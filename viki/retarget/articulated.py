"""Public orchestration of the articulated object-relative Shadow methods.

This module runs the two registered articulated methods end to end: hand
fitting on an explicitly supplied fitting model, object-relative palm targets,
framewise constrained IK against the complete vendor assembly, validated
retiming, and — only on an accepted full-path check — a schema-10 plan archive.

It owns no numerical objective.  Every solve, check and archive is delegated to
the public helper of its own package (``hand_fit``, ``object_targets``,
``framewise``, ``refinement``, ``validation``, ``timing``,
``control_archive``).  Pinocchio and the collision geometry are imported and
built lazily; importing this module loads no SDK, GPU or robotics stack.

Method semantics
----------------
``shadow-verified-continuation-v1`` requires a pinned prefix control whose
source SHA-256, full joint order, world frame, base pose and source clock prefix
are checked against this episode before anything is solved.  Equal synthetic
timestamps alone are not enough: ``ArticulatedRetargetConfig.prefix_source_sha256``
must equal this episode's ``cln.npz`` digest.  That CLN binding is separate from
the report's ``source_sha256``, which names the older polished *command*
artifact the prefix was regressed against and is kept as
``older_control_origin_sha256``, never compared with the CLN digest.  The frozen
commands and their action times are carried bitwise and are never refined.

``shadow-anatomical-object-v1`` has no prefix and starts from ``initial_q`` or
the RobotConfig home pose with zero wrist angles.

The result is a kinematic control.  Contact, task success, physics and hardware
readiness stay unverified; optimizer termination is reported separately from the
accepted constraint set.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from viki.contracts import (
    ARTICULATED_PREFIX_METHOD,
    PLAN_V10_KEYS,
    WORKSPACE_ROOT,
    ArticulatedRetargetConfig,
    Episode,
)
from viki.runs import atomic_json, file_hash, recording

from .archive import write_hdf5_archive
from .articulated_config import retarget_method_info
from .control_archive import (
    CONTROL_KEYS,
    control_plan_archive,
    validate_imported_control,
)
from .frames import base_rotation, calibration_rotation_to_robot, calibration_to_robot
from .framewise import SHADOW_FRAMEWISE_V1, solve_framewise_targets
from .hand_fit import fit_hand_geometry
from .hand_profiles import HUMAN_FROM_SHADOW, SHADOW_SEGMENT_DIRECTIONS_V1
from .object_targets import OBJECT_LIFT_RELATIVE_V1, object_relative_palm_targets
from .plans import register_plan, validate_plan_id
from .refinement import SHADOW_CLEARANCE_REFINEMENT_V1, refine_clearance_frames
from .robots import normalize_robot
from .solver import PinocchioKinematics
from .timing import retime_commands
from .validation import SHADOW_KINEMATIC_VALIDATION_V1, validate_articulated_commands

__all__ = ["retarget_articulated_episode"]

WRIST_JOINTS = ("rh_WRJ2", "rh_WRJ1")
SELF_CLEARANCE_M = 0.001
COLLISION_PAIRS = 8
FINGER_BLEND_FRAMES = 20


def _notify(report, **fields: Any) -> None:
    if report is not None:
        report(**fields)


def _require_file(value: object, label: str, suffix: str | None = None) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{label} must be a filesystem path")
    path = Path(value).expanduser()
    if not path.is_file():
        raise ValueError(f"{label} does not exist: {path}")
    if suffix is not None and path.suffix.lower() != suffix:
        raise ValueError(f"{label} must be a {suffix} file, got {path}")
    return path.resolve()


def _workspace_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty path string")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(WORKSPACE_ROOT) / path
    return path


def _mesh_files(urdf: Path) -> tuple[Path, ...]:
    """Collision/visual meshes referenced by ``urdf``, resolved on disk."""
    tree = ET.parse(urdf)
    root = tree.getroot()
    elements = [
        element
        for link in root.iter("link")
        for collision in link.findall("collision")
        for element in collision.iter("mesh")
    ]
    if not elements:
        elements = list(root.iter("mesh"))
    found = set()
    for element in elements:
        name = (element.get("filename") or "").strip().replace("file://", "")
        if not name:
            raise ValueError(f"assembly URDF {urdf} has a mesh without a filename")
        if name.startswith("package://"):
            raise ValueError(
                f"assembly URDF {urdf} references an unresolved package mesh {name!r}"
            )
        path = Path(name)
        if not path.is_absolute():
            path = urdf.parent / path
        if not path.is_file():
            raise ValueError(f"assembly URDF collision mesh does not exist: {path}")
        found.add(path.resolve())
    if not found:
        raise ValueError(f"assembly URDF {urdf} references no collision meshes")
    return tuple(sorted(found))


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _joint_names_from_model(model, robot) -> tuple[str, ...]:
    """Six arm joints, the two vendor wrist joints, then the 22 finger joints."""
    arm = tuple(robot.joint_names)
    hand = [str(name) for name in model.names if str(name).startswith("rh_")]
    missing = [name for name in WRIST_JOINTS if name not in hand]
    if missing:
        raise ValueError(f"assembly URDF is missing vendor wrist joint(s) {missing}")
    fingers = [name for name in hand if name not in WRIST_JOINTS]
    return arm + WRIST_JOINTS + tuple(fingers)


def _limits(model, robot, names) -> tuple[np.ndarray, np.ndarray]:
    arm = tuple(robot.joint_names)
    lower, upper = [], []
    for index, name in enumerate(names):
        if index < len(arm):
            low, high = robot.position_limits[index]
        else:
            joint = int(model.getJointId(name))
            if joint >= model.njoints:
                raise ValueError(f"assembly URDF does not declare joint {name!r}")
            q_index = int(model.idx_qs[joint])
            low = float(model.lowerPositionLimit[q_index])
            high = float(model.upperPositionLimit[q_index])
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError(f"joint {name!r} needs a finite, non-empty URDF range")
        lower.append(float(low))
        upper.append(float(high))
    return np.asarray(lower), np.asarray(upper)


def _speed_limits(model, names) -> np.ndarray:
    limits = []
    for name in names:
        joint = int(model.getJointId(name))
        index = int(model.idx_vs[joint])
        value = float(model.velocityLimit[index])
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"joint {name!r} needs a finite positive URDF speed limit")
        limits.append(value)
    return np.asarray(limits)


def _floor_in_robot_base(cfg: ArticulatedRetargetConfig) -> tuple[tuple[float, float, float], float]:
    """Calibration-frame table plane ``z = 0`` expressed in the robot base.

    ``calibration_to_robot`` maps ``p_robot = R^T (p_cal - base_position)``.  The
    plane through the calibration origin with normal ``+z`` therefore has
    robot-frame normal ``R^T z`` and signed offset ``-z . base_position``.
    """
    rotation = base_rotation(cfg.base_rpy_deg)
    normal = rotation.T @ np.asarray((0.0, 0.0, 1.0))
    normal = normal / np.linalg.norm(normal)
    points = (np.zeros(3) - np.asarray(cfg.base_position)) @ rotation
    offset = float(normal @ points)
    return (float(normal[0]), float(normal[1]), float(normal[2])), offset


def _compare(value: object, expected, label: str) -> None:
    actual = np.asarray(value, dtype=np.float64)
    if actual.shape != np.shape(expected) or not np.array_equal(
        actual, np.asarray(expected, dtype=np.float64)
    ):
        raise ValueError(
            f"prefix {label} does not match this retarget request: "
            f"prefix={actual.tolist()}, requested={np.asarray(expected).tolist()}"
        )


#: The one documented optional member of a legacy prefix candidate.  It is a
#: recording-side reference clock, not part of ``CONTROL_KEYS``: it is kept as
#: lineage and checked for integer dtype and frame alignment, never used as the
#: action clock.  Any other extra key is an undocumented schema change.
PREFIX_OPTIONAL_KEYS: tuple[str, ...] = ("reference_timestamps",)


def _prefix_reference_clock(values: object, frames: int, label: str) -> np.ndarray:
    """Validate the optional legacy reference clock: integer, 1-D, row-aligned."""
    array = np.asarray(values)
    if array.dtype == np.bool_ or array.dtype.kind not in "iu":
        raise ValueError(
            f"prefix control {label} must be integer microseconds, got dtype "
            f"{array.dtype}"
        )
    if array.ndim != 1:
        raise ValueError(
            f"prefix control {label} must be 1-D, got shape {array.shape}"
        )
    if array.shape[0] != frames:
        raise ValueError(
            f"prefix control {label} must align with the {frames} control rows, "
            f"got {array.shape[0]}"
        )
    return array.astype(np.int64, copy=True)


def _prefix_control(ep: Episode, cfg: ArticulatedRetargetConfig, frame: str):
    """Read and pin the verified continuation prefix, or raise.

    The saved candidate may carry the documented legacy optional
    ``reference_timestamps`` beside the ten ``CONTROL_KEYS``.  Only those keys
    are interpreted; the file is read as-is and its complete key set and
    reference clock are preserved as lineage, so nothing is rewritten and no
    unknown key is silently dropped.

    Two different digests are involved and are never conflated.  The report's
    ``source_sha256`` names the *older polished command artifact* the prefix was
    regressed against (recorded as ``older_control_origin_sha256``), while
    ``cfg.prefix_source_sha256`` independently binds this episode's ``cln.npz``
    (checked here).  If the report itself carries ``source_cln_sha256`` or
    ``episode_cln_sha256`` the CLN link is verified; otherwise the lineage says
    the link is declared by the pinned config, not proved by the report.
    """
    control_file = _require_file(cfg.prefix_control, "prefix_control", ".npz")
    report_file = _require_file(cfg.prefix_report, "prefix_report", ".json")
    control_sha = file_hash(control_file)
    if control_sha != cfg.prefix_sha256:
        raise ValueError(
            "prefix_control does not match prefix_sha256: "
            f"expected {cfg.prefix_sha256}, actual {control_sha}"
        )
    cln_sha = file_hash(ep.cln_npz)
    if cln_sha != cfg.prefix_source_sha256:
        raise ValueError(
            "prefix_source_sha256 does not match this episode's cln.npz: "
            f"expected {cfg.prefix_source_sha256}, actual {cln_sha}"
        )
    with np.load(control_file, allow_pickle=False) as archive:
        # The complete saved mapping is kept bitwise as stored; only CONTROL_KEYS
        # are interpreted by validate_imported_control.
        control = {key: archive[key].copy() for key in archive.files}
    missing = [key for key in CONTROL_KEYS if key not in control]
    if missing:
        raise ValueError(f"prefix control is missing required keys: {missing}")
    unexpected = sorted(
        key for key in control
        if key not in CONTROL_KEYS and key not in PREFIX_OPTIONAL_KEYS
    )
    if unexpected:
        raise ValueError(
            "prefix control has undocumented keys; only "
            f"{list(PREFIX_OPTIONAL_KEYS)} may accompany CONTROL_KEYS: {unexpected}"
        )
    canonical = {key: control[key] for key in CONTROL_KEYS}
    summary = validate_imported_control(canonical)
    frames = int(summary["frames"])
    reference_clock = None
    if "reference_timestamps" in control:
        reference_clock = _prefix_reference_clock(
            control["reference_timestamps"], frames, "reference_timestamps"
        )
    prefix_report = json.loads(report_file.read_text())
    if prefix_report.get("accepted_kinematic_control") is not True:
        raise ValueError("prefix report did not accept the prefix control")
    # ``source_sha256`` is the older polished command origin, not a CLN digest.
    older_origin = prefix_report.get("source_sha256")
    older_origin_sha256 = (
        None if older_origin is None else (str(older_origin).strip().lower() or None)
    )
    reported_cln = [
        str(prefix_report[key]).strip().lower()
        for key in ("source_cln_sha256", "episode_cln_sha256")
        if prefix_report.get(key) is not None
    ]
    for value in reported_cln:
        if value != cln_sha:
            raise ValueError(
                "prefix report CLN digest does not match this episode's cln.npz: "
                f"report={value}, actual={cln_sha}"
            )
    declared_frame = prefix_report.get("coordinate_frame") or prefix_report.get("world_frame")
    if declared_frame is not None and str(declared_frame).strip() != frame:
        raise ValueError(
            f"prefix world frame {declared_frame!r} does not match {frame!r}"
        )
    if prefix_report.get("frames") is not None and int(prefix_report["frames"]) != frames:
        raise ValueError(
            "prefix report frame count does not match the control: "
            f"report={prefix_report['frames']!r}, control={frames}"
        )
    if prefix_report.get("duration_s") is not None:
        action = summary["action_timestamps_us"]
        span_s = (int(action[-1]) - int(action[0])) / 1e6
        if abs(float(prefix_report["duration_s"]) - span_s) > 1e-6:
            raise ValueError(
                "prefix report duration does not match the action clock: "
                f"report={prefix_report['duration_s']!r}, control={span_s}"
            )
    _compare(control["base_position"], cfg.base_position, "base_position")
    _compare(control["base_rpy_deg"], cfg.base_rpy_deg, "base_rpy_deg")
    for key in ("base_position", "base_rpy_deg"):
        if key in prefix_report:
            _compare(prefix_report[key], getattr(cfg, key), key)
    action = summary["action_timestamps_us"]
    lineage = {
        "control_sha256": cfg.prefix_sha256,
        "report_sha256": file_hash(report_file),
        "control_mapping_keys": sorted(str(key) for key in control),
        "optional_reference_clock": None if reference_clock is None else {
            "key": "reference_timestamps",
            "units": "microseconds",
            "frames": int(reference_clock.shape[0]),
            "span_us": [int(reference_clock[0]), int(reference_clock[-1])],
        },
        "older_control_origin_sha256": older_origin_sha256,
        "older_control_origin_meaning": "prefix_report.source_sha256: the older "
        "polished command artifact this prefix was regressed against; it is not "
        "this episode's cln.npz digest",
        "source_episode": {
            "episode_id": str(ep.id),
            "cln_sha256": cln_sha,
            "binding": "ArticulatedRetargetConfig.prefix_source_sha256, checked "
            "here against this episode's cln.npz",
            "report_proof": (
                "verified: the prefix report carries its own CLN digest"
                if reported_cln else
                "declared by pinned config only; the prefix report carries no "
                "CLN digest"
            ),
        },
        "action_span_us": [int(action[0]), int(action[-1])],
        "accepted_kinematic_control": True,
    }
    return control, summary, prefix_report, control_file, report_file, lineage


def _prefix_urdf(prefix_report: Mapping[str, Any], key: str, candidates, label: str) -> Path:
    for name in candidates:
        value = prefix_report.get(name)
        if isinstance(value, str) and value.strip():
            path = _workspace_path(value, f"prefix report {name}")
            if not path.is_file():
                raise ValueError(f"prefix report {name} does not exist: {path}")
            return path.resolve()
    raise ValueError(f"prefix report does not name the {label} it was computed against")


def _validate_prefix_order(summary, names, fitting, assembly, prefix_report) -> None:
    if tuple(summary["joint_names"]) != tuple(names):
        raise ValueError(
            "prefix joint order does not match the assembly joint order; expected "
            f"{list(names)}, got {list(summary['joint_names'])}"
        )
    supplied_fitting = _prefix_urdf(
        prefix_report, "source_urdf", ("source_urdf", "fitting_urdf"), "fitting model",
    )
    if file_hash(supplied_fitting) != file_hash(fitting):
        raise ValueError("prefix report fitting model differs from fitting_urdf")
    supplied_assembly = _prefix_urdf(
        prefix_report, "new_urdf", ("new_urdf", "assembly_urdf", "urdf"), "assembly",
    )
    if file_hash(supplied_assembly) != file_hash(assembly):
        raise ValueError("prefix report assembly differs from assembly_urdf")


def _integer_clock(raw, label: str) -> tuple[np.ndarray, dict]:
    """Validate a cached microsecond clock without touching any pose."""
    values = np.asarray(raw)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{label} timestamps must be a non-empty vector")
    if np.issubdtype(values.dtype, np.floating):
        if not np.isfinite(values).all() or not np.array_equal(values, np.rint(values)):
            raise ValueError(f"{label} timestamps must be integer microseconds")
    elif not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{label} timestamps must be integer microseconds")
    times = values.astype(np.int64, copy=False)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{label} timestamps must be strictly increasing")
    return times, {
        "frames": int(times.shape[0]),
        "first_us": int(times[0]),
        "last_us": int(times[-1]),
    }


def _cln_clock(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        if "timestamps" not in data.files:
            raise ValueError(f"{path} has no timestamps")
        _, clock = _integer_clock(data["timestamps"], "cln.npz")
        frame = data["coordinate_frame"] if "coordinate_frame" in data.files else None
    clock["coordinate_frame"] = (
        str(np.asarray(frame).item()) if frame is not None else None
    )
    return clock


def _selected_object_ids(available: tuple[str, ...], selection: tuple[str, ...]) -> tuple[str, ...]:
    if not available:
        raise ValueError("object input declares no object IDs")
    if not selection:
        return available
    missing = [name for name in selection if name not in available]
    if missing:
        raise ValueError(
            f"requested object ID(s) {missing} are absent from the object input; "
            f"available: {list(available)}"
        )
    return selection


def _object_input(ep: Episode, cfg: ArticulatedRetargetConfig) -> dict:
    """Pin the declared object track and its clock metadata, without estimating."""
    selection = tuple(str(name) for name in (cfg.object_ids or ()))
    if cfg.object_tracks_path:
        if cfg.object_pose_provenance is None:
            raise ValueError(
                "explicit pose_provenance is required for a supplied object track"
            )
        path = _require_file(cfg.object_tracks_path, "object_tracks_path", ".npz")
        with np.load(path, allow_pickle=False) as data:
            required = ("poses_world", "object_ids", "valid", "timestamps_us", "world_frame")
            missing = [key for key in required if key not in data.files]
            if missing:
                raise ValueError(f"supplied object track lacks keys {missing}")
            ids = tuple(str(value) for value in np.asarray(data["object_ids"]).ravel())
            poses = np.asarray(data["poses_world"])
            valid = np.asarray(data["valid"])
            _, clock = _integer_clock(data["timestamps_us"], "supplied object track")
            world = str(np.asarray(data["world_frame"]).item())
        selected = _selected_object_ids(ids, selection)
        count = clock["frames"]
        if poses.shape != (count, len(ids), 4, 4) or valid.shape != (count, len(ids)):
            raise ValueError(
                "supplied object track shapes are not aligned: expected "
                f"({count}, {len(ids)}, 4, 4) poses and ({count}, {len(ids)}) valid"
            )
        clock["world_frame"] = world
        return {
            "source_kind": "supplied",
            "path": str(path),
            "sha256": file_hash(path),
            "pose_provenance": cfg.object_pose_provenance,
            "min_object_confidence": float(cfg.min_object_confidence),
            "available_object_ids": list(ids),
            "selected_object_ids": list(selected),
            "clock": clock,
        }

    if cfg.object_pose_provenance is not None:
        raise ValueError(
            "pose_provenance applies only to a supplied tracks_path; native "
            "object-model provenance is preserved from its inputs"
        )
    path = ep.object_models_npz
    if not path.is_file():
        raise ValueError(
            f"episode {ep.id} has neither object_tracks_path nor {path.name}"
        )
    with np.load(path, allow_pickle=False) as data:
        missing = [
            key for key in ("schema", "object_ids", "track_confidence")
            if key not in data.files
        ]
        if missing:
            raise ValueError(f"native object models lack keys {missing}")
        schema = str(np.asarray(data["schema"]).item())
        ids = tuple(str(int(value)) for value in np.asarray(data["object_ids"]).ravel())
        confidence = np.asarray(data["track_confidence"])
        frame = data["coordinate_frame"] if "coordinate_frame" in data.files else None
    if confidence.ndim != 2 or confidence.shape[1] != len(ids):
        raise ValueError(
            "native object-model track_confidence must align one column per object"
        )
    selected = _selected_object_ids(ids, selection)
    return {
        "source_kind": "native_object_models",
        "path": str(path),
        "sha256": file_hash(path),
        "schema": schema,
        "pose_provenance": None,
        "min_object_confidence": float(cfg.min_object_confidence),
        "available_object_ids": list(ids),
        "selected_object_ids": list(selected),
        "clock": {
            "source": "recorded scene sync_us, verified against the recording at execution",
            "frames": int(confidence.shape[0]),
            "coordinate_frame": (
                str(np.asarray(frame).item()) if frame is not None else None
            ),
        },
    }


def articulated_input_preflight(
    ep: Episode,
    cfg: ArticulatedRetargetConfig,
    *,
    plan_id: str,
) -> dict:
    """Resolve and pin every declared input of an articulated retarget.

    This is the data-only half of :func:`retarget_articulated_episode`: it
    validates the method/prefix invariants, resolves workspace-root-relative
    paths, verifies prefix pins, and reads clock and object metadata from the
    archives. It builds no robot model, runs no FK, no fitting and no solve, so
    a request can be normalized or queued before any work is admitted. The
    execution stage rechecks every pin through the same function.
    """
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    if not isinstance(cfg, ArticulatedRetargetConfig):
        raise TypeError("cfg must be an ArticulatedRetargetConfig")
    name = validate_plan_id(plan_id)
    information = retarget_method_info(cfg.method)
    if information.status != "experimental":
        raise ValueError(f"method {cfg.method!r} is not an experimental articulated method")
    if not ep.cln_npz.is_file():
        raise ValueError(f"episode {ep.id} has no cln.npz")
    prefix_keys = ("prefix_control", "prefix_report", "prefix_sha256",
                   "prefix_source_sha256")
    if cfg.method == ARTICULATED_PREFIX_METHOD:
        missing_prefix = [key for key in prefix_keys if getattr(cfg, key) is None]
        if missing_prefix:
            raise ValueError(f"continuation requires {missing_prefix}")
    else:
        if any(getattr(cfg, key) is not None for key in prefix_keys):
            raise ValueError(f"{cfg.method} is prefix-free")

    fitting = _require_file(cfg.fitting_urdf, "fitting_urdf", ".urdf")
    assembly = _require_file(cfg.assembly_urdf, "assembly_urdf", ".urdf")
    meshes = _mesh_files(assembly)
    cln_sha = file_hash(ep.cln_npz)
    clock = _cln_clock(ep.cln_npz)

    inputs = [
        {"name": "cln", "path": str(ep.cln_npz), "sha256": cln_sha},
        {"name": "fitting_urdf", "path": str(fitting), "sha256": file_hash(fitting)},
        {"name": "assembly_urdf", "path": str(assembly), "sha256": file_hash(assembly)},
    ]
    for path in meshes:
        inputs.append({
            "name": f"assembly_mesh:{path.name}",
            "path": str(path),
            "sha256": file_hash(path),
        })

    prefix_files: dict[str, str | None] = {"prefix_control": None, "prefix_report": None}
    if cfg.method == ARTICULATED_PREFIX_METHOD:
        control = _require_file(cfg.prefix_control, "prefix_control", ".npz")
        report_file = _require_file(cfg.prefix_report, "prefix_report", ".json")
        control_sha = file_hash(control)
        if control_sha != cfg.prefix_sha256:
            raise ValueError(
                "prefix_control does not match prefix_sha256: "
                f"expected {cfg.prefix_sha256}, actual {control_sha}"
            )
        if cln_sha != cfg.prefix_source_sha256:
            raise ValueError(
                "prefix_source_sha256 does not match this episode's cln.npz: "
                f"expected {cfg.prefix_source_sha256}, actual {cln_sha}"
            )
        import json
        prefix_report = json.loads(report_file.read_text())
        if not isinstance(prefix_report, Mapping):
            raise ValueError("prefix report must be a JSON object")
        supplied_fitting = _prefix_urdf(
            prefix_report, "source_urdf", ("source_urdf", "fitting_urdf"), "fitting model",
        )
        if file_hash(supplied_fitting) != file_hash(fitting):
            raise ValueError("prefix report fitting model differs from fitting_urdf")
        supplied_assembly = _prefix_urdf(
            prefix_report, "new_urdf", ("new_urdf", "assembly_urdf", "urdf"), "assembly",
        )
        if file_hash(supplied_assembly) != file_hash(assembly):
            raise ValueError("prefix report assembly differs from assembly_urdf")
        prefix_files = {"prefix_control": str(control), "prefix_report": str(report_file)}
        inputs.append({"name": "prefix_control", "path": str(control), "sha256": control_sha})
        inputs.append({
            "name": "prefix_report",
            "path": str(report_file),
            "sha256": file_hash(report_file),
        })

    object_input = _object_input(ep, cfg)
    inputs.append({
        "name": ("object_tracks" if object_input["source_kind"] == "supplied"
                 else "object_models"),
        "path": object_input["path"],
        "sha256": object_input["sha256"],
    })

    return {
        "plan_id": name,
        "method": {
            "name": cfg.method,
            "status": information.status,
            "lane": information.lane,
            "requires_prefix": information.requires_prefix,
            "production_ready": information.production_ready,
        },
        "clock": clock,
        "object_input": object_input,
        "inputs": inputs,
        "files": {
            "cln": str(ep.cln_npz),
            "fitting_urdf": str(fitting),
            "assembly_urdf": str(assembly),
            "assembly_meshes": [str(path) for path in meshes],
            **prefix_files,
        },
        "profiles": {
            "hand_fit": SHADOW_SEGMENT_DIRECTIONS_V1.name,
            "object_target": OBJECT_LIFT_RELATIVE_V1.name,
            "framewise": SHADOW_FRAMEWISE_V1.name,
            "refinement": SHADOW_CLEARANCE_REFINEMENT_V1.name,
            "validation": SHADOW_KINEMATIC_VALIDATION_V1.name,
        },
    }


def retarget_articulated_episode(
    ep: Episode,
    cfg: ArticulatedRetargetConfig,
    *,
    plan_id: str,
    report=None,
) -> str:
    """Run one registered articulated method and archive the accepted plan.

    Returns the plan path of the new completed ``retarget`` run.  The named plan
    is registered only after that run completes; a failed solve or check keeps
    the candidate, protocol, head/validation traces and optimizer diagnostics
    under the failed run directory and raises.
    """
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    if not isinstance(cfg, ArticulatedRetargetConfig):
        raise TypeError("cfg must be an ArticulatedRetargetConfig")
    name = validate_plan_id(plan_id)
    information = retarget_method_info(cfg.method)
    if information.status != "experimental":
        raise ValueError(f"method {cfg.method!r} is not an experimental articulated method")
    from viki.perception import load_hand_geometry, load_object_pose_batch
    preflight = articulated_input_preflight(ep, cfg, plan_id=name)
    fitting = Path(preflight["files"]["fitting_urdf"])
    assembly = Path(preflight["files"]["assembly_urdf"])
    meshes = tuple(Path(path) for path in preflight["files"]["assembly_meshes"])
    hand = load_hand_geometry(ep)
    batch = load_object_pose_batch(
        ep,
        tracks_path=cfg.object_tracks_path,
        object_ids=cfg.object_ids or None,
        pose_provenance=cfg.object_pose_provenance,
        min_confidence=cfg.min_object_confidence,
    )
    if not np.array_equal(batch.timestamps_us, hand.timestamps_us):
        raise ValueError("object and hand tracks are on different clocks")
    if batch.coordinate_frame != hand.coordinate_frame:
        raise ValueError(
            f"object world frame {batch.coordinate_frame!r} does not match the hand "
            f"frame {hand.coordinate_frame!r}"
        )
    source_times = np.asarray(hand.timestamps_us, dtype=np.int64).copy()
    frames = int(source_times.shape[0])
    cln_sha = file_hash(ep.cln_npz)

    prefix = prefix_summary = prefix_report = prefix_lineage = None
    prefix_files: list[Path] = []
    frozen = 0
    if cfg.method == ARTICULATED_PREFIX_METHOD:
        prefix, prefix_summary, prefix_report, _, _, prefix_lineage = _prefix_control(
            ep, cfg, hand.coordinate_frame
        )
        frozen = int(prefix_summary["frames"])
        if frozen >= frames:
            raise ValueError(
                f"prefix has {frozen} frames but the episode has {frames}"
            )
        if not np.array_equal(prefix["source_timestamps"], source_times[:frozen]):
            raise ValueError("prefix source timestamps are not a prefix of cln.npz")
        prefix_files = [
            _require_file(cfg.prefix_control, "prefix_control", ".npz"),
            _require_file(cfg.prefix_report, "prefix_report", ".json"),
        ]

    from viki.runs import json_value

    base = {
        "method": cfg.method,
        "method_status": information.status,
        "production_ready": information.production_ready,
        "plan_id": name,
        "fitting_urdf": {"path": str(fitting), "sha256": file_hash(fitting)},
        "assembly_urdf": {"path": str(assembly), "sha256": file_hash(assembly)},
        "assembly_collision_meshes": {
            str(path): file_hash(path) for path in meshes
        },
        "base_position": list(cfg.base_position),
        "base_rpy_deg": list(cfg.base_rpy_deg),
        "coordinate_frame": hand.coordinate_frame,
        "clock": {"frames": frames, "first_us": int(source_times[0]),
                  "last_us": int(source_times[-1]), "sha256": cln_sha},
        "object_pose_provenance": json_value(batch.provenance),
        "object_ids": list(batch.object_ids),
        "profiles": {
            "hand_fit": SHADOW_SEGMENT_DIRECTIONS_V1.name,
            "object_target": OBJECT_LIFT_RELATIVE_V1.name,
            "framewise": SHADOW_FRAMEWISE_V1.name,
            "refinement": SHADOW_CLEARANCE_REFINEMENT_V1.name,
            "validation": SHADOW_KINEMATIC_VALIDATION_V1.name,
        },
        "self_collision_clearance_m": SELF_CLEARANCE_M,
        "collision_pairs": COLLISION_PAIRS,
        "frozen_prefix_frames": frozen,
        "prefix_lineage": prefix_lineage,
        "task_unverified": True,
        "physics_unverified": True,
        "hardware_ready": False,
    }
    inputs = [ep.cln_npz, fitting, assembly, *meshes, *prefix_files]
    if cfg.object_tracks_path:
        inputs.append(_require_file(cfg.object_tracks_path, "object_tracks_path", ".npz"))
    elif ep.object_models_npz.is_file():
        inputs.append(ep.object_models_npz)

    with recording(ep, "retarget", config=base, inputs=inputs) as run:
        selected = replace(ep, plan_run_dir=run.directory)
        run.ep = selected
        run.value["plan_id"] = name
        run.value["method"] = cfg.method
        run.save()
        import pinocchio as pin

        robot = normalize_robot("ur10")
        fitting_model = pin.buildModelFromUrdf(str(fitting))
        model = pin.buildModelFromUrdf(str(assembly))
        collision_model = pin.buildGeomFromUrdf(
            model, str(assembly), pin.GeometryType.COLLISION
        )
        names = _joint_names_from_model(model, robot)
        arm_count = len(robot.joint_names)
        active = names[: arm_count + len(WRIST_JOINTS)]
        finger_names = names[arm_count + len(WRIST_JOINTS):]
        if len(finger_names) != 22:
            raise ValueError(
                f"assembly exposes {len(finger_names)} finger joints, expected 22"
            )
        if prefix is not None:
            _validate_prefix_order(
                prefix_summary, names, fitting, assembly, prefix_report
            )
        lower, upper = _limits(model, robot, names)
        position_limits = np.column_stack((lower, upper))
        speeds = _speed_limits(model, names)

        _notify(report, stage="articulated_fit", frames=frames)
        fit_report: dict[str, Any] = {}
        fitted = fit_hand_geometry(
            hand, fitting_model,
            profile=SHADOW_SEGMENT_DIRECTIONS_V1, report=fit_report,
        )
        missing = [joint for joint in finger_names if joint not in fitted]
        if missing:
            raise ValueError(f"hand fit did not produce finger joints {missing}")
        fingers = np.column_stack([fitted[joint] for joint in finger_names]).astype(
            np.float32
        )
        if prefix is not None:
            prefix_commands = np.asarray(prefix["commands"], dtype=np.float32)
            if prefix_commands.shape != (frozen, len(names)):
                raise ValueError("prefix command matrix shape does not match the assembly")
            fingers[:frozen] = prefix_commands[:, arm_count + len(WRIST_JOINTS):]
            for index in range(frozen, min(frozen + FINGER_BLEND_FRAMES, frames)):
                u = (index - frozen + 1) / FINGER_BLEND_FRAMES
                weight = u * u * (3.0 - 2.0 * u)
                fingers[index] = (
                    (1.0 - weight) * fingers[frozen - 1] + weight * fingers[index]
                )

        positions, rotations, carry, phases = object_relative_palm_targets(
            hand,
            object_poses_world=batch.poses_world,
            object_ids=batch.object_ids,
            object_timestamps_us=batch.timestamps_us,
            object_valid=batch.valid,
            coordinate_frame=batch.coordinate_frame,
            profile=OBJECT_LIFT_RELATIVE_V1,
        )
        rotations = rotations @ HUMAN_FROM_SHADOW
        positions = calibration_to_robot(positions, cfg.base_position, cfg.base_rpy_deg)
        rotations = calibration_rotation_to_robot(rotations, cfg.base_rpy_deg)
        if prefix is not None:
            positions[:frozen] = np.asarray(prefix["target_positions"], dtype=float)
            rotations[:frozen] = np.asarray(prefix["target_rotations"], dtype=float)

        normal, offset = _floor_in_robot_base(cfg)
        kinematics = PinocchioKinematics(
            SimpleNamespace(model=model, collision_model=collision_model),
            "rh_palm",
            actuated_joint_names=active,
            actuated_position_limits=[tuple(pair) for pair in position_limits[: len(active)]],
            reference_q=np.zeros(len(active)),
            passive_joint_positions={
                joint: fingers[:, index].astype(float)
                for index, joint in enumerate(finger_names)
            },
            gripper_prefix="rh_",
            floor_normal=normal,
            floor_offset_m=offset,
            collision_pairs=COLLISION_PAIRS,
            collision_min_distance_m=SELF_CLEARANCE_M,
        )
        if prefix is None:
            initial = (
                np.asarray(cfg.initial_q, dtype=np.float64)
                if cfg.initial_q is not None
                else np.r_[np.asarray(robot.home_q, dtype=np.float64),
                           np.zeros(len(WRIST_JOINTS))]
            )
        else:
            initial = np.asarray(prefix["commands"][frozen - 1, : len(active)], dtype=np.float64)
        if initial.shape != (len(active),) or not np.isfinite(initial).all():
            raise ValueError("initial arm state must be finite and have 8 values")

        protocol_path = run.directory / "protocol.json"
        protocol = dict(
            base,
            phases=[dict(phase) for phase in phases],
            initial_q=initial.tolist(),
            initialisation=(
                "prefix_last_8" if prefix is not None else
                ("config_initial_q" if cfg.initial_q is not None else "robot_home_zero_wrists")
            ),
            floor_in_robot_base={"normal": list(normal), "offset_m": offset},
            action_offset_us=(
                None if prefix is None else
                int(prefix["timestamps"][-1]) - int(prefix["source_timestamps"][-1])
            ),
            full_original_frame_indices=list(range(frames)),
            object_target_profile=OBJECT_LIFT_RELATIVE_V1.name,
            finger_blend_frames=FINGER_BLEND_FRAMES if prefix is not None else 0,
        )
        atomic_json(protocol_path, protocol)
        protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        _atomic_npz(
            run.directory / "finger_fit.npz",
            commands=fingers,
            joint_names=np.asarray(finger_names),
            source_timestamps=source_times,
            cln_sha256=np.asarray(cln_sha),
            fitting_urdf_sha256=np.asarray(file_hash(fitting)),
            prefix_sha256=np.asarray(cfg.prefix_sha256 or ""),
        )
        atomic_json(run.directory / "finger_fit.json", fit_report)

        def checkpoint(frame: int, rows: np.ndarray) -> None:
            _atomic_npz(
                run.directory / "ik_checkpoint.npz",
                q=np.asarray(rows, dtype=np.float32),
                frame_indices=np.arange(len(rows), dtype=np.int64),
                protocol_sha256=np.asarray(protocol_sha),
            )
            _notify(report, stage="articulated_ik", frame=frame, total=frames)

        def progress(diagnostic: Mapping[str, Any]) -> None:
            _notify(report, stage="articulated_frame", **dict(diagnostic))

        frozen_rows = None if prefix is None else np.asarray(
            prefix["commands"][:, : len(active)], dtype=np.float64
        )
        q, diagnostics = solve_framewise_targets(
            kinematics, positions, rotations,
            initial_q=initial,
            frozen_prefix_q=frozen_rows,
            profile=SHADOW_FRAMEWISE_V1,
            report=progress,
            checkpoint=checkpoint,
        )

        def build_commands(active_q: np.ndarray) -> np.ndarray:
            return np.column_stack((active_q, fingers)).astype(np.float32)

        def retime(active_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            commands = build_commands(active_q)
            clock = source_times.copy()
            if prefix is not None:
                clock[:frozen] = np.asarray(prefix["timestamps"], dtype=np.int64)
                clock[frozen:] += int(prefix["timestamps"][-1]) - int(
                    prefix["source_timestamps"][-1]
                )
            times, _margin = retime_commands(clock, commands, speeds)
            if prefix is not None:
                if not np.array_equal(
                    commands[:frozen], np.asarray(prefix["commands"], dtype=np.float32)
                ):
                    raise RuntimeError("retiming changed the frozen prefix commands")
                if not np.array_equal(times[:frozen], np.asarray(prefix["timestamps"], dtype=np.int64)):
                    raise RuntimeError("retiming changed the frozen prefix action times")
            return commands, times

        commands, times = retime(q)

        def write_optimizer_diagnostics(refinement_ledger=()) -> None:
            atomic_json(
                run.directory / "optimizer_diagnostics.json",
                {"framewise": [dict(item) for item in diagnostics],
                 "refinement": [dict(item) for item in refinement_ledger],
                 "scope": "optimizer termination only; not an acceptance, tracking or convergence claim"},
            )

        def build_control(commands: np.ndarray, times: np.ndarray,
                          traces: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "commands": np.asarray(commands, dtype=np.float32),
                "joint_names": np.asarray(names),
                "timestamps": np.asarray(times, dtype=np.int64),
                "source_timestamps": source_times,
                "base_position": np.asarray(cfg.base_position, dtype=np.float64),
                "base_rpy_deg": np.asarray(cfg.base_rpy_deg, dtype=np.float64),
                "target_positions": np.asarray(positions, dtype=np.float64),
                "target_rotations": np.asarray(rotations, dtype=np.float64),
                "position_error_m": np.asarray(traces["position_error_m"]),
                "orientation_error_rad": np.asarray(traces["orientation_error_rad"]),
            }

        def check(commands: np.ndarray, times: np.ndarray):
            return validate_articulated_commands(
                kinematics, commands,
                active_indices=np.arange(len(active)),
                timestamps=times,
                speed_limits=speeds,
                position_limits=position_limits,
                target_positions=positions,
                target_rotations=rotations,
                carry_mask=carry,
                profile=SHADOW_KINEMATIC_VALIDATION_V1,
            )

        validation, traces = check(commands, times)
        refinement_ledger: tuple[dict[str, Any], ...] = ()
        if not validation["accepted_kinematic_control"]:
            blocking = set(validation["failure_reasons"]) - {"floor margin", "collision margin"}
            offending = sorted(set(
                validation["checks"]["floor"]["offending_frame_indices"]
                + validation["checks"]["collision"]["offending_frame_indices"]
            ))
            actionable = [index for index in offending if index >= frozen]
            if blocking or not actionable:
                # A failed numerical path keeps everything needed to diagnose
                # it: the candidate control, the report, the traces and the
                # optimizer termination diagnostics.  No plan is registered.
                atomic_json(run.directory / "validation_report.json", validation)
                _atomic_npz(run.directory / "validation_traces.npz", **traces)
                _atomic_npz(
                    run.directory / "candidate.npz",
                    **build_control(commands, times, traces),
                )
                write_optimizer_diagnostics()
                raise RuntimeError(
                    "articulated control is not accepted and cannot be refined: "
                    + ", ".join(validation["failure_reasons"])
                )
            _notify(report, stage="articulated_refinement", frames=actionable)
            active_q = np.asarray(commands[:, : len(active)], dtype=np.float32)
            refined, refinement_ledger = refine_clearance_frames(
                kinematics, active_q, positions, rotations,
                frames=actionable,
                frozen_prefix_frames=frozen,
                report=lambda entry: _notify(report, stage="articulated_refine_frame", **entry),
                profile=SHADOW_CLEARANCE_REFINEMENT_V1,
            )
            commands, times = retime(refined)
            validation, traces = check(commands, times)

        atomic_json(
            run.directory / "optimizer_diagnostics.json",
            {"framewise": [dict(item) for item in diagnostics],
             "refinement": [dict(item) for item in refinement_ledger],
             "scope": "optimizer termination only; not an acceptance, tracking or convergence claim"},
        )
        atomic_json(run.directory / "validation_report.json", validation)
        _atomic_npz(run.directory / "validation_traces.npz", **traces)
        control = build_control(commands, times, traces)
        candidate_path = run.directory / "candidate.npz"
        _atomic_npz(candidate_path, **control)
        if not validation["accepted_kinematic_control"]:
            raise RuntimeError(
                "articulated control failed validation after exact refinement: "
                + ", ".join(validation["failure_reasons"])
            )

        source_metadata = {
            "computation": "retarget_articulated_episode",
            "method": cfg.method,
            "method_status": information.status,
            "production_ready": information.production_ready,
            "fitting_urdf": base["fitting_urdf"],
            "assembly_urdf": base["assembly_urdf"],
            "assembly_collision_meshes": base["assembly_collision_meshes"],
            "profiles": base["profiles"],
            "object_pose_provenance": base["object_pose_provenance"],
            "object_ids": base["object_ids"],
            "prefix_lineage": base["prefix_lineage"],
            "clock_sha256": cln_sha,
            "optimizer_termination": "diagnostics are termination only",
            "constraints_checked": "exact saved states and command segments",
            "task_success": "unverified",
            "physics_success": "unverified",
            "hardware_ready": False,
        }
        plan = control_plan_archive(
            control,
            urdf_path=assembly,
            coordinate_frame=hand.coordinate_frame,
            source_metadata=source_metadata,
            source_pose="hand_fit",
            origin="computed_control",
            validation_report=validation,
        )
        if set(plan) != set(PLAN_V10_KEYS):
            raise RuntimeError(
                "computed plan does not match PLAN_V10_KEYS: "
                f"missing={sorted(set(PLAN_V10_KEYS) - set(plan))}, "
                f"unexpected={sorted(set(plan) - set(PLAN_V10_KEYS))}"
            )
        if int(plan["schema_version"]) != 10:
            raise RuntimeError("computed plan must be schema version 10")
        if not np.array_equal(plan["source_timestamps_us"], source_times):
            raise RuntimeError("plan source clock changed during serialization")
        if not np.array_equal(plan["timestamps"], times):
            raise RuntimeError("plan action clock changed during serialization")
        write_hdf5_archive(selected.plan_h5, plan, schema="viki_plan_hdf5_v10")
        metrics = {
            "method": cfg.method,
            "frames": frames,
            "frozen_prefix_frames": frozen,
            "coordinate_frame": hand.coordinate_frame,
            "source_pose": "hand_fit",
            "solver_status": plan["solver_status"],
            "accepted_kinematic_control": bool(validation["accepted_kinematic_control"]),
            "refined_frames": len(refinement_ledger),
            "position_rmse_mm": float(
                np.sqrt(np.mean(np.square(control["position_error_m"], dtype=np.float64))) * 1000.0
            ),
            "position_max_mm": float(control["position_error_m"].max() * 1000.0),
            "orientation_max_rad": float(control["orientation_error_rad"].max()),
            "physical_success": False,
            "task_success": "unverified",
            "hardware_ready": False,
        }
        outputs = [
            selected.plan_h5, candidate_path, protocol_path,
            run.directory / "finger_fit.npz", run.directory / "finger_fit.json",
            run.directory / "optimizer_diagnostics.json",
            run.directory / "validation_report.json",
            run.directory / "validation_traces.npz",
            run.directory / "ik_checkpoint.npz",
        ]
        result_path = selected.plan_h5
        run.complete(outputs, metrics=metrics)
    register_plan(Episode(ep.root), name, run.run_id)
    return str(result_path)
