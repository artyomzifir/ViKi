"""Archive an externally checked Shadow control as a standard plan.

This module is a **serializer**, not a solver.  It accepts a control that was
either produced and checked outside this repository (``origin=
"imported_control"``, the default) or computed by the framewise solver and
accepted by the full-path kinematic checker (``origin="computed_control"``),
validates its declared structure, recomputes forward kinematics from the
caller's full vendor URDF, and returns a plan dictionary in the canonical
``PLAN_V10_KEYS`` layout.  It never runs IK, never runs the sequential baseline,
never substitutes a default gripper template, and never claims that the control
is newly solved, converged or physically successful.

The mapping layout matches ``data/full_shadow_20261203/control/candidate.npz``:
``commands (T, D)``, ``joint_names (D,)``, ``timestamps (T,)`` in action
microseconds, ``source_timestamps (T,)`` in recording microseconds,
``base_position (3,)`` / ``base_rpy_deg (3,)`` for the robot base in the
declared world frame, ``target_positions (T, 3)`` /
``target_rotations (T, 3, 3)`` **in the robot base frame**, and the imported
``position_error_m (T,)`` / ``orientation_error_rad (T,)`` residuals.

Frame handling is explicit and applied exactly once: the saved base transform
maps the robot-base targets into the declared world frame
(``coordinate_frame``).  No rig anchor, no relabelling and no second
application of the base transform exists on this path.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from viki.contracts import CommandTimeline, PLAN_V10_KEYS

# The arm half of the command matrix is exactly ``normalize_robot("ur10")``.
ROBOT_KEY = "ur10"

# All 24 actuated hand/wrist coordinates of the assembled Shadow right hand.
# THJ3 and LFJ5 are real vendor joints here; they are not forced to neutral.
SHADOW_HAND_WRIST_JOINTS: tuple[str, ...] = (
    "rh_WRJ2",
    "rh_WRJ1",
    "rh_FFJ4",
    "rh_FFJ3",
    "rh_FFJ2",
    "rh_FFJ1",
    "rh_LFJ5",
    "rh_LFJ4",
    "rh_LFJ3",
    "rh_LFJ2",
    "rh_LFJ1",
    "rh_MFJ4",
    "rh_MFJ3",
    "rh_MFJ2",
    "rh_MFJ1",
    "rh_RFJ4",
    "rh_RFJ3",
    "rh_RFJ2",
    "rh_RFJ1",
    "rh_THJ5",
    "rh_THJ4",
    "rh_THJ3",
    "rh_THJ2",
    "rh_THJ1",
)

EE_FRAME = "rh_palm"

# The vendor assembly mounts the Shadow forearm on the UR10 flange through a
# fixed joint.  Its transform is resolved from the passed URDF, never assumed.
MOUNT_PARENT_FRAME = "tool0"
MOUNT_CHILD_FRAME = "rh_forearm"

ORIGINS: tuple[str, ...] = ("imported_control", "computed_control")

#: ``solver_status`` written for a computed control whose exact arrays passed
#: the full-path kinematic check.  It names the scope of that check, not a
#: convergence or physical-success claim.
COMPUTED_SOLVER_STATUS = "framewise_complete"

CONTROL_KEYS: tuple[str, ...] = (
    "commands",
    "joint_names",
    "timestamps",
    "source_timestamps",
    "base_position",
    "base_rpy_deg",
    "target_positions",
    "target_rotations",
    "position_error_m",
    "orientation_error_rad",
)

_ROTATION_TOLERANCE = 1e-5

T_RIG_ALIGNMENT_UNAVAILABLE = (
    "T_calibration_rig is an identity placeholder for this imported named "
    "world, not a measured rig-to-calibration transform"
)


class _ValidatedControl:
    """Immutable-by-convention result of the pure input validation stage."""

    __slots__ = (
        "commands", "names", "arm", "hand", "hand_names", "timeline",
        "base_position", "base_rpy_deg", "target_positions", "target_rotations",
        "imported_position_error_m", "imported_orientation_error_rad",
        "action_seconds", "dt", "fps", "frames",
    )


def _integer_clock(values: object, label: str) -> np.ndarray:
    """Return a 1-D int64 clock; booleans and fractional input are rejected."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{label} must be a 1-D array, got shape {array.shape}")
    if array.dtype == np.bool_ or array.dtype.kind not in "iu":
        raise ValueError(f"{label} must be integer microseconds, got dtype {array.dtype}")
    if array.size == 0:
        raise ValueError(f"{label} must not be empty")
    return array.astype(np.int64, copy=True)


def _finite_matrix(values: object, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{label} must be a 2-D array, got shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{label} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    return array


def _joint_names(values: object) -> tuple[str, ...]:
    try:
        items = list(values)
    except TypeError as exc:  # pragma: no cover - defensive
        raise ValueError("joint_names must be a sequence of names") from exc
    names = tuple(str(item) for item in items)
    if not names:
        raise ValueError("joint_names must not be empty")
    if any(not name or name != name.strip() for name in names):
        raise ValueError("joint_names must be non-empty, unpadded names")
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"joint_names contains duplicates: {duplicates}")
    return names


def _proper_rotations(values: object, frames: int, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (frames, 3, 3):
        raise ValueError(f"{label} must have shape ({frames}, 3, 3), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    gram = np.einsum("tji,tjk->tik", array, array)
    if not np.allclose(gram, np.eye(3), atol=_ROTATION_TOLERANCE):
        raise ValueError(f"{label} rows must be orthonormal rotation matrices")
    determinant = np.linalg.det(array)
    if np.any(np.abs(determinant - 1.0) > _ROTATION_TOLERANCE):
        raise ValueError(f"{label} rows must be proper rotations (det = +1)")
    return array


def _non_negative(values: object, frames: int, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (frames,):
        raise ValueError(f"{label} must have shape ({frames},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    if np.any(array < 0.0):
        raise ValueError(f"{label} must be non-negative")
    return array


def _validate_control(control: Mapping[str, Any]) -> _ValidatedControl:
    """Validate the declared control before any kinematics code is imported."""
    if not isinstance(control, Mapping):
        raise ValueError("control must be a mapping of the declared arrays")
    missing = [key for key in CONTROL_KEYS if key not in control]
    unexpected = sorted(str(key) for key in control if key not in CONTROL_KEYS)
    if missing:
        raise ValueError(f"control is missing required keys: {missing}")
    if unexpected:
        raise ValueError(f"control has unexpected keys that would be dropped: {unexpected}")

    names = _joint_names(control["joint_names"])
    saved = np.asarray(control["commands"])
    if saved.dtype != np.float32:
        raise ValueError(
            "commands must be saved as float32 for this control-archive profile; "
            f"got dtype {saved.dtype}.  Refusing to coerce silently: the archived "
            "FK, targets and fingerprint must describe exactly the values that "
            "were checked, not a converted copy."
        )
    commands = _finite_matrix(control["commands"], "commands")
    frames, channels = commands.shape
    if frames < 2:
        raise ValueError("commands need at least two rows to define derivatives")
    if channels != len(names):
        raise ValueError(
            f"commands need one column per joint name ({len(names)}), got {channels}"
        )

    action = _integer_clock(control["timestamps"], "timestamps")
    source = _integer_clock(control["source_timestamps"], "source_timestamps")
    if len(action) != frames or len(source) != frames:
        raise ValueError(
            "timestamps, source_timestamps, commands and targets must align on "
            f"{frames} rows; got action {len(action)}, source {len(source)}"
        )
    timeline = CommandTimeline(
        source_timestamps_us=source,
        action_timestamps_us=action,
        source_frame_indices=np.arange(frames, dtype=np.int64),
    )

    base_position = np.asarray(control["base_position"], dtype=np.float64)
    if base_position.shape != (3,) or not np.isfinite(base_position).all():
        raise ValueError("base_position must be finite XYZ in the declared world frame")
    base_rpy_deg = np.asarray(control["base_rpy_deg"], dtype=np.float64)
    if base_rpy_deg.shape != (3,) or not np.isfinite(base_rpy_deg).all():
        raise ValueError("base_rpy_deg must be finite extrinsic XYZ degrees")

    target_positions = np.asarray(control["target_positions"], dtype=np.float64)
    if target_positions.shape != (frames, 3):
        raise ValueError(
            f"target_positions must have shape ({frames}, 3), got {target_positions.shape}"
        )
    if not np.isfinite(target_positions).all():
        raise ValueError("target_positions must be finite robot-base positions")
    target_rotations = _proper_rotations(
        control["target_rotations"], frames, "target_rotations"
    )
    imported_position_error_m = _non_negative(
        control["position_error_m"], frames, "position_error_m"
    )
    imported_orientation_error_rad = _non_negative(
        control["orientation_error_rad"], frames, "orientation_error_rad"
    )

    # Lazy import: the contract of this module is usable (and its input
    # validation testable) without the robotics stack.
    from viki.retarget.robots import normalize_robot

    robot = normalize_robot(ROBOT_KEY)
    arm_names = tuple(robot.joint_names)
    expected = set(arm_names) | set(SHADOW_HAND_WRIST_JOINTS)
    declared = set(names)
    missing_joints = sorted(expected - declared)
    unexpected_joints = sorted(declared - expected)
    if missing_joints or unexpected_joints:
        raise ValueError(
            "control joint_names must be exactly the six UR10 arm joints plus all "
            "declared Shadow hand/wrist joints; "
            f"missing={missing_joints}, unexpected={unexpected_joints}"
        )

    arm_columns = [names.index(name) for name in arm_names]
    hand_columns = [index for index, name in enumerate(names) if name not in set(arm_names)]
    validated = _ValidatedControl()
    validated.commands = commands
    validated.names = names
    validated.arm = commands[:, arm_columns].copy()
    validated.hand = commands[:, hand_columns].copy()
    validated.hand_names = tuple(names[index] for index in hand_columns)
    validated.timeline = timeline
    validated.base_position = base_position
    validated.base_rpy_deg = base_rpy_deg
    validated.target_positions = target_positions
    validated.target_rotations = target_rotations
    validated.imported_position_error_m = imported_position_error_m
    validated.imported_orientation_error_rad = imported_orientation_error_rad

    # The derivative clock is the *relative* action clock.  Absolute epoch
    # microseconds lose sub-microsecond resolution when converted to float64,
    # and subtracting two int64 epochs can overflow.  Both are decided in
    # integer space, on Python ints, before any conversion to float.
    first_us, last_us = int(action[0]), int(action[-1])
    span_us = last_us - first_us  # Python int: no int64 overflow here.
    if span_us <= 0:
        raise ValueError("action timestamps must span a positive interval")
    if span_us > int(np.iinfo(np.int64).max):
        raise ValueError(
            "action timestamp span exceeds int64 microseconds; rejecting the clock"
        )
    relative_us = action - action[0]
    deltas_us = np.diff(relative_us)
    if np.any(deltas_us <= 0):
        raise ValueError("action timestamps must be strictly increasing")
    validated.action_seconds = relative_us.astype(np.float64) / 1e6
    validated.dt = float(np.median(deltas_us.astype(np.float64))) / 1e6
    validated.fps = float(1.0 / validated.dt)
    validated.frames = frames
    return validated


def validate_imported_control(control: Mapping[str, Any]) -> dict:
    """Validate a saved control mapping without importing any robotics code.

    Returns the frame count, declared name order and both integer clocks so a
    caller can check a report and the episode's ``cln.npz`` before creating a
    run.  Raises ``ValueError`` on any structural mismatch.
    """
    values = _validate_control(control)
    action = values.timeline.action_timestamps_us
    source = values.timeline.source_timestamps_us
    return {
        "frames": int(values.frames),
        "joint_names": list(values.names),
        "hand_joint_names": list(values.hand_names),
        "action_timestamps_us": action.copy(),
        "source_timestamps_us": source.copy(),
        "action_span_us": [int(action[0]), int(action[-1])],
        "source_span_us": [int(source[0]), int(source[-1])],
        "action_relative_timestamps_us": action - action[0],
    }


def _check_vendor_model(model: Any, robot: Any) -> None:
    """The passed URDF must actually carry the arm, hand and palm frame."""
    joint_ids = {}
    for name in (*robot.joint_names, *SHADOW_HAND_WRIST_JOINTS):
        joint_id = int(model.getJointId(name))
        if joint_id >= model.njoints:
            raise ValueError(f"vendor URDF does not declare joint {name!r}")
        if int(model.nqs[joint_id]) != 1 or int(model.nvs[joint_id]) != 1:
            raise ValueError(f"joint {name!r} must be a scalar (1-DoF) coordinate")
        joint_ids[name] = joint_id
    if int(model.getFrameId(EE_FRAME)) >= len(model.frames):
        raise ValueError(f"vendor URDF does not declare end-effector frame {EE_FRAME!r}")


def _vendor_mount_transform(urdf: object) -> np.ndarray:
    """Resolve the fixed flange-to-forearm mount from the passed vendor URDF.

    The serializer may not invent an adapter: a URDF without a fixed chain from
    ``tool0`` to ``rh_forearm`` is refused before any FK is archived.
    """
    import xml.etree.ElementTree as ElementTree

    from viki.retarget.urdf_frames import fixed_link_transform

    try:
        tree = ElementTree.parse(str(urdf)).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"URDF is not readable XML: {exc}") from exc
    try:
        transform = fixed_link_transform(tree, MOUNT_PARENT_FRAME, MOUNT_CHILD_FRAME)
    except ValueError as exc:
        raise ValueError(
            "cannot archive the vendor fixed mount: no fixed URDF chain from "
            f"{MOUNT_PARENT_FRAME!r} to {MOUNT_CHILD_FRAME!r} ({exc}); "
            "an adapter transform is never invented as zero"
        ) from exc
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("resolved vendor mount is not a finite 4x4 transform")
    return transform


def _validate_metadata(source_metadata: object) -> dict:
    if not isinstance(source_metadata, Mapping):
        raise ValueError("source_metadata must be a mapping")
    metadata = dict(source_metadata)
    for key in metadata:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("source_metadata keys must be non-empty strings")
    collisions = sorted(key for key in metadata if key in set(PLAN_V10_KEYS))
    if collisions:
        raise ValueError(
            f"source_metadata must not override structural plan fields: {collisions}"
        )
    import json

    try:
        json.dumps(metadata, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"source_metadata must be finite, JSON-serializable data: {exc}") from exc
    return metadata


_COMPUTED_CHECKS: tuple[tuple[str, ...], ...] = (
    ("velocity",),
    ("position_limits",),
    ("floor",),
    ("collision",),
    ("pose", "all"),
)


def _require_computed_validation(
    report: object, values: _ValidatedControl
) -> tuple[dict, str]:
    """Return the checked report copy and fingerprint, or refuse to archive.

    A computed control is only archived on the strength of a full-path report
    that accepted **these exact arrays**.  A missing, failed, foreign or
    stale-by-one-value report is a refusal, never a fallback to the imported
    path.
    """
    import json

    from viki.retarget.validation import control_fingerprint

    if report is None:
        raise ValueError(
            "origin='computed_control' requires validation_report from "
            "validate_articulated_commands; a computed control is never "
            "archived unchecked"
        )
    if not isinstance(report, Mapping):
        raise ValueError(
            "validation_report must be the mapping returned by "
            f"validate_articulated_commands, got {type(report).__name__}"
        )
    if report.get("schema") != "viki_articulated_command_validation_v1":
        raise ValueError(
            "validation_report must have schema "
            f"'viki_articulated_command_validation_v1', got {report.get('schema')!r}"
        )
    accepted = report.get("accepted_kinematic_control")
    if accepted is not True:
        raise ValueError(
            "validation_report did not accept the control "
            f"(accepted_kinematic_control={accepted!r}, "
            f"failure_reasons={report.get('failure_reasons')!r}); refusing to "
            "archive a failed computed control"
        )
    checks = report.get("checks")
    if not isinstance(checks, Mapping):
        raise ValueError(
            "validation_report.checks must be a mapping of constraint results"
        )
    for path in _COMPUTED_CHECKS:
        node: Any = checks
        for key in path:
            node = node.get(key) if isinstance(node, Mapping) else None
        if not isinstance(node, Mapping) or node.get("passed") is not True:
            raise ValueError(
                "validation_report does not report a passed "
                f"{'.'.join(path)} check; refusing to archive the computed control"
            )
    expected = control_fingerprint(
        values.commands,
        values.timeline.action_timestamps_us,
        values.target_positions,
        values.target_rotations,
    )
    reported = report.get("control_fingerprint")
    if not isinstance(reported, str) or reported != expected:
        raise ValueError(
            "validation_report.control_fingerprint does not match the current "
            f"control arrays (report={reported!r}, current={expected}); refusing "
            "to archive a control that differs from the one that was checked"
        )
    nested = dict(report)
    try:
        json.dumps(nested, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"validation_report must be finite JSON-serializable data: {exc}"
        ) from exc
    return nested, expected


def control_plan_archive(
    control: Mapping[str, Any],
    *,
    urdf_path: object,
    coordinate_frame: str,
    source_metadata: Mapping[str, Any],
    source_pose: str | None = None,
    origin: str = "imported_control",
    validation_report: Mapping[str, Any] | None = None,
):
    """Return a ``PLAN_V10_KEYS`` plan dict for an already checked control.

    ``control`` is the saved control mapping described in the module docstring;
    its targets are declared **in the robot base frame**.  ``urdf_path`` must be
    the complete vendor assembly (UR10 + Shadow forearm/wrist/hand) whose FK is
    archived.  ``coordinate_frame`` names the declared world frame, and
    ``source_metadata`` carries caller provenance (URDF and mesh hashes); it may
    not override any structural plan field.

    ``origin`` selects the provenance that is archived.  The default
    ``"imported_control"`` is the external-import path: the control was checked
    outside this repository and only the inherited residuals are recorded.
    ``"computed_control"`` requires ``validation_report``, the report returned
    by :func:`viki.retarget.validation.validate_articulated_commands` for these
    exact arrays (compared by ``control_fingerprint``); the report must show
    every full-path check passed.  The computed plan then records
    ``solver_status="framewise_complete"``, the checked floor, self-collision
    and all-joint constraints, and the nested report, while optimizer
    convergence, task and physics stay explicitly unverified.

    The returned dict is not written anywhere and contains no solver output:
    the success and hardware flags stay unverified on both paths.
    """
    import json

    from pathlib import Path

    from scipy.spatial.transform import Rotation

    from viki.retarget.frames import (
        base_transform,
        robot_rotation_to_calibration,
        robot_to_calibration,
    )
    from viki.retarget.robots import normalize_robot

    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {list(ORIGINS)}, got {origin!r}")
    values = _validate_control(control)
    metadata = _validate_metadata(source_metadata)
    computed = origin == "computed_control"
    solver_status = COMPUTED_SOLVER_STATUS if computed else "imported_control"
    if source_pose is None:
        source_pose = origin
    if source_pose not in {origin, "hand_fit", "landmarks"}:
        raise ValueError(
            f"source_pose for origin {origin!r} must be {origin!r}, hand_fit or "
            f"landmarks; got {source_pose!r}"
        )
    checked_report = None
    fingerprint = None
    if computed:
        checked_report, fingerprint = _require_computed_validation(
            validation_report, values
        )
    elif validation_report is not None:
        raise ValueError(
            "validation_report is only consumed with origin='computed_control'; "
            "the imported path keeps its inherited external validation and "
            "would otherwise be mislabelled"
        )
    if not isinstance(coordinate_frame, str) or not coordinate_frame.strip():
        raise ValueError("coordinate_frame must be a non-empty declared frame name")
    frame_name = coordinate_frame.strip()
    urdf = Path(urdf_path).expanduser()
    if not urdf.is_file():
        raise ValueError(f"urdf_path does not exist: {urdf}")
    if urdf.suffix.lower() != ".urdf":
        raise ValueError(f"urdf_path must be a .urdf file, got {urdf}")
    urdf = urdf.resolve()
    mount = _vendor_mount_transform(urdf)
    mount_translation_m = mount[:3, 3].copy()
    mount_rpy_deg = np.rad2deg(
        Rotation.from_matrix(mount[:3, :3]).as_euler("xyz")
    )

    try:
        import pinocchio as pin
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("control archiving requires robotics Pinocchio") from exc

    from viki.retarget.solver import PinocchioKinematics

    robot = normalize_robot(ROBOT_KEY)
    model = pin.buildModelFromUrdf(str(urdf))
    collision_model = pin.buildGeomFromUrdf(model, str(urdf), pin.GeometryType.COLLISION)
    visual_model = pin.buildGeomFromUrdf(model, str(urdf), pin.GeometryType.VISUAL)
    _check_vendor_model(model, robot)
    kinematics_robot = SimpleNamespace(
        model=model, collision_model=collision_model, visual_model=visual_model
    )
    kinematics = PinocchioKinematics(
        kinematics_robot,
        EE_FRAME,
        collision_pairs=0,
        collision_min_distance_m=0.0,
        actuated_joint_names=tuple(robot.joint_names),
        actuated_position_limits=robot.position_limits,
        reference_q=np.asarray(robot.home_q, dtype=np.float64),
        passive_joint_positions={
            name: values.hand[:, index]
            for index, name in enumerate(values.hand_names)
        },
        gripper_prefix="rh_",
    )

    frames = values.frames
    achieved_position_base = np.empty((frames, 3), dtype=np.float64)
    achieved_rotation_base = np.empty((frames, 3, 3), dtype=np.float64)
    placements = np.empty((frames, model.njoints, 4, 4), dtype=np.float64)
    link_points = np.empty((frames, len(kinematics.point_groups), 3), dtype=np.float64)
    for index in range(frames):
        kinematics.set_frame(index)
        arm_q = values.arm[index]
        achieved_position_base[index], achieved_rotation_base[index] = kinematics.pose(arm_q)
        placements[index] = kinematics.joint_placements(arm_q)
        link_points[index] = kinematics.joint_points(arm_q)

    transform = base_transform(values.base_position, values.base_rpy_deg)
    target_position_calibration = robot_to_calibration(
        values.target_positions, values.base_position, values.base_rpy_deg
    )
    target_rotation_calibration = robot_rotation_to_calibration(
        values.target_rotations, values.base_rpy_deg
    )
    achieved_position_calibration = robot_to_calibration(
        achieved_position_base, values.base_position, values.base_rpy_deg
    )
    achieved_rotation_calibration = robot_rotation_to_calibration(
        achieved_rotation_base, values.base_rpy_deg
    )
    positions_calibration = robot_to_calibration(
        link_points, values.base_position, values.base_rpy_deg
    )
    placements_calibration = np.einsum("ij,tnjk->tnik", transform, placements)

    # Residuals are recomputed from the archived FK in the robot-base frame,
    # where the saved targets are declared.  They are kinematics only.
    position_error_m = np.linalg.norm(
        achieved_position_base - values.target_positions, axis=1
    )
    relative = np.einsum("tji,tjk->tik", achieved_rotation_base, values.target_rotations)
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    orientation_error_rad = np.arccos(cosine)

    # Derivatives use the actual relative action times, never a nominal rate.
    joint_velocity = np.gradient(values.arm, values.action_seconds, axis=0)
    joint_acceleration = np.gradient(joint_velocity, values.action_seconds, axis=0)

    not_available = (
        f"The {'computed' if computed else 'imported'} control archives no "
        "sequential-baseline run; no baseline is invented or copied from another "
        "plan."
    )
    source_layout = {
        "targets_saved_frame": "robot_base",
        "targets_converted_to_declared_world": 1,
        "declared_world_frame": frame_name,
        "base_transform_source": "control base_position/base_rpy_deg",
        "action_clock": "timestamps (microseconds)",
        "source_clock": "source_timestamps (microseconds)",
        "source_frame_indices": "arange(frames)",
        "derivative_clock": "actual relative action timestamps",
        "source_metadata": metadata,
    }
    if computed:
        source_section = {
            "description": "Control computed by the framewise solver and archived "
            "only because validate_articulated_commands accepted exactly these "
            "arrays through the vendor URDF; no optimizer convergence, physical "
            "or task success is claimed here.",
            **source_layout,
            "solver_status": COMPUTED_SOLVER_STATUS,
            "constraints_checked": {
                "self_collision": True,
                "floor": True,
                "all_joint_position_limits": True,
                "command_velocity": True,
                "palm_pose_all_states": True,
            },
            "constraint_tolerance": checked_report["policy"]["constraint_tolerance"],
            "validation_profile": checked_report["profile"],
            "control_fingerprint": fingerprint,
            "validation_report": checked_report,
        }
    else:
        source_section = {
            "description": "Externally produced and checked control archived "
            "unchanged; no IK, optimisation or constraint solve ran here.",
            **source_layout,
            "imported_position_error_rmse_mm": float(
                np.sqrt(np.mean(values.imported_position_error_m ** 2)) * 1000.0
            ),
            "imported_position_error_max_mm": float(
                values.imported_position_error_m.max() * 1000.0
            ),
            "imported_orientation_error_max_rad": float(
                values.imported_orientation_error_rad.max()
            ),
            "imported_position_error_m": values.imported_position_error_m.tolist(),
            "imported_orientation_error_rad": values.imported_orientation_error_rad.tolist(),
            "imported_residuals_meaning": "Inherited checks against the imported "
            "control's own targets; they are not a new success certificate.",
        }
    archived_fk = {
        "urdf_path": str(urdf),
        "ee_frame": EE_FRAME,
        "description": "FK of the archived command matrix through the passed "
        "vendor URDF; no target is adjusted to improve these residuals.",
        "position_rmse_mm": float(np.sqrt(np.mean(position_error_m ** 2)) * 1000.0),
        "position_max_mm": float(position_error_m.max() * 1000.0),
        "position_p95_mm": float(np.percentile(position_error_m, 95) * 1000.0),
        "orientation_rmse_rad": float(np.sqrt(np.mean(orientation_error_rad ** 2))),
        "orientation_max_rad": float(orientation_error_rad.max()),
        "imported_vs_archived_position_max_difference_mm": float(
            np.max(np.abs(position_error_m - values.imported_position_error_m)) * 1000.0
        ),
        "imported_vs_archived_orientation_max_difference_rad": float(
            np.max(
                np.abs(orientation_error_rad - values.imported_orientation_error_rad)
            )
        ),
    }
    metrics = {
        "command_source": origin,
        "solved_in_this_repository": bool(computed),
        "solver_executed_by_serializer": False,
        "solver_status": solver_status,
        "grasp_success": "unverified",
        "hardware_ready": False,
        "physical_success": False,
        "object_collision_checked": False,
        "self_collision_checked": bool(computed),
        "frames": frames,
        "joint_command_columns": len(values.names),
        "arm_command_columns": len(robot.joint_names),
        "hand_command_columns": len(values.hand_names),
        "hand_command_names": list(values.hand_names),
        origin: source_section,
        "archived_fk": archived_fk,
        # Standard top-level tracking aliases: exact copies of the archived FK
        # values, so render/ScenePlanMotion consumers need not know the shape
        # of ``archived_fk``.  Nothing is estimated or recomputed here.
        **{
            key: archived_fk[key]
            for key in (
                "position_rmse_mm",
                "position_max_mm",
                "position_p95_mm",
                "orientation_rmse_rad",
                "orientation_max_rad",
            )
        },
        "scalar_opening": {
            "status": "unsupported",
            "reason": "An articulated Shadow hand has no single scalar jaw opening; "
            "the named 24-coordinate command matrix is authoritative.",
            "nan_fields": [
                "gripper_opening",
                "gripper_opening_m",
                "gripper_joint_position",
                "gripper_closed",
                "omega",
            ],
        },
        "sequential_baseline": {
            "available": False,
            "reason": not_available,
        },
        "adapter_geometry": "The vendor flange-to-forearm mount is resolved from "
        "the passed URDF's fixed joint chain; no zero adapter and no default "
        "gripper template are applied.",
        "adapter_mount": {
            "parent_frame": MOUNT_PARENT_FRAME,
            "child_frame": MOUNT_CHILD_FRAME,
            "joint_type": "fixed",
            "source": "passed vendor URDF fixed joint chain",
            "translation_m": mount_translation_m.tolist(),
            "rpy_deg": mount_rpy_deg.tolist(),
            "transform_matrix": mount.tolist(),
        },
        "rig_alignment_available": False,
        "rig_alignment": {
            "available": False,
            "T_calibration_rig": "identity placeholder, not a measured transform",
            "reason": T_RIG_ALIGNMENT_UNAVAILABLE,
            "effect": "cross-world calibration_base -> rig composition is refused "
            "for this v10 plan; same-world loads are unaffected",
        },
    }
    if computed:
        # The serializer did not solve, converge or certify the task; it only
        # writes arrays that the full-path checker accepted.
        metrics["optimizer_convergence"] = "unverified"
        metrics["task_unverified"] = True
        metrics["physics_unverified"] = True
        metrics["unverified_claims"] = [
            "optimizer convergence or optimality",
            "swept volume between saved states",
            "contact or grasp stability",
            "task success",
            "hardware or physics feasibility",
        ]
    config = {
        "archive": origin,
        "robot": robot.description,
        "robot_key": ROBOT_KEY,
        "urdf_path": str(urdf),
        "coordinate_frame": frame_name,
        "targets_saved_frame": "robot_base",
        "base_position": values.base_position.tolist(),
        "base_rpy_deg": values.base_rpy_deg.tolist(),
        "action_timestamps_us_span": [
            int(values.timeline.action_timestamps_us[0]),
            int(values.timeline.action_timestamps_us[-1]),
        ],
        "source_timestamps_us_span": [
            int(values.timeline.source_timestamps_us[0]),
            int(values.timeline.source_timestamps_us[-1]),
        ],
        "source_metadata_location": f"metrics_json.{origin}.source_metadata",
        "adapter_mount": {
            "parent_frame": MOUNT_PARENT_FRAME,
            "child_frame": MOUNT_CHILD_FRAME,
            "joint_type": "fixed",
            "source": "passed vendor URDF fixed joint chain",
            "translation_m": mount_translation_m.tolist(),
            "rpy_deg": mount_rpy_deg.tolist(),
        },
        "rig_alignment_available": False,
        "rig_alignment_source": "unavailable placeholder for the imported named world",
        "geometry_dtype": "float64 for archived world/robot poses and errors",
        "command_dtype": f"float32 "
        f"{'computed' if computed else 'imported'} command matrix (q, gripper_command)",
    }
    if computed:
        config["validation_report_schema"] = checked_report["schema"]
        config["validation_profile"] = checked_report["profile"]
        config["control_fingerprint"] = fingerprint
        config["checked_constraints"] = ("floor", "self_collision",
                                         "all_joint_position_limits",
                                         "command_velocity", "palm_pose")
        config["optimizer_convergence_claimed"] = False
        config["task_or_physics_verified"] = False

    hand_values = values.hand.astype(np.float32)
    plan = {
        "schema_version": 10,
        "coordinate_frame": frame_name,
        # ``timestamps`` remains the action clock in microseconds.
        "timestamps": values.timeline.action_timestamps_us.copy(),
        "source_timestamps_us": values.timeline.source_timestamps_us.copy(),
        "source_frame_indices": values.timeline.source_frame_indices.copy(),
        "fps": values.fps,
        "dt": values.dt,
        "robot": robot.description,
        "robot_key": ROBOT_KEY,
        "ee_frame": EE_FRAME,
        "joint_names_json": json.dumps(list(robot.joint_names)),
        "link_edges": kinematics.link_edges,
        "link_groups_json": json.dumps(kinematics.link_groups),
        "point_groups_json": json.dumps(kinematics.point_groups),
        "T_calibration_rig": np.eye(4, dtype=np.float64),
        "base_position_calibration": values.base_position.copy(),
        "base_rpy_deg_calibration": values.base_rpy_deg.copy(),
        "target_position_anchor": origin,
        "q": values.arm.astype(np.float32),
        "q_approach": np.empty((0, len(robot.joint_names)), dtype=np.float32),
        "joint_velocity": joint_velocity.astype(np.float32),
        "joint_acceleration": joint_acceleration.astype(np.float32),
        "gripper_model": "shadow_hand_right",
        "gripper_description": str(urdf),
        "gripper_tcp_frame": EE_FRAME,
        "gripper_drive_joint": "",
        "adapter_kind": "vendor_fixed",
        "adapter_translation_m": mount_translation_m,
        "adapter_rpy_deg": mount_rpy_deg,
        "adapter_radius_m": 0.0,
        "gripper_command_names_json": json.dumps(list(values.hand_names)),
        "gripper_command": hand_values,
        "gripper_closed": np.zeros(frames, dtype=bool),
        "gripper_opening": np.full(frames, np.nan, dtype=np.float32),
        "gripper_joint_position": np.full(frames, np.nan, dtype=np.float32),
        "gripper_opening_m": np.full(frames, np.nan, dtype=np.float32),
        "omega": np.full(frames, np.nan, dtype=np.float32),
        # v10 preserves float64 for world/robot poses and errors: FK is
        # computed in float64 and the renderer converts transforms itself.
        # Saved commands stay float32 and clocks stay int64.
        "target_position_calibration": target_position_calibration,
        "target_rotation_calibration": target_rotation_calibration,
        "target_position_robot": values.target_positions,
        "achieved_position_calibration": achieved_position_calibration,
        "achieved_rotation_calibration": achieved_rotation_calibration,
        "position_error_m": position_error_m,
        "orientation_error_rad": orientation_error_rad,
        "sequential_baseline_q": np.empty((0, len(robot.joint_names)), dtype=np.float32),
        "sequential_baseline_achieved_position_calibration": np.empty(
            (0, 3), dtype=np.float32
        ),
        "sequential_baseline_achieved_rotation_calibration": np.empty(
            (0, 3, 3), dtype=np.float32
        ),
        "sequential_baseline_position_error_m": np.empty(0, dtype=np.float32),
        "sequential_baseline_orientation_error_rad": np.empty(0, dtype=np.float32),
        "sequential_baseline_metrics_json": json.dumps(
            {"available": False, "reason": not_available}, sort_keys=True
        ),
        "link_positions_calibration": positions_calibration,
        "robot_joint_placements_calibration": placements_calibration,
        "robot_visuals_json": json.dumps(kinematics.visual_geometries()),
        "solver_status": solver_status,
        "config_json": json.dumps(config, sort_keys=True),
        "metrics_json": json.dumps(metrics, sort_keys=True),
        "source_pose": source_pose,
    }
    if set(plan) != set(PLAN_V10_KEYS):
        raise RuntimeError(
            "archived plan does not match PLAN_V10_KEYS: "
            f"missing={sorted(set(PLAN_V10_KEYS) - set(plan))}, "
            f"unexpected={sorted(set(plan) - set(PLAN_V10_KEYS))}"
        )
    return plan
