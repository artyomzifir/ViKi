"""Import an externally verified control as a named, immutable retarget run.

This operation is **not** a solver.  It accepts

* a saved control mapping (the ``candidate.npz`` layout consumed by
  ``control_plan_archive``),
* the external kinematic-acceptance report for that control,
* the complete vendor URDF the control was built against,
* the caller's expected SHA-256 of the control file,
* the episode whose ``cln.npz`` is the recording source of that control,

validates every one of them, and only then serializes the control into a
standard schema-v10 ``plan.h5`` under a new immutable retarget run.  The named
plan is registered after the run completes, so a failed import never publishes
a plan.

The report is inherited external evidence: this module records and requires it,
but it does not re-certify the control, does not claim physical success, and
never writes to the original control or to protected baselines.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Mapping

import numpy as np

from viki.contracts import Episode, PLAN_V10_KEYS
from viki.retarget.archive import write_hdf5_archive
from viki.retarget.control_archive import (
    CONTROL_KEYS,
    control_plan_archive,
    validate_imported_control,
)
from viki.retarget.plans import register_plan, validate_plan_id
from viki.runs import file_hash, recording

HUMAN_POSE_SOURCES: tuple[str, ...] = ("unknown", "hand_fit", "landmarks")
# Explicit human sources are forwarded to the plan so export resolves the same
# human track.  ``unknown`` stays ``imported_control``: it is never relabelled
# ``hand_fit`` by default.
_EXPLICIT_POSE = {"hand_fit": "hand_fit", "landmarks": "landmarks"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_file(path: object, label: str, suffix: str) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist: {resolved}")
    if suffix and resolved.suffix.lower() != suffix:
        raise ValueError(f"{label} must be a {suffix} file, got {resolved}")
    return resolved.resolve()


def _load_report(path: Path) -> dict:
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"report is not readable JSON: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    if report.get("accepted_kinematic_control") is not True:
        raise ValueError(
            "report does not declare accepted_kinematic_control=true; "
            "an unaccepted control cannot become a named plan"
        )
    frame = report.get("coordinate_frame")
    if not isinstance(frame, str) or not frame.strip() or frame != frame.strip():
        raise ValueError("report must name a declared world coordinate_frame")
    frames = report.get("frames")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 2:
        raise ValueError("report frames must be an integer >= 2")
    source = report.get("source_sha256")
    if not isinstance(source, str) or not _SHA256.fullmatch(source.lower()):
        raise ValueError("report source_sha256 must be a SHA-256 hex digest")
    inputs = report.get("source_inputs", {})
    if not isinstance(inputs, Mapping):
        raise ValueError("report source_inputs must be a mapping")
    for key, value in inputs.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("report source_inputs keys must be non-empty paths")
        if not isinstance(value, str) or not _SHA256.fullmatch(value.lower()):
            raise ValueError(f"report source_inputs[{key!r}] must be a SHA-256 digest")
    return report


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _verify_report_sources(report: Mapping) -> dict:
    """Refuse available source inputs whose bytes differ from the report.

    A report may cite files that only existed on the machine that produced it;
    those are preserved as declared hashes and marked unverified.  Any cited
    file that is present here must still hash to the declared value.
    """
    status = {}
    root = _repo_root()
    for key, declared in report.get("source_inputs", {}).items():
        candidate = Path(key)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.is_file():
            status[key] = "missing"
            continue
        if file_hash(candidate) != declared.lower():
            raise ValueError(
                f"report source input no longer matches its declared hash: {key}"
            )
        status[key] = "match"
    return status


_REPORT_URDF_SHA_KEYS = ("new_urdf_sha256", "urdf_sha256")


def _verify_report_urdf(report: Mapping, urdf: Path) -> dict:
    """Bind the supplied URDF bytes to the report's declared assembly identity.

    The external report may declare the assembly as a path (``new_urdf``,
    resolved absolute or relative to the repository root) and/or as an explicit
    SHA-256.  Either form is sufficient only when the supplied ``urdf_path``
    hashes to the same bytes.  Path identity is never compared by string: a
    byte-identical copy elsewhere is accepted, and a different assembly that
    happens to share joint names is rejected before any run is created.
    """
    explicit_sha = None
    for key in _REPORT_URDF_SHA_KEYS:
        value = report.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not _SHA256.fullmatch(value.lower()):
            raise ValueError(f"report {key} must be a SHA-256 hex digest")
        if explicit_sha is not None and value.lower() != explicit_sha:
            raise ValueError("report new_urdf_sha256 and urdf_sha256 disagree")
        explicit_sha = value.lower()

    declared_path = None
    resolved = None
    path_sha = None
    path_status = None
    if report.get("new_urdf") is not None:
        declared_path = report["new_urdf"]
        if not isinstance(declared_path, str) or not declared_path.strip():
            raise ValueError("report new_urdf must be a non-empty path")
        candidate = Path(declared_path).expanduser()
        if not candidate.is_absolute():
            candidate = _repo_root() / candidate
        resolved = candidate.resolve()
        if resolved.is_file():
            path_sha = file_hash(resolved)
            path_status = "match"
            if explicit_sha is not None and path_sha != explicit_sha:
                raise ValueError(
                    "report new_urdf bytes do not match the report's declared SHA-256"
                )
        elif explicit_sha is not None:
            # A report path from the producing machine may be absent here; the
            # explicit digest still verifies the supplied bytes.
            path_status = "missing"
        else:
            raise ValueError(
                "report new_urdf is not available for verification: "
                f"{declared_path} -> {resolved}"
            )

    identity_sha = explicit_sha or path_sha
    if identity_sha is None:
        raise ValueError(
            "report declares no verifiable URDF identity (new_urdf, "
            "new_urdf_sha256 or urdf_sha256); refusing to inherit kinematic "
            "acceptance for an unspecified assembly"
        )
    supplied_sha = file_hash(urdf)
    if supplied_sha != identity_sha:
        raise ValueError(
            "urdf_path does not match the report's verified URDF identity: "
            f"report {identity_sha}, supplied {supplied_sha}"
        )
    return {
        "verified": True,
        "declared_path": declared_path,
        "resolved_path": str(resolved) if resolved is not None else None,
        "declared_path_status": path_status,
        "declared_sha256": identity_sha,
        "supplied_urdf_sha256": supplied_sha,
        "verification": (
            "explicit_sha256" if explicit_sha is not None
            else "declared_path_sha256"
        ),
        "path_matches": (resolved == urdf) if resolved is not None else None,
    }


def _resolve_mesh(filename: str, urdf: Path) -> Path:
    candidate = Path(filename)
    if candidate.is_file():
        return candidate.resolve()
    if not candidate.is_absolute():
        relative = urdf.parent / candidate
        if relative.is_file():
            return relative.resolve()
    else:
        # A build-image absolute prefix (e.g. /app/models/...) may not exist on
        # this host; re-root the tail below the URDF's own assembly tree.
        parts = candidate.parts
        if "models" in parts:
            index = len(parts) - 1 - parts[::-1].index("models")
            tail = Path(*parts[index:])
            for parent in urdf.parents:
                rooted = parent / tail
                if rooted.is_file():
                    return rooted.resolve()
    raise ValueError(f"URDF mesh file is not available from the assembly: {filename}")


def _assembly_meshes(urdf: Path) -> list[Path]:
    """Resolve every visual/collision mesh referenced by the vendor URDF."""
    import xml.etree.ElementTree as ElementTree

    try:
        root = ElementTree.parse(urdf).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"URDF is not readable XML: {exc}") from exc
    meshes = []
    seen = set()
    for element in root.iter("mesh"):
        filename = element.get("filename")
        if not filename:
            raise ValueError("URDF mesh entry has no filename")
        if filename.startswith("package://"):
            raise ValueError(
                "URDF uses package:// mesh URIs; pass the vendor URDF with "
                "resolved mesh paths"
            )
        resolved = _resolve_mesh(filename, urdf)
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            meshes.append(resolved)
    if not meshes:
        raise ValueError(
            f"URDF declares no visual/collision meshes: {urdf}"
        )
    return meshes


def _load_control(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in CONTROL_KEYS if key not in archive.files]
        if missing:
            raise ValueError(f"control is missing required keys: {missing}")
        return {key: archive[key].copy() for key in CONTROL_KEYS}


def _check_cln(ep: Episode, control_summary: Mapping, report: Mapping) -> tuple[str, np.ndarray]:
    with np.load(ep.cln_npz, allow_pickle=False) as cln:
        if "timestamps" not in cln.files:
            raise ValueError("cln.npz has no timestamps; cannot verify the source clock")
        timestamps = cln["timestamps"]
        if timestamps.ndim != 1 or timestamps.dtype.kind not in "iu":
            raise ValueError("cln.npz timestamps must be a 1-D integer array")
        timestamps = timestamps.astype(np.int64, copy=True)
        if "coordinate_frame" not in cln.files:
            raise ValueError(
                "cln.npz has no coordinate_frame; the source world cannot be verified"
            )
        frame = np.asarray(cln["coordinate_frame"])
        if frame.ndim != 0 or frame.dtype.kind not in "US":
            raise ValueError("cln.npz coordinate_frame must be a scalar string")
        cln_frame = frame.item()
        if isinstance(cln_frame, bytes):
            try:
                cln_frame = cln_frame.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("cln.npz coordinate_frame is not UTF-8") from exc
        if not isinstance(cln_frame, str) or not cln_frame.strip():
            raise ValueError("cln.npz coordinate_frame must be a non-empty string")
        declared_frame = report["coordinate_frame"]
        if cln_frame != declared_frame:
            raise ValueError(
                "cln.npz coordinate_frame does not match the report source world: "
                f"cln {cln_frame!r}, report {declared_frame!r}"
            )
        available = set(cln.files)
    frames = int(control_summary["frames"])
    if frames != int(report["frames"]):
        raise ValueError(
            f"control rows ({frames}) do not match report frames ({report['frames']})"
        )
    if frames != len(timestamps):
        raise ValueError(
            f"control rows ({frames}) do not match cln.npz frames ({len(timestamps)})"
        )
    if not np.array_equal(control_summary["source_timestamps_us"], timestamps):
        raise ValueError(
            "control source_timestamps do not match the episode cln.npz clock"
        )
    return file_hash(ep.cln_npz), available


def import_control_episode(
    ep: Episode,
    *,
    control_path,
    report_path,
    urdf_path,
    plan_id: str,
    expected_control_sha256: str,
    human_pose_source: str = "unknown",
) -> str:
    """Validate and import one externally checked control as a named plan.

    Every input is checked before any run directory is created.  The returned
    path is the immutable plan of the new completed retarget run; the named
    plan is registered only after that run completes.
    """
    from dataclasses import replace

    name = validate_plan_id(plan_id)
    if human_pose_source not in HUMAN_POSE_SOURCES:
        raise ValueError(
            f"human_pose_source must be one of {HUMAN_POSE_SOURCES}, "
            f"got {human_pose_source!r}"
        )
    control_file = _require_file(control_path, "control_path", ".npz")
    report_file = _require_file(report_path, "report_path", ".json")
    urdf = _require_file(urdf_path, "urdf_path", ".urdf")
    if not ep.cln_npz.is_file():
        raise ValueError(f"episode {ep.id} has no cln.npz; the source clock cannot be checked")

    expected = str(expected_control_sha256).strip().lower()
    if not _SHA256.fullmatch(expected):
        raise ValueError("expected_control_sha256 must be a SHA-256 hex digest")
    control_sha = file_hash(control_file)
    if control_sha != expected:
        raise ValueError(
            "control file does not match expected_control_sha256: "
            f"expected {expected}, actual {control_sha}"
        )

    report = _load_report(report_file)
    report_sha = file_hash(report_file)
    urdf_identity = _verify_report_urdf(report, urdf)
    source_status = _verify_report_sources(report)
    control = _load_control(control_file)
    summary = validate_imported_control(control)
    cln_sha, cln_keys = _check_cln(ep, summary, report)

    declared_cln_sha = str(report["source_sha256"]).lower()
    if declared_cln_sha != cln_sha:
        raise ValueError(
            "report source_sha256 does not match this episode's cln.npz: "
            f"report {declared_cln_sha}, actual {cln_sha}"
        )

    if human_pose_source == "hand_fit":
        if not {"hand_fit_positions", "hand_fit_rotations"} <= cln_keys:
            raise ValueError(
                "human_pose_source='hand_fit' was declared but cln.npz has no "
                "hand_fit_positions/hand_fit_rotations"
            )
    elif human_pose_source == "landmarks":
        if not {"positions", "rotations"} <= cln_keys:
            raise ValueError(
                "human_pose_source='landmarks' was declared but cln.npz has no "
                "positions/rotations"
            )

    meshes = _assembly_meshes(urdf)
    mesh_sha = {
        (str(path.relative_to(_repo_root())) if _repo_root() in path.parents else str(path)):
            file_hash(path)
        for path in meshes
    }
    urdf_sha = urdf_identity["supplied_urdf_sha256"]

    source_pose = _EXPLICIT_POSE.get(human_pose_source, "imported_control")
    source_metadata = {
        "import_operation": "import_control_episode",
        "inherited_external_validation": True,
        "freshly_certified_in_this_repository": False,
        "physical_success": False,
        "human_pose_source": human_pose_source,
        "control_sha256": control_sha,
        "expected_control_sha256": expected,
        "report_sha256": report_sha,
        "report_schema": report.get("schema"),
        "report_accepted_kinematic_control": True,
        "report_coordinate_frame": report["coordinate_frame"].strip(),
        "report_urdf_identity": urdf_identity,
        "report_source_sha256": declared_cln_sha,
        "episode_cln_sha256": cln_sha,
        "urdf_sha256": urdf_sha,
        "mesh_sha256": mesh_sha,
        "report_source_inputs": dict(report.get("source_inputs", {})),
        "report_source_inputs_status": source_status,
    }
    config = {
        "import": "verified_control",
        "plan_id": name,
        "control": {"path": str(control_file), "sha256": control_sha,
                    "expected_sha256": expected},
        "report": {"path": str(report_file), "sha256": report_sha,
                   "accepted_kinematic_control": True,
                   "inherited_external_validation": True,
                   "freshly_certified_in_this_repository": False},
        "urdf": {"path": str(urdf), "sha256": urdf_sha, "meshes": len(meshes),
                 "verified_against_report": True,
                 "report_identity": urdf_identity},
        "cln": {"path": str(ep.cln_npz), "sha256": cln_sha},
        "coordinate_frame": report["coordinate_frame"].strip(),
        "frames": int(summary["frames"]),
        "human_pose_source": human_pose_source,
        "source_pose": source_pose,
        "physical_success": False,
    }
    inputs = [ep.cln_npz, control_file, report_file, urdf, *meshes]

    result_path = None
    with recording(ep, "retarget", config=config, inputs=inputs,
                   dependencies=["prepare"]) as run:
        selected = replace(ep, plan_run_dir=run.directory)
        run.ep = selected
        run.value["plan_id"] = name
        plan = control_plan_archive(
            control,
            urdf_path=urdf,
            coordinate_frame=report["coordinate_frame"].strip(),
            source_metadata=source_metadata,
            source_pose=source_pose,
        )
        if set(plan) != set(PLAN_V10_KEYS):
            raise RuntimeError("imported plan does not match PLAN_V10_KEYS")
        if int(plan["schema_version"]) != 10:
            raise RuntimeError("imported plan must be schema version 10")
        if len(plan["timestamps"]) != int(summary["frames"]):
            raise RuntimeError("imported plan row count changed during serialization")
        if not np.array_equal(
            plan["source_timestamps_us"], summary["source_timestamps_us"]
        ):
            raise RuntimeError("imported plan source clock changed during serialization")
        write_hdf5_archive(selected.plan_h5, plan, schema="viki_plan_hdf5_v10")
        metrics = {
            "imported_control": True,
            "solver_status": plan["solver_status"],
            "frames": int(summary["frames"]),
            "coordinate_frame": plan["coordinate_frame"],
            "source_pose": source_pose,
            "human_pose_source": human_pose_source,
            "position_rmse_mm": float(
                np.sqrt(np.mean(np.square(plan["position_error_m"], dtype=np.float64)))
                * 1000.0
            ),
            "position_max_mm": float(plan["position_error_m"].max() * 1000.0),
            "orientation_max_rad": float(plan["orientation_error_rad"].max()),
            "accepted_kinematic_control_inherited": True,
            "freshly_certified_in_this_repository": False,
            "physical_success": False,
            "control_sha256": control_sha,
            "report_sha256": report_sha,
            "source_sha256": cln_sha,
        }
        result_path = selected.plan_h5
        run.complete([selected.plan_h5], metrics=metrics)
    register_plan(Episode(ep.root), name, run.run_id)
    return str(result_path)
