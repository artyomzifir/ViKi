"""Archive an externally checked imported Shadow control as a standard plan.

This module is a **serializer**, not a solver.  It accepts a control that was
already produced and checked outside this repository, validates its declared
structure, recomputes forward kinematics from the caller's full vendor URDF, and
returns a plan dictionary in the canonical ``PLAN_V10_KEYS`` layout.  It never
runs IK, never runs the sequential baseline, never substitutes a default
gripper template, and never claims that the imported control is a newly solved
or physically successful grasp.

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


def control_plan_archive(
    control: Mapping[str, Any],
    *,
    urdf_path: object,
    coordinate_frame: str,
    source_metadata: Mapping[str, Any],
    source_pose: str = "imported_control",
):
    """Return a ``PLAN_V10_KEYS`` plan dict for an already checked control.

    ``control`` is the saved control mapping described in the module docstring;
    its targets are declared **in the robot base frame**.  ``urdf_path`` must be
    the complete vendor assembly (UR10 + Shadow forearm/wrist/hand) whose FK is
    archived.  ``coordinate_frame`` names the declared world frame, and
    ``source_metadata`` carries caller provenance (URDF and mesh hashes); it may
    not override any structural plan field.

    The returned dict is not written anywhere and contains no solver output:
    ``solver_status`` is ``"imported_control"`` and the success and hardware
    flags stay unverified.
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

    values = _validate_control(control)
    metadata = _validate_metadata(source_metadata)
    if source_pose not in {"imported_control", "hand_fit", "landmarks"}:
        raise ValueError(
            "source_pose must be imported_control, hand_fit or landmarks; "
            f"got {source_pose!r}"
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

    not_available = "The imported control archives no sequential-baseline run; " \
        "no baseline is invented or copied from another plan."
    metrics = {
        "command_source": "imported_control",
        "solved_in_this_repository": False,
        "solver_status": "imported_control",
        "grasp_success": "unverified",
        "hardware_ready": False,
        "physical_success": False,
        "object_collision_checked": False,
        "self_collision_checked": False,
        "frames": frames,
        "joint_command_columns": len(values.names),
        "arm_command_columns": len(robot.joint_names),
        "hand_command_columns": len(values.hand_names),
        "hand_command_names": list(values.hand_names),
        "imported_control": {
            "description": "Externally produced and checked control archived "
            "unchanged; no IK, optimisation or constraint solve ran here.",
            "targets_saved_frame": "robot_base",
            "targets_converted_to_declared_world": 1,
            "declared_world_frame": frame_name,
            "base_transform_source": "control base_position/base_rpy_deg",
            "action_clock": "timestamps (microseconds)",
            "source_clock": "source_timestamps (microseconds)",
            "source_frame_indices": "arange(frames)",
            "derivative_clock": "actual relative action timestamps",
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
            "source_metadata": metadata,
        },
        "archived_fk": {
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
    config = {
        "archive": "imported_control",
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
        "source_metadata_location": "metrics_json.imported_control.source_metadata",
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
        "command_dtype": "float32 imported command matrix (q, gripper_command)",
    }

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
        "target_position_anchor": "imported_control",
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
        # Imported commands stay float32 and clocks stay int64.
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
        "solver_status": "imported_control",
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
