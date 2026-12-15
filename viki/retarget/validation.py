"""Validate an already saved articulated command trajectory.

This module is a **checker**, not a solver.  It accepts the caller's mutable
:class:`viki.retarget.solver.PinocchioKinematics`, the saved full ``(N, D)``
command matrix and the declared clocks/limits/targets.  It derives the active
joint vector from ``active_indices`` on every saved row, calls
``kinematics.set_frame(i)`` for all ``i`` in the trajectory, and measures the
exact floor and self-collision margins plus the palm pose residuals of the
stored ``float32`` values.  It never solves, retimes, writes a file or mutates
the command array.

The acceptance gates are the archived full-control gates:

* the public :func:`viki.retarget.timing.command_velocity_margin` is
  non-negative (every segment, every channel);
* every one of the ``D`` commanded joints lies inside ``position_limits``;
* every sampled saved state has a non-negative signed floor margin;
* every sampled saved state has a non-negative collision margin against the
  clearance configured on the caller's kinematics;
* every palm position error is at most ``0.02 m``;
* on carry rows only, position/orientation errors are at most
  ``0.0015 m`` / ``1 deg``.

Margins are allowed to miss zero by ``constraint_tolerance`` (``1e-7``), which
absorbs ``float32`` storage rounding only.  Missing or non-finite geometry
results never count as a pass.  This check samples saved states and command
segments; it says nothing about swept volume, contact, task success or physics.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from viki.contracts import strict_int64_vector
from viki.retarget.timing import command_velocity_margin

__all__ = [
    "KINEMATIC_VALIDATION_PROFILES",
    "SHADOW_KINEMATIC_VALIDATION_V1",
    "KinematicValidationProfile",
    "control_fingerprint",
    "get_kinematic_validation_profile",
    "validate_articulated_commands",
]

_ROTATION_ORTHONORMAL_TOLERANCE = 1e-5
_INT64_MAX = int(np.iinfo(np.int64).max)


@dataclass(frozen=True, eq=False)
class KinematicValidationProfile:
    """Frozen constants of one whole-command kinematic acceptance check.

    Frame counts, joint counts, paths and target construction belong to the
    caller; this profile owns only the acceptance policy.
    """

    name: str
    constraint_tolerance: float
    all_position_max_m: float
    carry_position_max_m: float
    carry_orientation_max_rad: float
    self_collision_clearance_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("profile name must be a non-empty string")
        for label in (
            "constraint_tolerance",
            "all_position_max_m",
            "carry_position_max_m",
            "carry_orientation_max_rad",
            "self_collision_clearance_m",
        ):
            value = getattr(self, label)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be a finite non-negative value")


#: The archived full-control acceptance policy.  ``self_collision_clearance_m``
#: is a report policy: the enforceable clearance is the one configured on the
#: caller's kinematics.  The 3 mm floor solve reserve is deliberately absent
#: because it is a solver reserve, not an achieved whole-path guarantee.
SHADOW_KINEMATIC_VALIDATION_V1 = KinematicValidationProfile(
    name="shadow-kinematic-validation-v1",
    constraint_tolerance=1e-7,
    all_position_max_m=0.02,
    carry_position_max_m=0.0015,
    carry_orientation_max_rad=float(np.deg2rad(1.0)),
    self_collision_clearance_m=0.001,
)

KINEMATIC_VALIDATION_PROFILES = MappingProxyType(
    {SHADOW_KINEMATIC_VALIDATION_V1.name: SHADOW_KINEMATIC_VALIDATION_V1}
)


def get_kinematic_validation_profile(name: str) -> KinematicValidationProfile:
    """Return the registered immutable profile named ``name``."""
    try:
        return KINEMATIC_VALIDATION_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown kinematic-validation profile {name!r}; known: "
            f"{sorted(KINEMATIC_VALIDATION_PROFILES)}"
        ) from None


def _require_profile(profile: KinematicValidationProfile) -> None:
    registered = KINEMATIC_VALIDATION_PROFILES.get(profile.name)
    if registered is None or registered is not profile:
        raise ValueError(
            "unsupported kinematic-validation profile: pass a registered "
            "immutable profile from viki.retarget.validation (known: "
            f"{sorted(KINEMATIC_VALIDATION_PROFILES)})"
        )


def _numeric_matrix(values: object, label: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind in "bO" or raw.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a finite numeric 2-D array")
    array = np.array(raw, dtype=np.float64, copy=True)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError(
            f"{label} must be a finite numeric (N, D) array with N >= 2, "
            f"got shape {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    return array


def _active_indices(values: object, columns: int, nq: int) -> tuple[int, ...]:
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("active_indices must be a non-empty one-dimensional vector")
    if raw.dtype.kind == "b" or raw.dtype.kind not in "iu":
        raise ValueError("active_indices must contain integers, not booleans or floats")
    indices = tuple(int(value) for value in raw)
    if len(set(indices)) != len(indices):
        raise ValueError("active_indices must be unique")
    if any(index < 0 or index >= columns for index in indices):
        raise ValueError(f"active_indices entries must lie in [0, {columns})")
    if len(indices) != nq:
        raise ValueError(
            f"active_indices selects {len(indices)} joints but kinematics.nq is {nq}"
        )
    return indices


def _timestamps(values: object, frames: int) -> np.ndarray:
    times = strict_int64_vector(values, name="timestamps")
    if times.size != frames:
        raise ValueError(
            f"timestamps and commands must be aligned: {frames} command rows, "
            f"got {times.size} timestamps"
        )
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("timestamps must be strictly increasing integers")
    if int(times[-1]) - int(times[0]) > _INT64_MAX:
        raise ValueError("timestamp span overflows int64 microseconds")
    return times


def _speed_limits(values: object, columns: int) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind in "bO" or raw.dtype.kind not in "iuf":
        raise ValueError("speed_limits must be a finite numeric vector")
    limits = np.array(raw, dtype=np.float64, copy=True)
    if limits.shape != (columns,):
        raise ValueError(
            f"speed_limits must have {columns} entries, got shape {limits.shape}"
        )
    if not np.isfinite(limits).all() or np.any(limits <= 0.0):
        raise ValueError("speed_limits must be finite and positive")
    return limits


def _position_limits(values: object, columns: int) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind in "bO" or raw.dtype.kind not in "iuf":
        raise ValueError("position_limits must be a finite numeric (D, 2) array")
    limits = np.array(raw, dtype=np.float64, copy=True)
    if limits.shape != (columns, 2):
        raise ValueError(
            f"position_limits must have shape {(columns, 2)}, got {limits.shape}"
        )
    if not np.isfinite(limits).all():
        raise ValueError("position_limits must be finite")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("position_limits lower bounds must be below upper bounds")
    return limits


def _targets(
    positions: object, rotations: object, frames: int
) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(positions, dtype=np.float64)
    rotation = np.asarray(rotations, dtype=np.float64)
    if position.shape != (frames, 3):
        raise ValueError(
            f"target_positions must have shape {(frames, 3)}, got {position.shape}"
        )
    if rotation.shape != (frames, 3, 3):
        raise ValueError(
            f"target_rotations must have shape {(frames, 3, 3)}, got {rotation.shape}"
        )
    if not np.isfinite(position).all() or not np.isfinite(rotation).all():
        raise ValueError("target_positions and target_rotations must be finite")
    gram = np.einsum("tji,tjk->tik", rotation, rotation)
    if not np.allclose(gram, np.eye(3), atol=_ROTATION_ORTHONORMAL_TOLERANCE):
        raise ValueError("target_rotations entries must be orthonormal matrices")
    determinant = np.linalg.det(rotation)
    if np.any(np.abs(determinant - 1.0) > _ROTATION_ORTHONORMAL_TOLERANCE):
        raise ValueError(
            "target_rotations entries must be proper rotations (det = +1)"
        )
    return position.copy(), rotation.copy()


def _carry_mask(values: object, frames: int) -> np.ndarray:
    mask = np.asarray(values)
    if mask.dtype != np.bool_:
        raise ValueError("carry_mask must be a boolean vector")
    if mask.shape != (frames,):
        raise ValueError(
            f"carry_mask must have shape {(frames,)}, got {mask.shape}"
        )
    return mask.copy()


def _kinematic_nq(kinematics: Any) -> int:
    if not callable(getattr(kinematics, "set_frame", None)):
        raise TypeError("kinematics must provide a callable set_frame(frame)")
    if not callable(getattr(kinematics, "pose", None)):
        raise TypeError("kinematics must provide a callable pose(q)")
    raw = getattr(kinematics, "nq", None)
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or raw <= 0:
        raise ValueError("kinematics.nq must be a positive integer")
    return int(raw)


def _geometry_margin(kinematics: Any, method_name: str, q: np.ndarray) -> float | None:
    method = getattr(kinematics, method_name, None)
    if method is None:
        return None
    values = np.asarray(method(q), dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        return None
    return float(np.min(values))


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2))) if values.size else 0.0


def _maximum(values: np.ndarray) -> float | None:
    return float(np.max(values)) if values.size else None


def _minimum(values: np.ndarray) -> float | None:
    return float(np.min(values)) if values.size else None


_FINGERPRINT_VALUE_DTYPE = np.dtype("<f8")
_FINGERPRINT_CLOCK_DTYPE = np.dtype("<i8")


def _fingerprint_values(
    values: object, label: str, shape: tuple[int, ...] | None
) -> np.ndarray:
    """Canonical little-endian float64 copy of a checked real-valued array."""
    raw = np.asarray(values)
    if raw.dtype.kind != "f":
        raise ValueError(
            f"{label} must be a real floating-point array for the control "
            f"fingerprint, got dtype {raw.dtype}"
        )
    array = np.ascontiguousarray(raw, dtype=_FINGERPRINT_VALUE_DTYPE)
    if shape is not None and array.shape != shape:
        raise ValueError(
            f"{label} must have shape {shape} for the control fingerprint, "
            f"got {array.shape}"
        )
    if array.ndim == 0 or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite non-scalar array")
    return array


def control_fingerprint(
    commands: object,
    timestamps: object,
    target_positions: object,
    target_rotations: object,
) -> str:
    """Return a deterministic SHA-256 of exactly the checked control arrays.

    The digest covers the full saved ``(N, D)`` command matrix, both the
    integer action clock and the rigid targets.  Every array is canonicalized
    to a fixed dtype, shape and row-major byte order, so equal values produce
    equal digests regardless of the input dtype (``float32`` commands and a
    ``float64`` upcast of them agree) and array object identity.  The shape of
    each array is part of the digest, so a reshaped or truncated array cannot
    collide with the checked one.

    This is an identity check only: it certifies that the values being written
    are the values that were validated, not that the trajectory is feasible.
    """
    command_array = _fingerprint_values(commands, "commands", None)
    if command_array.ndim != 2:
        raise ValueError(
            f"commands must be a 2-D (N, D) array for the control fingerprint, "
            f"got shape {command_array.shape}"
        )
    frames, columns = command_array.shape
    if frames < 2 or columns < 1:
        raise ValueError(
            "commands must have at least two rows and one column for the "
            f"control fingerprint, got shape {command_array.shape}"
        )
    clock = strict_int64_vector(timestamps, name="timestamps")
    if clock.size != frames:
        raise ValueError(
            f"timestamps must align with commands ({frames} rows), got {clock.size}"
        )
    positions = _fingerprint_values(
        target_positions, "target_positions", (frames, 3)
    )
    rotations = _fingerprint_values(
        target_rotations, "target_rotations", (frames, 3, 3)
    )
    digest = hashlib.sha256()
    clock_array = np.ascontiguousarray(
        clock.astype(_FINGERPRINT_CLOCK_DTYPE, copy=True)
    )
    for label, array in (
        ("commands", command_array),
        ("timestamps", clock_array),
        ("target_positions", positions),
        ("target_rotations", rotations),
    ):
        header = f"{label}|{array.dtype.str}|{array.shape}|".encode("ascii")
        digest.update(header)
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def validate_articulated_commands(
    kinematics: Any,
    commands: object,
    *,
    active_indices: object,
    timestamps: object,
    speed_limits: object,
    position_limits: object,
    target_positions: object,
    target_rotations: object,
    carry_mask: object,
    profile: KinematicValidationProfile = SHADOW_KINEMATIC_VALIDATION_V1,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Check every saved state and command segment of a trajectory.

    ``commands`` is the full saved ``(N, D)`` matrix (``float32`` in the
    archived control); only the columns named by ``active_indices`` form the
    active ``q`` vector passed to the kinematics.  All ``D`` columns are still
    checked against ``position_limits`` and ``speed_limits``.

    Returns ``(report, traces)``.  The report is finite JSON-compatible data,
    carries ``control_fingerprint`` (see :func:`control_fingerprint`) over the
    arrays it checked, and the traces are per-frame ``position_error_m`` / ``orientation_error_rad`` /
    ``floor_margin_m`` / ``collision_margin_m`` plus per-frame minimum joint
    position margin and per-segment minimum velocity margin.  Empty geometry
    traces mean the corresponding constraint was unavailable and fail the
    check.

    Numerical constraint failures return ``accepted_kinematic_control=False``
    with the measured traces and offending indices.  Malformed arguments raise
    :class:`ValueError`/:class:`TypeError`; the validator does not solve,
    retime, write files or modify ``commands``.
    """
    _require_profile(profile)
    nq = _kinematic_nq(kinematics)
    stored = _numeric_matrix(commands, "commands")
    frames, columns = stored.shape
    indices = _active_indices(active_indices, columns, nq)
    times = _timestamps(timestamps, frames)
    speeds = _speed_limits(speed_limits, columns)
    limits = _position_limits(position_limits, columns)
    target_p, target_r = _targets(target_positions, target_rotations, frames)
    carry = _carry_mask(carry_mask, frames)

    velocity_margin = float(command_velocity_margin(times, stored, speeds))
    dt_s = np.diff(times) / 1e6
    rates = np.abs(np.diff(stored, axis=0)) / dt_s[:, None]
    segment_margins = np.min(speeds[None, :] - rates, axis=1)
    tolerance = float(profile.constraint_tolerance)

    joint_margins = np.minimum(stored - limits[:, 0], limits[:, 1] - stored)
    frame_joint_margins = np.min(joint_margins, axis=1)

    position_errors = np.empty(frames, dtype=np.float64)
    orientation_errors = np.empty(frames, dtype=np.float64)
    floor_values: list[float | None] = []
    collision_values: list[float | None] = []

    for frame in range(frames):
        kinematics.set_frame(frame)
        q = stored[frame, list(indices)].astype(np.float64)
        p, r = kinematics.pose(q)
        position_errors[frame] = float(
            np.linalg.norm(np.asarray(p, dtype=np.float64) - target_p[frame])
        )
        relative = target_r[frame] @ np.asarray(r, dtype=np.float64).T
        orientation_errors[frame] = float(Rotation.from_matrix(relative).magnitude())
        floor_values.append(_geometry_margin(kinematics, "floor_margins", q))
        collision_values.append(
            _geometry_margin(kinematics, "collision_margins", q)
        )

    def _trace(values: list[float | None]) -> tuple[bool, np.ndarray, list[int]]:
        missing = [i for i, value in enumerate(values) if value is None]
        if missing or any(value is None for value in values):
            return False, np.empty(0, dtype=np.float64), missing
        return True, np.asarray(values, dtype=np.float64), missing

    floor_available, floor_margins, floor_missing = _trace(floor_values)
    collision_available, collision_margins, collision_missing = _trace(
        collision_values
    )

    velocity_offending = [
        int(index)
        for index in np.flatnonzero(segment_margins < -tolerance)
    ]
    position_offending = [
        int(index) for index in np.flatnonzero(frame_joint_margins < -tolerance)
    ]
    floor_offending = (
        [int(index) for index in np.flatnonzero(floor_margins < -tolerance)]
        if floor_available
        else []
    )
    collision_offending = (
        [
            int(index)
            for index in np.flatnonzero(collision_margins < -tolerance)
        ]
        if collision_available
        else []
    )
    all_position_offending = [
        int(index)
        for index in np.flatnonzero(position_errors > profile.all_position_max_m)
    ]
    carry_frames = np.flatnonzero(carry)
    carry_position_offending = [
        int(index)
        for index in carry_frames
        if position_errors[index] > profile.carry_position_max_m
    ]
    carry_orientation_offending = [
        int(index)
        for index in carry_frames
        if orientation_errors[index] > profile.carry_orientation_max_rad
    ]

    velocity_passed = velocity_margin >= -tolerance
    position_passed = not position_offending
    floor_passed = floor_available and not floor_offending
    collision_passed = collision_available and not collision_offending
    all_pose_passed = not all_position_offending
    carry_position_passed = not carry_position_offending
    carry_orientation_passed = not carry_orientation_offending

    failure_reasons: list[str] = []
    if not velocity_passed:
        failure_reasons.append("command speed limit")
    if not position_passed:
        failure_reasons.append("joint position limits")
    if not floor_available:
        failure_reasons.append("floor geometry unavailable")
    elif not floor_passed:
        failure_reasons.append("floor margin")
    if not collision_available:
        failure_reasons.append("collision geometry unavailable")
    elif not collision_passed:
        failure_reasons.append("collision margin")
    if not all_pose_passed:
        failure_reasons.append("all-state position tracking")
    if not carry_position_passed:
        failure_reasons.append("carry position tracking")
    if not carry_orientation_passed:
        failure_reasons.append("carry orientation tracking")

    accepted = bool(
        velocity_passed
        and position_passed
        and floor_passed
        and collision_passed
        and all_pose_passed
        and carry_position_passed
        and carry_orientation_passed
    )

    carry_position = position_errors[carry]
    carry_orientation = orientation_errors[carry]
    report: dict[str, Any] = {
        "schema": "viki_articulated_command_validation_v1",
        "profile": profile.name,
        "frames": int(frames),
        "command_dimensions": int(columns),
        "active_indices": list(indices),
        "active_joint_count": int(nq),
        # Identity of exactly the arrays this report checked.  A serializer that
        # writes a computed control compares this digest with its own arrays.
        "control_fingerprint": control_fingerprint(
            stored, times, target_p, target_r
        ),
        "timestamps": {
            "first_us": int(times[0]),
            "last_us": int(times[-1]),
            "strictly_increasing": True,
            "segments": int(frames - 1),
        },
        "policy": {
            "constraint_tolerance": tolerance,
            "all_position_max_m": profile.all_position_max_m,
            "carry_position_max_m": profile.carry_position_max_m,
            "carry_orientation_max_deg": float(
                np.rad2deg(profile.carry_orientation_max_rad)
            ),
            "self_collision_clearance_m": profile.self_collision_clearance_m,
            "floor_acceptance": "signed margin >= -constraint_tolerance",
            "floor_solve_reserve_m": 0.003,
            "floor_reserve_is_achieved_guarantee": False,
            "scope": "sampled saved states and command segments only",
        },
        "checks": {
            "velocity": {
                "minimum_margin_rad_s": velocity_margin,
                "offending_segment_indices": velocity_offending,
                "passed": velocity_passed,
            },
            "position_limits": {
                "minimum_margin_rad": float(np.min(frame_joint_margins)),
                "offending_frame_indices": position_offending,
                "passed": position_passed,
            },
            "floor": {
                "available": floor_available,
                "minimum_margin_m": _minimum(floor_margins),
                "offending_frame_indices": floor_offending,
                "unavailable_frame_indices": floor_missing,
                "passed": floor_passed,
            },
            "collision": {
                "available": collision_available,
                "minimum_margin_m": _minimum(collision_margins),
                "policy_clearance_m": profile.self_collision_clearance_m,
                "offending_frame_indices": collision_offending,
                "unavailable_frame_indices": collision_missing,
                "passed": collision_passed,
            },
            "pose": {
                "all": {
                    "position_rms_m": _rms(position_errors),
                    "position_max_m": _maximum(position_errors),
                    "orientation_rms_rad": _rms(orientation_errors),
                    "orientation_max_rad": _maximum(orientation_errors),
                    "position_offending_frame_indices": all_position_offending,
                    "passed": all_pose_passed,
                },
                "carry": {
                    "applicable": bool(carry_frames.size),
                    "frames": int(carry_frames.size),
                    "position_rms_m": _rms(carry_position),
                    "position_max_m": _maximum(carry_position),
                    "orientation_rms_rad": _rms(carry_orientation),
                    "orientation_max_rad": _maximum(carry_orientation),
                    "position_offending_frame_indices": carry_position_offending,
                    "orientation_offending_frame_indices": (
                        carry_orientation_offending
                    ),
                    "passed": bool(
                        carry_position_passed and carry_orientation_passed
                    ),
                },
            },
        },
        "accepted_kinematic_control": accepted,
        "failure_reasons": failure_reasons,
        "task_unverified": True,
        "physics_unverified": True,
        "unverified_claims": [
            "swept volume between saved states",
            "contact or grasp stability",
            "task success",
            "hardware or physics feasibility",
        ],
    }

    traces = {
        "position_error_m": position_errors,
        "orientation_error_rad": orientation_errors,
        "floor_margin_m": floor_margins,
        "collision_margin_m": collision_margins,
        "joint_position_margin_rad": frame_joint_margins,
        "velocity_margin_rad_s": segment_margins,
    }
    return report, traces
