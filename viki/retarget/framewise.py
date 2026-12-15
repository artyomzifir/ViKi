"""Stateful framewise constrained palm IK.

This module is the numerical solve loop lifted out of
``scripts/retarget_full_shadow_control.py``.  It owns no URDF loading, robot
assembly, target construction, timing, filesystem or server code: the caller
supplies an already mutable :class:`viki.retarget.solver.PinocchioKinematics`
and world-frame palm targets.

The archived loop solved each frame independently, warm-started from the
previous **saved** command, and used a two-branch strategy:

1. a smooth ``least_squares`` branch omitting the self-collision penalty --
   when that penalty is inactive its residual and Jacobian are zero;
2. an exact mesh-collision measurement of the smooth candidate, and only when
   that candidate violates the collision reserve, a constrained rerun that adds
   the linearised collision penalty.

Every saved frame is measured against the exact collision barrier, not the
linearisation.  Saving is ``float32`` and the next frame's temporal prior uses
that rounded value, exactly as the archived loop did.

The immutable profile ``shadow-framewise-v1`` freezes the archived weights,
reserves, bound inset and ``max_nfev``.  Profiles are code-owned and
registry-checked so an unversioned objective change cannot ride along.

Reporting
---------
The return value is ``(q, diagnostics)``: ``q`` is the saved ``(T, nq)``
``float32`` array and ``diagnostics`` has one dict per **solved** frame.  A
frozen prefix produces no diagnostics because it is never solved.  Optimizer
termination is reported separately from the exact constraint margins and
tracking errors; ``optimizer_success`` only says that ``least_squares`` stopped
for its own reason and is not an accepted feasibility or tracking claim.

``report`` and ``checkpoint`` are optional callbacks.  ``report(diagnostic)``
receives each solved frame's dict; ``checkpoint(frame, q_rows)`` receives the
full-original-frame index and a ``float32`` copy of all rows up to and including
that frame.  Exceptions from either callback (including cancellation) propagate
unchanged; no shell command or module-global state is used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

__all__ = [
    "FRAMEWISE_PROFILES",
    "SHADOW_FRAMEWISE_V1",
    "FramewiseProfile",
    "get_framewise_profile",
    "solve_framewise_targets",
]

_ROTATION_TOLERANCE = 1e-5
# Saved commands are float32; a value clipped to the float64 bound can round
# just outside it. State validation allows that storage representation only.
_STATE_RANGE_TOLERANCE = 1e-6


@dataclass(frozen=True, eq=False)
class FramewiseProfile:
    """Frozen constants of one framewise constrained-IK objective.

    Every value is the archived constant; frame counts and episode lengths are
    deliberately absent because they belong to the caller.
    """

    name: str
    pose_position_weight: float
    pose_rotation_weight: float
    floor_reserve_m: float
    floor_penalty_weight: float
    collision_reserve_m: float
    collision_penalty_weight: float
    temporal_weight: float
    max_nfev: int
    bound_inset: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("profile name must be a non-empty string")
        for label in (
            "pose_position_weight",
            "pose_rotation_weight",
            "floor_reserve_m",
            "floor_penalty_weight",
            "collision_reserve_m",
            "collision_penalty_weight",
            "temporal_weight",
            "bound_inset",
        ):
            value = getattr(self, label)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be a finite non-negative value")
        if int(self.max_nfev) <= 0:
            raise ValueError("max_nfev must be a positive integer")


#: The archived full-Shadow framewise objective, unchanged: pose position 100,
#: pose rotation 10, floor reserve 0.003 m penalised at 1000, collision reserve
#: 0.00001 m penalised at 2000, temporal prior 0.02, ``max_nfev=100`` and bounds
#: inset by 1e-7.
SHADOW_FRAMEWISE_V1 = FramewiseProfile(
    name="shadow-framewise-v1",
    pose_position_weight=100.0,
    pose_rotation_weight=10.0,
    floor_reserve_m=0.003,
    floor_penalty_weight=1000.0,
    collision_reserve_m=0.00001,
    collision_penalty_weight=2000.0,
    temporal_weight=0.02,
    max_nfev=100,
    bound_inset=1e-7,
)

FRAMEWISE_PROFILES = MappingProxyType(
    {SHADOW_FRAMEWISE_V1.name: SHADOW_FRAMEWISE_V1}
)


def get_framewise_profile(name: str) -> FramewiseProfile:
    """Return the registered immutable profile named ``name``."""
    try:
        return FRAMEWISE_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown framewise profile {name!r}; known: {sorted(FRAMEWISE_PROFILES)}"
        ) from None


def _require_profile(profile: FramewiseProfile) -> None:
    registered = FRAMEWISE_PROFILES.get(profile.name)
    if registered is None or registered is not profile:
        raise ValueError(
            "unsupported framewise profile: pass a registered immutable profile "
            f"from viki.retarget.framewise (known: {sorted(FRAMEWISE_PROFILES)})"
        )


def _require_callable(value: object, label: str) -> None:
    if value is not None and not callable(value):
        raise TypeError(f"{label} must be callable or None")


def _minimum(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.min(array)) if array.size else np.inf


def _validate_states(
    label: str,
    values: object,
    shape: tuple[int, ...],
    q_min: np.ndarray,
    q_max: np.ndarray,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    if np.any(array < q_min - _STATE_RANGE_TOLERANCE) or np.any(
        array > q_max + _STATE_RANGE_TOLERANCE
    ):
        raise ValueError(f"{label} must lie inside the kinematics joint range")
    return array


def _validate_targets(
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
    if not np.isfinite(position).all():
        raise ValueError("target_positions must be finite")
    if not np.isfinite(rotation).all():
        raise ValueError("target_rotations must be finite")
    gram = np.einsum("tji,tjk->tik", rotation, rotation)
    if not np.allclose(gram, np.eye(3), atol=_ROTATION_TOLERANCE):
        raise ValueError("target_rotations rows must be orthonormal matrices")
    determinant = np.linalg.det(rotation)
    if np.any(np.abs(determinant - 1.0) > _ROTATION_TOLERANCE):
        raise ValueError("target_rotations rows must be proper rotations (det = +1)")
    return position, rotation


def solve_framewise_targets(
    kinematics: Any,
    target_positions: object,
    target_rotations: object,
    *,
    initial_q: object,
    frozen_prefix_q: object | None = None,
    profile: FramewiseProfile = SHADOW_FRAMEWISE_V1,
    report: Callable[[dict[str, Any]], None] | None = None,
    checkpoint: Callable[[int, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, tuple[dict[str, Any], ...]]:
    """Solve aligned palm targets frame by frame against ``kinematics``.

    ``kinematics`` is the existing mutable
    :class:`viki.retarget.solver.PinocchioKinematics`; its ``set_frame`` is
    called with the **original full frame index**, so a frozen prefix does not
    shift passive-joint or collision state.

    ``initial_q`` is the frame-0 temporal prior when no prefix is supplied.  A
    non-empty ``frozen_prefix_q`` is copied as saved ``float32`` rows, is never
    solved, and its last row becomes the next frame's prior.  ``initial_q`` is
    still validated in that case.
    """
    _require_profile(profile)
    _require_callable(report, "report")
    _require_callable(checkpoint, "checkpoint")

    q_min = np.asarray(kinematics.q_min, dtype=np.float64)
    q_max = np.asarray(kinematics.q_max, dtype=np.float64)
    nq = int(kinematics.nq)
    if q_min.shape != (nq,) or q_max.shape != (nq,):
        raise ValueError("kinematics q_min/q_max must have one entry per joint")
    if np.isnan(q_min).any() or np.isnan(q_max).any():
        raise ValueError("kinematics q_min/q_max must not be NaN")
    if np.any(q_min > q_max):
        raise ValueError("kinematics q_min must not exceed q_max")

    position = np.asarray(target_positions, dtype=np.float64)
    if position.ndim != 2 or position.shape[1] != 3 or position.shape[0] < 1:
        raise ValueError("target_positions must be a non-empty (T, 3) array")
    rotation = np.asarray(target_rotations, dtype=np.float64)
    if rotation.ndim != 3 or rotation.shape[1:] != (3, 3):
        raise ValueError("target_rotations must be a (T, 3, 3) array")
    frames = position.shape[0]
    if rotation.shape[0] != frames:
        raise ValueError(
            "target_positions and target_rotations must have the same frame count"
        )
    position, rotation = _validate_targets(position, rotation, frames)

    initial = _validate_states("initial_q", initial_q, (nq,), q_min, q_max)

    q = np.empty((frames, nq), dtype=np.float32)
    if frozen_prefix_q is None:
        prefix_length = 0
    else:
        prefix = np.asarray(frozen_prefix_q, dtype=np.float64)
        if prefix.ndim != 2 or prefix.shape[1:] != (nq,):
            raise ValueError(
                f"frozen_prefix_q must have shape (F, {nq}), got {prefix.shape}"
            )
        prefix_length = prefix.shape[0]
        if prefix_length > frames:
            raise ValueError("frozen_prefix_q is longer than the target sequence")
        if prefix_length:
            prefix = _validate_states(
                "frozen_prefix_q", prefix, (prefix_length, nq), q_min, q_max
            )
            q[:prefix_length] = prefix
    if prefix_length:
        prior = q[prefix_length - 1].astype(np.float64)
    else:
        prior = initial.copy()

    diagnostics: list[dict[str, Any]] = []
    lower = q_min + profile.bound_inset
    upper = q_max - profile.bound_inset
    if np.any(lower >= upper):
        raise ValueError("kinematics joint range is narrower than the profile bound inset")

    def minimum(values: np.ndarray) -> float:
        return _minimum(values)

    for frame in range(prefix_length, frames):
        kinematics.set_frame(frame)
        target_p = position[frame]
        target_r = rotation[frame]

        constrained_cache: dict[str, Any] = {}

        def constrained(q_value: np.ndarray) -> dict[str, Any]:
            if "q" not in constrained_cache or not np.array_equal(
                q_value, constrained_cache["q"]
            ):
                p, r, jp, jw = kinematics.pose_jacobian(q_value)
                fm, fj = kinematics.floor_linearization(q_value)
                cm, cj = kinematics.collision_linearization(q_value)
                constrained_cache["q"] = q_value.copy()
                constrained_cache["fun"] = np.r_[
                    (p - target_p) * profile.pose_position_weight,
                    Rotation.from_matrix(target_r @ r.T).as_rotvec()
                    * profile.pose_rotation_weight,
                    np.minimum(fm - profile.floor_reserve_m, 0)
                    * profile.floor_penalty_weight,
                    np.minimum(cm - profile.collision_reserve_m, 0)
                    * profile.collision_penalty_weight,
                    (q_value - prior) * profile.temporal_weight,
                ]
                constrained_cache["jac"] = np.vstack(
                    (
                        jp * profile.pose_position_weight,
                        -jw * profile.pose_rotation_weight,
                        fj
                        * (fm < profile.floor_reserve_m)[:, None]
                        * profile.floor_penalty_weight,
                        cj
                        * (cm < profile.collision_reserve_m)[:, None]
                        * profile.collision_penalty_weight,
                        np.eye(nq) * profile.temporal_weight,
                    )
                )
            return constrained_cache

        smooth_cache: dict[str, Any] = {}

        def smooth(q_value: np.ndarray) -> dict[str, Any]:
            if "q" not in smooth_cache or not np.array_equal(
                q_value, smooth_cache["q"]
            ):
                p, r, jp, jw = kinematics.pose_jacobian(q_value)
                fm, fj = kinematics.floor_linearization(q_value)
                smooth_cache["q"] = q_value.copy()
                smooth_cache["fun"] = np.r_[
                    (p - target_p) * profile.pose_position_weight,
                    Rotation.from_matrix(target_r @ r.T).as_rotvec()
                    * profile.pose_rotation_weight,
                    np.minimum(fm - profile.floor_reserve_m, 0)
                    * profile.floor_penalty_weight,
                    (q_value - prior) * profile.temporal_weight,
                ]
                smooth_cache["jac"] = np.vstack(
                    (
                        jp * profile.pose_position_weight,
                        -jw * profile.pose_rotation_weight,
                        fj
                        * (fm < profile.floor_reserve_m)[:, None]
                        * profile.floor_penalty_weight,
                        np.eye(nq) * profile.temporal_weight,
                    )
                )
            return smooth_cache

        start = np.clip(prior, lower, upper)
        fitted = least_squares(
            lambda q_value: smooth(q_value)["fun"],
            start,
            jac=lambda q_value: smooth(q_value)["jac"],
            bounds=(lower, upper),
            max_nfev=profile.max_nfev,
        )
        smooth_result = fitted
        smooth_collision = minimum(kinematics.collision_margins(fitted.x))
        constrained_result = None
        if smooth_collision < profile.collision_reserve_m:
            fitted = least_squares(
                lambda q_value: constrained(q_value)["fun"],
                np.clip(prior, lower, upper),
                jac=lambda q_value: constrained(q_value)["jac"],
                bounds=(lower, upper),
                max_nfev=profile.max_nfev,
            )
            constrained_result = fitted

        # The archived loop saved float32 and used that rounded row as the
        # next temporal prior; keep exactly that roundtrip.
        saved = fitted.x.astype(np.float32)
        row = saved.astype(np.float64)
        q[frame] = saved
        prior = row

        p, r = kinematics.pose(row)
        diagnostic = {
            "frame": frame,
            "branch": "constrained" if constrained_result is not None else "smooth",
            "max_nfev": profile.max_nfev,
            "optimizer_success": bool(fitted.success),
            "optimizer_status": int(fitted.status),
            "optimizer_nfev": int(fitted.nfev),
            "optimizer_message": str(fitted.message),
            "fallback_triggered": constrained_result is not None,
            "smooth": {
                "success": bool(smooth_result.success),
                "status": int(smooth_result.status),
                "nfev": int(smooth_result.nfev),
            },
            "constrained": None
            if constrained_result is None
            else {
                "success": bool(constrained_result.success),
                "status": int(constrained_result.status),
                "nfev": int(constrained_result.nfev),
            },
            "collision_margin_m": minimum(kinematics.collision_margins(row)),
            "floor_margin_m": minimum(kinematics.floor_margins(row)),
            "position_error_m": float(np.linalg.norm(p - target_p)),
            "orientation_error_rad": float(
                Rotation.from_matrix(target_r @ r.T).magnitude()
            ),
        }
        diagnostics.append(diagnostic)
        if report is not None:
            report(dict(diagnostic))
        if checkpoint is not None:
            checkpoint(frame, q[: frame + 1].copy())

    return q, tuple(diagnostics)
