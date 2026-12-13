"""Bounded clearance refinement of flagged states in an existing trajectory.

This module is the numerical loop of
``scripts/refine_full_shadow_clearance.py`` without its archive, URDF,
multiprocessing or file handling.  The caller supplies an already mutable
:class:`viki.retarget.solver.PinocchioKinematics` whose passive finger commands
are set per frame by ``set_frame(frame)``, the current best ``q`` path, and the
world-frame palm targets for that path.  Only frames named in ``frames`` are
re-solved; every other row is returned untouched (the frozen prefix bitwise).

The objective and the constraints are the archived ones:

* residual ``[(p - target) * 100, rotvec(target @ r.T) * 10, (q - prior) * 0.02]``
  where ``prior`` is the previous row of the **returned** path, i.e. the saved
  ``float32`` state that preceded this frame unless that frame was itself
  refined;
* hard inequality ``floor_margin - 0.003`` and
  ``collision_margin - 0.00001`` using the exact linearisations;
* ``SLSQP``, bounds inset by ``1e-7`` from ``kin.q_min``/``kin.q_max``,
  ``maxiter=100``, ``ftol=1e-12``.

The candidate is cast to ``float32`` *before* the postcheck, and the postcheck
measures the exact floor/collision margins and palm tracking error of that
stored row.  A row is kept only when both margins are non-negative and the
position/orientation errors are within 0.0015 m and 1 deg; otherwise the whole
call raises and nothing is returned.  Optimizer termination
(``optimizer_success``) is reported separately and is not a feasibility claim.

This function refines the listed frames only.  It does **not** re-measure the
unaltered neighbours and does not retime commands, so its output is not an
accepted whole path: the caller must revalidate every state and retime the
adjacent segments before treating the result as a plan.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

__all__ = [
    "CLEARANCE_REFINEMENT_PROFILES",
    "SHADOW_CLEARANCE_REFINEMENT_V1",
    "ClearanceRefinementProfile",
    "get_clearance_refinement_profile",
    "refine_clearance_frames",
]

_ROTATION_ORTHONORMAL_TOLERANCE = 1e-5
# Saved commands are float32; a value clipped to the float64 range bound can
# round just outside it.  Only that storage representation is tolerated.
_STATE_RANGE_TOLERANCE = 1e-6


@dataclass(frozen=True, eq=False)
class ClearanceRefinementProfile:
    """Frozen constants of one bounded clearance-refinement solve.

    Episode lengths, flagged frames and the frozen prefix belong to the caller.
    """

    name: str
    pose_position_weight: float
    pose_rotation_weight: float
    temporal_weight: float
    floor_reserve_m: float
    collision_reserve_m: float
    bound_inset: float
    maxiter: int
    ftol: float
    pose_position_tolerance_m: float
    pose_rotation_tolerance_rad: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("profile name must be a non-empty string")
        for label in (
            "pose_position_weight",
            "pose_rotation_weight",
            "temporal_weight",
            "floor_reserve_m",
            "collision_reserve_m",
            "bound_inset",
            "pose_position_tolerance_m",
            "pose_rotation_tolerance_rad",
        ):
            value = getattr(self, label)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{label} must be a finite non-negative value")
        if int(self.maxiter) <= 0:
            raise ValueError("maxiter must be a positive integer")
        if not np.isfinite(self.ftol) or self.ftol <= 0.0:
            raise ValueError("ftol must be a finite positive value")


#: The archived clearance-refinement constants, unchanged: pose position 100,
#: rotation 10, temporal prior 0.02, hard floor reserve 0.003 m, hard collision
#: reserve 0.00001 m, bound inset 1e-7, ``maxiter=100``, ``ftol=1e-12`` and the
#: same-strictness postcheck of 0.0015 m / 1 deg.
SHADOW_CLEARANCE_REFINEMENT_V1 = ClearanceRefinementProfile(
    name="shadow-clearance-refinement-v1",
    pose_position_weight=100.0,
    pose_rotation_weight=10.0,
    temporal_weight=0.02,
    floor_reserve_m=0.003,
    collision_reserve_m=0.00001,
    bound_inset=1e-7,
    maxiter=100,
    ftol=1e-12,
    pose_position_tolerance_m=0.0015,
    pose_rotation_tolerance_rad=float(np.deg2rad(1.0)),
)

CLEARANCE_REFINEMENT_PROFILES = MappingProxyType(
    {SHADOW_CLEARANCE_REFINEMENT_V1.name: SHADOW_CLEARANCE_REFINEMENT_V1}
)


def get_clearance_refinement_profile(name: str) -> ClearanceRefinementProfile:
    """Return the registered immutable profile named ``name``."""
    try:
        return CLEARANCE_REFINEMENT_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown clearance-refinement profile {name!r}; known: "
            f"{sorted(CLEARANCE_REFINEMENT_PROFILES)}"
        ) from None


def _require_profile(profile: ClearanceRefinementProfile) -> None:
    registered = CLEARANCE_REFINEMENT_PROFILES.get(profile.name)
    if registered is None or registered is not profile:
        raise ValueError(
            "unsupported clearance-refinement profile: pass a registered "
            "immutable profile from viki.retarget.refinement (known: "
            f"{sorted(CLEARANCE_REFINEMENT_PROFILES)})"
        )


def _require_callable(value: object, label: str) -> None:
    if value is not None and not callable(value):
        raise TypeError(f"{label} must be callable or None")


def _joint_limits(kinematics: Any) -> tuple[np.ndarray, np.ndarray, int]:
    nq = int(kinematics.nq)
    q_min = np.asarray(kinematics.q_min, dtype=np.float64)
    q_max = np.asarray(kinematics.q_max, dtype=np.float64)
    if q_min.shape != (nq,) or q_max.shape != (nq,):
        raise ValueError("kinematics q_min/q_max must have one entry per joint")
    if not np.isfinite(q_min).all() or not np.isfinite(q_max).all():
        raise ValueError("kinematics q_min/q_max must be finite")
    if np.any(q_min >= q_max):
        raise ValueError("kinematics q_min must be strictly below q_max")
    return q_min, q_max, nq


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
    if not np.allclose(gram, np.eye(3), atol=_ROTATION_ORTHONORMAL_TOLERANCE):
        raise ValueError("target_rotations entries must be orthonormal matrices")
    determinant = np.linalg.det(rotation)
    if np.any(np.abs(determinant - 1.0) > _ROTATION_ORTHONORMAL_TOLERANCE):
        raise ValueError("target_rotations entries must be proper rotations (det = +1)")
    return position, rotation


def _validate_frames(
    frames: object, frame_count: int, frozen_prefix_frames: int
) -> tuple[int, ...]:
    if isinstance(frames, (str, bytes)):
        raise TypeError("frames must be an iterable of integer frame indices")
    try:
        requested = list(frames)
    except TypeError:
        raise TypeError("frames must be an iterable of integer frame indices") from None
    seen: set[int] = set()
    for frame in requested:
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise TypeError(f"frames must contain integers only, got {frame!r}")
        index = int(frame)
        if index in seen:
            raise ValueError(f"duplicate frame {index} requested")
        seen.add(index)
        if index < 0 or index >= frame_count:
            raise ValueError(
                f"frame {index} is outside the path of {frame_count} frames"
            )
        if index < frozen_prefix_frames:
            raise ValueError(f"frame {index} lies inside the frozen prefix")
        if index == 0:
            raise ValueError("frame 0 has no previous saved row to use as a prior")
    return tuple(sorted(seen))


def refine_clearance_frames(
    kinematics: Any,
    q: object,
    target_positions: object,
    target_rotations: object,
    *,
    frames: Iterable[int],
    frozen_prefix_frames: int = 0,
    report: Callable[[dict[str, Any]], None] | None = None,
    profile: ClearanceRefinementProfile = SHADOW_CLEARANCE_REFINEMENT_V1,
) -> tuple[np.ndarray, tuple[dict[str, Any], ...]]:
    """Re-solve only ``frames`` of ``q`` against unchanged palm targets.

    ``q`` is copied; rows before ``frozen_prefix_frames`` are never solved and
    are returned bitwise as the saved ``float32`` input.  Every solve calls
    ``kinematics.set_frame`` with the original full frame index, so passive
    finger commands and collision state stay aligned with the full path.

    Returns ``(q_refined, ledger)``.  ``q_refined`` is ``float32`` and holds
    the input rows everywhere except the successfully refined frames; the
    ledger has one mapping per requested frame, in ascending frame order, with
    the optimizer's own status plus the exact post-refinement margins and palm
    tracking errors.  A frame whose stored row fails the postcheck raises
    :class:`RuntimeError`, because the archived loop must not keep it.
    """
    _require_profile(profile)
    _require_callable(report, "report")

    q_min, q_max, nq = _joint_limits(kinematics)
    state = np.array(q, dtype=np.float32, copy=True)
    if state.ndim != 2 or state.shape[1:] != (nq,) or state.shape[0] < 1:
        raise ValueError(
            f"q must have shape (T, {nq}) with T >= 1, got {np.shape(q)}"
        )
    frame_count = int(state.shape[0])
    if not np.isfinite(state).all():
        raise ValueError("q must be finite")
    stored = state.astype(np.float64)
    if np.any(stored < q_min - _STATE_RANGE_TOLERANCE) or np.any(
        stored > q_max + _STATE_RANGE_TOLERANCE
    ):
        raise ValueError("q rows must lie inside the kinematics joint range")

    position, rotation = _validate_targets(
        target_positions, target_rotations, frame_count
    )

    if isinstance(frozen_prefix_frames, bool) or not isinstance(
        frozen_prefix_frames, (int, np.integer)
    ):
        raise TypeError("frozen_prefix_frames must be an integer")
    prefix = int(frozen_prefix_frames)
    if prefix < 0 or prefix > frame_count:
        raise ValueError(
            f"frozen_prefix_frames must lie in [0, {frame_count}], got {prefix}"
        )

    requested = _validate_frames(frames, frame_count, prefix)
    ledger: list[dict[str, Any]] = []
    if not requested:
        return state, ()

    lower = q_min + profile.bound_inset
    upper = q_max - profile.bound_inset
    if np.any(lower >= upper):
        raise ValueError(
            "kinematics joint range is narrower than the profile bound inset"
        )

    for frame in requested:
        kinematics.set_frame(frame)
        original = state[frame].astype(np.float64)
        prior = state[frame - 1].astype(np.float64)
        target_p = position[frame]
        target_r = rotation[frame]
        cache: dict[str, Any] = {}

        def evaluate(candidate: np.ndarray) -> dict[str, Any]:
            if "q" not in cache or not np.array_equal(candidate, cache["q"]):
                p, r, jacobian_p, jacobian_w = kinematics.pose_jacobian(candidate)
                floor_margin, floor_jacobian = kinematics.floor_linearization(
                    candidate
                )
                collision_margin, collision_jacobian = (
                    kinematics.collision_linearization(candidate)
                )
                residual = np.r_[
                    (p - target_p) * profile.pose_position_weight,
                    Rotation.from_matrix(target_r @ r.T).as_rotvec()
                    * profile.pose_rotation_weight,
                    (candidate - prior) * profile.temporal_weight,
                ]
                cache.update(
                    q=candidate.copy(),
                    loss=0.5 * float(residual @ residual),
                    grad=np.vstack(
                        (
                            jacobian_p * profile.pose_position_weight,
                            -jacobian_w * profile.pose_rotation_weight,
                            np.eye(nq) * profile.temporal_weight,
                        )
                    ).T
                    @ residual,
                    margins=np.r_[
                        floor_margin - profile.floor_reserve_m,
                        collision_margin - profile.collision_reserve_m,
                    ],
                    jacobian=np.vstack((floor_jacobian, collision_jacobian)),
                )
            return cache

        fitted = minimize(
            lambda candidate: evaluate(candidate)["loss"],
            original,
            jac=lambda candidate: evaluate(candidate)["grad"],
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda candidate: evaluate(candidate)["margins"],
                    "jac": lambda candidate: evaluate(candidate)["jacobian"],
                }
            ],
            options={"maxiter": profile.maxiter, "ftol": profile.ftol},
        )

        # The archived loop stored float32 before measuring the row.
        saved = np.asarray(fitted.x, dtype=np.float64).astype(np.float32)
        row = saved.astype(np.float64)
        p, r = kinematics.pose(row)
        floor_margin = float(np.min(np.asarray(kinematics.floor_margins(row))))
        collision_margin = float(
            np.min(np.asarray(kinematics.collision_margins(row)))
        )
        position_error = float(np.linalg.norm(p - target_p))
        rotation_error = float(Rotation.from_matrix(target_r @ r.T).magnitude())
        value = {
            "frame": frame,
            "optimizer_success": bool(fitted.success),
            "message": str(fitted.message),
            "floor_m": floor_margin,
            "collision_margin_m": collision_margin,
            "position_error_mm": position_error * 1000.0,
            "orientation_error_deg": float(np.rad2deg(rotation_error)),
            "max_joint_change_rad": float(np.abs(row - original).max()),
        }
        if (
            floor_margin < 0.0
            or collision_margin < 0.0
            or position_error > profile.pose_position_tolerance_m
            or rotation_error > profile.pose_rotation_tolerance_rad
        ):
            raise RuntimeError(
                f"frame {frame}: same-constraint local refinement failed "
                f"(floor={floor_margin:.6f} m, collision={collision_margin:.6f} m, "
                f"position={position_error:.6f} m, orientation="
                f"{np.rad2deg(rotation_error):.4f} deg)"
            )
        state[frame] = saved
        ledger.append(value)
        if report is not None:
            report(dict(value))

    return state, tuple(ledger)
