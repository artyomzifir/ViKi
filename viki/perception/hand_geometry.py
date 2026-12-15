"""Public reader for fitted articulated-hand geometry.

The fitted hand model itself (calibrated :class:`HandParams`, Pinocchio model)
stays internal to :mod:`viki.perception`. This module exposes only the
:class:`viki.contracts.HandGeometryTrack` DTO.

The palm-frame landmarks are forward kinematics of the stored fitted
configuration with the wrist free-flyer neutralised::

    q = stored_hand_fit_joint_angles[t].copy()
    q[:3] = 0
    q[3:7] = [0, 0, 0, 1]
    landmarks = fk_landmark_positions(hand, q, [0..20])

That is exactly the input prepared by ``experiments/shadow_hand_fit.py``; it is
deliberately not re-derived by inverse world rotations or axis reinterpretation.
"""

from __future__ import annotations

import json

import numpy as np

from viki.contracts import (
    HAND_LM_COUNT,
    Episode,
    HandGeometryTrack,
    LM,
    strict_int64_vector,
)

_MODEL_KEYS = ("geometry_hand_params_json", "hand_fit_model_params_json")
_CANONICAL_LM_ORDER = tuple(int(lm) for lm in LM)


def _require(clean, key: str) -> np.ndarray:
    if key not in clean:
        raise ValueError(f"fitted hand geometry requires {key}")
    return np.asarray(clean[key])


def _json_text(clean, key: str) -> str:
    value = np.asarray(clean[key])
    if value.ndim != 0:
        raise ValueError(f"{key} must be a scalar JSON string")
    item = value.item()
    return item.decode() if isinstance(item, bytes) else str(item)


def _scalar_text(clean, key: str) -> str:
    value = _require(clean, key)
    if value.ndim != 0:
        raise ValueError(f"{key} must be a scalar")
    item = value.item()
    return item.decode() if isinstance(item, bytes) else str(item)


def hand_geometry_from_clean(clean) -> HandGeometryTrack:
    """Build the public geometry DTO from an opened ``cln.npz`` mapping.

    ``clean`` is an ``np.load(...)`` archive or any mapping with the same keys.
    The caller owns the file; nothing is written and the heavy model is
    imported lazily so metadata-only users do not pay for Pinocchio.
    """
    key = next((k for k in _MODEL_KEYS if k in clean), None)
    if key is None:
        raise ValueError(
            "fitted hand geometry has no stored model parameters; rerun the hand fit"
        )

    from . import hand_model as hm

    hand = hm.build(hm.HandParams.from_dict(json.loads(_json_text(clean, key))))

    q = np.array(_require(clean, "hand_fit_joint_angles"), dtype=float, copy=True)
    if q.ndim != 2 or q.shape[1] != hand.model.nq:
        raise ValueError("fitted hand/model coordinate counts differ")
    if "hand_fit_model_nq" in clean:
        stored_nq = np.asarray(clean["hand_fit_model_nq"])
        if stored_nq.ndim != 0 or not np.issubdtype(stored_nq.dtype, np.integer):
            raise ValueError("hand_fit_model_nq must be a scalar integer")
        if int(stored_nq) != hand.model.nq:
            raise ValueError("stored fitted-hand nq does not match the model parameters")

    times = strict_int64_vector(_require(clean, "timestamps"), name="timestamps")
    count = int(times.shape[0])
    if q.shape[0] != count:
        raise ValueError("hand_fit_joint_angles rows must match timestamps")

    valid = np.asarray(_require(clean, "valid"))
    if valid.shape != (count,):
        raise ValueError("valid must be aligned with timestamps")

    positions = np.array(_require(clean, "hand_fit_positions"), dtype=float, copy=True)
    rotations = np.array(_require(clean, "hand_fit_rotations"), dtype=float, copy=True)
    if positions.shape != (count, 3) or rotations.shape != (count, 3, 3):
        raise ValueError("fitted wrist poses must be (T, 3) and (T, 3, 3)")

    joints = np.empty((count, HAND_LM_COUNT, 3), dtype=float)
    for t, configuration in enumerate(q):
        neutral = configuration.copy()
        neutral[:3] = 0.0
        neutral[3:7] = (0.0, 0.0, 0.0, 1.0)
        joints[t] = hm.fk_landmark_positions(hand, neutral, _CANONICAL_LM_ORDER)

    return HandGeometryTrack(
        timestamps_us=times,
        joint_names=tuple(lm.name for lm in LM),
        joints_palm_m=joints,
        palm_positions_world=positions,
        palm_rotations_world=rotations,
        valid=valid,
        coordinate_frame=_scalar_text(clean, "coordinate_frame"),
        provenance={
            "model_source": key,
            "model_nq": int(hand.model.nq),
            "joint_layout": "LM index order 0..20",
            "neutralization": "q[:3]=0, q[3:7]=[0,0,0,1] before FK",
            "palm_frame": "calibrated hand palm frame",
            "world_pose_source": "hand_fit_positions/hand_fit_rotations",
        },
    )


def load_hand_geometry(ep: Episode) -> HandGeometryTrack:
    """Read-only :class:`HandGeometryTrack` from an episode's ``cln.npz``."""
    with np.load(ep.cln_npz, allow_pickle=False) as archive:
        return hand_geometry_from_clean(archive)
