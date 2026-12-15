"""Anatomical robot-hand fitting from public :class:`HandGeometryTrack` data.

The human landmarks are read through the public perception contract only; this
module never imports :mod:`viki.perception.hand_model` and never assembles or
validates a vendor hand. The robot model is an explicit caller argument because
the archived anatomical baseline fitted an older hand-only model than the full
vendor rendering/validation assembly.

The objective is the original segment-direction match, unchanged: robot segment
directions from the human phalanges with Shadow rest lengths, palm-frame
positions weighted ``100``, a ``0.08`` temporal prior, and the sampled
cross-finger ``0.018 m`` / ``0.002 m`` clearance proxy weighted ``2000``.
It is a fitting proxy, not a collision-success result.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import numpy as np

from viki.contracts import HAND_LM_COUNT, HandGeometryTrack
from viki.retarget.hand_profiles import (
    HAND_FIT_PROFILES,
    SHADOW_SEGMENT_DIRECTIONS_V1,
    HandFitProfile,
)

__all__ = ["fit_hand_geometry"]


def _require_track(track: HandGeometryTrack) -> None:
    if not isinstance(track, HandGeometryTrack):
        raise TypeError("fit_hand_geometry requires a HandGeometryTrack")
    count = int(track.timestamps_us.shape[0])
    if count <= 0:
        raise ValueError("unsupported hand geometry: no fitted frames")
    if not bool(track.valid.all()):
        raise ValueError(
            "unsupported hand geometry: invalid fitted rows cannot produce "
            "robot hand commands"
        )
    joints = np.asarray(track.joints_palm_m)
    if joints.shape != (count, HAND_LM_COUNT, 3):
        raise ValueError("unsupported hand geometry: joints_palm_m layout is not LM 0..20")
    if not np.isfinite(joints).all():
        raise ValueError(
            "unsupported hand geometry: non-finite fitted landmarks cannot be fit"
        )


def _require_profile(profile: HandFitProfile) -> None:
    registered = HAND_FIT_PROFILES.get(profile.name)
    if registered is None or registered is not profile:
        raise ValueError(
            "unsupported hand-fit profile: pass a registered immutable profile "
            f"from viki.retarget.hand_profiles (known: {sorted(HAND_FIT_PROFILES)})"
        )


def _require_model(model, profile: HandFitProfile) -> None:
    import pinocchio as pin  # lazy: retarget stays importable without pinocchio

    names = [str(name) for name in model.names if str(name).startswith(profile.joint_prefix)]
    if not names:
        raise ValueError(
            f"unsupported hand model: no {profile.joint_prefix!r}-prefixed joints"
        )
    # The real hand names a joint and a body alike (``rh_thtip``), so a bare
    # ``getFrameId`` is ambiguous and raises; the frame type must be explicit.
    required = (profile.palm_frame, *profile.robot_frames)
    # With an explicit type Pinocchio does not raise for an unknown name: it
    # returns ``len(model.frames)`` as a sentinel, which must also be rejected.
    sentinel = len(model.frames)
    try:
        ids = [int(model.getFrameId(frame, pin.FrameType.BODY)) for frame in required]
    except Exception as exc:  # pinocchio may still raise for malformed models
        raise ValueError(f"unsupported hand model: missing required frame ({exc})") from exc
    missing = [frame for frame, idx in zip(required, ids) if idx >= sentinel]
    if missing:
        raise ValueError(
            "unsupported hand model: missing required body frame(s) "
            f"{missing} (not a BODY frame; sentinel id {sentinel})"
        )


def _clearances(positions: np.ndarray, profile: HandFitProfile) -> np.ndarray:
    fingers = len(profile.finger_codes)
    per_finger = len(profile.segment_names)
    points = positions.reshape(fingers, per_finger, 3)
    samples = np.concatenate([points, (points[:, :-1] + points[:, 1:]) / 2], axis=1)
    return np.array(
        [
            np.linalg.norm(samples[a, :, None] - samples[b, None, :], axis=-1).min()
            - profile.clearance_min_distance_m
            for a in range(fingers)
            for b in range(a)
        ]
    )


def fit_hand_geometry(
    track: HandGeometryTrack,
    model,
    *,
    profile: HandFitProfile = SHADOW_SEGMENT_DIRECTIONS_V1,
    report: MutableMapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Fit the robot hand to a fitted human geometry track.

    ``track`` is the public perception DTO; its palm-frame landmarks already
    contain the neutralised wrist of the stored articulated fit. ``model`` is
    the explicit Pinocchio hand model (the baseline used the old hand-only
    model, not the full vendor assembly).

    Returns one float command array per ``rh_``-prefixed joint, shape ``(T,)``
    in the track's frame order. Invalid or non-finite rows raise rather than
    being padded or interpolated: the result is not fabricated.

    ``report``, when supplied, is filled with fitting diagnostics. It never
    changes the objective or the returned commands.
    """
    _require_track(track)
    _require_profile(profile)
    import pinocchio as pin  # local import: retarget stays importable without it
    from scipy.optimize import least_squares

    _require_model(model, profile)

    names = [str(name) for name in model.names if str(name).startswith(profile.joint_prefix)]
    indices = [model.idx_qs[model.getJointId(name)] for name in names]
    data = model.createData()
    palm = model.getFrameId(profile.palm_frame, pin.FrameType.BODY)
    frames = [model.getFrameId(f, pin.FrameType.BODY) for f in profile.robot_frames]

    lo = model.lowerPositionLimit[indices].copy()
    hi = model.upperPositionLimit[indices].copy()
    neutral = pin.neutral(model)

    def positions(x: np.ndarray) -> np.ndarray:
        q = neutral.copy()
        q[indices] = x
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        p = data.oMf[palm]
        return np.stack(
            [p.rotation.T @ (data.oMf[f].translation - p.translation) for f in frames]
        )

    rest = positions(np.zeros(len(names)))

    landmarks = np.asarray(track.joints_palm_m)
    selected = landmarks[:, profile.human_landmark_indices]
    result: list[np.ndarray] = []
    errors: list[np.ndarray] = []
    gaps: list[float] = []
    prev = np.clip(np.zeros(len(names)), lo + profile.initial_margin, hi - profile.initial_margin)
    for t, pts in enumerate(selected):
        # Per-row 2-D multiply keeps the exact arithmetic of the original fit;
        # the public track holds the same neutralised FK landmarks.
        pts = pts @ profile.human_from_shadow
        # Match directions along each phalanx, using robot segment lengths.
        target = rest.copy()
        for f in range(len(profile.finger_codes)):
            start = f * len(profile.segment_names)
            for j in range(1, len(profile.segment_names)):
                v = pts[start + j] - pts[start + j - 1]
                length = np.linalg.norm(rest[start + j] - rest[start + j - 1])
                target[start + j] = (
                    target[start + j - 1] + v / (np.linalg.norm(v) + 1e-12) * length
                )

        def residual(x: np.ndarray) -> np.ndarray:
            p = positions(x)
            return np.r_[
                (p - target).ravel() * profile.position_weight,
                (x - prev) * profile.temporal_weight,
                np.minimum(
                    _clearances(p, profile) - profile.clearance_penalty_reserve_m, 0
                )
                * profile.clearance_penalty_weight,
            ]

        fit = least_squares(
            residual,
            prev,
            bounds=(lo + profile.bound_margin, hi - profile.bound_margin),
            max_nfev=profile.max_nfev,
        )
        prev = fit.x
        result.append(prev.copy())
        errors.append(np.linalg.norm(positions(prev) - target, axis=1))
        gaps.append(float(_clearances(positions(prev), profile).min()))

    commands = {name: np.array(result)[:, i] for i, name in enumerate(names)}
    if report is not None:
        if not isinstance(report, MutableMapping):
            raise TypeError("report must be a mutable mapping or None")
        error_values = np.concatenate(errors) if errors else np.zeros(0)
        report.update(
            {
                "profile": profile.name,
                "frames": len(result),
                "joints": tuple(names),
                "mean_error_m": float(np.mean(error_values)),
                "median_error_m": float(np.median(error_values)),
                "min_cross_finger_clearance_m": float(min(gaps)),
                "max_nfev": int(profile.max_nfev),
                "objective": "segment-directions-palm-positions-temporal-clearance-proxy",
            }
        )
    return commands
