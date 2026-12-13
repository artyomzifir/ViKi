"""Immutable embodiment profiles for anatomical hand fitting.

A profile names the robot hand frames, the human landmark correspondence and
the exact optimizer constants of one published fit. Profiles are code-owned and
immutable; :func:`viki.retarget.hand_fit.fit_hand_geometry` rejects an
unregistered copy so unversioned objective changes cannot silently ride along.

``SHADOW_SEGMENT_DIRECTIONS_V1`` reproduces the original
``experiments/shadow_hand_fit.py`` objective byte-for-byte in its constants:

* directions (not positions) along each phalanx, with the robot segment length
  taken from the Shadow rest configuration;
* palm-frame positions, residual weight ``100``;
* temporal prior ``0.08`` toward the previous frame;
* sampled cross-finger clearance proxy: minimum pair distance minus
  ``0.018 m``, penalised only below ``0.002 m`` with weight ``2000``;
* ``least_squares`` with ``max_nfev=40`` and bounds inset by ``1e-7``;
* initialization at the neutral configuration clipped by ``1e-6``.

The clearance term is the fitting proxy only. It is not a collision check and
makes no success claim about the assembled vendor hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

__all__ = [
    "HUMAN_FROM_SHADOW",
    "HAND_FIT_PROFILES",
    "HandFitProfile",
    "SHADOW_SEGMENT_DIRECTIONS_V1",
    "get_hand_fit_profile",
]

# Human palm axes: +x fingers, +y little finger, +z palmar.
# Shadow palm axes: +z fingers, -x little finger, -y palmar.
# A row vector of human points multiplied by this matrix is expressed in the
# Shadow palm axes, exactly as in the original anatomical fit.
HUMAN_FROM_SHADOW = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
HUMAN_FROM_SHADOW.setflags(write=False)


@dataclass(frozen=True, eq=False)
class HandFitProfile:
    """Frozen constants for one anatomical segment-direction fit."""

    name: str
    human_from_shadow: np.ndarray
    joint_prefix: str
    palm_frame: str
    finger_codes: tuple[str, ...]
    segment_names: tuple[str, ...]
    human_landmark_indices: tuple[int, ...]
    position_weight: float
    temporal_weight: float
    clearance_min_distance_m: float
    clearance_penalty_reserve_m: float
    clearance_penalty_weight: float
    max_nfev: int
    bound_margin: float
    initial_margin: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("profile name must be a non-empty string")
        matrix = np.array(self.human_from_shadow, dtype=float, copy=True)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("human_from_shadow must be a finite 3x3 matrix")
        matrix.setflags(write=False)
        object.__setattr__(self, "human_from_shadow", matrix)

        codes = tuple(self.finger_codes)
        segments = tuple(self.segment_names)
        landmarks = tuple(int(i) for i in self.human_landmark_indices)
        if len(codes) != 5 or len(segments) != 4:
            raise ValueError("the anatomical fit expects five fingers and four segments")
        if len(landmarks) != len(codes) * len(segments):
            raise ValueError("human_landmark_indices must align with fingers x segments")
        if len(set(codes)) != len(codes) or len(set(segments)) != len(segments):
            raise ValueError("finger codes and segment names must be unique")
        if len(set(landmarks)) != len(landmarks):
            raise ValueError("human landmark indices must be unique")
        object.__setattr__(self, "finger_codes", codes)
        object.__setattr__(self, "segment_names", segments)
        object.__setattr__(self, "human_landmark_indices", landmarks)

        for value, label in (
            (self.position_weight, "position_weight"),
            (self.temporal_weight, "temporal_weight"),
            (self.clearance_min_distance_m, "clearance_min_distance_m"),
            (self.clearance_penalty_reserve_m, "clearance_penalty_reserve_m"),
            (self.clearance_penalty_weight, "clearance_penalty_weight"),
            (self.bound_margin, "bound_margin"),
            (self.initial_margin, "initial_margin"),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be a finite non-negative value")
        if int(self.max_nfev) <= 0:
            raise ValueError("max_nfev must be positive")

    @property
    def robot_frames(self) -> tuple[str, ...]:
        """Frame names in finger-major order, matching the human landmark order."""
        return tuple(
            f"{self.joint_prefix}{code}{segment}"
            for code in self.finger_codes
            for segment in self.segment_names
        )

    @property
    def clearance_samples_per_finger(self) -> int:
        """Endpoints plus one midpoint per phalanx: four points, three midpoints."""
        segments = len(self.segment_names)
        return segments + (segments - 1)


SHADOW_SEGMENT_DIRECTIONS_V1 = HandFitProfile(
    name="shadow-segment-directions-v1",
    human_from_shadow=HUMAN_FROM_SHADOW,
    joint_prefix="rh_",
    palm_frame="rh_palm",
    finger_codes=("th", "ff", "mf", "rf", "lf"),
    segment_names=("proximal", "middle", "distal", "tip"),
    human_landmark_indices=tuple(range(1, 21)),
    position_weight=100.0,
    temporal_weight=0.08,
    clearance_min_distance_m=0.018,
    clearance_penalty_reserve_m=0.002,
    clearance_penalty_weight=2000.0,
    max_nfev=40,
    bound_margin=1e-7,
    initial_margin=1e-6,
)

HAND_FIT_PROFILES = MappingProxyType(
    {SHADOW_SEGMENT_DIRECTIONS_V1.name: SHADOW_SEGMENT_DIRECTIONS_V1}
)


def get_hand_fit_profile(name: str) -> HandFitProfile:
    """Return a registered immutable profile by name."""
    try:
        return HAND_FIT_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown hand-fit profile {name!r}; known: {sorted(HAND_FIT_PROFILES)}"
        ) from None
