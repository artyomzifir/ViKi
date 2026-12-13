"""Fit Shadow's different anatomy to landmarks from the final articulated fit.

Compatibility adapter over the public stages: human geometry comes from
:func:`viki.perception.hand_geometry_from_clean`, and robot commands from
:func:`viki.retarget.fit_hand_geometry`. The optimizer objective and constants
live in the immutable ``shadow-segment-directions-v1`` retarget profile.

``collision`` is retained only for the historical call signature. It was never
used by this fit: the clearance term is a sampled cross-finger proxy, not a
collision check of the assembled vendor hand.
"""

from viki.perception import hand_geometry_from_clean
from viki.retarget import (
    HUMAN_FROM_SHADOW,
    SHADOW_SEGMENT_DIRECTIONS_V1,
    fit_hand_geometry,
)

__all__ = ["fit_shadow", "HUMAN_FROM_SHADOW"]


def fit_shadow(clean, model, collision):
    """Fit the explicit ``model`` to a cleaned hand-fit archive.

    ``clean`` is an opened ``cln.npz`` mapping. The returned mapping is the
    original public form: one command array per ``rh_`` joint, frame order
    preserved. Unsupported (invalid or non-finite) geometry raises.
    """
    del collision  # historical argument only; never part of the objective
    track = hand_geometry_from_clean(clean)
    return fit_hand_geometry(
        track, model, profile=SHADOW_SEGMENT_DIRECTIONS_V1
    )

