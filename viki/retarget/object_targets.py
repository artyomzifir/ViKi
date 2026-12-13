"""Object-relative palm targets for one actively carried object.

The target of a lift-and-carry segment is not the human palm path itself: once
the palm is anchored on the object, the palm pose must follow the object's own
rigid motion, so the robot reproduces the relative grasp rather than an absolute
human trajectory. This module extracts exactly that construction from the
archived full Shadow control, unchanged, and returns it as world-frame data.

What it does *not* do:

* it never applies the ``HUMAN_FROM_SHADOW`` palm-axis matrix, a robot base
  position/roll-pitch-yaw, or any embodiment calibration — those belong to the
  downstream solver;
* it never overrides an earlier accepted trajectory prefix: every returned row
  is produced by this function and no frame is copied from a frozen control;
* it holds no frame count, object ID, recording path or baseline path constant.

Pointers to the old behaviour that stay outside this function are deliberate:
the archived control converted the returned rotations with ``HUMAN_FROM_SHADOW``
and then took both arrays through ``calibration_to_robot`` /
``calibration_rotation_to_robot`` with the saved base pose. A caller that wants
the archived numbers must do the same, in that order.

Units and clocks
----------------
Every constant in the profile is a **frame count, not a time**. The archived
patches were described in frames ("approach 19 frames", "release 25 frames");
they are deliberately not converted to seconds, because the recording is not
guaranteed to be uniformly sampled. Timestamps are integer microseconds on the
hand track's own clock and the object track must share that clock exactly
(``array_equal``), never merely "close enough".

Phase semantics (all indices are inclusive frame indices into the returned
arrays):

``approach_blend``
    first blended frame, ``max(0, lift_start - approach_frames)``; the blend
    weight ramps 0 -> 1 up to ``lift_start``;
``lift_start``
    first frame above the lift threshold in the single sustained lifted group;
    the anchor frame for the palm-relative offset;
``lift_end``
    last frame of that group; blending holds weight 1 through it;
``release_blend_end``
    ``min(T - 1, lift_end + release_frames)``; the weight ramps 1 -> 0 after
    ``lift_end``. Frames after it are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from viki.contracts import HandGeometryTrack

__all__ = [
    "OBJECT_TARGET_PROFILES",
    "OBJECT_LIFT_RELATIVE_V1",
    "ObjectTargetProfile",
    "get_object_target_profile",
    "object_relative_palm_targets",
]


@dataclass(frozen=True, eq=False)
class ObjectTargetProfile:
    """Frozen, code-owned constants of one object-relative target construction.

    All sizes are frame counts; see the module docstring on why they are not
    seconds. Profiles are immutable and registry-checked so an unversioned
    change of the lift detector or the blend window cannot ride along silently.
    """

    name: str
    baseline_frames: int
    lift_threshold_m: float
    min_lift_frames: int
    approach_frames: int
    release_frames: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("profile name must be a non-empty string")
        for field in ("baseline_frames", "min_lift_frames", "approach_frames", "release_frames"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field} must be a positive integer frame count")
        threshold = float(self.lift_threshold_m)
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("lift_threshold_m must be a finite positive height")
        object.__setattr__(self, "lift_threshold_m", threshold)


#: The archived full-control constants, unchanged:
#: median of the first 15 frames plus 0.01 m, a sustained lifted group of at
#: least 20 frames, 19 approach frames and 25 release frames.
OBJECT_LIFT_RELATIVE_V1 = ObjectTargetProfile(
    name="object-lift-relative-v1",
    baseline_frames=15,
    lift_threshold_m=0.01,
    min_lift_frames=20,
    approach_frames=19,
    release_frames=25,
)

OBJECT_TARGET_PROFILES = MappingProxyType(
    {OBJECT_LIFT_RELATIVE_V1.name: OBJECT_LIFT_RELATIVE_V1}
)


def get_object_target_profile(name: str) -> ObjectTargetProfile:
    """Return the registered immutable profile named ``name``."""
    profile = OBJECT_TARGET_PROFILES.get(name)
    if profile is None:
        raise KeyError(
            f"unknown object-target profile {name!r} "
            f"(known: {sorted(OBJECT_TARGET_PROFILES)})"
        )
    return profile


def _require_profile(profile: ObjectTargetProfile) -> None:
    registered = OBJECT_TARGET_PROFILES.get(getattr(profile, "name", None))
    if registered is None or registered is not profile:
        raise ValueError(
            "unsupported object-target profile: pass a registered immutable "
            f"profile from viki.retarget.object_targets (known: {sorted(OBJECT_TARGET_PROFILES)})"
        )


def _require_hand(track: HandGeometryTrack) -> int:
    if not isinstance(track, HandGeometryTrack):
        raise TypeError("object_relative_palm_targets requires a HandGeometryTrack")
    count = int(track.timestamps_us.shape[0])
    if count <= 0:
        raise ValueError("unsupported hand geometry: no fitted frames")
    if not bool(track.valid.all()):
        raise ValueError(
            "unsupported hand geometry: invalid fitted rows cannot anchor a "
            "carry target; this function does not pad or interpolate"
        )
    positions = np.asarray(track.palm_positions_world)
    rotations = np.asarray(track.palm_rotations_world)
    if positions.shape != (count, 3):
        raise ValueError("unsupported hand geometry: palm_positions_world must be (T, 3)")
    if rotations.shape != (count, 3, 3):
        raise ValueError("unsupported hand geometry: palm_rotations_world must be (T, 3, 3)")
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("unsupported hand geometry: non-finite palm pose on a valid row")
    return count


def _world_frame(coordinate_frame: str, track: HandGeometryTrack) -> str:
    if not isinstance(coordinate_frame, str) or not coordinate_frame.strip():
        raise ValueError("coordinate_frame must be a non-empty named world frame")
    if track.coordinate_frame != coordinate_frame:
        raise ValueError(
            "coordinate_frame does not name the hand track's world frame: "
            f"hand is {track.coordinate_frame!r}, objects were declared as "
            f"{coordinate_frame!r}"
        )
    return coordinate_frame


def _require_object_ids(object_ids) -> tuple[str, ...]:
    if isinstance(object_ids, str):
        raise ValueError("object_ids must be a sequence of IDs, not a single string")
    ids = tuple(str(object_id) for object_id in object_ids)
    if not ids:
        raise ValueError("object_ids must select at least one object")
    if any(not object_id.strip() for object_id in ids):
        raise ValueError("object_ids must not contain empty IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"object_ids must be unique, got {ids}")
    return ids


def _require_objects(
    object_poses_world,
    ids: tuple[str, ...],
    object_timestamps_us,
    object_valid,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    poses = np.array(object_poses_world, dtype=float, copy=True)
    if poses.shape != (count, len(ids), 4, 4):
        raise ValueError(
            "object_poses_world must have shape "
            f"{(count, len(ids), 4, 4)} (frames, selected objects, 4, 4), "
            f"got {poses.shape}"
        )
    if not np.isfinite(poses).all():
        raise ValueError("object_poses_world must be finite")

    times = np.asarray(object_timestamps_us)
    if times.ndim != 1 or times.shape[0] != count:
        raise ValueError("object_timestamps_us must align one-to-one with the hand frames")
    if times.dtype.kind not in "iu":
        raise ValueError("object_timestamps_us must be integer microseconds on the hand clock")

    valid = np.asarray(object_valid)
    if valid.shape != (count, len(ids)):
        raise ValueError(
            f"object_valid must have shape {(count, len(ids))} "
            f"(frames, selected objects), got {valid.shape}"
        )
    if valid.dtype.kind not in "biu":
        raise ValueError("object_valid must be boolean")
    if valid.dtype.kind in "iu" and not np.isin(valid, (0, 1)).all():
        raise ValueError("object_valid integers must be 0 or 1")
    invalid = ~valid.astype(bool)
    if invalid.any():
        frame, column = (int(i) for i in np.argwhere(invalid)[0])
        raise ValueError(
            f"object {ids[column]!r} has an invalid pose at frame {frame}; every "
            "selected object must be valid in every frame"
        )

    lower = poses[:, :, 3, :]
    if not np.allclose(lower, np.broadcast_to([0.0, 0.0, 0.0, 1.0], lower.shape), atol=1e-9, rtol=0):
        raise ValueError("object_poses_world rows must be rigid transforms (last row 0,0,0,1)")
    rotations = poses[:, :, :3, :3]
    gram = rotations @ np.transpose(rotations, (0, 1, 3, 2))
    if not np.allclose(gram, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError("object_poses_world rotations must be orthonormal")
    if not np.all(np.abs(np.linalg.det(rotations) - 1.0) <= 1e-5):
        raise ValueError("object_poses_world rotations must be proper (det = +1)")
    return poses, valid.astype(bool)


def object_relative_palm_targets(
    hand: HandGeometryTrack,
    *,
    object_poses_world,
    object_ids,
    object_timestamps_us,
    object_valid,
    coordinate_frame: str,
    profile: ObjectTargetProfile = OBJECT_LIFT_RELATIVE_V1,
):
    """Palm targets that ride the selected object through one lift and carry.

    Parameters
    ----------
    hand
        Public :class:`HandGeometryTrack`. Its ``palm_positions_world`` and
        ``palm_rotations_world`` initialize the targets and are never modified.
    object_poses_world
        ``(T, M, 4, 4)`` rigid object-to-world transforms, ``M`` matching
        ``object_ids`` in order. Every row of every **selected** object must be
        valid; a caller that has extra unselected objects must slice them out
        before calling.
    object_ids
        Non-empty, unique object identifiers in the same column order as
        ``object_poses_world``. They are preserved verbatim in ``phases``.
    object_timestamps_us
        The object clock; it must equal ``hand.timestamps_us`` exactly.
    object_valid
        ``(T, M)`` boolean flags; anything other than fully valid raises.
    coordinate_frame
        The named world frame; must equal ``hand.coordinate_frame``.
    profile
        Registered immutable :class:`ObjectTargetProfile`; defaults to
        ``object-lift-relative-v1``.

    Returns
    -------
    positions_world : ndarray, ``(T, 3)``
    rotations_world : ndarray, ``(T, 3, 3)`` proper rotations
    carry_mask : ndarray, ``(T,)`` bool, true from ``lift_start`` to
        ``lift_end`` inclusive for every selected object
    phases : tuple of dicts
        One entry per selected object, in ``object_ids`` order but sorted by
        ``lift_start``: ``object_id``, ``approach_blend``, ``lift_start``,
        ``lift_end``, ``release_blend_end``, ``anchor``.

    Frame order is never permuted and no frame is dropped. An object without
    exactly one sustained lifted group (static, jittery or ambiguous) raises
    instead of receiving a guessed phase window. Objects are blended in the
    caller's order, exactly as the archived control did, so a later anchor
    observes an earlier object's already-blended palm pose.
    """
    _require_profile(profile)
    count = _require_hand(hand)
    if count < profile.baseline_frames:
        raise ValueError(
            f"unsupported hand geometry: {count} frames is shorter than the "
            f"{profile.baseline_frames}-frame pre-lift baseline"
        )
    _world_frame(coordinate_frame, hand)
    ids = _require_object_ids(object_ids)
    poses, _valid = _require_objects(
        object_poses_world, ids, object_timestamps_us, object_valid, count
    )
    if not np.array_equal(np.asarray(object_timestamps_us), hand.timestamps_us):
        raise ValueError(
            "object and hand tracks are on different clocks: object_timestamps_us "
            "must equal hand.timestamps_us exactly"
        )

    target_p = np.array(hand.palm_positions_world, dtype=float, copy=True)
    human_r = np.array(hand.palm_rotations_world, dtype=float, copy=True)
    target_r = human_r.copy()
    carry = np.zeros(count, dtype=bool)
    phases: list[dict] = []
    for column, object_id in enumerate(ids):
        object_pose = poses[:, column]
        z = object_pose[:, 2, 3]
        baseline = float(np.median(z[: profile.baseline_frames]))
        lifted = np.flatnonzero(z > baseline + profile.lift_threshold_m)
        groups = np.split(lifted, np.flatnonzero(np.diff(lifted) > 1) + 1)
        groups = [group for group in groups if len(group) >= profile.min_lift_frames]
        if len(groups) != 1:
            raise ValueError(
                f"ambiguous lift phase for object {object_id!r}: found "
                f"{len(groups)} sustained lifted groups (>= {profile.min_lift_frames} "
                "frames); static or ambiguous motion is rejected rather than guessed"
            )
        start, end = int(groups[0][0]), int(groups[0][-1])
        first = max(0, start - profile.approach_frames)
        last = min(count - 1, end + profile.release_frames)
        anchor = start
        anchor_rotation = object_pose[anchor, :3, :3]
        local_p = anchor_rotation.T @ (target_p[anchor] - object_pose[anchor, :3, 3])
        local_r = anchor_rotation.T @ human_r[anchor]
        relative_p = object_pose[:, :3, 3] + object_pose[:, :3, :3] @ local_p
        relative_r = object_pose[:, :3, :3] @ local_r
        weight = np.zeros(count)
        weight[first : start + 1] = np.linspace(0.0, 1.0, start - first + 1)
        weight[start : end + 1] = 1.0
        weight[end : last + 1] = np.linspace(1.0, 0.0, last - end + 1)
        for i in range(first, last + 1):
            w = weight[i]
            target_p[i] = (1.0 - w) * target_p[i] + w * relative_p[i]
            target_r[i] = (
                Slerp([0.0, 1.0], Rotation.from_matrix([human_r[i], relative_r[i]]))([w])
                .as_matrix()[0]
            )
        carry[start : end + 1] = True
        phases.append(
            {
                "object_id": object_id,
                "approach_blend": first,
                "lift_start": start,
                "lift_end": end,
                "release_blend_end": last,
                "anchor": anchor,
            }
        )
    phases.sort(key=lambda row: row["lift_start"])
    return target_p, target_r, carry, tuple(phases)
