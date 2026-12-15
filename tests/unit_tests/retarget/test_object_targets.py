"""Object-relative palm-target construction: constants, math and rejection.

These cases were authored with the M3b extraction but **not executed** by Goose;
root runs them. They pin the archived arithmetic (threshold, group, blend
window, frame-space constants, Slerp) and the explicit failure paths, and they
assert that no axis matrix or robot base is applied here.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from viki.contracts import HAND_LM_COUNT, HandGeometryTrack, LM
from viki.retarget import (
    OBJECT_LIFT_RELATIVE_V1,
    OBJECT_TARGET_PROFILES,
    ObjectTargetProfile,
    get_object_target_profile,
    object_relative_palm_targets,
)

NAMES = tuple(lm.name for lm in LM)
FRAMES = 80
STEP_US = 33_333
LIFT = slice(20, 46)


def _axis_rotation(axis, angle):
    return Rotation.from_rotvec(np.asarray(axis, float) * angle).as_matrix()


def _hand(count=FRAMES, frame="rig", valid=None, positions=None, rotations=None):
    times = np.arange(count, dtype=np.int64) * STEP_US
    if positions is None:
        positions = np.column_stack(
            (
                np.linspace(0.0, 0.2, count),
                np.zeros(count),
                np.full(count, 0.9),
            )
        )
    if rotations is None:
        rotations = np.tile(_axis_rotation([0.0, 0.0, 1.0], 0.3), (count, 1, 1))
    if valid is None:
        valid = np.ones(count, dtype=bool)
    return HandGeometryTrack(
        timestamps_us=times,
        joint_names=NAMES,
        joints_palm_m=np.zeros((count, HAND_LM_COUNT, 3)),
        palm_positions_world=positions,
        palm_rotations_world=rotations,
        valid=valid,
        coordinate_frame=frame,
        provenance={"source": "test"},
    )


def _object_track(count=FRAMES, *, height=0.05, lift_height=0.02, tilt=0.4,
                  offset=(0.1, 0.0, 0.0)):
    """One rigid object lifted over exactly ``LIFT`` (20..45) and rotated as it rises.

    The ramp starts above the 0.01 m threshold at ``LIFT.start`` and ends at
    ``height`` on ``LIFT.stop - 1``; frame 0..19 (baseline) and ``LIFT.stop``
    are below the threshold, so the detected sustained group is exactly
    ``LIFT``.
    """
    poses = np.zeros((count, 1, 4, 4))
    poses[:, 0] = np.eye(4)
    poses[:, 0, :3, 3] = offset
    poses[:, 0, :3, :3] = _axis_rotation([1.0, 0.0, 0.0], tilt)
    for i in range(LIFT.start, min(LIFT.stop, count)):
        u = (i - LIFT.start) / (LIFT.stop - LIFT.start - 1)
        poses[i, 0, 2, 3] = lift_height + (height - lift_height) * u
        poses[i, 0, :3, :3] = _axis_rotation([1.0, 0.0, 0.0], tilt + 0.2 * u)
        poses[i, 0, 0, 3] += 0.03 * u
    return poses


def _call(hand, poses, ids=("mug",), times=None, valid=None, frame="rig", profile=None):
    kwargs = dict(
        object_poses_world=poses,
        object_ids=ids,
        object_timestamps_us=hand.timestamps_us if times is None else times,
        object_valid=np.ones(poses.shape[:2], bool) if valid is None else valid,
        coordinate_frame=frame,
    )
    if profile is not None:
        kwargs["profile"] = profile
    return object_relative_palm_targets(hand, **kwargs)


def test_profile_is_registered_immutable_and_uses_frame_counts():
    profile = OBJECT_LIFT_RELATIVE_V1
    assert get_object_target_profile("object-lift-relative-v1") is profile
    assert OBJECT_TARGET_PROFILES == {"object-lift-relative-v1": profile}
    assert profile.baseline_frames == 15
    assert profile.lift_threshold_m == 0.01
    assert profile.min_lift_frames == 20
    assert profile.approach_frames == 19
    assert profile.release_frames == 25
    with pytest.raises(Exception):
        profile.lift_threshold_m = 0.02
    with pytest.raises(ValueError):
        replace(profile, approach_frames=0)
    with pytest.raises(ValueError):
        replace(profile, min_lift_frames=True)
    with pytest.raises(KeyError):
        get_object_target_profile("object-lift-relative-v2")


def test_phase_indices_weight_and_carry_mask_follow_the_archived_window():
    hand = _hand()
    poses = _object_track()
    positions, rotations, carry, phases = _call(hand, poses)
    assert positions.shape == (FRAMES, 3)
    assert rotations.shape == (FRAMES, 3, 3)
    assert len(phases) == 1
    phase = phases[0]
    assert phase["object_id"] == "mug"
    assert phase["lift_start"] == LIFT.start
    assert phase["lift_end"] == LIFT.stop - 1
    assert phase["anchor"] == LIFT.start
    assert phase["approach_blend"] == max(0, LIFT.start - 19)
    assert phase["release_blend_end"] == min(FRAMES - 1, LIFT.stop - 1 + 25)
    assert carry[LIFT.start : LIFT.stop].all()
    assert not carry[: LIFT.start].any()


def test_carry_rows_equal_the_object_relative_rigid_construction():
    hand = _hand()
    poses = _object_track()
    positions, rotations, carry, phases = _call(hand, poses)
    anchor = phases[0]["anchor"]
    object_pose = poses[anchor, 0]
    local_p = object_pose[:3, :3].T @ (hand.palm_positions_world[anchor] - object_pose[:3, 3])
    local_r = object_pose[:3, :3].T @ hand.palm_rotations_world[anchor]
    expected_p = poses[:, 0, :3, 3] + poses[:, 0, :3, :3] @ local_p
    expected_r = poses[:, 0, :3, :3] @ local_r
    span = slice(LIFT.start, LIFT.stop)
    assert np.allclose(positions[span], expected_p[span], atol=1e-12)
    assert np.allclose(rotations[span], expected_r[span], atol=1e-12)
    # Release complement blends back to the human pose, and the end frame is exact.
    last = phases[0]["release_blend_end"]
    assert np.allclose(positions[last], hand.palm_positions_world[last], atol=1e-12)
    assert np.allclose(rotations[last], hand.palm_rotations_world[last], atol=1e-12)
    # Untouched frames keep the input palm pose bitwise.
    assert np.array_equal(positions[: phases[0]["approach_blend"]],
                          hand.palm_positions_world[: phases[0]["approach_blend"]])
    assert np.array_equal(rotations[last + 1 :], hand.palm_rotations_world[last + 1 :])


def test_blend_weights_are_linear_slerp_and_match_the_source_formula():
    hand = _hand()
    poses = _object_track()
    positions, rotations, _, phases = _call(hand, poses)
    phase = phases[0]
    first, start = phase["approach_blend"], phase["lift_start"]
    anchor = phase["anchor"]
    object_pose = poses[anchor, 0]
    local_p = object_pose[:3, :3].T @ (hand.palm_positions_world[anchor] - object_pose[:3, 3])
    local_r = object_pose[:3, :3].T @ hand.palm_rotations_world[anchor]
    relative_p = poses[:, 0, :3, 3] + poses[:, 0, :3, :3] @ local_p
    relative_r = poses[:, 0, :3, :3] @ local_r
    weight = np.linspace(0.0, 1.0, start - first + 1)
    for i, w in enumerate(weight):
        frame = first + i
        assert np.allclose(
            positions[frame], (1 - w) * hand.palm_positions_world[frame] + w * relative_p[frame]
        )
        slerp = Slerp([0, 1], Rotation.from_matrix(
            [hand.palm_rotations_world[frame], relative_r[frame]]))([w]).as_matrix()[0]
        assert np.allclose(rotations[frame], slerp, atol=1e-12)
    assert np.allclose(rotations[start], relative_r[start], atol=1e-12)


def test_rotations_stay_proper_and_no_axis_matrix_or_base_is_applied():
    hand = _hand()
    poses = _object_track()
    positions, rotations, _, _ = _call(hand, poses)
    gram = rotations @ np.transpose(rotations, (0, 2, 1))
    assert np.allclose(gram, np.eye(3), atol=1e-10)
    assert np.allclose(np.linalg.det(rotations), 1.0, atol=1e-10)
    # Identity object motion through the carry stays the human rotation itself:
    # a Shadow axis matrix or robot base would move it.
    static_offsets = np.zeros((FRAMES, 1, 4, 4))
    static_offsets[:, 0] = np.eye(4)
    static_offsets[LIFT.start : LIFT.stop, 0, 2, 3] = 0.05
    _, rel_rotations, _, _ = _call(hand, static_offsets)
    span = slice(LIFT.start, LIFT.stop)
    assert np.allclose(rel_rotations[span], hand.palm_rotations_world[span], atol=1e-12)


def test_world_frame_rotation_moves_targets_rigidly():
    """A pure world-frame change conjugates the result; nothing embodiment-specific."""
    hand = _hand()
    poses = _object_track()
    positions, rotations, carry, old_phases = _call(hand, poses)
    world = _axis_rotation([0.0, 0.0, 1.0], 0.7)
    rotated_hand = _hand(
        positions=hand.palm_positions_world @ world.T,
        rotations=world @ hand.palm_rotations_world,
    )
    rotated_poses = poses.copy()
    rotated_poses[:, :, :3, :3] = world @ poses[:, :, :3, :3]
    rotated_poses[:, :, :3, 3] = poses[:, :, :3, 3] @ world.T
    new_p, new_r, new_carry, new_phases = _call(rotated_hand, rotated_poses)
    assert np.allclose(new_p, positions @ world.T, atol=1e-10)
    assert np.allclose(new_r, world @ rotations, atol=1e-10)
    assert np.array_equal(new_carry, carry)
    assert new_phases[0]["approach_blend"] == old_phases[0]["approach_blend"]
    assert new_phases[0]["release_blend_end"] == old_phases[0]["release_blend_end"]


def test_two_objects_are_blended_in_caller_order_and_phases_sorted():
    hand = _hand()
    first = _object_track()
    second = _object_track()
    # Second object lifts later, so its order-independent phase sort puts it last.
    second[:, 0] = np.eye(4)
    second[:, 0, :3, 3] = (0.3, 0.1, 0.0)
    second[30:56, 0, 2, 3] = np.linspace(0, 0.06, 26)
    poses = np.concatenate([second, first], axis=1)
    _, _, carry, phases = _call(hand, poses, ids=("late", "early"))
    assert [p["object_id"] for p in phases] == ["early", "late"]
    assert phases[0]["lift_start"] == 20 and phases[1]["lift_start"] == 35
    assert carry[20:56].all()


def test_named_frame_must_match_hand_track():
    hand = _hand()
    with pytest.raises(ValueError, match="world frame"):
        _call(hand, _object_track(), frame="hocap_tag_1")


def test_object_clock_must_equal_the_hand_clock_exactly():
    hand = _hand()
    poses = _object_track()
    wrong = hand.timestamps_us.copy()
    wrong[-1] += 1
    with pytest.raises(ValueError, match="clock"):
        _call(hand, poses, times=wrong)
    with pytest.raises(ValueError, match="clock"):
        _call(hand, poses, times=hand.timestamps_us.astype(np.float64))


def test_object_ids_must_be_unique_non_empty_and_explicit():
    hand = _hand()
    poses = np.concatenate([_object_track(), _object_track()], axis=1)
    with pytest.raises(ValueError, match="unique"):
        _call(hand, poses, ids=("mug", "mug"))
    with pytest.raises(ValueError, match="empty"):
        _call(hand, poses, ids=("", "cup"))
    with pytest.raises(ValueError, match="at least one"):
        _call(hand, poses, ids=())
    with pytest.raises(ValueError, match="single string"):
        _call(hand, poses, ids="mug")


def test_object_shapes_validity_and_rigidity_are_enforced():
    hand = _hand()
    poses = _object_track()
    with pytest.raises(ValueError, match="shape"):
        _call(hand, poses[:, :, :3, :])
    valid = np.ones(poses.shape[:2], bool)
    valid[5, 0] = False
    with pytest.raises(ValueError, match="invalid pose at frame 5"):
        _call(hand, poses, valid=valid)
    skew = poses.copy()
    skew[0, 0, :3, :3] = np.eye(3) * 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        _call(hand, skew)
    sheared = poses.copy()
    sheared[0, 0, :3, 2] = 0.0
    with pytest.raises(ValueError, match="orthonormal"):
        _call(hand, sheared)
    singular = poses.copy()
    singular[0, 0, :3, :3] = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="proper"):
        _call(hand, singular)
    dropped = poses.copy()
    dropped[0, 0, 3] = (0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="rigid"):
        _call(hand, dropped)


def test_hand_must_be_fully_valid_and_long_enough():
    with pytest.raises(ValueError, match="invalid fitted rows"):
        _call(_hand(valid=np.r_[np.zeros(1, bool), np.ones(FRAMES - 1, bool)]), _object_track())
    with pytest.raises(ValueError, match="shorter than"):
        count = OBJECT_LIFT_RELATIVE_V1.baseline_frames - 1
        _call(_hand(count=count), _object_track(count=count)[:count])


def test_static_or_ambiguous_objects_fail_instead_of_guessing():
    hand = _hand()
    static = np.zeros((FRAMES, 1, 4, 4))
    static[:, 0] = np.eye(4)
    with pytest.raises(ValueError, match="ambiguous lift phase"):
        _call(hand, static)
    short = _object_track()
    short[:, 0, 2, 3] = 0.0
    short[10:25, 0, 2, 3] = 0.05  # 15 frames < 20
    with pytest.raises(ValueError, match="ambiguous lift phase"):
        _call(hand, short)
    two_groups = _object_track()
    two_groups[LIFT.start : LIFT.stop, 0, 2, 3] = 0.05
    two_groups[LIFT.stop, 0, 2, 3] = 0.0
    two_groups[LIFT.stop + 1 :, 0, 2, 3] = 0.05
    with pytest.raises(ValueError, match="ambiguous lift phase"):
        _call(hand, two_groups)


def test_arbitrary_frame_count_and_offsets_are_not_hard_coded():
    count = 37
    hand = _hand(count=count)
    poses = np.zeros((count, 1, 4, 4))
    poses[:, 0] = np.eye(4)
    poses[12:33, 0, 2, 3] = 0.04
    positions, _, carry, phases = _call(hand, poses)
    assert positions.shape == (count, 3)
    assert phases[0]["lift_start"] == 12 and phases[0]["lift_end"] == 32
    assert carry[12:33].all()


def test_inputs_are_not_mutated():
    hand = _hand()
    poses = _object_track()
    hand_p = hand.palm_positions_world.copy()
    hand_r = hand.palm_rotations_world.copy()
    poses_copy = poses.copy()
    _call(hand, poses)
    assert np.array_equal(hand.palm_positions_world, hand_p)
    assert np.array_equal(hand.palm_rotations_world, hand_r)
    assert np.array_equal(poses, poses_copy)


def test_unregistered_profile_copy_is_rejected():
    copy = ObjectTargetProfile(
        name="object-lift-relative-v1",
        baseline_frames=15,
        lift_threshold_m=0.01,
        min_lift_frames=20,
        approach_frames=19,
        release_frames=25,
    )
    with pytest.raises(ValueError, match="registered immutable profile"):
        _call(_hand(), _object_track(), profile=copy)
