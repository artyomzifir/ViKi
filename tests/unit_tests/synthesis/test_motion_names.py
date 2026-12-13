"""Articulated names and the exact source->action map for ScenePlanMotion."""

import numpy as np
import pytest

from viki.contracts import ScenePlanMotion
from viki.synthesis.motion import _archived_names, _v10_articulated_timeline

ARM = ("shoulder_pan_joint", "shoulder_lift_joint")
HAND = ("rh_FFJ1", "rh_FFJ2", "rh_THJ1")


def _plan(**overrides):
    plan = {
        "joint_names_json": '["shoulder_pan_joint", "shoulder_lift_joint"]',
        "gripper_command_names_json": '["rh_FFJ1", "rh_FFJ2", "rh_THJ1"]',
        "timestamps": np.array([1000, 2000, 4000], dtype=np.int64),
        "source_timestamps_us": np.array([900, 1900, 3900], dtype=np.int64),
        # Deliberately not arange: the archived mapping must be preserved.
        "source_frame_indices": np.array([0, 2, 7], dtype=np.int64),
    }
    plan.update(overrides)
    return plan


def test_v10_names_and_source_map_are_preserved_exactly():
    arm, hand, source, action, frames = _v10_articulated_timeline(_plan(), 3, 2, 3)
    assert arm == ARM and hand == HAND
    assert source.tolist() == [900, 1900, 3900]
    assert action.tolist() == [1000, 2000, 4000]
    assert frames.tolist() == [0, 2, 7]


def test_legacy_dto_defaults_are_explicitly_unavailable():
    motion = ScenePlanMotion(
        "run", "rig", "ur10", "gripper", 30.0, [0], [[0.0]], [[0.0]], [], [],
        "rig", np.eye(4).tolist(),
    )
    assert motion.arm_joint_names == ()
    assert motion.hand_joint_names == ()
    assert motion.source_timestamps_us == ()
    assert motion.source_frame_indices == ()
    assert motion.timeline_provenance == "unknown"


def test_name_width_must_match_command_columns():
    with pytest.raises(ValueError, match="command columns"):
        _v10_articulated_timeline(_plan(), 3, 3, 3)
    with pytest.raises(ValueError, match="command columns"):
        _v10_articulated_timeline(_plan(), 3, 2, 2)


@pytest.mark.parametrize(
    "raw, match",
    [
        ('["a", "a"]', "duplicate"),
        ('["a", " "]', "non-empty"),
        ('["a", 3]', "array of strings"),
        ("[]", "declare channel names"),
        ("not json", "readable JSON"),
    ],
)
def test_names_reject_invalid_declarations(raw, match):
    with pytest.raises(ValueError, match=match):
        _archived_names(raw, "joint_names_json", 2)


def test_arm_and_hand_groups_must_be_disjoint():
    plan = _plan(gripper_command_names_json='["rh_FFJ1", "rh_FFJ2", "shoulder_pan_joint"]')
    with pytest.raises(ValueError, match="overlap"):
        _v10_articulated_timeline(plan, 3, 2, 3)


def test_timeline_arrays_must_align_with_rows():
    with pytest.raises(ValueError, match="align"):
        _v10_articulated_timeline(_plan(), 4, 2, 3)


def test_float_or_dropped_clock_is_rejected():
    with pytest.raises(ValueError, match="integers"):
        _v10_articulated_timeline(_plan(timestamps=[1000.0, 2000.0, 4000.0]), 3, 2, 3)
    with pytest.raises(ValueError, match="aligned"):
        _v10_articulated_timeline(
            _plan(source_frame_indices=np.array([0, 2], dtype=np.int64)), 3, 2, 3
        )


def test_descending_clock_overflow_is_not_reported_as_increasing():
    # int64.max then int64.min: np.diff would overflow and look positive.
    plan = _plan(
        timestamps=np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], dtype=np.int64),
        source_timestamps_us=np.array([1, 2], dtype=np.int64),
        source_frame_indices=np.array([0, 1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="action timestamps must be strictly increasing"):
        _v10_articulated_timeline(plan, 2, 2, 3)


def test_non_increasing_source_frames_are_rejected():
    with pytest.raises(ValueError, match="source frame indices"):
        _v10_articulated_timeline(
            _plan(source_frame_indices=np.array([0, 2, 2], dtype=np.int64)), 3, 2, 3
        )
