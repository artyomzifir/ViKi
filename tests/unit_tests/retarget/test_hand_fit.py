from dataclasses import replace

import numpy as np
import pytest

from viki.contracts import HAND_LM_COUNT, HandGeometryTrack, LM
from viki.retarget import (
    HUMAN_FROM_SHADOW,
    HAND_FIT_PROFILES,
    HandFitProfile,
    SHADOW_SEGMENT_DIRECTIONS_V1,
    fit_hand_geometry,
    get_hand_fit_profile,
)

NAMES = tuple(lm.name for lm in LM)


def _track(**overrides):
    count = 2
    kwargs = dict(
        timestamps_us=np.array([0, 33333], dtype=np.int64),
        joint_names=NAMES,
        joints_palm_m=np.zeros((count, HAND_LM_COUNT, 3)),
        palm_positions_world=np.zeros((count, 3)),
        palm_rotations_world=np.tile(np.eye(3), (count, 1, 1)),
        valid=np.array([True, True]),
        coordinate_frame="world",
        provenance={"model_source": "test"},
    )
    kwargs.update(overrides)
    return HandGeometryTrack(**kwargs)


def test_profile_preserves_original_correspondence_and_constants():
    profile = SHADOW_SEGMENT_DIRECTIONS_V1
    assert profile.name == "shadow-segment-directions-v1"
    np.testing.assert_array_equal(profile.human_from_shadow, HUMAN_FROM_SHADOW)
    np.testing.assert_array_equal(
        HUMAN_FROM_SHADOW, np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    )
    assert profile.palm_frame == "rh_palm"
    assert profile.joint_prefix == "rh_"
    assert profile.finger_codes == ("th", "ff", "mf", "rf", "lf")
    assert profile.segment_names == ("proximal", "middle", "distal", "tip")
    assert profile.human_landmark_indices == tuple(range(1, 21))
    assert profile.robot_frames[:5] == (
        "rh_thproximal", "rh_thmiddle", "rh_thdistal", "rh_thtip", "rh_ffproximal",
    )
    assert profile.position_weight == 100.0
    assert profile.temporal_weight == 0.08
    assert profile.clearance_min_distance_m == 0.018
    assert profile.clearance_penalty_reserve_m == 0.002
    assert profile.clearance_penalty_weight == 2000.0
    assert profile.max_nfev == 40
    assert profile.bound_margin == 1e-7
    assert profile.initial_margin == 1e-6
    assert profile.clearance_samples_per_finger == 7
    assert HAND_FIT_PROFILES[profile.name] is profile
    assert get_hand_fit_profile(profile.name) is profile


def test_profile_is_immutable_and_registry_is_read_only():
    with pytest.raises(ValueError):
        SHADOW_SEGMENT_DIRECTIONS_V1.human_from_shadow[0, 0] = 9.0
    with pytest.raises(TypeError):
        HAND_FIT_PROFILES["other"] = SHADOW_SEGMENT_DIRECTIONS_V1
    with pytest.raises(ValueError, match="unknown hand-fit profile"):
        get_hand_fit_profile("shadow-unregistered")


def test_fit_rejects_unregistered_profile_before_model_work():
    profile = replace(SHADOW_SEGMENT_DIRECTIONS_V1, name="shadow-copied-v1")
    assert isinstance(profile, HandFitProfile)
    with pytest.raises(ValueError, match="unsupported hand-fit profile"):
        fit_hand_geometry(_track(), object(), profile=profile)


def test_fit_rejects_invalid_or_non_track_geometry_without_fabricating():
    with pytest.raises(TypeError, match="HandGeometryTrack"):
        fit_hand_geometry(object(), object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported hand geometry: invalid"):
        fit_hand_geometry(_track(valid=np.array([True, False])), object())


def test_fit_requires_mutable_report_only_after_successful_input_checks():
    with pytest.raises(TypeError, match="HandGeometryTrack"):
        fit_hand_geometry(object(), object(), report={})  # type: ignore[arg-type]
