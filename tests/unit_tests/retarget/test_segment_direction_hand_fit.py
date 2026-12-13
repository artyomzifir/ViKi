import sys
import types
from dataclasses import replace

import numpy as np
import pytest
import scipy.optimize as optimize

import viki.retarget.hand_fit as hf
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


# ── fake Pinocchio model: frame-name semantics and clearance argument ────
#
# These regressions need no real URDF, so they pin the two behaviours the real
# hand model exposed: ``rh_thtip`` names both a joint and a body frame, and a
# missing frame comes back as the ``len(model.frames)`` sentinel, not an error.

_N_JOINTS = len(SHADOW_SEGMENT_DIRECTIONS_V1.finger_codes) * len(
    SHADOW_SEGMENT_DIRECTIONS_V1.segment_names
)


class _FakePinModel:
    def __init__(self, profile, *, missing=(), ambiguous=()):
        self.frames = [profile.palm_frame, *profile.robot_frames]
        self.names = [f"rh_j{i}" for i in range(_N_JOINTS)] + ["other_joint"]
        self.idx_qs = list(range(_N_JOINTS))
        self.nq = _N_JOINTS
        self.lowerPositionLimit = np.full(_N_JOINTS, -np.pi)
        self.upperPositionLimit = np.full(_N_JOINTS, np.pi)
        self.missing = set(missing)
        self.ambiguous = set(ambiguous)

    def getJointId(self, name):
        return self.names.index(name)

    def getFrameId(self, name, frame_type=None):
        if frame_type is None and name in self.ambiguous:
            raise ValueError(f"Frame {name} is ambiguous")  # as Pinocchio does
        if name in self.missing:
            return len(self.frames)  # Pinocchio sentinel, not an exception
        return self.frames.index(name)

    def createData(self):
        return types.SimpleNamespace(oMf=[])

    @staticmethod
    def frame_translation(frame_index, q):
        if frame_index == 0:  # palm: palm-frame origin
            return np.zeros(3)
        joint = frame_index - 1
        return np.array(
            [0.02 + np.sin(q[joint]), 0.03 * np.cos(2 * q[joint]), 0.01 * q[joint] ** 3]
        )


def _install_fake_pin(monkeypatch):
    module = types.ModuleType("pinocchio")

    class FrameType:
        BODY = "BODY"

    module.FrameType = FrameType
    module.neutral = lambda model: np.zeros(model.nq)

    def forwardKinematics(model, data, q):
        data.q = np.asarray(q, dtype=float).copy()

    def updateFramePlacements(model, data):
        data.oMf = [
            types.SimpleNamespace(
                translation=model.frame_translation(i, data.q), rotation=np.eye(3)
            )
            for i in range(len(model.frames))
        ]

    module.forwardKinematics = forwardKinematics
    module.updateFramePlacements = updateFramePlacements
    monkeypatch.setitem(sys.modules, "pinocchio", module)


def _install_passthrough_least_squares(monkeypatch):
    def least_squares(fun, x0, **kwargs):
        fun(np.asarray(x0, dtype=float))  # exercise the residual once
        return types.SimpleNamespace(x=np.asarray(x0, dtype=float).copy())

    monkeypatch.setattr(optimize, "least_squares", least_squares)


def test_require_model_is_not_confused_by_joint_body_name_clash(monkeypatch):
    _install_fake_pin(monkeypatch)
    model = _FakePinModel(SHADOW_SEGMENT_DIRECTIONS_V1, ambiguous={"rh_thtip"})
    hf._require_model(model, SHADOW_SEGMENT_DIRECTIONS_V1)  # must not raise


def test_require_model_rejects_sentinel_missing_frame_ids(monkeypatch):
    _install_fake_pin(monkeypatch)
    model = _FakePinModel(SHADOW_SEGMENT_DIRECTIONS_V1, missing={"rh_lftip"})
    with pytest.raises(ValueError, match="missing required body frame"):
        hf._require_model(model, SHADOW_SEGMENT_DIRECTIONS_V1)


def test_clearances_receive_fk_positions_not_joint_vectors(monkeypatch):
    _install_fake_pin(monkeypatch)
    _install_passthrough_least_squares(monkeypatch)
    profile = SHADOW_SEGMENT_DIRECTIONS_V1
    model = _FakePinModel(profile)

    seen = []
    real_clearances = hf._clearances

    def spy(positions, profile):
        values = np.asarray(positions, dtype=float)
        seen.append(np.array(values, copy=True))
        return real_clearances(values, profile)

    monkeypatch.setattr(hf, "_clearances", spy)

    joints = np.random.default_rng(7).normal(scale=0.02, size=(2, HAND_LM_COUNT, 3))
    hf.fit_hand_geometry(_track(joints_palm_m=joints), model, profile=profile)

    assert seen, "the clearance term was never evaluated"
    assert all(values.shape == (_N_JOINTS, 3) for values in seen)
    # The evaluated argument is the palm-frame FK output, not the 20-value joint
    # vector (which cannot be read as 20 3-vectors at all).
    start = np.clip(np.zeros(_N_JOINTS), model.lowerPositionLimit + 1e-6,
                    model.upperPositionLimit - 1e-6)
    expected = np.stack(
        [model.frame_translation(i, start) for i in range(1, _N_JOINTS + 1)]
    )
    np.testing.assert_allclose(seen[-1], expected)
    with pytest.raises(ValueError):
        real_clearances(start, profile)
