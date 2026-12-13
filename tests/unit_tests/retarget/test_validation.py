"""Focused cases for the saved articulated-command validator.

These cases were written with the M3e extraction and are **not run** by Goose;
root executes them.  A fake kinematics object supplies per-frame state and
exact margins without Pinocchio.  No test solves, retimes or writes a file.
"""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from viki.retarget import (
    KINEMATIC_VALIDATION_PROFILES,
    SHADOW_KINEMATIC_VALIDATION_V1,
    KinematicValidationProfile,
    control_fingerprint,
    get_kinematic_validation_profile,
    validate_articulated_commands,
)


class _Kinematics:
    nq = 2

    def __init__(self, *, floor=0.01, collision=0.002):
        self.floor = floor
        self.collision = collision
        self.frames = []
        self.queries = []

    def set_frame(self, frame):
        self.frames.append(int(frame))

    def pose(self, q):
        self.queries.append(np.asarray(q, dtype=float).copy())
        return np.zeros(3), np.eye(3)

    def floor_margins(self, q):
        if self.floor is None:
            return np.empty(0)
        return np.array([self.floor], dtype=float)

    def collision_margins(self, q):
        if self.collision is None:
            return np.empty(0)
        return np.array([self.collision], dtype=float)


def _inputs(frames=3, columns=4):
    return {
        "commands": np.zeros((frames, columns), dtype=np.float32),
        "active_indices": [3, 1],
        "timestamps": np.arange(frames, dtype=np.int64) * 100_000,
        "speed_limits": np.full(columns, 10.0),
        "position_limits": np.tile([-np.pi, np.pi], (columns, 1)),
        "target_positions": np.zeros((frames, 3)),
        "target_rotations": np.tile(np.eye(3), (frames, 1, 1)),
        "carry_mask": np.zeros(frames, dtype=bool),
    }


def _validate(kinematics=None, **overrides):
    values = _inputs()
    values.update(overrides)
    return validate_articulated_commands(kinematics or _Kinematics(), **values)


def test_profile_is_immutable_and_registered():
    profile = SHADOW_KINEMATIC_VALIDATION_V1
    assert profile is get_kinematic_validation_profile(profile.name)
    assert KINEMATIC_VALIDATION_PROFILES[profile.name] is profile
    assert profile.constraint_tolerance == pytest.approx(1e-7)
    assert profile.all_position_max_m == pytest.approx(0.02)
    assert profile.carry_position_max_m == pytest.approx(0.0015)
    assert profile.carry_orientation_max_rad == pytest.approx(np.deg2rad(1.0))
    assert profile.self_collision_clearance_m == pytest.approx(0.001)
    with pytest.raises(Exception):
        profile.constraint_tolerance = 1.0


def test_valid_path_derives_active_q_and_does_not_mutate_commands():
    kin = _Kinematics()
    values = _inputs()
    values["commands"][:, 3] = [0.1, 0.2, 0.3]
    values["commands"][:, 1] = [-0.1, -0.2, -0.3]
    original = values["commands"].copy()

    report, traces = _validate(kin, **values)

    assert report["accepted_kinematic_control"] is True
    assert report["active_indices"] == [3, 1]
    assert report["checks"]["pose"]["carry"]["applicable"] is False
    assert kin.frames == [0, 1, 2]
    assert np.array_equal(np.asarray(kin.queries), values["commands"][:, [3, 1]])
    assert np.array_equal(values["commands"], original)
    assert traces["position_error_m"].shape == (3,)
    assert traces["floor_margin_m"].shape == (3,)
    assert traces["collision_margin_m"].shape == (3,)
    json.dumps(report, allow_nan=False)


def test_speed_uses_every_channel_and_actual_segment():
    values = _inputs()
    values["commands"][1, 2] = 5.0  # inactive column, first segment
    # Non-uniform clock: the same 5 rad step is 50 rad/s over the first 0.1 s
    # segment but only 8.33 rad/s over the second 0.6 s segment, so the
    # validator must use each segment's own dt, not one assumed interval.
    values["timestamps"] = np.array([0, 100_000, 700_000], dtype=np.int64)
    report, traces = _validate(**values)
    assert report["accepted_kinematic_control"] is False
    assert report["checks"]["velocity"]["offending_segment_indices"] == [0]
    assert traces["velocity_margin_rad_s"][0] == pytest.approx(10.0 - 5.0 / 0.1)
    assert traces["velocity_margin_rad_s"][1] == pytest.approx(10.0 - 5.0 / 0.6)
    assert traces["velocity_margin_rad_s"][0] < 0 < traces["velocity_margin_rad_s"][1]


def test_position_limits_cover_every_joint_not_only_active():
    values = _inputs()
    values["commands"][2, 0] = 4.0  # inactive column outside its limit
    report, _ = _validate(**values)
    assert report["accepted_kinematic_control"] is False
    assert report["checks"]["position_limits"]["offending_frame_indices"] == [2]


def test_negative_constraint_returns_failed_report_not_raise():
    report, traces = _validate(_Kinematics(floor=-0.001), **{})
    assert report["accepted_kinematic_control"] is False
    assert report["checks"]["floor"]["offending_frame_indices"] == [0, 1, 2]
    assert traces["floor_margin_m"].tolist() == [-0.001] * 3
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field", ["floor", "collision"])
def test_unavailable_geometry_never_passes(field):
    kin = _Kinematics(**{field: None})
    report, traces = _validate(kin, **{})
    assert report["accepted_kinematic_control"] is False
    assert report["checks"][field]["available"] is False
    assert report["checks"][field]["minimum_margin_m"] is None
    assert traces[f"{field}_margin_m"].size == 0


def test_carry_gates_are_stricter_than_the_all_state_position_limit():
    values = _inputs()
    values["target_positions"][1] = [0.01, 0.0, 0.0]
    values["carry_mask"][1] = True
    report, _ = _validate(**values)
    assert report["checks"]["pose"]["all"]["passed"] is True
    assert report["checks"]["pose"]["carry"]["position_offending_frame_indices"] == [1]
    assert report["accepted_kinematic_control"] is False


def test_carry_orientation_is_limited_to_one_degree():
    values = _inputs()
    values["target_rotations"][1] = Rotation.from_euler("z", 2.0, degrees=True).as_matrix()
    values["carry_mask"][1] = True
    report, _ = _validate(**values)
    assert report["checks"]["pose"]["carry"]["orientation_offending_frame_indices"] == [1]
    assert report["accepted_kinematic_control"] is False


def test_all_state_position_max_is_twenty_millimetres():
    values = _inputs()
    values["target_positions"][2] = [0.021, 0.0, 0.0]
    report, _ = _validate(**values)
    assert report["checks"]["pose"]["all"]["position_offending_frame_indices"] == [2]
    assert report["accepted_kinematic_control"] is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"commands": np.zeros((3, 4), dtype=np.float32)[:1]},
        {"commands": np.full((3, 4), np.nan, dtype=np.float32)},
        {"timestamps": np.array([0, 100.0, 200.0])},
        {"timestamps": np.array([0, 100, 100], dtype=np.int64)},
        {"timestamps": np.array([True, False, True])},
        {"timestamps": np.arange(2, dtype=np.int64)},
        {"active_indices": [3, 3]},
        {"active_indices": [0, 4]},
        {"active_indices": [0]},
        {"speed_limits": np.ones(3)},
        {"speed_limits": np.zeros(4)},
        {"position_limits": np.zeros((4, 2))},
        {"position_limits": np.zeros((3, 2))},
        {"target_positions": np.zeros((2, 3))},
        {"target_rotations": np.tile(2 * np.eye(3), (3, 1, 1))},
        {"carry_mask": np.zeros(2, dtype=bool)},
        {"carry_mask": np.zeros(3, dtype=int)},
    ],
)
def test_malformed_inputs_raise(overrides):
    with pytest.raises((ValueError, TypeError)):
        _validate(**overrides)


def test_unregistered_profile_copy_is_refused():
    copied = replace(SHADOW_KINEMATIC_VALIDATION_V1, name="shadow-kinematic-validation-v1")
    with pytest.raises(ValueError, match="unsupported kinematic-validation profile"):
        _validate(profile=copied)


def test_non_kinematic_arguments_raise():
    with pytest.raises(TypeError):
        _validate(KinematicValidationProfile)  # no set_frame/pose


def test_report_fingerprint_identifies_exactly_the_checked_arrays():
    values = _inputs()
    report, _ = _validate(**values)
    expected = control_fingerprint(
        values["commands"],
        values["timestamps"],
        values["target_positions"],
        values["target_rotations"],
    )
    assert report["control_fingerprint"] == expected
    assert len(expected) == 64 and int(expected, 16) >= 0


def test_fingerprint_is_stable_across_equal_dtypes_and_moves_with_values():
    values = _inputs()
    fp32 = control_fingerprint(
        values["commands"],
        values["timestamps"],
        values["target_positions"],
        values["target_rotations"],
    )
    # The saved float32 control and its float64 upcast are the same values.
    fp64 = control_fingerprint(
        values["commands"].astype(np.float64),
        values["timestamps"].astype(np.int64),
        values["target_positions"].astype(np.float64),
        values["target_rotations"].astype(np.float64),
    )
    assert fp32 == fp64
    mutated = values["commands"].copy()
    mutated[1, 0] = np.float32(1e-6)
    assert control_fingerprint(
        mutated,
        values["timestamps"],
        values["target_positions"],
        values["target_rotations"],
    ) != fp32
    moved_targets = values["target_positions"].copy()
    moved_targets[2, 2] = 1e-9
    assert control_fingerprint(
        values["commands"],
        values["timestamps"],
        moved_targets,
        values["target_rotations"],
    ) != fp32


@pytest.mark.parametrize(
    "overrides",
    [
        {"commands": np.zeros((3, 4), dtype=bool)},
        {"commands": np.zeros((3, 4), dtype=int)},
        {"timestamps": np.arange(3, dtype=float)},
        {"target_positions": np.zeros((2, 3))},
        {"target_rotations": np.zeros((3, 3))},
    ],
)
def test_fingerprint_rejects_non_canonical_inputs(overrides):
    values = {
        "commands": np.zeros((3, 4), dtype=np.float32),
        "timestamps": np.arange(3, dtype=np.int64),
        "target_positions": np.zeros((3, 3)),
        "target_rotations": np.tile(np.eye(3), (3, 1, 1)),
    }
    values.update(overrides)
    with pytest.raises(ValueError):
        control_fingerprint(
            values["commands"],
            values["timestamps"],
            values["target_positions"],
            values["target_rotations"],
        )
