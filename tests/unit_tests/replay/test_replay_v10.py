"""Schema-2 replay archive for articulated (schema-10) plans."""

import json

import numpy as np
import pytest

from viki.contracts import Episode, REPLAY_KEYS, REPLAY_V10_KEYS
from viki.replay.driver import DryRunDriver, load_driver
from viki.replay.run import replay_episode
from viki.replay.screen import archived_urdf_limits, screen_articulated
from viki.retarget.archive import load_archive, write_hdf5_archive

ARM = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
HAND = tuple(f"rh_{name}" for name in (
    "WRJ2", "WRJ1", "FFJ4", "FFJ3", "FFJ2", "FFJ1", "MFJ4", "MFJ3", "MFJ2",
    "MFJ1", "RFJ4", "RFJ3", "RFJ2", "RFJ1", "LFJ5", "LFJ4", "LFJ3", "LFJ2",
    "LFJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
))


# ────────────────────────────── driver ───────────────────────────────────


def test_driver_echoes_articulated_matrix_without_opening_gate():
    q = np.zeros((5, 6), dtype=np.float32)
    hand = np.full((5, 24), -1.25, dtype=np.float32)  # radians, negative allowed
    log = DryRunDriver().execute(q, hand, dt=1 / 30)
    np.testing.assert_array_equal(log.gripper_attained, hand)
    assert log.gripper_attained.dtype == np.float32
    assert log.q_attained.dtype == np.float32
    assert np.isnan(log.controller_residual).all()


@pytest.mark.parametrize(
    "bad",
    [
        np.full((4, 24), np.nan),  # non-finite articulated command
        np.zeros((4, 3)),  # row count disagrees with q
        np.zeros(4),  # a scalar opening is the legacy form, not an (T, D)
    ],
)
def test_driver_rejects_bad_articulated_commands(bad):
    q = np.zeros((5, 6), dtype=np.float32)
    with pytest.raises(ValueError):
        DryRunDriver().execute(q, bad, dt=1 / 30)


def test_driver_scalar_opening_keeps_legacy_gate():
    q = np.zeros((3, 6))
    with pytest.raises(ValueError, match=r"stay in \[0, 1\]"):
        DryRunDriver().execute(q, np.array([0.0, 0.5, 1.2]), dt=0.1)


# ────────────────────────────── helpers ──────────────────────────────────


def _urdf(path, *, limits=(-3.0, 3.0), velocity=3.0, skip=()):
    joints = []
    for name in ARM + HAND:
        if name in skip:
            joints.append(f'<joint name="{name}" type="revolute"/>')
            continue
        joints.append(
            f'<joint name="{name}" type="revolute"><limit lower="{limits[0]}" '
            f'upper="{limits[1]}" velocity="{velocity}"/></joint>'
        )
    path.write_text('<robot name="assembly">' + "".join(joints) + "</robot>")
    return path


def _plan(tmp_path, *, frames=4, times=None, hand=None, approach=0, urdf=None,
          intervals=None):
    if times is None:
        times = np.array([0, 33333, 66666, 100000][:frames], dtype=np.int64)
    default_hand = (np.arange(frames * 24, dtype=np.float32).reshape(frames, 24) / 100.0) - 0.5
    plan = {
        "schema_version": 10,
        "timestamps": times,
        "source_timestamps_us": np.arange(frames, dtype=np.int64) * 33333 + 1000,
        "source_frame_indices": np.arange(frames, dtype=np.int64) + 7,
        "dt": 1 / 30.0,
        "robot": "ur10_official_description",
        "robot_key": "ur10",
        "gripper_model": "shadow_hand_right",
        "gripper_description": str(urdf or tmp_path / "missing.urdf"),
        "joint_names_json": json.dumps(list(ARM)),
        "gripper_command_names_json": json.dumps(list(HAND)),
        "q": np.linspace(-0.2, 0.2, frames * 6, dtype=np.float32).reshape(frames, 6),
        "q_approach": np.zeros((approach, 6), dtype=np.float32),
        "gripper_command": default_hand if hand is None else hand,
        "metrics_json": json.dumps({"computed_control": {"validation_report": {
            "accepted_kinematic_control": True, "schema": "x", "profile": "p"}}}),
    }
    if intervals is not None:
        plan["timestamps"] = np.cumsum(np.array([0] + list(intervals), dtype=np.int64))
        plan["source_timestamps_us"] = plan["timestamps"] + 1000
        plan["source_frame_indices"] = np.arange(len(plan["timestamps"]), dtype=np.int64)
    return plan


def _replay(tmp_path, monkeypatch, plan, captured=None):
    ep = Episode(root=tmp_path / "ep0")
    ep.raw_dir.mkdir(parents=True, exist_ok=True)
    write_hdf5_archive(ep.plan_h5, plan)
    if captured is not None:
        driver = DryRunDriver()
        original = driver.execute

        def record(q, gripper, dt):
            captured["q"] = np.asarray(q).copy()
            captured["gripper"] = np.asarray(gripper).copy()
            return original(q, gripper, dt)

        driver.execute = record
        monkeypatch.setattr("viki.replay.run.load_driver", lambda _name: driver)
    replay_episode(ep, driver="dryrun")
    return ep


# ─────────────────────────── schema-2 archive ─────────────────────────────


def test_v10_archive_preserves_full_matrix_dtype_order_and_clock(tmp_path):
    urdf = _urdf(tmp_path / "assembly.urdf")
    plan = _plan(tmp_path, urdf=urdf)
    ep = _replay(tmp_path, pytest.MonkeyPatch(), plan)
    with load_archive(ep.replay_h5) as arc:
        assert set(arc.files) == set(REPLAY_V10_KEYS)
        assert set(arc.files) != set(REPLAY_KEYS)
        assert int(arc["archive_schema_version"]) == 2
        matrix = np.asarray(arc["command_matrix"])
        assert matrix.dtype == np.float32 and matrix.shape == (4, 30)
        np.testing.assert_array_equal(matrix[:, :6], plan["q"])
        np.testing.assert_array_equal(matrix[:, 6:], plan["gripper_command"])
        np.testing.assert_array_equal(np.asarray(arc["arm_command"]), plan["q"])
        np.testing.assert_array_equal(np.asarray(arc["hand_command"]), plan["gripper_command"])
        assert str(arc["command_dtype"]) == "float32"
        assert json.loads(str(arc["command_names_json"])) == list(ARM + HAND)
        assert json.loads(str(arc["joint_names_json"])) == list(ARM)
        assert json.loads(str(arc["hand_command_names_json"])) == list(HAND)
        np.testing.assert_array_equal(arc["timestamps"], plan["timestamps"])
        np.testing.assert_array_equal(
            arc["source_timestamps_us"], plan["source_timestamps_us"])
        np.testing.assert_array_equal(arc["source_frame_indices"], plan["source_frame_indices"])
        assert np.isnan(np.asarray(arc["controller_residual"])).all()
        assert int(arc["resolve_attempts"]) == 0
        assert bool(arc["copies_of_plan"]) and bool(arc["physical_unverified"])
        assert str(arc["dt_semantics"]).startswith("advisory")
        assert str(arc["kinematic_report_source"]).endswith("computed_control.validation_report")
        report = json.loads(str(arc["kinematic_report_json"]))
        assert report["status"] == "accepted_carried"
        assert report["report"]["accepted_kinematic_control"] is True
        assert str(arc["joint_limit_check"]) == "checked"
        assert str(arc["speed_limit_check"]) == "checked"


def test_v10_negative_angles_and_variable_clock_are_accepted(tmp_path):
    urdf = _urdf(tmp_path / "assembly.urdf", limits=(-2.0, 2.0))
    hand = np.full((4, 24), -1.5, dtype=np.float32)
    plan = _plan(tmp_path, urdf=urdf, hand=hand, intervals=[33333, 50000, 12345])
    # The default q ramp moves ~104 mrad in 12 ms (>3 rad/s); hold the arm
    # still so this case isolates the accepted negative hand angles and the
    # variable clock from the dedicated speed-rejection cases below.
    plan["q"] = np.zeros_like(plan["q"])
    ep = _replay(tmp_path, pytest.MonkeyPatch(), plan)
    with load_archive(ep.replay_h5) as arc:
        assert str(arc["verdict"]) == "dry-run"
        np.testing.assert_array_equal(np.asarray(arc["command_matrix"])[:, 6:], hand)
        intervals = np.diff(np.asarray(arc["timestamps"]))
        assert list(intervals) == [33333, 50000, 12345]
        assert float(arc["dt"]) == pytest.approx(1 / 30.0)  # advisory, not the clock


def test_v10_nan_hand_command_is_rejected(tmp_path):
    hand = np.zeros((4, 24), dtype=np.float32)
    hand[2, 5] = np.nan
    plan = _plan(tmp_path, hand=hand)
    with pytest.raises(ValueError, match="finite"):
        _replay(tmp_path, pytest.MonkeyPatch(), plan)


def test_v10_joint_limit_violation_rejects(tmp_path):
    urdf = _urdf(tmp_path / "assembly.urdf", limits=(-1.0, 1.0), velocity=100.0)
    hand = np.zeros((4, 24), dtype=np.float32)
    hand[2, 3] = 1.5
    plan = _plan(tmp_path, urdf=urdf, hand=hand)
    ep = _replay(tmp_path, pytest.MonkeyPatch(), plan)
    with load_archive(ep.replay_h5) as arc:
        assert str(arc["verdict"]) == "reject"
        assert str(arc["rejection_cause"]) == "joint_limit"


def test_v10_speed_check_uses_actual_intervals(tmp_path):
    urdf = _urdf(tmp_path / "assembly.urdf", limits=(-5.0, 5.0), velocity=3.0)
    hand = np.zeros((4, 24), dtype=np.float32)
    hand[:, 0] = [0.0, 1.0, 1.0, 1.0]  # 1 rad in 10 ms = 100 rad/s
    plan = _plan(tmp_path, urdf=urdf, hand=hand, intervals=[10000, 10000, 10000])
    ep = _replay(tmp_path, pytest.MonkeyPatch(), plan)
    with load_archive(ep.replay_h5) as arc:
        assert str(arc["rejection_cause"]) == "joint_speed"
        assert str(arc["speed_limit_check"]) == "checked"


def test_v10_unavailable_limits_are_unknown_not_a_pass(tmp_path):
    plan = _plan(tmp_path, urdf=tmp_path / "absent.urdf")
    ep = _replay(tmp_path, pytest.MonkeyPatch(), plan)
    with load_archive(ep.replay_h5) as arc:
        assert str(arc["verdict"]) == "dry-run"
        assert str(arc["joint_limit_check"]) == "unknown"
        assert str(arc["speed_limit_check"]) == "unknown"
        assert "not readable" in str(arc["joint_limit_source"])


def test_v10_partial_limits_are_reported(tmp_path):
    urdf = _urdf(tmp_path / "assembly.urdf", skip=(HAND[0],))
    limits = archived_urdf_limits(urdf, ARM + HAND)
    assert HAND[0] in limits.unknown
    verdict = screen_articulated(
        np.zeros((2, 30), dtype=np.float32), ARM + HAND,
        timestamps_us=np.array([0, 33333], dtype=np.int64), urdf_path=urdf,
    )
    assert verdict.joint_limit_check == "partial"
    assert verdict.verdict == "dry-run"


def test_v10_approach_holds_first_hand_row_and_is_excluded(tmp_path):
    urdf = _urdf(tmp_path / "assembly.urdf")
    plan = _plan(tmp_path, urdf=urdf, approach=2)
    captured = {}
    ep = _replay(tmp_path, pytest.MonkeyPatch(), plan, captured)
    assert captured["q"].shape == (6, 6)
    assert captured["gripper"].shape == (6, 30)
    np.testing.assert_array_equal(
        captured["gripper"][:2, 6:], np.repeat(plan["gripper_command"][:1], 2, axis=0))
    with load_archive(ep.replay_h5) as arc:
        assert np.asarray(arc["command_matrix"]).shape == (4, 30)
        np.testing.assert_array_equal(
            np.asarray(arc["command_matrix"]), np.concatenate(
                (plan["q"], plan["gripper_command"]), axis=1))


def test_legacy_v9_archive_is_unchanged(tmp_path, monkeypatch):
    ep = Episode(root=tmp_path / "ep9")
    ep.raw_dir.mkdir(parents=True)
    write_hdf5_archive(ep.plan_h5, {
        "schema_version": 9, "q": np.zeros((4, 6)), "dt": 1 / 30.0,
        "q_approach": np.zeros((1, 6)), "robot": "ur3_official_description",
        "gripper_model": "binary",
        "gripper_command_names_json": json.dumps(["closed"]),
        "gripper_command": np.ones((4, 1), dtype=np.float32),
    })
    driver = DryRunDriver()
    monkeypatch.setattr("viki.replay.run.load_driver", lambda _name: driver)
    replay_episode(ep, driver="dryrun")
    with load_archive(ep.replay_h5) as arc:
        assert set(arc.files) == set(REPLAY_KEYS)
        np.testing.assert_array_equal(np.asarray(arc["gripper_attained"]), np.zeros(4))
        assert np.asarray(arc["q_attained"]).shape == (4, 6)
        assert np.isnan(np.asarray(arc["controller_residual"])).all()


def test_unknown_driver_still_rejected():
    with pytest.raises(ValueError, match="known: dryrun"):
        load_driver("mujoco")
