"""Focused tests for the imported/computed-control plan serializer.

The validation cases run without the robotics stack; the forward-kinematics
cases skip when Pinocchio/Pink or the vendor assembly are unavailable.  Root
executes these cases.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from viki.contracts import PLAN_V10_KEYS
from viki.retarget.control_archive import (
    CONTROL_KEYS,
    SHADOW_HAND_WRIST_JOINTS,
    control_plan_archive,
)
from viki.retarget.robots import normalize_robot
from viki.retarget.validation import control_fingerprint

ARM = tuple(normalize_robot("ur10").joint_names)
HAND = SHADOW_HAND_WRIST_JOINTS


def _control(frames=5, *, hand_order=HAND, names=None, times=None):
    """A small synthetic imported control in the declared npz layout."""
    names = tuple(names or (*ARM, *hand_order))
    if times is None:
        times = np.arange(frames, dtype=np.int64) * 33333
    rotations = np.repeat(np.eye(3, dtype=np.float64)[None], frames, axis=0)
    return {
        # The saved-control profile writes float32 commands; the serializer
        # refuses to coerce any other dtype.
        "commands": np.zeros((frames, len(names)), dtype=np.float32),
        "joint_names": np.asarray(names),
        "timestamps": np.asarray(times, dtype=np.int64),
        "source_timestamps": np.asarray(times, dtype=np.int64) - 1000,
        "base_position": np.array([0.0, -1.0, 0.0]),
        "base_rpy_deg": np.zeros(3),
        "target_positions": np.linspace(
            [0.1, 0.2, 0.3], [0.4, 0.5, 0.6], frames
        ),
        "target_rotations": rotations,
        "position_error_m": np.linspace(0.001, 0.002, frames),
        "orientation_error_rad": np.linspace(0.01, 0.02, frames),
    }


def _vendor_urdf():
    root = Path(__file__).resolve().parents[3] / "models" / "robot_descriptions"
    candidates = sorted(root.glob("shadow_hand/*/ur10_shadow.urdf"))
    if not candidates:
        pytest.skip("vendor UR10+Shadow assembly is not present")
    return candidates[0]


def _archive(control, **overrides):
    options = {
        "urdf_path": _vendor_urdf(),
        "coordinate_frame": "declared_world",
        "source_metadata": {"control_sha256": "deadbeef"},
    }
    options.update(overrides)
    pytest.importorskip("pinocchio")
    pytest.importorskip("pink")
    return control_plan_archive(control, **options)


def test_control_keys_are_the_declared_layout():
    assert set(CONTROL_KEYS) == set(_control())
    assert len(SHADOW_HAND_WRIST_JOINTS) == 24
    assert len(set(SHADOW_HAND_WRIST_JOINTS)) == 24


def test_missing_and_unexpected_keys_are_rejected():
    control = _control()
    del control["target_rotations"]
    with pytest.raises(ValueError, match="missing required keys"):
        control_plan_archive(
            control,
            urdf_path="unused.urdf",
            coordinate_frame="world",
            source_metadata={},
        )
    control = _control()
    control["extra"] = np.zeros(3)
    with pytest.raises(ValueError, match="unexpected keys"):
        control_plan_archive(
            control,
            urdf_path="unused.urdf",
            coordinate_frame="world",
            source_metadata={},
        )


def test_misaligned_rows_and_fractional_clocks_are_rejected():
    control = _control()
    control["timestamps"] = control["timestamps"][:-1]
    with pytest.raises(ValueError, match="must align"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )
    control = _control()
    control["timestamps"] = control["timestamps"].astype(np.float64)
    with pytest.raises(ValueError, match="integer microseconds"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )
    control = _control()
    control["commands"] = np.zeros((5, 29), dtype=np.float32)
    with pytest.raises(ValueError, match="one column per joint name"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )


def test_duplicate_and_wrong_joint_names_are_rejected():
    control = _control()
    control["joint_names"] = np.asarray((*ARM, *HAND[:-1], HAND[0]))
    with pytest.raises(ValueError, match="duplicates"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )
    control = _control()
    names = (*ARM, *HAND[1:], "rh_THJ6")
    control = _control(names=names)
    with pytest.raises(ValueError, match="missing=.*rh_WRJ2"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )


def test_improper_target_rotations_are_rejected():
    control = _control()
    control["target_rotations"] = control["target_rotations"].copy()
    control["target_rotations"][0] = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="proper rotations"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )
    control = _control()
    control["target_rotations"] = control["target_rotations"].copy()
    control["target_rotations"][0, 0, 0] = 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )


def test_source_metadata_may_not_override_structure():
    control = _control()
    with pytest.raises(ValueError, match="structural plan fields"):
        control_plan_archive(
            control,
            urdf_path="unused.urdf",
            coordinate_frame="w",
            source_metadata={"q": [0.0]},
        )


def test_declared_world_frame_and_urdf_are_checked_before_kinematics():
    control = _control()
    with pytest.raises(ValueError, match="coordinate_frame"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="  ", source_metadata={}
        )
    with pytest.raises(ValueError, match="urdf_path does not exist"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )


def test_plan_layout_clocks_and_named_split():
    shuffled_hand = tuple(reversed(HAND))
    control = _control(hand_order=shuffled_hand)
    plan = _archive(control)
    assert set(plan) == set(PLAN_V10_KEYS)
    assert plan["schema_version"] == 10
    assert plan["coordinate_frame"] == "declared_world"
    # ``timestamps`` stays the action clock; the recording clock is separate.
    np.testing.assert_array_equal(plan["timestamps"], control["timestamps"])
    np.testing.assert_array_equal(
        plan["source_timestamps_us"], control["source_timestamps"]
    )
    np.testing.assert_array_equal(plan["source_frame_indices"], np.arange(5))
    # Arm columns follow the UR10 joint order, hand columns keep declaration order.
    assert json.loads(plan["joint_names_json"]) == list(ARM)
    assert json.loads(plan["gripper_command_names_json"]) == list(shuffled_hand)
    assert plan["q"].shape == (5, 6)
    assert plan["gripper_command"].shape == (5, 24)
    # No inherited gripper template, opening or baseline is fabricated.
    assert np.isnan(plan["gripper_opening"]).all()
    assert np.isnan(plan["gripper_joint_position"]).all()
    assert np.isnan(plan["gripper_opening_m"]).all()
    assert np.isnan(plan["omega"]).all()
    assert not plan["gripper_closed"].any()
    assert plan["sequential_baseline_q"].shape == (0, 6)
    assert plan["sequential_baseline_position_error_m"].shape == (0,)
    baseline = json.loads(plan["sequential_baseline_metrics_json"])
    assert baseline["available"] is False and baseline["reason"]
    metrics = json.loads(plan["metrics_json"])
    assert metrics["command_source"] == "imported_control"
    assert metrics["physical_success"] is False
    assert metrics["hardware_ready"] is False
    # The serializer archives an external control; it never solves.
    assert metrics["solved_in_this_repository"] is False
    assert metrics["solver_executed_by_serializer"] is False
    # Standard top-level tracking aliases are exact copies of archived_fk.
    for key in (
        "position_rmse_mm",
        "position_max_mm",
        "position_p95_mm",
        "orientation_rmse_rad",
        "orientation_max_rad",
    ):
        assert metrics[key] == metrics["archived_fk"][key]
    assert metrics["scalar_opening"]["status"] == "unsupported"
    assert metrics["imported_control"]["source_metadata"]["control_sha256"] == "deadbeef"


def test_targets_are_converted_from_robot_base_exactly_once():
    from viki.retarget.frames import robot_rotation_to_calibration, robot_to_calibration

    control = _control()
    control["base_rpy_deg"] = np.array([0.0, 0.0, 30.0])
    plan = _archive(control)
    np.testing.assert_allclose(
        plan["target_position_robot"], control["target_positions"], atol=1e-6
    )
    np.testing.assert_allclose(
        plan["target_position_calibration"],
        robot_to_calibration(
            control["target_positions"], control["base_position"], control["base_rpy_deg"]
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        plan["target_rotation_calibration"],
        robot_rotation_to_calibration(
            control["target_rotations"], control["base_rpy_deg"]
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(plan["T_calibration_rig"], np.eye(4))


def test_adapter_mount_is_the_vendor_fixed_chain_not_zero():
    import xml.etree.ElementTree as ElementTree

    from viki.retarget.urdf_frames import fixed_link_transform

    urdf = _vendor_urdf()
    tree = ElementTree.parse(urdf).getroot()
    expected = fixed_link_transform(tree, "tool0", "rh_forearm")
    plan = _archive(_control(frames=3))
    translation = np.asarray(plan["adapter_translation_m"])
    rotations = np.asarray(plan["adapter_rpy_deg"])
    assert translation.dtype == np.float64 and rotations.dtype == np.float64
    np.testing.assert_allclose(translation, expected[:3, 3], atol=1e-12)
    # The real vendor mount is not the previously archived zero transform.
    assert not np.allclose(translation, np.zeros(3), atol=1e-9)
    from scipy.spatial.transform import Rotation

    np.testing.assert_allclose(
        Rotation.from_euler("xyz", rotations, degrees=True).as_matrix(),
        expected[:3, :3],
        atol=1e-12,
    )
    metrics = json.loads(plan["metrics_json"])
    config = json.loads(plan["config_json"])
    for payload in (metrics["adapter_mount"], config["adapter_mount"]):
        assert payload["parent_frame"] == "tool0"
        assert payload["child_frame"] == "rh_forearm"
        assert payload["joint_type"] == "fixed"
        np.testing.assert_allclose(payload["translation_m"], expected[:3, 3], atol=1e-12)
    assert plan["adapter_kind"] == "vendor_fixed"


def test_adapter_mount_fails_clearly_without_a_fixed_chain(tmp_path):
    urdf = tmp_path / "no_mount.urdf"
    urdf.write_text(
        '<robot name="r"><link name="tool0"/><link name="rh_forearm"/>'
        '<joint name="m" type="revolute"><parent link="tool0"/>'
        '<child link="rh_forearm"/><axis xyz="0 0 1"/></joint></robot>'
    )
    with pytest.raises(ValueError, match="fixed URDF chain"):
        control_plan_archive(
            _control(frames=3),
            urdf_path=urdf,
            coordinate_frame="w",
            source_metadata={},
        )


def test_v10_preserves_float64_geometry_and_float32_commands():
    plan = _archive(_control(frames=3))
    for key in (
        "robot_joint_placements_calibration",
        "link_positions_calibration",
        "target_position_calibration",
        "target_rotation_calibration",
        "target_position_robot",
        "achieved_position_calibration",
        "achieved_rotation_calibration",
        "position_error_m",
        "orientation_error_rad",
    ):
        assert plan[key].dtype == np.float64, key
    assert plan["robot_joint_placements_calibration"].shape == (3, 31, 4, 4)
    for key in ("q", "gripper_command", "joint_velocity", "joint_acceleration"):
        assert plan[key].dtype == np.float32, key
    assert plan["timestamps"].dtype == np.int64
    assert plan["source_timestamps_us"].dtype == np.int64
    # The archived errors stay the float64 FK values, not a float32 round-trip.
    control = _control(frames=3)
    np.testing.assert_allclose(
        plan["target_position_robot"], control["target_positions"].astype(np.float64),
        atol=0.0,
    )


def test_rig_alignment_is_declared_unavailable():
    plan = _archive(_control(frames=3))
    config = json.loads(plan["config_json"])
    metrics = json.loads(plan["metrics_json"])
    assert config["rig_alignment_available"] is False
    assert metrics["rig_alignment_available"] is False
    assert metrics["rig_alignment"]["available"] is False
    assert "placeholder" in metrics["rig_alignment"]["reason"]
    # The placeholder array itself is unchanged and still identity.
    np.testing.assert_array_equal(plan["T_calibration_rig"], np.eye(4))


def test_derivatives_use_actual_relative_action_times():
    frames = 5
    # Absolute epoch microseconds must not enter the float derivative clock.
    epoch = 1_700_000_000_000_000
    times = np.array([0, 10000, 50000, 60000, 200000], dtype=np.int64) + epoch
    control = _control(frames=frames, times=times)
    control["commands"][:, 0] = np.array([0.0, 0.01, 0.02, 0.03, 0.1])
    plan = _archive(control)
    expected = np.gradient(control["commands"][:, 0], (times - times[0]) / 1e6)
    np.testing.assert_allclose(plan["joint_velocity"][:, 0], expected, atol=1e-5)
    metrics = json.loads(plan["metrics_json"])
    assert metrics["imported_control"]["derivative_clock"] == (
        "actual relative action timestamps"
    )
    assert plan["dt"] == pytest.approx(0.025)


def test_action_clock_span_overflow_and_non_increasing_are_rejected():
    control = _control(frames=3)
    control["timestamps"] = np.array(
        [np.iinfo(np.int64).min, 0, np.iinfo(np.int64).max], dtype=np.int64
    )
    with pytest.raises(ValueError, match="span exceeds int64"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )
    control = _control(frames=3)
    control["timestamps"] = np.array([10, 20, 20], dtype=np.int64)
    with pytest.raises(ValueError, match="strictly increasing"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )


def test_source_pose_is_explicit_and_validated():
    control = _control(frames=3)
    with pytest.raises(ValueError, match="source_pose"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, source_pose="guess",
        )
    plan = _archive(control, source_pose="hand_fit")
    assert plan["source_pose"] == "hand_fit"


def test_achieved_pose_residuals_match_archived_fk():
    control = _control(frames=3)
    plan = _archive(control)
    metrics = json.loads(plan["metrics_json"])
    position_error = np.linalg.norm(
        plan["achieved_position_calibration"] - plan["target_position_calibration"],
        axis=1,
    )
    np.testing.assert_allclose(plan["position_error_m"], position_error, atol=1e-5)
    assert metrics["archived_fk"]["position_max_mm"] == pytest.approx(
        float(plan["position_error_m"].max() * 1000.0), rel=1e-5
    )
    assert plan["link_positions_calibration"].shape[0] == 3
    assert plan["robot_joint_placements_calibration"].shape[0] == 3
    assert plan["solver_status"] == "imported_control"
    assert plan["source_pose"] == "imported_control"


def _accepted_report(control, **overrides):
    """A minimal accepted full-path report for the refusal cases."""
    report = {
        "schema": "viki_articulated_command_validation_v1",
        "profile": "shadow-kinematic-validation-v1",
        "accepted_kinematic_control": True,
        "control_fingerprint": control_fingerprint(
            control["commands"],
            control["timestamps"],
            control["target_positions"],
            control["target_rotations"],
        ),
        "policy": {"constraint_tolerance": 1e-7},
        "failure_reasons": [],
        "checks": {
            "velocity": {"passed": True},
            "position_limits": {"passed": True},
            "floor": {"passed": True},
            "collision": {"passed": True},
            "pose": {"all": {"passed": True}, "carry": {"passed": True}},
        },
    }
    report.update(overrides)
    return report


def test_float64_commands_are_rejected_not_silently_coerced():
    control = _control()
    control["commands"] = control["commands"].astype(np.float64)
    with pytest.raises(ValueError, match="float32"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w", source_metadata={}
        )


def test_computed_origin_must_not_fall_back_to_the_imported_path():
    control = _control()
    with pytest.raises(ValueError, match="requires validation_report"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="computed_control",
        )
    with pytest.raises(ValueError, match="only consumed with origin"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, validation_report=_accepted_report(control),
        )
    with pytest.raises(ValueError, match="origin must be one of"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="solved_control",
        )


def test_computed_origin_refuses_a_failed_or_foreign_report():
    control = _control()
    failed = _accepted_report(
        control, accepted_kinematic_control=False, failure_reasons=["floor margin"]
    )
    with pytest.raises(ValueError, match="did not accept"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="computed_control", validation_report=failed,
        )
    wrong_schema = _accepted_report(control, schema="viki_something_else")
    with pytest.raises(ValueError, match="schema"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="computed_control",
            validation_report=wrong_schema,
        )
    unpassed = _accepted_report(control)
    unpassed["checks"]["floor"]["passed"] = False
    with pytest.raises(ValueError, match="floor"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="computed_control",
            validation_report=unpassed,
        )
    foreign = _accepted_report(control, control_fingerprint="0" * 64)
    with pytest.raises(ValueError, match="does not match the current control"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="computed_control",
            validation_report=foreign,
        )


def test_computed_origin_refuses_a_control_changed_after_validation():
    control = _control(frames=3)
    report = _accepted_report(control)
    mutated = {key: value for key, value in control.items()}
    mutated["commands"] = control["commands"].copy()
    mutated["commands"][1, 0] = np.float32(1e-3)
    with pytest.raises(ValueError, match="does not match the current control"):
        control_plan_archive(
            mutated, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="computed_control", validation_report=report,
        )
    # The unchanged control passes the report gate and reaches the URDF check.
    with pytest.raises(ValueError, match="urdf_path does not exist"):
        control_plan_archive(
            control, urdf_path="unused.urdf", coordinate_frame="w",
            source_metadata={}, origin="computed_control", validation_report=report,
        )
