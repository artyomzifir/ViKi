"""
Real end-to-end IK: cln.npz -> plan.h5 via Pinocchio + sparse batch QP.

Skips cleanly when Pinocchio is missing or the robot description cannot be
fetched (the first run git-clones it, which a sandboxed CI blocks).
"""

import json

import numpy as np
import pytest

from viki.episode import new_episode, stage_done
from viki.retarget.archive import load_archive


def _synthetic_cln(ep, T: int = 12) -> None:
    pos = np.linspace([0.30, 0.0, 0.30], [0.38, 0.05, 0.30], T).astype(np.float32)
    gripper = np.linspace(1.0, 0.0, T, dtype=np.float32)
    points = np.zeros((T, 21, 3), np.float32)
    points[:, 4] = pos + np.array([0.0, -0.02, 0.0], np.float32)
    points[:, 8] = pos + np.array([0.0, 0.02, 0.0], np.float32)
    np.savez_compressed(
        ep.cln_npz,
        positions=pos,
        rotations=np.tile(np.eye(3), (T, 1, 1)).astype(np.float32),
        rpy=np.zeros((T, 3), np.float32),
        valid=np.ones(T, bool),
        omega=np.ones(T, np.float32),
        gripper=gripper,
        timestamps=(np.arange(T) * 33_000).astype(np.int64),
        raw_points=points,
        smoothed_points=points,
        landmark_ids=np.arange(21, dtype=np.int32),
        coordinate_frame="rig",
    )


@pytest.mark.slow
def test_retarget_episode_real_ik(tmp_path):
    pytest.importorskip("pinocchio")
    pytest.importorskip("pink")

    ep = new_episode(tmp_path)
    _synthetic_cln(ep)

    from viki.retarget.run import _load_robot_description, retarget_episode

    try:
        _load_robot_description("ur3_official_description")
    except Exception as exc:  # noqa: BLE001 - offline model fetch failure only
        pytest.skip(f"robot description unavailable: {exc}")
    # Solver, assembly and archive failures must fail the test rather than being
    # misreported as an unavailable optional model.
    retarget_episode(ep, robot="ur3", options={
        "max_iterations": 3,
        "object_grasp": False,
        "collision_enabled": True,
        "collision_pairs": 2,
        "approach_sec": 0.2,
        "velocity_limit_scale": 1.5,
        "w_orientation": 0.0,
        "sequential_baseline": True,
        "base_position": [0.7, 0.0, 0.0],
        "base_rpy_deg": [0.0, 0.0, 180.0],
        "table_plane_z_m": 0.02,
    })

    assert ep.plan_h5.exists() and stage_done(ep, "retarget")
    from viki.retarget import list_plans
    from viki.runs import artifact_path, load_run
    selected = next(plan for plan in list_plans(ep) if plan["active"])
    assert selected["state"] == "current"
    run = load_run(ep, "retarget", selected["run_id"])
    assert any(entry["path"].endswith(".urdf") for entry in run["inputs"])
    assert any(entry["path"].lower().endswith((".stl", ".dae", ".obj")) for entry in run["inputs"])
    assert artifact_path(ep, run["source_archive"]).is_file()
    assert run["config"]["retarget"]["velocity_limit_scale"] == 1.5
    with load_archive(ep.plan_h5) as plan:
        q = np.asarray(plan["q"])
        assert q.ndim == 2 and q.shape[1] == 6 and np.isfinite(q).all()
        assert float(np.max(np.asarray(plan["position_error_m"]))) < 0.20  # < 20 cm
        assert np.asarray(plan["link_positions_calibration"]).shape[0] == len(q)
        assert str(plan["gripper_model"]) == "robotiq_2f85"
        assert str(plan["gripper_tcp_frame"]).endswith("grasp_center")
        opening = np.asarray(plan["gripper_opening"], dtype=np.float64)
        assert np.all(np.diff(opening) <= 1e-8)
        assert float(np.max(np.abs(np.diff(opening)))) <= 0.150 / 30 / 0.085 + 1e-6
        contact_width = np.asarray(plan["gripper_opening_m"])
        assert np.all(np.diff(contact_width) <= 1e-8)
        assert contact_width[0] > 0.085
        assert contact_width[-1] < contact_width[0]
        from viki.retarget.grippers import attach_gripper, normalize_gripper
        from viki.retarget.robots import normalize_robot

        robot = normalize_robot("ur3")
        gripper = normalize_gripper("robotiq_2f85")
        assembly = attach_gripper(_load_robot_description(robot.description), robot, gripper)
        np.testing.assert_allclose(
            contact_width, gripper.contact_widths(assembly, opening), atol=1e-6
        )
        assert str(plan["gripper_command_names_json"]) == '["opening"]'
        np.testing.assert_allclose(np.asarray(plan["gripper_command"])[:, 0], opening)
        assert "gripper" in str(plan["point_groups_json"])
        assert int(plan["schema_version"]) == 9
        np.testing.assert_allclose(plan["base_position_calibration"], [0.7, 0.0, 0.0])
        np.testing.assert_allclose(plan["base_rpy_deg_calibration"], [0.0, 0.0, 180.0])
        assert str(plan["target_position_anchor"]) == "wrist"
        assert str(plan["adapter_kind"]) == "user_cylinder"
        metrics = json.loads(str(plan["metrics_json"]))
        config = json.loads(str(plan["config_json"]))
        assert config["velocity_limit_scale"] == pytest.approx(1.5)
        assert metrics["velocity_limit_scale"] == pytest.approx(1.5)
        assert metrics["min_urdf_velocity_limit_margin_rad_s"] is not None
        assert metrics["reference_policy"] == "robot_home"
        np.testing.assert_allclose(
            metrics["reference_q"],
            [0.0, -np.pi / 2.0, 0.0, -np.pi / 2.0, 0.0, 0.0],
        )
        assert 0.0 <= metrics["wrist_above_target_fraction"] <= 1.0
        assert 0.0 <= metrics["target_tool_axis_down_fraction"] <= 1.0
        assert 0.0 <= metrics["achieved_tool_axis_down_fraction"] <= 1.0
        assert metrics["min_floor_margin_mm"] >= -1e-6
        assert metrics["table_plane_z_calibration_m"] == pytest.approx(0.02)
        assert metrics["min_collision_margin"] >= -1e-7
        assert metrics["min_joint_limit_margin_rad"] >= -1e-7
        assert metrics["min_velocity_limit_margin_rad_s"] >= -1e-7
        assert metrics["approach_duration_sec"] >= 0.2
        assert metrics["objective"] == pytest.approx(
            metrics["objective_terms"]["total"]
        )
        baseline_q = np.asarray(plan["sequential_baseline_q"])
        assert baseline_q.shape == q.shape and np.isfinite(baseline_q).all()
        assert np.asarray(
            plan["sequential_baseline_achieved_position_calibration"]
        ).shape == (len(q), 3)
        baseline = metrics["sequential_baseline"]
        assert baseline["method"] == "causal_frame_ik_then_savgol"
        assert baseline["objective"] == pytest.approx(
            baseline["objective_terms"]["total"]
        )
        assert set(baseline["constraint_margins"]) == {
            "joint", "velocity", "floor", "collision",
        }


@pytest.mark.slow
def test_ur10_default_collision_set_is_feasible_at_neutral():
    pytest.importorskip("pinocchio")
    pytest.importorskip("pink")

    from viki.retarget.run import _load_robot_description
    from viki.retarget.solver import PinocchioKinematics

    try:
        robot = _load_robot_description("ur10_official_description")
    except Exception as exc:  # noqa: BLE001 - offline / model fetch failure
        pytest.skip(f"robot description unavailable: {exc}")
    kinematics = PinocchioKinematics(
        robot, "wrist_3_link", collision_pairs=8, collision_min_distance_m=0.02,
    )
    margin, _ = kinematics.collision_linearization(kinematics.q_reference)
    assert len(margin) == 8
    assert float(np.min(margin)) >= 0.0
