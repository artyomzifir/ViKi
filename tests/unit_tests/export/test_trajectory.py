"""The dependency-free trajectory bundle: what it writes, and what it admits to."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from viki.contracts import Episode
from viki.episode import mark_stage, new_episode
from viki.export import export_trajectories
from viki.retarget.archive import load_archive, write_hdf5_archive


def _planned_episode(tmp_path, n=12, task="pick up the block", source_pose="landmarks"):
    ep = new_episode(tmp_path)
    meta = json.loads(ep.meta_path.read_text())
    meta["task"] = task
    meta["calibration_preset"] = "unit-test"
    ep.meta_path.write_text(json.dumps(meta))
    write_hdf5_archive(
        ep.plan_h5,
        {
            "q": np.arange(n * 6, dtype=np.float64).reshape(n, 6),
            "joint_velocity": np.zeros((n, 6)),
            "gripper_opening": np.linspace(0.0, 1.0, n),
            "timestamps": np.arange(n, dtype=np.int64) * 33333,
            "target_position_calibration": np.zeros((n, 3), np.float32),
            "achieved_position_calibration": np.ones((n, 3), np.float32),
            "position_error_m": np.full(n, 0.01, np.float32),
            "dt": 1 / 30.0,
            "fps": 30.0,
            "robot": "ur10_official_description",
            "robot_key": "ur10",
            "solver_status": "converged",
            "joint_names_json": json.dumps([f"j{i}" for i in range(6)]),
            "config_json": "{}",
            "metrics_json": json.dumps({"position_rmse_mm": 12.5}),
            "source_pose": source_pose,
        },
    )
    mark_stage(ep, "retarget", robot="ur10_official_description")
    return ep, n


def test_bundle_round_trips_the_plan(tmp_path):
    ep, n = _planned_episode(tmp_path / "ep")
    out = export_trajectories([str(ep.root)], tmp_path / "bundle", name="v0-test")

    manifest = json.loads((tmp_path / "bundle" / "dataset.json").read_text())
    assert manifest["schema"] == "viki_trajectory_bundle"
    assert manifest["schema_version"] == 6
    assert manifest["name"] == "v0-test"
    assert manifest["robots"] == ["ur10"]
    assert manifest["episode_count"] == 1 and manifest["total_frames"] == n
    assert manifest["code_sha256"]
    # Units and frames are stated rather than assumed by the consumer.
    assert manifest["units"]["position"] == "m"
    assert "calibration frame" in manifest["frames"]["poses"]

    arrays = np.load(
        tmp_path / "bundle" / "episodes" / ep.id / "trajectory.npz", allow_pickle=False
    )
    assert arrays["q"].shape == (n, 6)
    np.testing.assert_allclose(arrays["q"], np.arange(n * 6).reshape(n, 6))
    assert arrays["gripper_opening"].shape == (n,)
    assert str(out).endswith("bundle")

    record = json.loads((tmp_path / "bundle" / "episodes" / ep.id / "meta.json").read_text())
    assert record["task"] == "pick up the block"
    assert record["robot_key"] == "ur10"
    assert record["frames"] == n
    assert record["retarget_metrics"]["position_rmse_mm"] == 12.5
    assert record["provenance"]["retarget"]["state"] == "unknown"
    assert record["export_run_id"]


def test_manifest_distinguishes_provenance_from_task_success(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    export_trajectories([str(ep.root)], tmp_path / "bundle")

    manifest = json.loads((tmp_path / "bundle" / "dataset.json").read_text())
    # A consumer must not be able to mistake this for a screened dataset.
    assert "PROVENANCE ONLY" in manifest["screening"]
    assert "simulation success" in manifest["screening"]
    screening = manifest["episodes"][0]["screening"]
    assert screening["replay_run"] is False
    assert screening["replay_verdict"] is None
    assert screening["outcome_rated"] is False


def test_bundle_carries_completed_object_model_sidecar(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    ep.object_models_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ep.object_models_npz, schema=np.asarray("viki_object_models_v2"))
    mark_stage(ep, "segment", lifted_3d=True)
    mark_stage(ep, "object_model", objects=1, artifact="object_models.npz")

    export_trajectories([str(ep.root)], tmp_path / "bundle")
    exported = tmp_path / "bundle" / "episodes" / ep.id
    assert (exported / "object_models.npz").is_file()
    record = json.loads((exported / "meta.json").read_text())
    scene = record["scene_perception"]
    assert scene["segment_run"] is True
    assert scene["object_model_run"] is True
    assert scene["object_model_included"] is True
    assert scene["object_model_stage"]["objects"] == 1


def test_bundle_carries_completed_object_relative_sidecar(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    ep.object_relative_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ep.object_relative_npz, schema=np.asarray("viki_object_relative_v1")
    )
    mark_stage(ep, "object_relative", objects=1)

    export_trajectories([str(ep.root)], tmp_path / "bundle")
    exported = tmp_path / "bundle" / "episodes" / ep.id
    assert (exported / "object_relative.npz").is_file()
    record = json.loads((exported / "meta.json").read_text())
    assert record["scene_perception"]["object_relative_included"] is True
    assert record["scene_perception"]["object_relative_stage"]["objects"] == 1


def test_unretargeted_episode_is_skipped_not_fatal(tmp_path):
    good, n = _planned_episode(tmp_path / "good")
    # new_episode names by timestamp, so two made in the same second collide.
    # The ids have to differ for this test to say anything.
    made = new_episode(tmp_path / "bad")
    bad_root = made.root.parent / f"{made.root.name}-second"
    made.root.rename(bad_root)
    bad = Episode(root=bad_root)
    assert bad.id != good.id

    export_trajectories([str(good.root), str(bad.root)], tmp_path / "bundle")

    manifest = json.loads((tmp_path / "bundle" / "dataset.json").read_text())
    assert manifest["episode_count"] == 1
    assert [s["episode_id"] for s in manifest["skipped"]] == [bad.id]
    assert "retarget" in manifest["skipped"][0]["why"]
    assert not (tmp_path / "bundle" / "episodes" / bad.id).exists()
    assert [d.name for d in (tmp_path / "bundle" / "episodes").iterdir()] == [good.id]


def test_nothing_exportable_fails_loudly(tmp_path):
    ep = new_episode(tmp_path / "ep")
    with pytest.raises(RuntimeError, match="no episodes could be exported"):
        export_trajectories([str(ep.root)], tmp_path / "bundle")


def test_bundle_uses_plan_pose_source_not_current_config(tmp_path, monkeypatch):
    ep, frames = _planned_episode(tmp_path / "ep", source_pose="hand_fit")
    np.savez_compressed(
        ep.cln_npz,
        positions=np.zeros((frames, 3), dtype=np.float32),
        rotations=np.repeat(np.eye(3, dtype=np.float32)[None], frames, axis=0),
        hand_fit_positions=np.full((frames, 3), 2, dtype=np.float32),
        hand_fit_rotations=np.repeat(np.diag([-1.0, -1.0, 1.0]).astype(np.float32)[None], frames, axis=0),
        valid=np.ones(frames, dtype=bool),
    )
    monkeypatch.setattr("viki.config.PERCEPTION_HAND_POSE_SOURCE", "landmarks")

    export_trajectories([str(ep.root)], tmp_path / "bundle")
    exported = tmp_path / "bundle" / "episodes" / ep.id
    with np.load(exported / "trajectory.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["hand_position_rig"], 2)
    record = json.loads((exported / "meta.json").read_text())
    assert record["hand_pose_source"] == "hand_fit"


def test_bundle_rejects_missing_plan_pose_source(tmp_path):
    ep, frames = _planned_episode(tmp_path / "ep", source_pose="hand_fit")
    np.savez_compressed(
        ep.cln_npz,
        positions=np.zeros((frames, 3), dtype=np.float32),
        rotations=np.repeat(np.eye(3, dtype=np.float32)[None], frames, axis=0),
        valid=np.ones(frames, dtype=bool),
    )
    with pytest.raises(RuntimeError, match="no episodes could be exported"):
        export_trajectories([str(ep.root)], tmp_path / "bundle")


def test_missing_cln_does_not_prevent_export(tmp_path):
    """The plan is the deliverable; the human trajectory is carried when present."""
    ep, n = _planned_episode(tmp_path / "ep")
    assert not ep.cln_npz.exists()
    export_trajectories([str(ep.root)], tmp_path / "bundle")
    arrays = np.load(
        tmp_path / "bundle" / "episodes" / ep.id / "trajectory.npz", allow_pickle=False
    )
    assert "q" in arrays.files
    assert "hand_position_rig" not in arrays.files


def _articulated_episode(tmp_path, n=6, *, source_pose="imported_control",
                         schema_version=10, with_source=True, names=True,
                         hand_columns=3, hand_name_columns=None):
    ep = new_episode(tmp_path)
    meta = json.loads(ep.meta_path.read_text())
    meta["task"] = "shadow pick"
    ep.meta_path.write_text(json.dumps(meta))
    arm_names = [f"arm_{i}" for i in range(2)]
    hand_names = [f"rh_{i}" for i in
                  range(hand_columns if hand_name_columns is None else hand_name_columns)]
    plan = {
        "schema_version": schema_version,
        "q": np.arange(n * 2, dtype=np.float32).reshape(n, 2),
        "joint_velocity": np.zeros((n, 2), np.float32),
        "timestamps": np.arange(n, dtype=np.int64) * 25000 + 1_000_000,
        "gripper_command": np.arange(n * hand_columns, dtype=np.float32).reshape(n, hand_columns),
        "gripper_opening": np.full(n, np.nan, np.float32),
        "gripper_model": "shadow_hand_right",
        "joint_names_json": json.dumps(arm_names) if names else "",
        "gripper_command_names_json": json.dumps(hand_names) if names else "",
        "config_json": "{}",
        "metrics_json": "{}",
        "source_pose": source_pose,
        "target_position_calibration": np.zeros((n, 3), np.float32),
        "achieved_position_calibration": np.zeros((n, 3), np.float32),
        "position_error_m": np.zeros(n, np.float32),
        "robot": "ur10_shadow",
        "robot_key": "ur10_shadow",
    }
    if with_source:
        plan["source_timestamps_us"] = np.arange(n, dtype=np.int64) * 25000 + 900_000
        plan["source_frame_indices"] = np.arange(n, dtype=np.int64)
    write_hdf5_archive(ep.plan_h5, plan)
    mark_stage(ep, "retarget", robot="ur10_shadow")
    return ep, n


def _cln(ep, frames, offset=0.0):
    np.savez_compressed(
        ep.cln_npz,
        positions=np.arange(frames, dtype=np.float32)[:, None] + offset + np.zeros((frames, 3), np.float32),
        rotations=np.repeat(np.eye(3, dtype=np.float32)[None], frames, axis=0),
        valid=np.ones(frames, dtype=bool),
    )


def test_v10_copies_articulated_commands_and_both_clocks(tmp_path):
    ep, n = _articulated_episode(tmp_path / "ep")
    plan = {"schema_version": 10}
    _cln(ep, n)
    export_trajectories([str(ep.root)], tmp_path / "bundle")
    exported = tmp_path / "bundle" / "episodes" / ep.id
    with np.load(exported / "trajectory.npz", allow_pickle=False) as arrays:
        assert arrays["q"].dtype == np.float32
        assert arrays["gripper_command"].dtype == np.float32
        np.testing.assert_array_equal(
            arrays["gripper_command"], np.arange(n * 3, dtype=np.float32).reshape(n, 3)
        )
        assert arrays["joint_names"].dtype.kind == "U"
        assert arrays["gripper_command_names"].tolist() == ["rh_0", "rh_1", "rh_2"]
        np.testing.assert_array_equal(
            arrays["source_timestamps_us"], np.arange(n, dtype=np.int64) * 25000 + 900_000
        )
        np.testing.assert_array_equal(arrays["source_frame_indices"], np.arange(n))
        np.testing.assert_array_equal(
            arrays["timestamps"], np.arange(n, dtype=np.int64) * 25000 + 1_000_000
        )
        # imported_control is not relabelled as a landmark track.
        assert "hand_position_rig" not in arrays.files
        assert np.isnan(arrays["gripper_opening"]).all()

    record = json.loads((exported / "meta.json").read_text())
    assert record["human_track"]["status"] == "unavailable"
    assert record["human_track"]["source_pose"] == "imported_control"
    assert "rad" in record["units"]["gripper_command"]
    assert "unavailable" in record["units"]["gripper_opening"]
    assert record["source_clock"]["available"] is True
    assert record["command_semantics"]["kind"] == "sampled_joint_position_setpoints"
    assert "terminal" in record["command_semantics"]["terminal_semantics"]
    assert "not a fixed 1/30 s action" in record["command_semantics"]["not_fixed_rate"]
    manifest = json.loads((tmp_path / "bundle" / "dataset.json").read_text())
    assert manifest["schema_version"] == 6
    assert "setpoints" in manifest["command_semantics"]["kind"]


def test_explicit_hand_track_is_sampled_at_source_frame_indices(tmp_path):
    ep, n = _articulated_episode(tmp_path / "ep", source_pose="hand_fit", with_source=False)
    total = n + 4
    np.savez_compressed(
        ep.cln_npz,
        positions=np.arange(total, dtype=np.float32)[:, None] + np.zeros((total, 3), np.float32),
        rotations=np.repeat(np.eye(3, dtype=np.float32)[None], total, axis=0),
        valid=np.ones(total, dtype=bool),
        hand_fit_positions=np.arange(total, dtype=np.float32)[:, None]
        + 10 + np.zeros((total, 3), np.float32),
        hand_fit_rotations=np.repeat(np.eye(3, dtype=np.float32)[None], total, axis=0),
    )
    # Re-write the plan with a non-trivial but explicit source frame map.
    with load_archive(ep.plan_h5) as arc:
        plan = {key: arc[key] for key in arc.files}
    index = np.arange(n, dtype=np.int64) + 2
    plan["source_frame_indices"] = index
    plan["source_timestamps_us"] = np.arange(n, dtype=np.int64) * 25000 + 900_000
    write_hdf5_archive(ep.plan_h5, plan)

    export_trajectories([str(ep.root)], tmp_path / "bundle")
    with np.load(
        tmp_path / "bundle" / "episodes" / ep.id / "trajectory.npz", allow_pickle=False
    ) as arrays:
        np.testing.assert_array_equal(arrays["hand_position_rig"][:, 0], index + 10)
        np.testing.assert_array_equal(arrays["source_frame_indices"], index)
    record = json.loads(
        (tmp_path / "bundle" / "episodes" / ep.id / "meta.json").read_text()
    )
    assert record["human_track"]["status"] == "included"
    assert record["human_track"]["alignment"] == "sampled at source_frame_indices"


def test_legacy_landmark_track_is_declared_unknown(tmp_path):
    ep, n = _planned_episode(tmp_path / "ep", source_pose="")
    _cln(ep, n)
    export_trajectories([str(ep.root)], tmp_path / "bundle")
    record = json.loads(
        (tmp_path / "bundle" / "episodes" / ep.id / "meta.json").read_text()
    )
    assert record["hand_pose_source"] == "landmarks"
    assert record["human_track"]["status"] == "included"
    assert record["human_track"]["provenance"].startswith("unknown")
    assert record["source_clock"]["available"] is False
    with np.load(
        tmp_path / "bundle" / "episodes" / ep.id / "trajectory.npz", allow_pickle=False
    ) as arrays:
        assert arrays["hand_position_rig"].shape == (n, 3)


def test_malformed_v10_fails_instead_of_dropping_articulation(tmp_path):
    ep, _ = _articulated_episode(tmp_path / "ep", with_source=False)
    with pytest.raises(RuntimeError, match="no episodes could be exported"):
        export_trajectories([str(ep.root)], tmp_path / "bundle")
    manifest = json.loads((tmp_path / "bundle" / "dataset.json").read_text()) if (
        tmp_path / "bundle" / "dataset.json"
    ).exists() else None
    assert manifest is None  # all-rejected export fails without publishing an index


def test_malformed_v10_hand_name_alignment_is_rejected(tmp_path):
    # Four command columns, three declared names: a real alignment failure.
    ep, _ = _articulated_episode(tmp_path / "ep", hand_columns=4,
                                 hand_name_columns=3)
    with pytest.raises(RuntimeError, match="no episodes could be exported"):
        export_trajectories([str(ep.root)], tmp_path / "bundle")


def test_duplicate_joint_names_are_rejected(tmp_path):
    ep, n = _planned_episode(tmp_path / "ep")
    plan = {
        "q": np.zeros((n, 2)),
        "timestamps": np.arange(n, dtype=np.int64),
        "joint_names_json": json.dumps(["same", "same"]),
        "gripper_model": "robotiq_2f_85",
        "gripper_opening": np.zeros(n),
        "config_json": "{}",
        "metrics_json": "{}",
    }
    write_hdf5_archive(ep.plan_h5, plan)
    with pytest.raises(RuntimeError, match="no episodes could be exported"):
        export_trajectories([str(ep.root)], tmp_path / "bundle")


def test_existing_output_is_refused_and_left_untouched(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "keep.txt").write_text("published earlier")
    with pytest.raises(FileExistsError, match="already exists"):
        export_trajectories([str(ep.root)], out)
    assert (out / "keep.txt").read_text() == "published earlier"
    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def test_bundle_is_published_without_staging_leftovers(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    out = export_trajectories([str(ep.root)], tmp_path / "bundle",
                              name="published")
    out = tmp_path / "bundle"
    assert (out / "dataset.json").is_file()
    assert (out / "episodes" / ep.id / "trajectory.npz").is_file()
    assert not list(tmp_path.glob(".bundle.partial-*"))

    from viki.runs import load_run, freshness
    record = json.loads((out / "episodes" / ep.id / "meta.json").read_text())
    run = load_run(ep, "export", record["export_run_id"])
    assert freshness(ep, "export", run["run_id"])["state"] == "current"
    assert run["state"] == "done"
    assert run["outputs"]
    for entry in run["outputs"]:
        path = Path(entry["path"])
        assert path.is_absolute() and path.is_file()
        assert path == out or out in path.parents


def test_published_npz_is_plain_numpy_with_original_timestamps(tmp_path):
    ep, n = _planned_episode(tmp_path / "ep")
    export_trajectories([str(ep.root)], tmp_path / "bundle")
    with np.load(tmp_path / "bundle" / "episodes" / ep.id / "trajectory.npz",
                 allow_pickle=False) as arrays:
        for key in arrays.files:
            assert arrays[key].dtype.hasobject is False
        np.testing.assert_array_equal(arrays["timestamps"],
                                      np.arange(n, dtype=np.int64) * 33333)


def _versioned_plan(ep, plan_id="test"):
    from viki.retarget.plans import register_plan
    from viki.runs import recording
    with recording(ep, "retarget", config={}, inputs=[]) as run:
        staged = run.directory / "plan.h5"
        shutil.copy2(ep.plan_h5, staged)
        run.complete([staged])
    register_plan(ep, plan_id, run.run_id)
    return run.run_id


def test_null_transport_selector_honors_the_configured_plan(tmp_path):
    """HTTP forwards ``plan_id=body.plan`` (None); the config still selects."""
    from viki.workflows import normalize_operation
    ep, _ = _planned_episode(tmp_path / "ep")
    configured = _versioned_plan(ep, "configured")
    active = _versioned_plan(ep, "active")
    assert configured != active
    config = {"out_dir": str(tmp_path / "bundle"), "plan_id": "configured"}

    implicit = normalize_operation(ep, "trajectory_export", config, plan_id=None)
    explicit = normalize_operation(ep, "trajectory_export", config,
                                   plan_id=configured)

    assert implicit["plan"]["run_id"] == configured
    assert explicit["plan"]["run_id"] == configured
    assert implicit["plan"]["requested"] == "configured"
    assert implicit["fingerprint"] == explicit["fingerprint"]


def test_label_change_between_normalize_and_execute_is_rejected(tmp_path):
    from viki.workflows import normalize_operation, execute_operation
    ep, _ = _planned_episode(tmp_path / "ep")
    _versioned_plan(ep)
    request = normalize_operation(ep, "trajectory_export",
                                  {"out_dir": str(tmp_path / "wf-bundle")},
                                  plan_id="test")
    meta = json.loads(ep.meta_path.read_text())
    meta["labels"] = {"task": "a different task"}
    ep.meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="stale or was altered"):
        execute_operation(request)
    assert not (tmp_path / "wf-bundle").exists()


def test_cancel_before_completion_publishes_nothing(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    from viki.runs import execution_hooks

    def veto(run):
        raise KeyboardInterrupt("cancelled")

    with pytest.raises(KeyboardInterrupt):
        with execution_hooks(before_complete=veto):
            export_trajectories([str(ep.root)], tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()
    assert not list(tmp_path.glob(".bundle.partial-*"))


def test_rgb_export_names_exactly_one_episode(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    other, _ = _planned_episode(tmp_path / "other")
    with pytest.raises(ValueError, match="exactly one episode"):
        export_trajectories([str(ep.root), str(other.root)], tmp_path / "bundle",
                            synthesis_run_id="render-run")
    assert not (tmp_path / "bundle").exists()


def test_unknown_render_run_is_refused_before_any_output(tmp_path):
    ep, _ = _planned_episode(tmp_path / "ep")
    with pytest.raises(RuntimeError, match="scene_render run not found"):
        export_trajectories([str(ep.root)], tmp_path / "bundle",
                            synthesis_run_id="20260101T000000-deadbeefcafe")
    assert not (tmp_path / "bundle").exists()
    assert not list(tmp_path.glob(".bundle.partial-*"))


def test_export_episode_is_the_single_episode_public_api(tmp_path):
    from viki.export import export_episode
    ep, n = _planned_episode(tmp_path / "ep")
    out = export_episode(ep.root, tmp_path / "bundle")
    manifest = json.loads((Path(out) / "dataset.json").read_text())
    assert manifest["episode_count"] == 1 and manifest["total_frames"] == n
