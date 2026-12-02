"""Multiple robots, revisions and their sidecars stay separate in one episode."""

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from viki.episode import new_episode, mark_stage, read_status, stage_done
from viki.retarget import retarget_episode, list_plans, plan_episode, select_plan, write_hdf5_archive
from viki.runs import recording, freshness


@pytest.fixture
def planned(tmp_path, monkeypatch):
    ep = new_episode(tmp_path / "episodes")
    np.savez(ep.cln_npz, positions=np.zeros((3, 3)), rotations=np.tile(np.eye(3), (3, 1, 1)),
             valid=np.ones(3, bool))

    def fake_ik(selected, robot=None, *, _cfg, **_kwargs):
        write_hdf5_archive(selected.plan_h5, {
            "q": np.full((3, 6), 10 if _cfg.robot == "ur10" else 5),
            "robot": _cfg.robot, "robot_key": _cfg.robot,
            "metrics_json": "{}", "source_pose": "landmarks",
        })
        mark_stage(selected, "retarget", robot=_cfg.robot)
        return str(selected.plan_h5)

    monkeypatch.setattr("viki.retarget.run._retarget_episode", fake_ik)
    return ep


def _retarget(ep, robot="ur10", **kwargs):
    return Path(retarget_episode(ep, robot, options={"object_grasp": False}, **kwargs))


def test_robots_and_revisions_are_retained_and_selection_is_explicit(planned):
    ep = planned
    first = _retarget(ep, "ur10")
    original_bytes = first.read_bytes()
    second = _retarget(ep, "ur5")
    third = _retarget(ep, "ur10")
    assert len({first, second, third}) == 3
    assert first.read_bytes() == original_bytes
    assert ep.plan_h5.resolve() == third
    assert len(list_plans(ep)) == 3
    selected = select_plan(ep, "ur5-robotiq_2f85")
    assert selected.plan_h5 == second
    assert ep.plan_h5.resolve() == second
    assert read_status(ep)["stages"]["retarget"]["robot"] == "ur5"
    assert plan_episode(ep, first.parent.name).plan_h5 == first
    select_plan(ep, first.parent.name)
    assert ep.plan_h5.resolve() == first


def test_rerun_checks_the_requested_robot_and_configuration(planned):
    ep = planned
    _retarget(ep)
    assert retarget_episode.is_current(ep, "ur10", options={"object_grasp": False})
    assert not retarget_episode.is_current(ep, "ur5", options={"object_grasp": False})
    assert not retarget_episode.is_current(ep, "ur10", options={"object_grasp": False, "base_position": [1, 0, 0]})
    ep.cln_npz.write_bytes(b"changed source")
    assert not retarget_episode.is_current(ep, "ur10", options={"object_grasp": False})


def test_sidecars_and_completion_belong_to_the_selected_plan(planned):
    ep = planned
    first = _retarget(ep, "ur10")
    selected = plan_episode(ep)
    with recording(selected, "replay", config={}, inputs=[first], dependencies=["retarget"]) as run:
        selected.replay_h5.write_bytes(b"ur10-only")
        run.complete([selected.replay_h5])
    selected.object_relative_npz.write_bytes(b"ur10-relative")
    mark_stage(selected, "object_relative")
    _retarget(ep, "ur5")
    assert not ep.replay_h5.exists()
    assert not stage_done(ep, "replay")
    assert not ep.object_relative_npz.exists()
    select_plan(ep, first.parent.name)
    assert ep.replay_h5.read_bytes() == b"ur10-only"
    assert stage_done(ep, "replay")
    assert ep.object_relative_npz.read_bytes() == b"ur10-relative"


def test_failed_plan_does_not_replace_selected_plan(planned, monkeypatch):
    ep = planned
    first = _retarget(ep)

    def broken(*args, **kwargs):
        raise ValueError("infeasible")

    monkeypatch.setattr("viki.retarget.run._retarget_episode", broken)
    with pytest.raises(ValueError, match="infeasible"):
        _retarget(ep, "ur5")
    assert ep.plan_h5.resolve() == first
    assert len(list_plans(ep)) == 1
    attempts = [json.loads(p.read_text()) for p in (ep.intermediates_dir / "runs" / "retarget").glob("*/manifest.json")]
    assert {r["state"] for r in attempts} == {"done", "error"}


def test_legacy_plan_and_sidecars_survive_first_named_run(planned):
    ep = planned
    ep.plan_h5.write_bytes(b"original-plan")
    ep.replay_h5.write_bytes(b"original-dryrun")
    ep.object_relative_npz.parent.mkdir(parents=True, exist_ok=True)
    ep.object_relative_npz.write_bytes(b"original-relative")
    mark_stage(ep, "retarget", robot="old")
    mark_stage(ep, "replay")
    _retarget(ep)
    select_plan(ep, "legacy")
    assert ep.plan_h5.read_bytes() == b"original-plan"
    assert ep.replay_h5.read_bytes() == b"original-dryrun"
    assert ep.object_relative_npz.read_bytes() == b"original-relative"
    assert next(p for p in list_plans(ep) if p["plan_id"] == "legacy")["state"] == "unknown"


def test_export_uses_requested_plan_and_rejects_changed_inputs(planned, tmp_path):
    from viki.export import export_trajectories
    ep = planned
    first = _retarget(ep, "ur10")
    _retarget(ep, "ur5")
    destination = tmp_path / "bundle"
    export_trajectories([ep.root], destination, plan_id=first.parent.name)
    record = json.loads((destination / "episodes" / ep.id / "meta.json").read_text())
    assert record["robot_key"] == "ur10"
    assert record["plan_run_id"] == first.parent.name
    assert record["provenance"]["retarget"]["state"] == "current"
    with np.load(destination / "episodes" / ep.id / "trajectory.npz") as arrays:
        np.testing.assert_array_equal(arrays["q"], 10)
    assert list((destination / "episodes" / ep.id / "provenance").glob("retarget-*.json"))
    ep.cln_npz.write_bytes(b"different hand track")
    assert freshness(ep, "retarget", first.parent.name)["state"] == "stale"
    with pytest.raises(ValueError, match="stale"):
        plan_episode(ep, first.parent.name, require_current=True)
    with pytest.raises(RuntimeError, match="no episodes could be exported"):
        export_trajectories([ep.root], tmp_path / "stale-bundle", plan_id=first.parent.name)


def test_clearing_completion_cannot_bypass_named_plan_input_checks(planned):
    from viki.episode import clear_stage
    from viki.runs import stage_provenance
    ep = planned
    first = _retarget(ep)
    clear_stage(ep, "retarget")
    ep.cln_npz.write_bytes(b"changed")
    assert stage_provenance(ep, "retarget")["state"] == "stale"
    with pytest.raises(ValueError, match="stale"):
        plan_episode(ep, first.parent.name, require_current=True)


@pytest.mark.parametrize("name", ["../escape", "/tmp/escape", "a/b", "", ".", "a\\b"])
def test_invalid_plan_names_do_not_create_outputs(planned, name):
    with pytest.raises(ValueError, match="plan"):
        _retarget(planned, plan_id=name)


def test_plan_api_lists_and_selects_saved_runs(planned, monkeypatch):
    from viki.server.routes.pipeline import episode_plans, episode_select_plan, _PlanSelection
    first = _retarget(planned, "ur10")
    _retarget(planned, "ur5")
    monkeypatch.setattr("viki.server.routes.pipeline._episode", lambda _: planned)
    assert len(asyncio.run(episode_plans(planned.id))["plans"]) == 2
    response = asyncio.run(episode_select_plan(planned.id, _PlanSelection(plan_id=first.parent.name)))
    assert next(p for p in response["plans"] if p["active"])["run_id"] == first.parent.name
