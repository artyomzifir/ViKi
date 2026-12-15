"""Focused offline-lane checks. Committed unexecuted (no goose test run).

Covers lane filtering, tears of terminal states for retry, attempt identity and
startup reconciliation limited to the worker's own lane.
"""
import json
import time
from uuid import uuid4
from pathlib import Path

import pytest

from viki.jobs import OfflineJobStore, _job_lane
from viki.runs import atomic_json


def _job(store, kind, *, lane=None, state="queued"):
    job_id = uuid4().hex
    job = {"schema": "viki_offline_job_v1", "id": job_id, "kind": kind,
           "episode": "/tmp/episode", "config": {}, "state": state,
           "created_at": time.time(), "progress": {}, "cancel_requested": False}
    if lane:
        job["lane"] = lane
    atomic_json(store._path(job_id), job)
    return job


def test_legacy_kinds_infer_lane():
    assert _job_lane({"kind": "scene_prepare"}) == "cpu"
    assert _job_lane({"kind": "scene_train"}) == "gpu"
    assert _job_lane({"kind": "anything", "lane": "cpu"}) == "cpu"
    assert _job_lane({"kind": "x", "request": {"lane": "gpu"}}) == "gpu"


def test_worker_lane_filter(tmp_path, monkeypatch):
    from viki import job_resources
    # Dispatch is what this test isolates: give admission a deterministic host
    # with no container ceiling so host load cannot keep scene_train queued.
    monkeypatch.setattr(job_resources, "memory_available_mb", lambda: 65536)
    monkeypatch.setattr(job_resources, "_cgroup_limit_mb", lambda: None)
    store = OfflineJobStore(tmp_path / "queue")
    cpu = _job(store, "scene_prepare", lane="cpu")
    gpu = _job(store, "scene_train", lane="gpu")
    executed = []
    monkeypatch.setattr(store, "_execute", lambda job: executed.append(job["id"]))
    store.work(lane="cpu", once=True)
    assert executed == [cpu["id"]]
    executed.clear()
    store.work(lane="gpu", once=True)
    assert executed == [gpu["id"]]


def test_lane_locks_are_separate(tmp_path):
    store = OfflineJobStore(tmp_path)
    with (tmp_path / ".worker.lock").open("a"):
        pass
    store.work(lane="cpu", once=True)  # must not contend with the GPU lock
    with (tmp_path / ".cpu-worker.lock").open("a"):
        pass


def test_retry_only_terminal_and_never_overwrites(tmp_path):
    store = OfflineJobStore(tmp_path)
    queued = _job(store, "scene_prepare", lane="cpu")
    with pytest.raises(ValueError, match="cannot retry"):
        store.retry(queued["id"])

    failed = _job(store, "scene_prepare", lane="cpu", state="error")
    fresh = store.retry(failed["id"])
    assert fresh["id"] != failed["id"]
    assert fresh["attempt_from"] == failed["id"]
    assert fresh["state"] == "queued"
    assert fresh["config"] == failed["config"]
    assert store.get(failed["id"])["state"] == "error"


def test_retry_keeps_pinned_request_verbatim(tmp_path):
    store = OfflineJobStore(tmp_path)
    request = {"schema": "viki_offline_request_v1", "kind": "replay",
               "lane": "cpu", "episode": "/tmp/ep", "plan": {"requested": "p", "run_id": "r1"}}
    job = _job(store, "replay", state="cancelled")
    value = store.get(job["id"])
    value.update(request=request, lane="cpu")
    atomic_json(store._path(job["id"]), value)
    fresh = store.retry(job["id"])
    assert fresh["request"] == request
    assert fresh["attempt_from"] == job["id"]


def test_reconcile_only_touches_own_lane(tmp_path):
    store = OfflineJobStore(tmp_path)
    cpu_running = _job(store, "scene_prepare", lane="cpu", state="running")
    gpu_running = _job(store, "scene_train", lane="gpu", state="running")
    store.work(lane="cpu", once=True)
    assert store.get(cpu_running["id"])["state"] == "interrupted"
    assert store.get(gpu_running["id"])["state"] == "running"


def test_cancel_refused_after_finalizing(tmp_path):
    store = OfflineJobStore(tmp_path)
    job = _job(store, "scene_prepare", lane="cpu", state="running")
    store._change(job["id"], finalizing=True)
    with pytest.raises(ValueError, match="completion in progress"):
        store.cancel(job["id"])
    value = store.get(job["id"])
    assert value["state"] == "running"
    assert value["cancel_requested"] is False


def test_cancel_accepted_before_completion(tmp_path):
    store = OfflineJobStore(tmp_path)
    job = _job(store, "scene_prepare", lane="cpu", state="running")
    assert store.cancel(job["id"])["cancel_requested"] is True


def test_retry_drops_previous_run_identity(tmp_path):
    store = OfflineJobStore(tmp_path)
    job = _job(store, "scene_prepare", lane="cpu", state="error")
    store._change(job["id"], run_id="20260101T000000-abcdef123456")
    fresh = store.retry(job["id"])
    assert "run_id" not in fresh


def _heartbeat(path, lane, cgroup_mb, updated_at):
    atomic_json(path, {"updated_at": updated_at, "worker_id": f"{lane}-worker",
                       "capabilities": {"lane": lane},
                       "budgets": {"host_available_mb": 60000, "host_headroom_mb": 1024,
                                   "cgroup_limit_mb": cgroup_mb, "promised_ram_mb": 0,
                                   "promised_threads": 0, "cpu_threads": 16,
                                   "gpu_threads": 8, "total_threads": 24,
                                   "reservations": []}})


def test_health_reports_each_worker_container_budget(tmp_path, monkeypatch):
    """The web process' cgroup ceiling must never stand in for a worker's."""
    from viki import job_resources

    class Observer:
        def __init__(self, directory):
            self.directory = Path(directory)

        def snapshot(self):
            return {"host_available_mb": 99999, "host_headroom_mb": 512,
                    "cgroup_limit_mb": 777, "promised_ram_mb": 0,
                    "promised_threads": 0, "cpu_threads": 2, "gpu_threads": 1,
                    "total_threads": 3, "reservations": []}

    monkeypatch.setattr(job_resources, "ResourceAdmission", Observer)
    store = OfflineJobStore(tmp_path / "queue")
    now = time.time()
    _heartbeat(store.directory / "cpu-worker.json", "cpu", 11264, now)
    _heartbeat(store.directory / "worker.json", "gpu", 20480, now)

    lanes = store.health_by_lane()
    assert lanes["cpu"]["online"] is True and lanes["gpu"]["online"] is True
    assert lanes["cpu"]["budgets"]["cgroup_limit_mb"] == 11264
    assert lanes["gpu"]["budgets"]["cgroup_limit_mb"] == 20480
    assert lanes["cpu"]["budgets"]["source"] == "worker"

    legacy = store.health()  # legacy worker.json is the GPU lane's file
    assert legacy["budgets"]["cgroup_limit_mb"] == 20480
    assert legacy["budgets"]["cgroup_limit_mb"] != 777

    # A legacy heartbeat without budgets reports unknown cgroup, not the web
    # container's limit nor an invented worker figure.
    value = json.loads((store.directory / "worker.json").read_text())
    value.pop("budgets")
    atomic_json(store.directory / "worker.json", value)
    missing = store.health()["budgets"]
    assert missing["cgroup_limit_mb"] is None
    assert missing["source"] == "observer"
    assert store.health_by_lane()["gpu"]["budgets"]["cgroup_limit_mb"] is None
