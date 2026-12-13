"""Focused admission checks. Committed unexecuted (no goose test run)."""
import json

from viki import job_resources
from viki.job_resources import ResourceAdmission, job_hint


def _admission(tmp_path, monkeypatch, available=4096, headroom=1024):
    monkeypatch.setattr(job_resources, "memory_available_mb", lambda: available)
    return ResourceAdmission(tmp_path / "queue", headroom_mb=headroom,
                             cpu_threads=8, gpu_threads=8)


def test_hints_are_conservative():
    assert job_hint("scene_train")[0] >= 16384
    assert job_hint("retarget")[0] >= 1024
    assert job_hint("unknown-kind") == (job_resources.DEFAULT_RAM_MB,
                                        job_resources.DEFAULT_THREADS)


def test_claim_release_and_lane_separation(tmp_path, monkeypatch):
    admission = _admission(tmp_path, monkeypatch)
    ok, reason = admission.claim("cpu", "w1", "prepare")
    assert ok and reason is None
    # The other lane's promise is subtracted, so the same job no longer fits.
    ok, reason = admission.claim("gpu", "g2", "prepare")
    assert not ok and "unclaimed" in reason
    admission.release("cpu", "w1")
    ok, _ = admission.claim("gpu", "g2", "prepare")
    assert ok
    admission.release("gpu", "g2")


def test_oversize_job_gets_clear_reason(tmp_path, monkeypatch):
    admission = _admission(tmp_path, monkeypatch, available=8192, headroom=4096)
    ok, reason = admission.claim("gpu", "g1", "scene_train")
    assert not ok
    assert "needs 20480 MB" in reason
    saved = json.loads((tmp_path / "queue" / ".resource-reservations.json")
                       .read_text()) if (tmp_path / "queue" / ".resource-reservations.json").is_file() else {}
    assert saved == {}


def test_thread_cap_blocks_second_job(tmp_path, monkeypatch):
    admission = _admission(tmp_path, monkeypatch)
    assert admission.claim("cpu", "w1", "scene_train")[0]  # 8 of 8 threads
    ok, reason = admission.claim("cpu", "w1", "prepare")
    assert not ok and "threads" in reason
    admission.release("cpu", "w1")


def test_crashed_worker_reservation_is_dropped_on_next_claim(tmp_path, monkeypatch):
    admission = _admission(tmp_path, monkeypatch)
    assert admission.claim("cpu", "crashed", "prepare")[0]
    assert admission.claim("cpu", "replacement", "prepare")[0]
    snapshot = admission.snapshot()
    assert list(snapshot["reservations"]["cpu"]) == ["replacement"]
    admission.release("cpu", "replacement")


def test_container_total_limit_is_checked_separately(tmp_path, monkeypatch):
    monkeypatch.setattr(job_resources, "memory_available_mb", lambda: 20000)
    monkeypatch.setattr(job_resources, "_cgroup_limit_mb", lambda: 8192)
    admission = ResourceAdmission(tmp_path / "queue", headroom_mb=4096,
                                  cpu_threads=16, gpu_threads=16,
                                  total_threads=24)
    job = {"kind": "background_restore",
           "request": {"config": {"backend": "flux_klein"}}}
    ok, reason = admission.claim("gpu", "g", job)
    assert not ok and "container limit" in reason


def test_backend_and_frame_scaled_footprints(tmp_path):
    timestamps = tmp_path / "timestamps.json"
    timestamps.write_text(json.dumps([{"t": 0}, {"t": 1}, {"t": 2}, {"t": 3}]))
    short = {"kind": "mask_track",
             "request": {"inputs": [{"name": "source:timestamps",
                                     "path": str(timestamps)}]}}
    assert job_hint("mask_track", short)[0] == 3072
    lama = {"kind": "background_restore",
            "request": {"config": {"backend": "lama"}}}
    flux = {"kind": "background_restore",
            "request": {"config": {"backend": "flux_klein"}}}
    assert job_hint("background_restore", lama)[0] == 3072
    assert job_hint("background_restore", flux)[0] == 16384
