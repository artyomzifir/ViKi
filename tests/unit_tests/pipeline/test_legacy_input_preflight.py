"""Legacy stages must pin the inputs and runtime defaults they actually use."""

import json

import pytest

from viki import config as runtime_config
from viki.episode import new_episode
from viki.workflows import _changed_inputs, execute_operation, normalize_operation


def _episode(tmp_path):
    ep = new_episode(tmp_path)
    ep.meta_path.write_text(json.dumps({"cameras": {}}))
    (ep.raw_dir / "intrinsics.json").write_text(json.dumps({"cam0": {"fx": 500}}))
    (ep.raw_dir / "extrinsics.json").write_text(json.dumps(
        {"cam0": {"rvec": [0.0, 0.0, 0.0], "tvec": [0.0, 0.0, 0.0]}}))
    (ep.raw_dir / "timestamps.json").write_text("[]")
    (ep.raw_dir / "observations.npz").write_bytes(b"observations")
    (ep.raw_dir / "observations_meta.json").write_text("{}")
    ep.rec_npz.write_bytes(b"rec")
    return ep


def _paths(request):
    return {entry["path"]: entry for entry in request["inputs"]}


def test_extract_pins_source_recording_not_derived_sidecars(tmp_path):
    ep = _episode(tmp_path)
    (ep.raw_dir / "joints3d.npz").write_bytes(b"derived")
    request = normalize_operation(ep, "extract", {})
    paths = _paths(request)
    assert "raw/intrinsics.json" in paths
    assert "raw/observations.npz" not in paths
    assert "raw/observations_meta.json" not in paths
    assert "raw/joints3d.npz" not in paths
    assert request["config"]["defaults"]


def test_prepare_pins_recording_intrinsics_and_missing_markers(tmp_path):
    ep = _episode(tmp_path)
    request = normalize_operation(ep, "prepare", {})
    paths = _paths(request)
    assert {"rec.npz", "raw/intrinsics.json", "raw/extrinsics.json",
            "raw/timestamps.json", "raw/observations.npz"} <= set(paths)
    assert "raw/joints3d.npz" not in paths
    assert request["config"]["defaults"]
    # A missing optional input is a descriptor, not an error, and comparing two
    # missing descriptors must not raise on a non-existent hash.
    missing = {"path": "raw/joints3d.npz", "kind": "missing", "sha256": None}
    assert _changed_inputs({"inputs": [missing]}, {"inputs": [missing]}) == []


def test_stale_prepare_intrinsics_reject_execution(tmp_path):
    ep = _episode(tmp_path)
    request = normalize_operation(ep, "prepare", {})
    (ep.raw_dir / "intrinsics.json").write_text(json.dumps({"cam0": {"fx": 501}}))
    with pytest.raises(ValueError, match="stale"):
        execute_operation(request)


def test_changed_worker_default_snapshot_rejects_execution(tmp_path, monkeypatch):
    ep = _episode(tmp_path)
    request = normalize_operation(ep, "prepare", {})
    key = sorted(
        name for name, value in vars(runtime_config).items()
        if name.startswith("PERCEPTION_") and isinstance(
            value, (str, bool, int, float, list, dict, type(None))
        )
    )[0]
    old = getattr(runtime_config, key)
    changed = (not old) if isinstance(old, bool) else (
        old + " changed" if isinstance(old, str) else (
            old + 1 if isinstance(old, (int, float)) else
            old + ["changed"] if isinstance(old, list) else
            {**old, "_changed": True} if isinstance(old, dict) else "changed"
        )
    )
    monkeypatch.setattr(runtime_config, key, changed)
    with pytest.raises(ValueError, match="stale"):
        execute_operation(request)


def test_cloud_pins_raw_inputs_and_runtime_defaults_in_fingerprint(tmp_path):
    ep = _episode(tmp_path)
    request = normalize_operation(ep, "cloud", {})
    paths = _paths(request)
    assert "raw/intrinsics.json" in paths
    assert "raw/observations.npz" not in paths
    assert request["config"]["defaults"]
    assert request["details"] == {}
