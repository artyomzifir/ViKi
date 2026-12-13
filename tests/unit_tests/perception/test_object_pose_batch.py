"""ObjectPoseBatch: supplied archives and native object-model tracks."""
import hashlib

import numpy as np
import pytest

from viki.contracts import ObjectPoseBatch, RecordedObjectTrack
from viki.perception import object_tracks
from viki.perception.object_tracks import load_object_pose_batch


def _rigid(translation):
    matrix = np.eye(4)
    matrix[:3, 3] = np.asarray(translation, float)
    return matrix


def _supplied_archive(path, times=(10, 20, 30), ids=("a", "b", "c")):
    count, columns = len(times), len(ids)
    poses = np.zeros((count, columns, 4, 4))
    for t in range(count):
        for j in range(columns):
            poses[t, j] = _rigid((j, t, 0.5))
    valid = np.ones((count, columns), dtype=bool)
    valid[1, 2] = False
    poses[1, 2] = np.nan
    np.savez(
        path,
        poses_world=poses,
        object_ids=np.asarray(ids),
        valid=valid,
        timestamps_us=np.asarray(times, np.int64),
        world_frame=np.asarray("supplied_world"),
    )
    return poses, valid


def _track(object_id, times, rotations, provenance, frame="recorded_world"):
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = np.arange(len(times))[:, None]
    return RecordedObjectTrack(
        object_id,
        f"object_{object_id}",
        frame,
        np.asarray(times, np.int64),
        poses,
        np.asarray([0.9, 0.4, 0.95][: len(times)], np.float32),
        np.zeros(len(times), bool),
        np.zeros((6, 3), np.float32),
        provenance,
    )


def _identity(count):
    rotations = np.tile(np.eye(3), (count, 1, 1))
    return rotations


def test_supplied_batch_keeps_values_clock_and_caller_order(tmp_path):
    path = tmp_path / "track.npz"
    poses, valid = _supplied_archive(path)
    batch = load_object_pose_batch(
        None,
        tracks_path=path,
        object_ids=("c", "a"),
        pose_provenance={"dataset": "benchmark_x", "method": "external_pose"},
    )
    assert isinstance(batch, ObjectPoseBatch)
    assert batch.object_ids == ("c", "a")
    assert batch.coordinate_frame == "supplied_world"
    np.testing.assert_array_equal(batch.timestamps_us, [10, 20, 30])
    np.testing.assert_array_equal(batch.valid, valid[:, [2, 0]])
    np.testing.assert_array_equal(batch.poses_world, poses[:, [2, 0]])
    assert batch.provenance["source_kind"] == "supplied"
    assert batch.provenance["pose_provenance"] == {
        "dataset": "benchmark_x",
        "method": "external_pose",
    }
    assert batch.provenance["selected_object_ids"] == ["c", "a"]
    assert batch.provenance["input"]["sha256"] == hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    assert "confidence" not in batch.provenance
    assert batch.provenance["pose_estimated_by_this_call"] is False
    with pytest.raises(ValueError):
        batch.poses_world[0, 0, 0, 0] = 9.0
    with pytest.raises(ValueError):
        batch.timestamps_us[0] = 9


def test_supplied_batch_requires_explicit_declaration(tmp_path):
    path = tmp_path / "track.npz"
    _supplied_archive(path)
    with pytest.raises(ValueError, match="pose_provenance"):
        load_object_pose_batch(None, tracks_path=path)
    with pytest.raises(ValueError, match="pose_provenance"):
        load_object_pose_batch(None, tracks_path=path, pose_provenance="")
    declared = load_object_pose_batch(None, tracks_path=path, pose_provenance="sensor")
    assert declared.provenance["pose_provenance"] == "sensor"


def test_supplied_batch_rejects_bad_selection_and_missing_keys(tmp_path):
    path = tmp_path / "track.npz"
    _supplied_archive(path)
    with pytest.raises(ValueError, match="single string"):
        load_object_pose_batch(
            None, tracks_path=path, object_ids="a", pose_provenance="sensor"
        )
    with pytest.raises(ValueError, match="unknown object ID"):
        load_object_pose_batch(
            None, tracks_path=path, object_ids=("z",), pose_provenance="sensor"
        )
    with pytest.raises(ValueError, match="unique"):
        load_object_pose_batch(
            None, tracks_path=path, object_ids=("a", "a"), pose_provenance="sensor"
        )
    broken = tmp_path / "broken.npz"
    np.savez(broken, poses_world=np.zeros((1, 1, 4, 4)), timestamps_us=[1])
    with pytest.raises(ValueError, match="lacks keys"):
        load_object_pose_batch(
            None, tracks_path=broken, pose_provenance="sensor"
        )
    with pytest.raises(ValueError, match="does not exist"):
        load_object_pose_batch(
            None, tracks_path=tmp_path / "absent.npz", pose_provenance="sensor"
        )


def test_native_batch_preserves_upstream_provenance_and_unknown_pose_source(
    monkeypatch,
):
    times = np.asarray([100, 150, 200], np.int64)
    upstream_a = {"stage": {"state": "current"}, "recording_prior": {"k": 1}}
    upstream_b = {"stage": {"state": "current"}, "model_metrics": {"iou": 0.8}}
    tracks = {
        7: _track(7, times, _identity(3), upstream_a),
        9: _track(9, times, _identity(3), upstream_b),
    }
    monkeypatch.setattr(
        object_tracks,
        "inspect_object_tracks",
        lambda ep: {
            "available": True,
            "objects": [{"object_id": 7}, {"object_id": 9}],
        },
    )
    monkeypatch.setattr(
        object_tracks, "load_recorded_object_track", lambda ep, oid: tracks[oid]
    )
    batch = load_object_pose_batch(object(), object_ids=(9, 7))
    assert batch.object_ids == ("9", "7")
    np.testing.assert_array_equal(batch.timestamps_us, times)
    assert batch.coordinate_frame == "recorded_world"
    # upstream confidence is 0.9 / 0.4 / 0.95 in that order.
    np.testing.assert_array_equal(batch.valid, [[True, True], [False, False],
                                                [True, True]])
    assert batch.provenance["source_kind"] == "native_object_models"
    assert batch.provenance["pose_source"] == "unknown"
    assert batch.provenance["pose_source_documented_upstream"] is False
    assert batch.provenance["pose_estimated_by_this_call"] is False
    assert [entry["object_id"] for entry in batch.provenance["inputs"]] == [9, 7]
    assert [dict(entry["provenance"]) for entry in batch.provenance["inputs"]] == [
        upstream_b,
        upstream_a,
    ]
    assert "confidence" not in batch.provenance
    # input arrays are not shared with the upstream DTOs
    assert not np.shares_memory(batch.poses_world, tracks[9].T_world_object)


def test_native_batch_reports_documented_pose_source(monkeypatch):
    times = np.asarray([1, 2], np.int64)
    tracks = {
        1: _track(1, times, _identity(2), {"pose_source": "scene/optical_flow"}),
    }
    monkeypatch.setattr(
        object_tracks,
        "inspect_object_tracks",
        lambda ep: {"available": True, "objects": [{"object_id": 1}]},
    )
    monkeypatch.setattr(
        object_tracks, "load_recorded_object_track", lambda ep, oid: tracks[oid]
    )
    batch = load_object_pose_batch(object())
    assert batch.provenance["pose_source"] == "scene/optical_flow"
    assert batch.provenance["pose_source_documented_upstream"] is True


def test_native_batch_rejects_clock_and_frame_mismatch(monkeypatch):
    tracks = {
        1: _track(1, [1, 2], _identity(2), {}),
        2: _track(2, [1, 3], _identity(2), {}),
        3: _track(3, [1, 2], _identity(2), {}, frame="other_world"),
    }
    objects = [{"object_id": 1}, {"object_id": 2}, {"object_id": 3}]
    monkeypatch.setattr(
        object_tracks,
        "inspect_object_tracks",
        lambda ep: {"available": True, "objects": objects},
    )
    monkeypatch.setattr(
        object_tracks, "load_recorded_object_track", lambda ep, oid: tracks[oid]
    )
    with pytest.raises(ValueError, match="different clocks"):
        load_object_pose_batch(object(), object_ids=(1, 2))
    with pytest.raises(ValueError, match="different world frames"):
        load_object_pose_batch(object(), object_ids=(1, 3))


def test_native_batch_rejects_unavailable_models_and_supplied_declaration(
    monkeypatch,
):
    monkeypatch.setattr(
        object_tracks,
        "inspect_object_tracks",
        lambda ep: {"available": False, "reason": "no models"},
    )
    with pytest.raises(ValueError, match="no models"):
        load_object_pose_batch(object())
    with pytest.raises(ValueError, match="pose_provenance"):
        load_object_pose_batch(object(), pose_provenance="sensor")


def test_batch_contract_rejects_non_rigid_and_misaligned_input():
    times = np.asarray([1, 2], np.int64)
    poses = np.tile(np.eye(4), (2, 1, 1, 1))
    valid = np.ones((2, 1), bool)
    batch = ObjectPoseBatch(times, ("a",), poses, valid, "w", {})
    assert batch.object_ids == ("a",)
    poses[0, 0, 0, 0] = 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        ObjectPoseBatch(times, ("a",), poses, valid, "w", {})
    with pytest.raises(ValueError, match="strictly increasing"):
        ObjectPoseBatch(np.asarray([2, 1]), ("a",), np.tile(np.eye(4), (2, 1, 1, 1)),
                        valid, "w", {})
    with pytest.raises(ValueError, match="valid must have shape"):
        ObjectPoseBatch(times, ("a",), np.tile(np.eye(4), (2, 1, 1, 1)),
                        np.ones((2, 2), bool), "w", {})
    with pytest.raises(ValueError, match="floating point"):
        ObjectPoseBatch(np.asarray([1.0, 2.0]), ("a",),
                        np.tile(np.eye(4), (2, 1, 1, 1)), valid, "w", {})
