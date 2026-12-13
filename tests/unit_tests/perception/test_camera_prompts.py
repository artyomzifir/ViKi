"""Versioned prompt seeds are validated without loading SAM or touching a GPU.

These tests never run the real 4-frame GPU tracking path; that verification is
left to the UI/GPU workflow after a seed is saved.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from viki.contracts import Episode
from viki.perception import (
    CAMERA_PROMPTS_SCHEMA,
    camera_prompts_revision,
    prompt_frame_preview,
    read_camera_prompts_seed,
    save_camera_mask_prompts,
    validate_camera_prompts_seed,
)
from viki.perception.mask_tracking import _load_prompts
from viki.perception.prompts import parse_prompt_objects
from viki.perception.recorded import RecordedSceneReader
from viki.runs import digest


def _episode(tmp_path, frames: int = 4, camera: str = "cam0") -> Episode:
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    shape = (48, 64)
    writer = cv2.VideoWriter(str(raw / f"{camera}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 15,
                             (shape[1], shape[0]))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((shape[0], shape[1], 3), 40 + index, np.uint8))
    writer.release()
    K = {"fx": 60.0, "fy": 60.0, "cx": 32.0, "cy": 24.0}
    (raw / "intrinsics.json").write_text(json.dumps({camera: {"color": K, "depth": K}}))
    (raw / "extrinsics.json").write_text(json.dumps(
        {camera: {"rvec": [0.0, 0.0, 0.0], "tvec": [0.0, 0.0, 1.0]}}))
    (raw / "timestamps.json").write_text(json.dumps(
        [{"sync_us": i * 66_000} for i in range(frames)]))
    (tmp_path / "meta.json").write_text(json.dumps(
        {"coordinate_frame": "rig", "cameras": {camera: {}}}))
    return Episode(root=tmp_path)


def _tracking_view(ep, camera="cam0"):
    with RecordedSceneReader(ep, (camera,)) as reader:
        frames = int(reader.frame_count(camera))
        stamps, first = [], None
        K = T = None
        for index in range(frames):
            frame = reader.read(camera, index, max_width=640)
            stamps.append(int(frame.timestamp_us))
            if first is None:
                first = np.ascontiguousarray(frame.rgb)
                K = np.asarray(frame.K, dtype=float)
                T = np.asarray(frame.T_world_camera, dtype=float)
        import hashlib
        return frames, stamps, K, T, hashlib.sha256(first.tobytes()).hexdigest()


def test_pure_parser_rejects_out_of_bounds_and_role_mismatch():
    good = {"1": {"box": [2, 3, 20, 30]}}
    assert parse_prompt_objects(good, [1], 64, 48)[1]["box"] == [2, 3, 20, 30]
    with pytest.raises(ValueError, match="outside"):
        parse_prompt_objects({"1": {"box": [2, 3, 65, 30]}}, [1], 64, 48)
    with pytest.raises(ValueError, match="exactly cover"):
        parse_prompt_objects({"1": {"box": [2, 3, 20, 30]}}, [1, 2], 64, 48)


def test_save_is_versioned_and_bound_to_frame_zero(tmp_path):
    ep = _episode(tmp_path)
    prompts = {"1": {"box": [2, 3, 20, 30]},
               "7": {"points": [[10, 12]], "labels": [1]}}
    first = save_camera_mask_prompts(ep, camera="cam0", person_ids=[1],
                                     object_ids=[7], prompts=prompts)
    second = save_camera_mask_prompts(ep, camera="cam0", person_ids=[1],
                                      object_ids=[7], prompts=prompts)
    assert first["run_id"] != second["run_id"]  # no overwrite
    seed = read_camera_prompts_seed(first["prompts_json"])
    assert seed["schema"] == CAMERA_PROMPTS_SCHEMA
    assert seed["roles"] == {"1": "person", "7": "object"}
    assert seed["source"]["first_rgb_sha256"]
    assert seed["source"]["source_clock_sha256"] == digest(
        [entry["sync_us"] for entry in json.loads(
            (ep.raw_dir / "timestamps.json").read_text())][:4])
    assert camera_prompts_revision(ep, first["run_id"])["metadata"]["prompts"] == seed["prompts"]

    frames, stamps, K, T, first_hash = _tracking_view(ep)
    normalized = validate_camera_prompts_seed(
        seed, declared=[1, 7], camera="cam0", frames=frames, timestamps=stamps,
        world="rig", K=K, T=T, first_rgb_sha256=first_hash,
        width=seed["width"], height=seed["height"])
    assert normalized[1]["box"] == [2, 3, 20, 30]
    assert normalized[7]["points"] == [[10, 12]]


def test_tampered_seed_is_rejected_before_any_model(tmp_path):
    ep = _episode(tmp_path)
    saved = save_camera_mask_prompts(ep, camera="cam0", person_ids=[1],
                                     object_ids=[], prompts={"1": {"box": [1, 1, 10, 10]}})
    seed = read_camera_prompts_seed(saved["prompts_json"])
    frames, stamps, K, T, first_hash = _tracking_view(ep)

    bad = json.loads(json.dumps(seed))
    bad["source"]["first_rgb_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="first RGB"):
        validate_camera_prompts_seed(
            bad, declared=[1], camera="cam0", frames=frames, timestamps=stamps,
            world="rig", K=K, T=T, first_rgb_sha256=first_hash,
            width=seed["width"], height=seed["height"])

    bad = json.loads(json.dumps(seed))
    bad["source"]["source_clock_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="clock"):
        validate_camera_prompts_seed(
            bad, declared=[1], camera="cam0", frames=frames, timestamps=stamps,
            world="rig", K=K, T=T, first_rgb_sha256=first_hash,
            width=seed["width"], height=seed["height"])


def test_tracking_loader_accepts_bound_seed_and_flags_legacy_lineage(tmp_path):
    ep = _episode(tmp_path)
    saved = save_camera_mask_prompts(ep, camera="cam0", person_ids=[1],
                                     object_ids=[], prompts={"1": {"box": [1, 1, 10, 10]}})
    frames, stamps, K, T, first_hash = _tracking_view(ep)
    width = height = None
    with RecordedSceneReader(ep, ("cam0",)) as reader:
        frame = reader.read("cam0", 0)
        height, width = frame.rgb.shape[:2]
    normalized, record = _load_prompts(
        ep.root / "intermediates" / "runs" / "camera_prompts" / saved["run_id"]
        / "camera_prompts.json",
        [1], width, height, camera="cam0", frames=frames, timestamps=stamps,
        world="rig", K=K, T=T, first_rgb_sha256=first_hash)
    assert normalized[1]["box"] == [1, 1, 10, 10]
    assert record["kind"] == "camera_prompts_seed"
    assert record["lineage"] == "source_rgb_frame0_bound"

    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"1": {"box": [1, 1, 10, 10]}}))
    normalized, record = _load_prompts(
        legacy, [1], width, height, camera="cam0", frames=frames,
        timestamps=stamps, world="rig", K=K, T=T, first_rgb_sha256=first_hash)
    assert normalized[1]["box"] == [1, 1, 10, 10]
    assert record["kind"] == "prompts_json"
    assert record["lineage"] == "unknown"


def test_preview_uses_frame_zero_and_existing_jpeg_encoder(tmp_path):
    ep = _episode(tmp_path)
    data, metadata = prompt_frame_preview(ep, "cam0", max_width=32)
    assert data[:2] == b"\xff\xd8"
    assert metadata["width"] == 32
    assert metadata["frame"] == 0
    assert metadata["frames"] == 4
    assert metadata["first_rgb_sha256"]
