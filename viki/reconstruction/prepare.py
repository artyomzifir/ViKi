"""Prepare bounded, metric reconstruction inputs, with explicit readiness.

This stage initializes geometry; it does not claim a trained or human-free GS.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re

import cv2
import numpy as np

from viki.contracts import Episode, ScenePreparationConfig
from viki.perception import RecordedSceneReader
from viki.runs import recording, raw_inputs, atomic_json, freshness, code_identity, runtime_versions, digest


def validate_preparation_config(cfg):
    if (not isinstance(cfg.cameras, (tuple, list)) or len(cfg.cameras) > 64
            or any(not isinstance(c, str) for c in cfg.cameras)
            or len(set(cfg.cameras)) != len(cfg.cameras)):
        raise ValueError("cameras must contain at most 64 unique camera IDs")
    for name, lo, hi in (("max_frames", 0, 10000000), ("max_width", 32, 4096),
                         ("seed_every", 1, 10000000), ("point_stride", 1, 64), ("max_points", 100, 1000000)):
        value = getattr(cfg, name)
        if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
            raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    if not np.isfinite(cfg.voxel_m) or not 0.0001 <= cfg.voxel_m <= 1:
        raise ValueError("voxel_m must be between 0.0001 and 1 metre")


def reconstruction_artifact(ep: Episode, run_id: str, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("invalid reconstruction run ID")
    candidates = [ep.intermediates_dir / "runs" / stage / run_id
                  for stage in ("reconstruction", "scene_clean", "scene_train", "scene_eval")]
    directory = next((p for p in candidates if (p / "manifest.json").is_file()), candidates[0])
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("artifact escapes reconstruction run")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["state"] != "done":
        raise ValueError("reconstruction inputs are not complete")
    if not path.is_file():
        raise FileNotFoundError(name)
    return path


def list_reconstructions(ep: Episode):
    results = []
    manifests = [p for stage in ("reconstruction", "scene_clean", "scene_train")
                 for p in (ep.intermediates_dir / "runs" / stage).glob("*/manifest.json")]
    for manifest in sorted(manifests, key=lambda p:p.parent.name, reverse=True):
        value = json.loads(manifest.read_text())
        stage = manifest.parent.parent.name
        results.append({"run_id": value["run_id"], "stage": stage, "state": value["state"],
                        "config": value["config"], "created_at": value["created_at"],
                        "metrics": value.get("metrics"), "error": value.get("error"),
                        "freshness": freshness(ep, stage, value["run_id"])})
    return results


def _points(frame, stride):
    depth = frame.depth_m[::stride, ::stride]
    yy, xx = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    xyz = np.column_stack(((xx[valid]*stride-frame.K[0, 2])*z/frame.K[0, 0],
                           (yy[valid]*stride-frame.K[1, 2])*z/frame.K[1, 1], z))
    xyz = xyz @ frame.T_world_camera[:3, :3].T + frame.T_world_camera[:3, 3]
    return xyz.astype(np.float32), frame.rgb[::stride, ::stride][valid]


def _voxel(xyz, rgb, leaf, limit):
    _, index = np.unique(np.floor(xyz / leaf).astype(np.int64), axis=0, return_index=True)
    index.sort()
    if len(index) > limit:
        index = index[np.linspace(0, len(index)-1, limit, dtype=int)]
    return xyz[index], rgb[index]


def _ply(path, xyz, rgb):
    values = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                       ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, key in enumerate(("x", "y", "z")):
        values[key] = xyz[:, i]
    for i, key in enumerate(("red", "green", "blue")):
        values[key] = rgb[:, i]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(values.tobytes())


def _gaussian_ply(path, xyz, rgb, voxel_m):
    """Standard 3DGS encoding of depth seeds, explicitly NOT a trained model."""
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
             "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    values = np.zeros(len(xyz), dtype=[(n, "<f4") for n in names])
    for i, n in enumerate(("x", "y", "z")):
        values[n] = xyz[:, i]
        values[f"f_dc_{i}"] = (rgb[:, i]/255. - .5) / .28209479177387814
        values[f"scale_{i}"] = np.log(voxel_m * .5)
    values["opacity"] = np.log(.8/.2)
    values["rot_0"] = 1
    with path.open("wb") as stream:
        stream.write((f"ply\nformat binary_little_endian 1.0\ncomment untrained measured RGB-D initialization\nelement vertex {len(xyz)}\n" +
                     "".join(f"property float {n}\n" for n in names) + "end_header\n").encode("ascii"))
        stream.write(values.tobytes())


def prepare_scene_inputs(ep: Episode, cfg: ScenePreparationConfig | None = None, *, report=None, force=False):
    cfg = cfg or ScenePreparationConfig()
    validate_preparation_config(cfg)
    emit = report or (lambda **_: None)
    if not force:
        for manifest in sorted((ep.intermediates_dir / "runs/reconstruction").glob("*/manifest.json"), reverse=True):
            previous = json.loads(manifest.read_text())
            if (previous["state"] == "done" and digest(previous["config"]) == digest(asdict(cfg))
                    and previous["code"] == code_identity() and previous["runtime"] == runtime_versions()
                    and freshness(ep, "reconstruction", previous["run_id"])["state"] == "current"):
                emit(stage="cached", run_id=previous["run_id"])
                return {"run_id": previous["run_id"], "path": str(manifest.parent), "metrics": previous["metrics"], "reused": True}
    with RecordedSceneReader(ep, cfg.cameras) as reader:
        inspection = reader.inspect()
        if not inspection["ready"]:
            raise ValueError(f"recording needs calibrated RGB-D: {inspection}")
        inputs = raw_inputs(ep)
        inputs[0]["json_fields"] += ["coordinate_frame", "depth_aligned_to_color"]
        with recording(ep, "reconstruction", config=asdict(cfg), inputs=inputs) as run:
            directory = run.directory
            (directory / "observations").mkdir()
            (directory / "previews").mkdir()
            atomic_json(directory / "inputs.json", inspection)
            xyz, rgb = np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
            observations, cameras = [], []
            total = sum(min(c["frames"], cfg.max_frames or c["frames"]) for c in inspection["cameras"])
            for camera in reader.camera_ids:
                count = reader.frame_count(camera)
                indices = np.unique(np.linspace(0, count-1, min(count, cfg.max_frames or count), dtype=int))
                for index in indices:
                    emit(stage="prepare_rgbd", camera=camera, frame=len(observations), total=total)
                    frame = reader.read(camera, int(index), max_width=cfg.max_width)
                    stem = f"{camera}-{index:06d}"
                    relative = f"observations/{stem}.npz"
                    np.savez_compressed(directory / relative, rgb=frame.rgb, depth_m=frame.depth_m,
                                        depth_valid=frame.depth_valid, K=frame.K,
                                        T_world_camera=frame.T_world_camera, timestamp_us=frame.timestamp_us)
                    observations.append({"camera": camera, "frame": int(index), "path": relative,
                                         "timestamp_us": frame.timestamp_us,
                                         "registration": frame.registration,
                                         "depth_valid_fraction": float(frame.depth_valid.mean())})
                    if index % cfg.seed_every == 0:
                        points, colors = _points(frame, cfg.point_stride)
                        xyz, rgb = _voxel(np.concatenate((xyz, points)), np.concatenate((rgb, colors)), cfg.voxel_m, cfg.max_points)
                    if index == indices[0]:
                        if not cv2.imwrite(str(directory / f"previews/{camera}.jpg"), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)):
                            raise OSError("cannot write RGB preview")
                        cameras.append({"id": camera, "width": frame.rgb.shape[1], "height": frame.rgb.shape[0],
                                        "K": frame.K.tolist(), "T_world_camera": frame.T_world_camera.tolist()})
            if not len(xyz):
                raise ValueError("no valid measured depth points in sampled frames")
            _ply(directory / "seed.ply", xyz, rgb)
            _gaussian_ply(directory / "gaussians_init.ply", xyz, rgb, cfg.voxel_m)
            metrics = {"observations": len(observations), "seed_points": len(xyz),
                       "depth_valid_fraction": float(np.mean([o["depth_valid_fraction"] for o in observations])),
                       "asset_kind": "measured_rgbd_initialization", "human_removed": False,
                       "trained_gaussians": False, "synthesis_ready": False}
            atomic_json(directory / "scene.json", {"schema": "viki_reconstruction_inputs_v1",
                        "run_id": run.run_id, "coordinate_frame": reader.coordinate_frame,
                        "units": "metres", "camera_convention": "opencv", "depth_convention": "optical_axis_z",
                        "observations": observations, "cameras": cameras, "metrics": metrics,
                        "gaussian_seed": "gaussians_init.ply",
                        "bounds": {"min": xyz.min(0).tolist(), "max": xyz.max(0).tolist()},
                        "pending": ["human_and_dynamic_masks", "restoration", "gaussian_training", "object_assets"]})
            run.complete([directory / name for name in ("inputs.json", "scene.json", "seed.ply", "gaussians_init.ply", "observations", "previews")], metrics=metrics)
            emit(stage="done", frame=total, total=total)
            return {"run_id": run.run_id, "path": str(directory), "metrics": metrics}
