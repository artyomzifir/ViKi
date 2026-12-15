"""Streaming, calibrated recorded RGB-D. No device is opened by this reader."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import CalibrationExtrinsics, Episode, RecordedRGBD
from viki.perception.k4a_offline import K4ACalibration
from viki.perception.rs_offline import RealSenseCalibration


def _json(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


class RecordedSceneReader:
    """One decoder per camera; caller owns lifetime through the context manager.

    Reuses offline SDK calibration maps, rectifies both channels to one pinhole
    camera and z-buffers depth into colour pixels. Uncalibrated alignment is
    rejected rather than silently resizing native depth.
    """

    def __init__(self, ep: Episode, cameras=()):
        self.ep = ep
        self.meta = _json(ep.meta_path, {})
        self.intrinsics = _json(ep.raw_dir / "intrinsics.json", {})
        self.extrinsics = _json(ep.raw_dir / "extrinsics.json", {})
        self.timestamps = _json(ep.raw_dir / "timestamps.json", [])
        self.coordinate_frame = self.meta.get("coordinate_frame", "rig")
        # Recorded extrinsics define this world, independently of a prepared
        # hand trajectory (including legacy CLN frame labels). HO-Cap imports
        # save tag_1 extrinsics and declare that convention in metadata.
        if self.meta.get("source") == "hocap":
            if self.meta.get("hocap_world_frame") != "tag_1":
                raise ValueError("HO-Cap recording requires declared tag_1 extrinsics")
            self.coordinate_frame = "hocap_tag_1"
        available = {p.stem for p in ep.raw_dir.glob("*.mp4")}
        declared=self.meta.get("cameras", {})
        declared=set(declared) if isinstance(declared,(dict,list)) and all(isinstance(c,str) for c in declared) else set()
        self._missing_declared=sorted(declared-available) if not cameras else []
        self.camera_ids = sorted(cameras or available)
        unknown = set(self.camera_ids) - available
        if unknown:
            raise ValueError(f"no recorded RGB for cameras: {sorted(unknown)}")
        self._caps, self._calibrations = {}, {}

    def close(self):
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        for cal in self._calibrations.values():
            if cal is not None and hasattr(cal, "close"):
                cal.close()
        self._calibrations.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _cap(self, camera):
        if camera not in self.camera_ids:
            raise ValueError(f"unknown camera {camera!r}")
        if camera not in self._caps:
            params = [cv2.CAP_PROP_N_THREADS, 1] if hasattr(cv2, "CAP_PROP_N_THREADS") else []
            cap = cv2.VideoCapture(str(self.ep.raw_dir / f"{camera}.mp4"), cv2.CAP_FFMPEG, params)
            if not cap.isOpened():
                cap.release()
                raise ValueError(f"cannot decode camera {camera}")
            self._caps[camera] = cap
        return self._caps[camera]

    def frame_count(self, camera):
        count = int(self._cap(camera).get(cv2.CAP_PROP_FRAME_COUNT))
        return min(count, len(self.timestamps)) if self.timestamps else count

    def camera(self, camera):
        entry = self.intrinsics.get(camera, {})
        intr = entry.get("color", entry)
        if any(k not in intr for k in ("fx", "fy", "cx", "cy")):
            raise ValueError(f"missing colour intrinsics: {camera}")
        K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], float)
        if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f"invalid intrinsics: {camera}")
        ext = self.extrinsics.get(camera)
        if ext is None:
            raise ValueError(f"missing extrinsics: {camera}")
        T = CalibrationExtrinsics(np.asarray(ext["rvec"], float), np.asarray(ext["tvec"], float)).transform_matrix
        if not np.isfinite(T).all():
            raise ValueError(f"invalid extrinsics: {camera}")
        return K, np.asarray(intr.get("dist_coeffs", []), float), T

    def inspect(self):
        cameras = []
        for camera in self.camera_ids:
            item = {"id": camera, "frames": self.frame_count(camera), "issues": []}
            try:
                K, distortion, T = self.camera(camera)
                item.update(K=K.tolist(), distortion=distortion.tolist(), T_world_camera=T.tolist())
            except ValueError as exc:
                item["issues"].append(str(exc))
            item["depth_frames"] = len(list((self.ep.raw_dir / f"{camera}_depth").glob("*.npy")))
            if not item["depth_frames"]:
                item["issues"].append("no measured depth")
            elif item["depth_frames"] != item["frames"]:
                item["issues"].append("RGB/depth frame counts differ")
            if not item["frames"]:
                item["issues"].append("no decodable RGB frames")
            if not item["issues"]:
                try:
                    sample = self.read(camera, 0, max_width=320)
                    item["registration"] = sample.registration
                    item["sample_depth_valid_fraction"] = float(sample.depth_valid.mean())
                except (ValueError, OSError) as exc:
                    item["issues"].append(str(exc))
            cameras.append(item)
        return {"schema": "viki_recorded_scene_v1", "episode": str(self.ep.root),
                "coordinate_frame": self.coordinate_frame, "depth_units": "metres",
                "depth_convention": "optical_axis_z", "cameras": cameras,
                "recording_issues": [f"declared camera has no RGB: {c}" for c in self._missing_declared],
                "ready": bool(cameras) and not self._missing_declared and all(not c["issues"] for c in cameras),
                "has_object_models": self.ep.object_models_npz.is_file(),
                "has_empty_rgb_scan": False}

    def read(self, camera: str, frame: int, *, max_width=640) -> RecordedRGBD:
        if frame < 0 or frame >= self.frame_count(camera):
            raise ValueError(f"frame {frame} outside camera {camera}")
        K, distortion, T = self.camera(camera)
        cap = self._cap(camera)
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != int(frame):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f"cannot decode {camera}/{frame}")
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.undistort(bgr, K, distortion) if distortion.size else bgr, cv2.COLOR_BGR2RGB)
        path = self.ep.raw_dir / f"{camera}_depth" / f"{frame:06d}.npy"
        depth = np.full((h, w), np.nan, np.float32)
        registration = "missing"
        if path.is_file():
            raw = np.load(path, allow_pickle=False)
            if raw.ndim != 2 or raw.dtype != np.uint16:
                raise ValueError(f"expected uint16 millimetre depth at {path}")
            if camera not in self._calibrations:
                self._calibrations[camera] = K4ACalibration.from_episode(self.ep.raw_dir, camera, self.meta) or RealSenseCalibration.from_episode(self.ep.raw_dir, camera, self.meta)
            cal = self._calibrations[camera]
            dh, dw = raw.shape
            yy, xx = np.indices((dh, dw))
            keep = raw > 0
            if cal is not None:
                A, B = cal.color_deproject_maps(dh, dw)
                xyz = (raw[keep, None] * A[keep] + B[keep]) / 1000.
                registration = "calibrated_depth_to_color"
            else:
                entry = self.intrinsics[camera]
                # Legacy ViKi records may explicitly promise aligned depth;
                # HO-Cap's importer writes depth_frame=color.
                aligned = entry.get("depth_frame") == "color" or self.meta.get("depth_aligned_to_color") is True
                if (dh, dw) != (h, w) or not aligned:
                    raise ValueError(f"{camera}: native depth needs depth-to-colour calibration; resize is not registration")
                uv = np.stack((xx[keep], yy[keep]), -1).astype(float)
                rays = cv2.undistortPoints(uv[:, None, :], K, distortion).reshape(-1, 2) if distortion.size else (uv - K[:2, 2]) / np.diag(K)[:2]
                xyz = np.column_stack((rays, np.ones(len(rays)))) * (raw[keep, None] / 1000.)
                registration = "colour_aligned_depth"
            valid = np.isfinite(xyz).all(1) & (xyz[:, 2] > 0)
            xyz = xyz[valid]
            uv = xyz[:, :2] / xyz[:, 2:] * np.diag(K)[:2] + K[:2, 2]
            uv = np.rint(uv).astype(int)
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            flat = np.full(h*w, np.inf, np.float32)
            np.minimum.at(flat, uv[inside, 1]*w+uv[inside, 0], xyz[inside, 2])
            depth = flat.reshape(h, w)
            depth[~np.isfinite(depth)] = np.nan
        if max_width < 1:
            raise ValueError("max_width must be positive")
        if w > max_width:
            out_w, out_h = int(max_width), max(1, round(h*max_width/w))
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
            scale = np.array([out_w/w, out_h/h])
            K = K.copy()
            K[:2, :] *= scale[:, None]
            # OpenCV resize maps pixel centres, not pixel corners.
            K[:2, 2] += (scale - 1)/2
        if self.timestamps:
            stamp = int(self.timestamps[frame]["sync_us"])
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                raise ValueError(f"{camera}: timestamps and FPS both missing")
            stamp = round(frame / fps * 1e6)
        return RecordedRGBD(camera, frame, stamp, rgb, depth, np.isfinite(depth), K, T, self.coordinate_frame, registration)


def inspect_recording(ep: Episode):
    with RecordedSceneReader(ep) as reader:
        return reader.inspect()
