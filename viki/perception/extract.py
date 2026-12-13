"""
viki.perception.extract
-----------------------
Offline orchestrator: ``episodes/<id>/raw/`` -> ``rec.npz``.

Decodes the recorded colour frames + raw depth, runs the configured hand-pose
backend per camera per frame, lifts to 3-D with measured depth, transforms into
the workspace frame with the recorded extrinsics, and writes per-camera landmark
trajectories in the ``rec.npz`` schema.

Colour→depth pixel mapping: if the episode carries a Kinect raw calibration blob
(``raw/<dev>_k4a_calib.bin``, written by the recorder) it is rebuilt offline and
used as the projector. Otherwise we fall back to the identity map
(``_IdentityProjector``) — correct only when depth is already aligned to colour
(RealSense, whose depth is colour-aligned at capture).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import (
    HAND_LM_COUNT,
    CalibrationExtrinsics,
    LM,
    PreparedFrame,
)
from viki.episode import mark_stage
from viki.runs import artifact, tracked, configuration, raw_inputs
from viki.perception.backends import load_backend
from viki.perception.geometry import camera_landmarks_to_world, lift_to_3d

logger = logging.getLogger(__name__)


class _IdentityProjector:
    """Colour pixel == depth pixel (aligned depth)."""

    def project_color_to_depth(self, u: float, v: float, z: float):
        return (u, v)


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _depth_K(entry: dict) -> np.ndarray | None:
    """Depth camera matrix from one camera's ``raw/intrinsics.json`` entry.

    Handles both layouts: the recorder's nested form
    ``{"color": {...}, "depth": {...}, "source": ...}`` and the older flat form
    ``{"fx": ..., "fy": ..., "cx": ..., "cy": ...}``.
    """
    if not entry:
        return None
    intr = entry.get("depth") or entry.get("color") or entry
    if not intr or "fx" not in intr:
        return None
    return np.array(
        [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]],
        dtype=np.float32,
    )


def _from_fxfy(intr: dict) -> np.ndarray | None:
    """3x3 K from a flat ``{fx,fy,cx,cy}`` dict, or ``None``."""
    if not intr or "fx" not in intr:
        return None
    return np.array(
        [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]],
        dtype=np.float64,
    )


def _load_projector(raw: Path, dev_id: str, meta: dict):
    """Real SDK colour→depth projector, tried in order:
    the episode's ``raw/<dev>_k4a_calib.bin`` (Kinect) → ``raw/<dev>_rs_calib.json``
    (RealSense) → the k4a blob on the episode's calibration preset
    (``meta['calibration_preset']``) → ``None`` (caller falls back to identity)."""
    try:
        from viki.perception.k4a_offline import K4ACalibration

        cal = K4ACalibration.from_episode(raw, dev_id, meta)
        if cal is not None:
            return cal
    except Exception as exc:  # noqa: BLE001 — never let calib issues abort extract
        logger.warning("extract %s: episode k4a blob unusable (%s)", dev_id, exc)

    try:
        from viki.perception.rs_offline import RealSenseCalibration

        cal = RealSenseCalibration.from_episode(raw, dev_id, meta)
        if cal is not None:
            return cal
    except Exception as exc:  # noqa: BLE001
        logger.warning("extract %s: rs calib unusable (%s)", dev_id, exc)

    preset = (meta or {}).get("calibration_preset")
    if preset:
        try:
            from viki.calibration import presets as _presets

            return _presets.k4a_calibration(preset, dev_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("extract %s: preset %r k4a unusable (%s)", dev_id, preset, exc)
    return None


def _frame_timestamps(raw: Path) -> list[dict]:
    ts = _read_json(raw / "timestamps.json")
    return ts if isinstance(ts, list) else []


def _row_ts_us(ts_list: list[dict], idx: int, dev_id: str) -> int:
    """Host-monotonic µs (arbitrary epoch, monotonic within the recording) for
    camera ``dev_id`` at synced-group ``idx`` — the sync tick plus that camera's
    measured offset from it."""
    if 0 <= idx < len(ts_list):
        e = ts_list[idx]
        return int(e.get("sync_us", idx)) + int((e.get("offsets_us") or {}).get(dev_id, 0))
    return int(idx)


def _extrinsics(raw_extr: dict, dev_id: str) -> CalibrationExtrinsics | None:
    e = raw_extr.get(dev_id)
    if not e:
        return None
    return CalibrationExtrinsics(
        rvec=np.asarray(e["rvec"], dtype=np.float64),
        tvec=np.asarray(e["tvec"], dtype=np.float64),
    )


def _noop(**_kw):
    return None


def extraction_input_preflight(ep, cfg=None) -> dict:
    """Pin the source recording and the runtime defaults extraction consumes.

    Public helper shared by the workflow normalizer, the durable executor and
    the tracked stage, so all three derive the same scoped configuration and
    input descriptors.  ``raw_inputs`` deliberately excludes the derived
    ``observations.npz`` / ``joints3d.npz`` sidecars this stage overwrites.
    """
    values = dict(cfg or {})
    defaults = configuration(("POSE_", "SKELETON_", "PERCEPTION_", "MODELS_DIR"))
    save_obs = values.get("save_observations")
    if save_obs is None:
        save_obs = defaults.get("PERCEPTION_SAVE_OBSERVATIONS", True)
    return {"config": values, "defaults": defaults,
            "inputs": [artifact(ep, item) for item in raw_inputs(ep)],
            "save_observations": bool(save_obs)}


def _extract_spec(args):
    ep = args["ep"]
    preflight = extraction_input_preflight(
        ep, {k: v for k, v in args.items() if k not in {"ep", "report"}})
    config = dict(preflight["config"])
    config["defaults"] = preflight["defaults"]
    save_obs = preflight["save_observations"]
    return {"config": config, "inputs": raw_inputs(ep),
            "outputs": lambda _result: [ep.rec_npz] + (
                [ep.raw_dir / name for name in ("observations.npz", "observations_meta.json")
                 if (ep.raw_dir / name).exists()] if save_obs else [])}


@tracked("extract", _extract_spec)
def extract_episode(
    ep,
    *,
    model: str | None = None,
    backend: str | None = None,  # deprecated alias for ``model``
    hand: str = "right",
    track_lm: list[int] | None = None,
    min_confidence: float | None = None,
    tracking_confidence: float | None = None,
    depth_radius_px: int | None = None,
    depth_radius_mrad: float | None = None,
    save_observations: bool | None = None,
    profile: str | None = None,
    flip: bool = False,
    report=None,
) -> str:
    """Run perception over an episode's raw frames; write ``rec.npz``. Returns the path.

    ``flip`` mirrors each colour frame before detection (landmark x flipped back
    before the depth lift). The MediaPipe Tasks model usually reports the correct
    anatomical side on non-mirrored Kinect frames, so the default is off; flip +
    the opposite ``hand`` is the escape hatch when a camera's handedness label
    comes out wrong. ``track_lm`` keeps only
    those landmark indices (others are left NaN). ``report(stage, camera, frame,
    total)`` is called for progress.
    """
    from viki import config as _cfg

    from viki.contracts import SkeletonFrame
    from viki.perception.recorder import write_rec

    report = report or _noop
    raw = ep.raw_dir
    model_id = model or backend or getattr(_cfg, "POSE_BACKEND", None) or "mediapipe"
    keep = set(track_lm) if track_lm else None
    intr_all = _read_json(raw / "intrinsics.json")
    extr_all = _read_json(raw / "extrinsics.json")
    meta_all = _read_json(ep.meta_path)
    ts_list = _frame_timestamps(raw)
    identity = _IdentityProjector()
    be_kw = {"mode": "video"}
    if min_confidence is not None:
        be_kw["min_confidence"] = float(min_confidence)
    if tracking_confidence is not None:
        be_kw["tracking_confidence"] = float(tracking_confidence)

    records: list[tuple[str, SkeletonFrame, dict]] = []
    mp4s = sorted(raw.glob("*.mp4"))

    # Stage 1 (multi-view triangulation): raw 2-D observations, written alongside
    # rec.npz, never instead of it. See viki/perception/observations.py.
    save_obs = bool(
        save_observations
        if save_observations is not None
        else getattr(_cfg, "PERCEPTION_SAVE_OBSERVATIONS", True)
    )
    obs_rows: list[dict] = []
    obs_cams: dict[str, dict] = {}
    obs_radius = int(
        depth_radius_px
        if depth_radius_px is not None
        else getattr(_cfg, "SKELETON_DEPTH_SAMP_RADIUS", 15)
    )

    def _depth_radius_for(dev_id: str) -> int:
        """Median-filter patch radius, in pixels of THIS camera's depth image.

        The patch is a solid angle around the landmark, not a pixel count: the
        same 15 px covers 38 mrad on a 640x576 NFOV depth frame and 30 mrad on
        a 512x512 WFOV binned one, and this project has already switched depth
        modes once. When the profile states an angle it is converted per camera
        from that camera's own depth focal length; otherwise the frozen pixel
        count is used unchanged.
        """
        if depth_radius_mrad is None:
            return obs_radius
        Kd = _from_fxfy((intr_all.get(dev_id, {}) or {}).get("depth") or {})
        if Kd is None:
            return obs_radius
        f = 0.5 * (float(Kd[0, 0]) + float(Kd[1, 1]))
        return max(1, int(round(depth_radius_mrad / 1000.0 * f)))
    _obs_calib_id = None
    if save_obs:
        from viki.perception import observations as _obs

        _obs_calib_id = _obs.calib_id(raw)

    for mp4 in mp4s:
        dev_id = mp4.stem
        depth_dir = raw / f"{dev_id}_depth"
        total = int(cv2.VideoCapture(str(mp4)).get(cv2.CAP_PROP_FRAME_COUNT)) or \
            (len(list(depth_dir.glob("*.npy"))) if depth_dir.is_dir() else 0)
        K = _depth_K(intr_all.get(dev_id, {}))
        extr = _extrinsics(extr_all, dev_id)
        projector = _load_projector(raw, dev_id, meta_all) or identity
        if projector is identity:
            logger.warning(
                "extract %s/%s: no k4a calibration — assuming depth is "
                "colour-aligned (identity colour→depth map)", ep.id, dev_id,
            )
        det_backend = load_backend(model_id, **be_kw)

        # calibrated empty-scene depth (metres) for scene subtraction in the lift
        base_depth_m = None
        _preset = (meta_all or {}).get("calibration_preset")
        if _preset:
            try:
                from viki.calibration import presets as _presets

                _bg = _presets.background_depth(_preset, dev_id)
                if _bg is not None:
                    base_depth_m = (_bg.astype(np.float32) / 1000.0)
                    base_depth_m[base_depth_m == 0] = np.nan
            except Exception as exc:  # noqa: BLE001
                logger.warning("extract %s/%s: background load failed (%s)", ep.id, dev_id, exc)

        cap = cv2.VideoCapture(str(mp4))
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            det_rgb = rgb[:, ::-1].copy() if flip else rgb
            # match depth by frame index (a colour-only capture skips its .npy,
            # so list position would desync)
            dpath = depth_dir / f"{idx:06d}.npy"
            if dpath.is_file():
                depth_mm = np.load(dpath)
                depth_m = depth_mm.astype(np.float32) / 1000.0
                depth_m[depth_m == 0] = np.nan
            else:
                depth_m = np.full((h, w), np.nan, dtype=np.float32)

            ts_us = _row_ts_us(ts_list, idx, dev_id)
            det = det_backend.detect(
                PreparedFrame(rgb=det_rgb, depth_m=depth_m, depth_K=K,
                              device_id=dev_id, timestamp_us=ts_us,
                              base_depth_m=base_depth_m),
                hand,
            )
            idx += 1
            if idx % 30 == 0 or idx == total:
                report(stage="extract", camera=dev_id, frame=idx, total=total)
            if det is None:
                continue
            if flip:  # undo the mirror so coords are in the real colour frame
                for lm in det.points:
                    det.points[lm][0] = w - 1.0 - det.points[lm][0]

            if save_obs:
                if dev_id not in obs_cams:
                    ci = (intr_all.get(dev_id, {}) or {}).get("color") or {}
                    Kc = _from_fxfy(ci)
                    obs_cams[dev_id] = {
                        "K": Kc.tolist() if Kc is not None else None,
                        "dist": list(ci.get("dist_coeffs", [0.0] * 5)),
                        "T_wc": (extr.transform_matrix.tolist() if extr is not None else None),
                        "image_size": [int(ci.get("width", w)), int(ci.get("height", h))],
                        "calib_id": _obs_calib_id,
                    }
                obs_rows.append(_obs.collect_row(
                    camera_id=dev_id, frame_index=idx - 1, host_timestamp_us=int(ts_us),
                    detection=det, depth_m=depth_m, projector=projector,
                    depth_radius=_depth_radius_for(dev_id),
                ))

            prepared = PreparedFrame(rgb=rgb, depth_m=depth_m, depth_K=K,
                                     device_id=dev_id, timestamp_us=ts_us,
                                     base_depth_m=base_depth_m)
            lms = lift_to_3d(det, prepared, projector)
            if lms is None:
                continue
            # lift_to_3d deprojects with the depth intrinsics → depth-camera
            # frame; extrinsics are the colour camera's ChArUco pose, so move the
            # points into the colour frame first (SDK depth↔colour extrinsic).
            d2c = getattr(projector, "depth3d_to_color3d", None)
            if d2c is not None:
                for lm, p in list(lms.points.items()):
                    if np.isfinite(p).all():
                        cp = d2c(p)
                        if cp is not None:
                            lms.points[lm] = cp.astype(np.float32)
            world = camera_landmarks_to_world(lms, extr)
            if keep is not None:
                world = {lm: p for lm, p in world.items() if int(lm) in keep}
            if not world:
                continue

            w_cam = lms.weights or {}
            records.append((
                dev_id,
                SkeletonFrame(device_id=dev_id, points=world, timestamp_us=int(ts_us)),
                {lm: w_cam.get(lm, 0.0) for lm in world},
            ))
        cap.release()
        det_backend.close()

    write_rec(ep.rec_npz, records)
    if save_obs:
        sampler_cfg = {
            "depth_radius_px": obs_radius,
            # Recorded only when in use: a frozen profile's sampler metadata
            # must stay byte-for-byte what it recorded.
            **({"depth_radius_mrad": depth_radius_mrad}
               if depth_radius_mrad is not None else {}),
            "model": model_id,
            "min_confidence": min_confidence,
            "profile": profile,
            "flip": bool(flip),
        }
        # Do not mutate historical V1/V2 observation metadata with new default
        # fields. Experimental split thresholds identify themselves explicitly.
        if tracking_confidence is not None:
            sampler_cfg["tracking_confidence"] = float(tracking_confidence)
        _obs.write_observations(
            raw / "observations.npz", obs_rows, obs_cams,
            sampler_cfg,
        )
    mark_stage(
        ep, "extract", frames=len(records), model=model_id,
        track_lm=sorted(keep) if keep else "all", profile=profile or "config",
    )
    logger.info("extract %s: %d frames -> %s", ep.id, len(records), ep.rec_npz)
    return str(ep.rec_npz)
