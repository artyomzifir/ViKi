"""Full-video SAM 2.1 tracking of one camera into a versioned mask revision.

This stage propagates explicit frame-0 boxes/points or a reviewed seed revision
across every source frame of exactly one recorded camera. It writes the same
``camera_masks`` contract as :func:`viki.perception.import_camera_masks`: one
canonical boolean ``(N,H,W)`` mask archive per source frame under a run
directory, plus ``camera_masks.json``. Unlike an import, this run estimates the
masks and therefore records ``regeneration='performed'`` and never claims a
reviewed input.

Torch and SAM 2 are imported lazily inside the tracking call. There is no CPU
fallback and no hidden chunking: the selected propagation profile is one whole
video. The checkpoint is pinned by SHA-256 from :data:`SAM2_REGISTRY`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from viki import config as viki_config
from viki.contracts import Episode, WORKSPACE_ROOT, normalize_workspace_path
from viki.perception.masks import (
    CAMERA_MASKS_SCHEMA,
    _file_sha256,
    _ids,
    _provenance,
    _write_mask_frame,
    _readback_mask_frame,
    camera_mask_revision,
)
from viki.perception.recorded import RecordedSceneReader
from viki.perception.segmentation import (
    SAM2_CHECKPOINT_SHA256,
    SAM2_MODEL_CONFIG,
    SAM2_MODEL_KEY,
    SAM2_UPSTREAM_COMMIT,
)
from viki.runs import artifact, atomic_json, digest, recording

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SAFE_RUN = re.compile(r"[A-Za-z0-9._-]+")
_MODEL_DIR = Path(getattr(viki_config, "MODELS_DIR", WORKSPACE_ROOT / "models"))

# The registry is the single place this stage may obtain SAM weights from.
SAM2_REGISTRY: dict[str, dict[str, Any]] = {
    SAM2_MODEL_KEY: {
        "model_config": SAM2_MODEL_CONFIG,
        "sam2_version": "2.1",
        "sam2_commit": SAM2_UPSTREAM_COMMIT,
        "checkpoint": "reconstruction/sam2.1_hiera_small.pt",
        "sha256": SAM2_CHECKPOINT_SHA256,
    },
}
DEFAULT_MODEL = SAM2_MODEL_KEY

# One profile per supported propagation mode. Adding a mode must not silently
# change the behaviour of an existing named profile.
PROPAGATION_PROFILES: dict[str, dict[str, Any]] = {
    "sam2-whole-video-v1": {
        "mode": "full_video",
        "chunk_frames": None,
        "init_state": {"offload_video_to_cpu": True, "offload_state_to_cpu": True},
        "apply_postprocessing": False,
        "jpeg_quality": 96,
        "prompt_frame": 0,
        "device": "cuda",
        "precision": "bfloat16",
        "binary_threshold": 0.0,
    },
}
DEFAULT_PROFILE = "sam2-whole-video-v1"

_CONFIG_KEYS = frozenset({
    "camera", "person_ids", "object_ids", "source_episode", "prompts_json",
    "seed_revision", "provenance", "max_width", "checkpoint",
    "checkpoint_sha256", "model", "propagation_profile",
})


@dataclass(frozen=True)
class CameraMaskTrackingConfig:
    """Immutable, fully explicit input to :func:`track_camera_masks`.

    ``prompts_json`` and ``seed_revision`` are mutually exclusive. Prompt
    coordinates are in the decoded tracking frames written at ``max_width``
    (the source RGB resolution after the reader's resize), never in native
    sensor pixels and never rescaled implicitly.
    """

    camera: str
    person_ids: tuple[int, ...]
    object_ids: tuple[int, ...] = ()
    source_episode: Episode | None = None
    prompts_json: Path | None = None
    seed_revision: str | None = None
    provenance: Any = None
    max_width: int = 640
    checkpoint: Path = field(
        default_factory=lambda: _MODEL_DIR / "reconstruction/sam2.1_hiera_small.pt")
    checkpoint_sha256: str = SAM2_CHECKPOINT_SHA256
    model: str = DEFAULT_MODEL
    propagation_profile: str = DEFAULT_PROFILE

    def roles(self) -> dict[int, str]:
        roles = {int(value): "person" for value in self.person_ids}
        roles.update({int(value): "object" for value in self.object_ids})
        return roles


def _config_source(value) -> Any:
    if isinstance(value, CameraMaskTrackingConfig):
        # Accept an already-built dataclass, but keep nested Episode objects
        # intact (asdict would deep-copy them into plain dicts and break the
        # later Episode check). The caller still re-validates every field.
        return {name: getattr(value, name) for name in _CONFIG_KEYS}
    if isinstance(value, Mapping):
        return value
    if isinstance(value, Path):
        return json.loads(value.expanduser().read_text())
    if isinstance(value, str):
        path = Path(value).expanduser()
        if path.is_file():
            return json.loads(path.read_text())
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            raise ValueError("camera mask tracking config must be JSON or a JSON file")
    raise ValueError("camera mask tracking config must be a mapping, JSON string or file")


def parse_camera_mask_tracking_config(value, *, ep: Episode) -> CameraMaskTrackingConfig:
    """Strict parser/factory for an explicit JSON tracking configuration.

    Unknown keys are rejected. There are no architecture switches: the model,
    profile and checkpoint pin are named registry entries, not free-form
    knobs. Exactly one explicit seed source is required.
    """
    raw = _config_source(value)
    unknown = sorted(set(raw) - _CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unknown camera mask tracking config keys: {unknown}")
    for required in ("camera", "person_ids", "provenance"):
        if required not in raw or raw[required] in (None, "", []):
            raise ValueError(f"camera mask tracking config requires {required}")

    camera = raw["camera"]
    if not isinstance(camera, str) or not camera.strip() or Path(camera).name != camera:
        raise ValueError("camera must be a plain non-empty camera ID")
    persons, objects = _ids(raw["person_ids"], "person_ids"), _ids(
        raw.get("object_ids", ()), "object_ids")
    if set(persons) & set(objects):
        raise ValueError("person_ids and object_ids overlap")
    if not persons and not objects:
        raise ValueError("at least one person or object ID is required")

    prompts_json = raw.get("prompts_json")
    seed_revision = raw.get("seed_revision")
    if bool(prompts_json) == bool(seed_revision):
        raise ValueError("declare exactly one of prompts_json or seed_revision")
    if prompts_json is not None:
        # Resolve relative paths against WORKSPACE_ROOT (not Path.cwd) so CLI
        # and HTTP resolve to the same file from /tmp and /app.
        prompts_json = Path(str(prompts_json)).expanduser()
        prompts_json = Path(normalize_workspace_path(
            str(prompts_json).strip(), name="prompts_json"))
        if not prompts_json.is_file():
            raise ValueError("prompts_json must be an existing path")
        prompts_json = prompts_json.resolve()
    if seed_revision is not None:
        if not isinstance(seed_revision, str) or not _SAFE_RUN.fullmatch(seed_revision) \
                or seed_revision in {".", ".."}:
            raise ValueError("seed_revision must be a safe camera_masks run ID")

    source_episode = raw.get("source_episode")
    if source_episode is None:
        source_episode = ep
    elif not isinstance(source_episode, Episode):
        # Relative episode roots resolve against WORKSPACE_ROOT, never CWD.
        root = Path(str(source_episode)).expanduser()
        root = Path(normalize_workspace_path(str(root).strip(), name="source_episode"))
        source_episode = Episode(root.resolve())

    max_width = raw.get("max_width", 640)
    if isinstance(max_width, bool) or not isinstance(max_width, int) or not 0 < max_width <= 640:
        raise ValueError("max_width must be an integer in 1..640")

    model = raw.get("model", DEFAULT_MODEL)
    if model not in SAM2_REGISTRY:
        raise ValueError(f"unknown SAM model {model!r}; known: {sorted(SAM2_REGISTRY)}")
    registry = SAM2_REGISTRY[model]
    # Resolve relative checkpoints against WORKSPACE_ROOT, never Path.cwd, so the
    # same config resolves identically from /tmp and /app.
    checkpoint = Path(str(raw.get("checkpoint", _MODEL_DIR / registry["checkpoint"]))).expanduser()
    checkpoint = Path(normalize_workspace_path(str(checkpoint).strip(), name="checkpoint")).resolve()
    expected = str(raw.get("checkpoint_sha256", registry["sha256"])).lower()
    if not _SHA256.fullmatch(expected):
        raise ValueError("checkpoint_sha256 must be a SHA-256 hex digest")
    if expected != registry["sha256"]:
        raise ValueError(
            f"{model} is pinned to {registry['sha256']}; refusing a different checkpoint hash")

    profile = raw.get("propagation_profile", DEFAULT_PROFILE)
    if profile not in PROPAGATION_PROFILES:
        raise ValueError(f"unknown propagation_profile {profile!r}; known: "
                         f"{sorted(PROPAGATION_PROFILES)}")

    return CameraMaskTrackingConfig(
        camera=camera, person_ids=tuple(persons), object_ids=tuple(objects),
        source_episode=source_episode, prompts_json=prompts_json,
        seed_revision=seed_revision, provenance=_provenance(raw["provenance"]),
        max_width=max_width, checkpoint=checkpoint, checkpoint_sha256=expected,
        model=model, propagation_profile=profile)


def _prompt_mapping(payload):
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("prompts JSON must be a non-empty object")
    nested = payload.get("objects", payload.get("prompts"))
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise ValueError("prompts JSON 'objects' must be an object keyed by ID")
        return nested
    return payload


def _load_prompts(path: Path, declared: Sequence[int], width: int, height: int):
    payload = json.loads(path.read_text())
    mapping = _prompt_mapping(payload)
    normalized: dict[int, dict[str, Any]] = {}
    for key, value in mapping.items():
        try:
            object_id = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"prompt ID {key!r} is not an integer") from exc
        if object_id in normalized:
            raise ValueError(f"prompt ID {object_id} is declared twice")
        if not isinstance(value, Mapping):
            raise ValueError(f"prompt {object_id} must be an object")
        box = value.get("box")
        points = value.get("points")
        labels = value.get("labels")
        if box is None and points is None:
            raise ValueError(f"prompt {object_id} needs a box or points")
        item: dict[str, Any] = {"id": object_id, "label": value.get("label")}
        if box is not None:
            if isinstance(box, (str, bytes)) or len(box) != 4:
                raise ValueError(f"prompt {object_id} box must be [x1,y1,x2,y2]")
            coords = [int(v) for v in box]
            if coords != list(box):
                raise ValueError(f"prompt {object_id} box must be integer pixels")
            x1, y1, x2, y2 = coords
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"prompt {object_id} box is outside the {width}x{height} frames")
            item["box"] = coords
        if points is not None:
            if isinstance(points, (str, bytes)) or not points:
                raise ValueError(f"prompt {object_id} points must be non-empty")
            coords = []
            for point in points:
                if isinstance(point, (str, bytes)) or len(point) != 2:
                    raise ValueError(f"prompt {object_id} point must be [x,y]")
                x, y = int(point[0]), int(point[1])
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"prompt {object_id} point is outside the {width}x{height} frames")
                coords.append([x, y])
            if labels is None:
                point_labels = [1] * len(coords)
            else:
                if len(labels) != len(coords) or any(int(v) not in (0, 1) for v in labels):
                    raise ValueError(f"prompt {object_id} labels must be one 0/1 per point")
                point_labels = [int(v) for v in labels]
            item["points"] = coords
            item["labels"] = point_labels
        normalized[object_id] = item
    if set(normalized) != set(declared):
        raise ValueError(f"prompts IDs {sorted(normalized)} must exactly cover declared roles "
                         f"{sorted(declared)}")
    return normalized


def _decode_frames(reader: RecordedSceneReader, camera: str, frame_dir: Path,
                   max_width: int, jpeg_quality: int):
    frames = int(reader.frame_count(camera))
    if frames <= 0:
        raise ValueError("source camera has no frames")
    timestamps, rgb_hashes = [], []
    width = height = None
    K = T = None
    for index in range(frames):
        frame = reader.read(camera, index, max_width=max_width)
        if frame.camera_id != camera:
            raise ValueError("source reader returned a different camera")
        rgb = np.ascontiguousarray(frame.rgb)
        if width is None:
            height, width = rgb.shape[:2]
            K = np.asarray(frame.K, dtype=float).copy()
            T = np.asarray(frame.T_world_camera, dtype=float).copy()
        elif rgb.shape[:2] != (height, width):
            raise ValueError(f"source RGB shape changed at frame {index}")
        path = frame_dir / f"{index:06d}.jpg"
        if not cv2_imwrite(path, rgb, jpeg_quality):
            raise RuntimeError(f"could not write tracking frame {path}")
        timestamps.append(int(frame.timestamp_us))
        rgb_hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
    if width is None or K is None or T is None:
        raise ValueError("source camera produced no frames")
    if not np.isfinite(K).all() or not np.isfinite(T).all():
        raise ValueError("source calibration is incomplete")
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("source clock must be strictly increasing")
    return frames, width, height, K, T, timestamps, rgb_hashes


def cv2_imwrite(path: Path, rgb: np.ndarray, quality: int) -> bool:
    import cv2
    return bool(cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, int(quality)]))


def _seed_masks(ep: Episode, config: CameraMaskTrackingConfig, width: int, height: int,
                timestamps: Sequence[int], world: str, K: np.ndarray, T: np.ndarray,
                first_rgb_sha256: str):
    """Load frame-0 seed masks, bound to the exact capture they were made from.

    A seed is no longer trusted merely because its camera ID, roles and shape
    agree. The revision's ``source`` identity must name the same capture: the
    same clock, world frame, resized K/T geometry and first RGB frame. Missing
    identity fields are rejected explicitly rather than accepted as "unknown".
    """
    revision = camera_mask_revision(ep, config.seed_revision)
    metadata = revision["metadata"]
    if metadata.get("camera_id") != config.camera:
        raise ValueError("seed revision belongs to a different camera")
    if int(metadata.get("frames", -1)) != len(timestamps):
        raise ValueError("seed revision frame count differs from the source clock")
    if int(metadata.get("width", -1)) != width or int(metadata.get("height", -1)) != height:
        raise ValueError("seed revision mask resolution differs; tracking does not resize seeds")
    if sorted(map(int, metadata.get("person_ids", ()))) != list(config.person_ids) \
            or sorted(map(int, metadata.get("object_ids", ()))) != list(config.object_ids):
        raise ValueError("seed revision roles differ from the declared roles")

    source = metadata.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("seed revision has no source identity; refusing an unknown capture")
    if source.get("camera") != config.camera:
        raise ValueError("seed revision source camera differs from the tracking camera")
    if source.get("source_clock_sha256") != digest(timestamps):
        raise ValueError("seed revision source clock differs from the tracking clock")
    if source.get("coordinate_frame") != world:
        raise ValueError("seed revision world frame differs from the tracking world")
    calibration = source.get("calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError("seed revision has no source calibration; refusing an unknown geometry")
    if calibration.get("camera") != config.camera:
        raise ValueError("seed revision calibration camera differs")
    if calibration.get("coordinate_frame") != world:
        raise ValueError("seed revision calibration world frame differs")
    seed_K, seed_T = calibration.get("K"), calibration.get("T_world_camera")
    if seed_K is None or seed_T is None:
        raise ValueError("seed revision has no resized K/T geometry; refusing an unknown geometry")
    try:
        seed_K = np.asarray(seed_K, dtype=float)
        seed_T = np.asarray(seed_T, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed revision calibration geometry is malformed") from exc
    if not np.array_equal(seed_K, K) or not np.array_equal(seed_T, T):
        raise ValueError("seed revision resized K/T differs from the tracking calibration")
    rgb_hashes = source.get("rgb_sha256")
    if isinstance(rgb_hashes, (str, bytes)) or not isinstance(rgb_hashes, Sequence) \
            or not rgb_hashes:
        raise ValueError("seed revision has no source RGB hashes; refusing an unknown capture")
    if rgb_hashes[0] != first_rgb_sha256:
        raise ValueError("seed revision first RGB frame differs from the tracking capture")

    declared = sorted(config.roles())
    path = Path(revision["masks"]) / "000000.npz"
    with np.load(path, allow_pickle=False) as archive:
        ids = [int(v) for v in archive["ids"]]
        masks = np.array(archive["masks"], copy=True)
    if masks.dtype != np.bool_ or masks.shape != (len(declared), height, width):
        raise ValueError("seed revision frame-0 masks are not canonical for the declared roles")
    # Canonical IDs may be stored in any unique order; map id -> row and check
    # the role set instead of demanding a pre-sorted archive.
    if len(ids) != len(set(ids)) or set(ids) != set(declared):
        raise ValueError("seed revision frame-0 mask IDs do not match the declared roles")
    row_of = {object_id: row for row, object_id in enumerate(ids)}
    return {object_id: masks[row_of[object_id]].copy() for object_id in declared}, revision


def _run_sam2_video(config: CameraMaskTrackingConfig, frame_dir: Path, prompts, seed,
                    frame_dir_name: str, total_frames: int, write_frame, report):
    # Lazy GPU lease: the common scene lease is still the reconstruction public
    # wrapper. Imported here so perception keeps no import edge on reconstruction.
    from viki.reconstruction import exclusive_scene_gpu

    @exclusive_scene_gpu
    def propagate():
        try:
            import torch
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as exc:
            raise RuntimeError(
                "SAM 2 dependencies are unavailable; run through `docker compose run --rm sam2 ...`"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("SAM 2.1 full-video tracking requires a visible CUDA GPU")
        actual = _file_sha256(config.checkpoint)
        if actual != config.checkpoint_sha256:
            raise ValueError(f"SAM checkpoint SHA-256 mismatch: expected "
                             f"{config.checkpoint_sha256}, got {actual}")
        registry = SAM2_REGISTRY[config.model]
        profile = PROPAGATION_PROFILES[config.propagation_profile]
        if profile["chunk_frames"] is not None:
            raise ValueError("whole-video profile must not declare chunk frames")
        predictor = None
        state = None
        try:
            # The legacy fixed-camera script built the model, seeded prompts and
            # propagated all inside one inference-mode + bfloat16 autocast region.
            # Reproduce that exactly: changing where the image encoder runs would
            # change its precision and the frame-0 embeddings the tracker seeds
            # against. Only cleanup runs outside the contexts.
            with torch.inference_mode(), torch.autocast(
                    device_type=profile["device"], dtype=torch.bfloat16):
                predictor = build_sam2_video_predictor(
                    registry["model_config"], str(config.checkpoint),
                    device=profile["device"],
                    apply_postprocessing=profile["apply_postprocessing"])
                state = predictor.init_state(
                    frame_dir_name,
                    offload_video_to_cpu=profile["init_state"]["offload_video_to_cpu"],
                    offload_state_to_cpu=profile["init_state"]["offload_state_to_cpu"])
                declared = sorted(config.roles())
                for object_id, prompt in sorted(prompts.items()):
                    predictor.add_new_points_or_box(
                        state, frame_idx=profile["prompt_frame"], obj_id=object_id,
                        points=np.asarray(prompt.get("points"), dtype=np.float32)
                        if prompt.get("points") else None,
                        labels=np.asarray(prompt.get("labels"), dtype=np.int32)
                        if prompt.get("labels") else None,
                        box=np.asarray(prompt.get("box"), dtype=np.float32)
                        if prompt.get("box") else None)
                for object_id, mask in sorted(seed.items()):
                    predictor.add_new_mask(state, frame_idx=profile["prompt_frame"],
                                           obj_id=object_id, mask=mask)
                for index, output_ids, logits in predictor.propagate_in_video(state):
                    values = logits.detach().float().cpu().numpy()
                    if values.ndim == 5:
                        values = values[:, 0]
                    elif values.ndim == 4 and values.shape[1] == 1:
                        values = values[:, 0]
                    if values.ndim != 3 or values.shape[0] != len(output_ids):
                        raise RuntimeError(f"SAM returned unexpected logits {values.shape}")
                    rows = {int(value): row for row, value in enumerate(output_ids)}
                    if set(rows) != set(declared):
                        raise RuntimeError(f"SAM frame {index} IDs {sorted(rows)} do not cover "
                                           f"declared roles {declared}")
                    masks = np.stack([values[rows[object_id]] > profile["binary_threshold"]
                                      for object_id in declared]).astype(np.bool_)
                    write_frame(index, np.asarray(declared, dtype=np.int64), masks)
                    if report is not None:
                        report(camera=config.camera, frame=index, total=total_frames)
        finally:
            # Cancellation must release model RAM without deleting the failed
            # run manifest or the pinned checkpoint.
            if state is not None:
                try:
                    predictor.reset_state(state)
                except Exception:
                    pass
            del state
            del predictor
            gc.collect()
            torch.cuda.empty_cache()

    return propagate()


def track_camera_masks(ep: Episode, config: CameraMaskTrackingConfig | Mapping | str,
                       report=None):
    """Track one camera across its whole recording and write a mask revision.

    Returns ``{'run_id', 'path', 'masks', 'metadata'}``. The run is a normal
    ``camera_masks`` revision and must be read back through
    :func:`viki.perception.camera_mask_revision`, not by touching run internals.
    """
    config = parse_camera_mask_tracking_config(config, ep=ep)
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    roles = config.roles()
    declared = sorted(roles)
    source_ep = config.source_episode or ep

    if not config.checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {config.checkpoint}")
    checkpoint_sha = _file_sha256(config.checkpoint)
    if checkpoint_sha != config.checkpoint_sha256:
        raise ValueError(f"SAM checkpoint SHA-256 mismatch: expected "
                         f"{config.checkpoint_sha256}, got {checkpoint_sha}")
    if config.prompts_json is not None:
        prompts_sha = _file_sha256(config.prompts_json)
    else:
        prompts_sha = None

    source_inputs = [
        source_ep.raw_dir / f"{config.camera}.mp4",
        source_ep.raw_dir / "timestamps.json",
        source_ep.raw_dir / "intrinsics.json",
        source_ep.raw_dir / "extrinsics.json",
        {"path": str(source_ep.meta_path),
         "json_fields": ["cameras", "source", "coordinate_frame", "calibration_preset",
                         "hocap_world_frame"]},
    ]
    source_pins = [artifact(ep, item) for item in source_inputs]

    profile = PROPAGATION_PROFILES[config.propagation_profile]
    registry = SAM2_REGISTRY[config.model]
    with RecordedSceneReader(source_ep) as reader:
        if reader.coordinate_frame is None or not str(reader.coordinate_frame).strip():
            raise ValueError("source coordinate frame must be non-empty")
        world = str(reader.coordinate_frame).strip()
        source_model = reader.meta.get("source")
        import tempfile
        with tempfile.TemporaryDirectory(prefix=f"viki-camera-masks-{config.camera}-") as tmp:
            frame_dir = Path(tmp)
            frames, width, height, K, T, timestamps, rgb_hashes = _decode_frames(
                reader, config.camera, frame_dir, config.max_width, profile["jpeg_quality"])
            declared_prompts = _load_prompts(config.prompts_json, declared, width, height) \
                if config.prompts_json is not None else {}
            seed, seed_revision = _seed_masks(
                ep, config, width, height, timestamps, world, K, T, rgb_hashes[0]) \
                if config.seed_revision is not None else ({}, None)
            native_K, native_distortion, _native_T = reader.camera(config.camera)

            prompts_record = ({"kind": "prompts_json", "path": str(config.prompts_json),
                               "sha256": prompts_sha,
                               "objects": [declared_prompts[key] for key in declared]}
                              if config.prompts_json is not None else None)
            seed_record = ({"kind": "camera_masks_revision", "run_id": config.seed_revision,
                            "sha256": _file_sha256(
                                Path(seed_revision["masks"]) / "000000.npz"),
                            "reference_provided": True, "independence": "not_claimed"}
                           if seed_revision is not None else
                           {"kind": "prompts_json", "reference_provided": False,
                            "independence": "not_claimed"})

            config_record = {
                "backend": "sam2_whole_video", "camera_id": config.camera,
                "person_ids": list(config.person_ids), "object_ids": list(config.object_ids),
                "max_width": config.max_width, "model": config.model,
                "checkpoint": str(config.checkpoint),
                "checkpoint_sha256": config.checkpoint_sha256,
                "propagation_profile": config.propagation_profile,
                "prompts_json": str(config.prompts_json) if config.prompts_json else None,
                "seed_revision": config.seed_revision,
                "provenance": config.provenance,
                "expected_hashes": {str(config.checkpoint): checkpoint_sha,
                                    **({str(config.prompts_json): prompts_sha}
                                       if config.prompts_json is not None else {})},
            }
            inputs = list(source_inputs) + [config.checkpoint]
            if config.prompts_json is not None:
                inputs.append(config.prompts_json)
            if seed_revision is not None:
                inputs.append(Path(seed_revision["masks"]) / "000000.npz")
            hash_inputs = [path for path in inputs if isinstance(path, Path)]

            with recording(ep, "camera_masks", config=config_record, inputs=inputs) as run:
                run.add_inputs(inputs)
                mask_dir = run.directory / "masks"
                mask_dir.mkdir(parents=True, exist_ok=True)
                records, digests = [], {}

                def write_frame(index, ids, masks):
                    path, value_sha = _write_mask_frame(mask_dir, index, ids, masks)
                    records.append({"frame": int(index), "ids": [int(v) for v in ids],
                                    "canonical_sha256": value_sha,
                                    "mask_fraction": float(masks.mean()),
                                    "timestamp_us": int(timestamps[index])})
                    digests[int(index)] = value_sha

                _run_sam2_video(config, frame_dir, declared_prompts, seed,
                                str(frame_dir), frames, write_frame, report)

                if len(records) != frames or [r["frame"] for r in records] != list(range(frames)):
                    raise RuntimeError(f"SAM produced {len(records)} masks for {frames} frames")
                output_paths = [mask_dir / f"{index:06d}.npz" for index in range(frames)]

                calibration = {"camera": config.camera, "K": K.tolist(),
                               "T_world_camera": T.tolist(),
                               "distortion": np.zeros_like(native_distortion).tolist(),
                               "rectified": True,
                               "native_K": np.asarray(native_K).tolist(),
                               "native_distortion": np.asarray(native_distortion).tolist(),
                               "coordinate_frame": world, "frames": frames,
                               "width": width, "height": height}
                source = {"episode": str(source_ep.root), "raw": str(source_ep.raw_dir),
                          "camera": config.camera, "coordinate_frame": world,
                          "source_model": source_model,
                          "frames": frames, "calibration": calibration,
                          "calibration_sha256": digest(calibration),
                          "source_clock": {"count": frames, "first_us": timestamps[0],
                                           "last_us": timestamps[-1], "values": timestamps},
                          "source_clock_sha256": digest(timestamps),
                          "rgb_sha256": rgb_hashes}
                metadata = {
                    "schema": CAMERA_MASKS_SCHEMA,
                    "backend": "sam2_whole_video",
                    "mask_source": "sam2_propagation",
                    "regeneration": "performed",
                    "mask_format": "ids_masks",
                    "selected_field": None,
                    "filename_prefix": None,
                    "camera_id": config.camera,
                    "coordinate_frame": world,
                    "width": width,
                    "height": height,
                    "frames": frames,
                    "person_ids": list(config.person_ids),
                    "object_ids": list(config.object_ids),
                    "single_id": None,
                    "roles": {str(key): value for key, value in roles.items()},
                    "source": source,
                    "source_inputs": source_pins,
                    "source_masks": None,
                    "generated_masks": {"directory": "masks", "files": records},
                    "prompts": prompts_record,
                    "seed": seed_record,
                    "provenance": config.provenance,
                    "model": {
                        "backend": config.model,
                        "sam2_version": registry["sam2_version"],
                        "sam2_commit": registry["sam2_commit"],
                        "checkpoint": str(config.checkpoint),
                        "checkpoint_sha256": config.checkpoint_sha256,
                        "checkpoint_sha256_verified": checkpoint_sha,
                        "propagation_profile": config.propagation_profile,
                        "mode": profile["mode"],
                        "chunk_frames": profile["chunk_frames"],
                        "apply_postprocessing": profile["apply_postprocessing"],
                        "device": profile["device"],
                        "precision": profile["precision"],
                        "init_state": dict(profile["init_state"]),
                        "jpeg_quality": profile["jpeg_quality"],
                        "prompt_frame": profile["prompt_frame"],
                        "binary_threshold": profile["binary_threshold"],
                    },
                    "input_sha256": {str(path): _file_sha256(path) for path in hash_inputs},
                    "reviewed_input": "not_provided",
                    "pose_estimation": "not_performed",
                    "mask_tracking": "sam2_whole_video",
                    "mask_quality": "unverified",
                    "training": "not_performed",
                    "model_weights": "used",
                    "synthesis_ready": False,
                    "grasp_success": "unverified",
                }
                metadata_path = run.directory / "camera_masks.json"
                atomic_json(metadata_path, metadata)

                # Exact mask readback from disk; never trust the write return.
                for record in records:
                    _readback_mask_frame(
                        mask_dir / f"{record['frame']:06d}.npz", height=height, width=width,
                        expected_ids=np.asarray(record["ids"], dtype=np.int64),
                        expected_sha=record["canonical_sha256"])
                readback = json.loads(metadata_path.read_text())
                if (readback.get("schema") != CAMERA_MASKS_SCHEMA
                        or readback.get("frames") != frames
                        or readback.get("roles") != metadata["roles"]
                        or readback.get("source_inputs") != metadata["source_inputs"]
                        or readback.get("generated_masks") != metadata["generated_masks"]):
                    raise RuntimeError("camera mask metadata readback differs")
                for path in hash_inputs:
                    if _file_sha256(path) != metadata["input_sha256"][str(path)]:
                        raise RuntimeError(f"tracking input hash changed: {path}")
                if any(artifact(ep, item) != pin for item, pin in zip(source_inputs, source_pins)):
                    raise RuntimeError("source camera inputs changed before completion")
                run.complete(output_paths + [metadata_path], metrics={
                    "backend": "sam2_whole_video", "regeneration": "performed",
                    "frames": frames, "masks": frames, "model": config.model,
                    "checkpoint_sha256": config.checkpoint_sha256,
                    "propagation": "full_video", "reviewed_input": "not_provided",
                    "mask_quality": "unverified", "mask_tracking": "sam2_whole_video",
                    "pose_estimation": "not_performed", "training": "not_performed",
                    "synthesis_ready": False, "grasp_success": "unverified"})
                return {"run_id": run.run_id, "path": str(run.directory),
                        "masks": str(mask_dir), "metadata": metadata}
