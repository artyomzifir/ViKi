"""Versioned, capture-bound frame-0 SAM prompt seeds.

A prompt seed is the immutable, reviewable answer to *where* an annotator put
the boxes/points for one camera. It is deliberately separate from the SAM 2
tracking stage: saving a seed performs no model load, no GPU work and no mask
math. It reads frame 0, records the exact capture it was annotated on (source
clock, world frame, resized K/T, first RGB hash) and writes one versioned run.

The same strict prompt parser is used here, by :mod:`viki.perception.mask_tracking`
and by the HTTP layer, so annotation coordinates can only enter the pipeline in
one validated shape: integer pixels, in bounds, covering exactly the declared
person/object roles.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from viki.contracts import Episode
from viki.perception.masks import _file_sha256, _ids, _provenance
from viki.perception.recorded import RecordedSceneReader
from viki.runs import (
    artifact,
    atomic_json,
    digest,
    freshness,
    load_run,
    manifest_path,
    recording,
)

CAMERA_PROMPTS_SCHEMA = "viki_camera_prompts_v1"
PROMPT_FRAME = 0
LINEAGE_BOUND = "source_rgb_frame0_bound"
LINEAGE_LEGACY = "unknown"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _prompt_mapping(payload):
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("prompts JSON must be a non-empty object")
    nested = payload.get("objects", payload.get("prompts"))
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise ValueError("prompts JSON 'objects' must be an object keyed by ID")
        return nested
    return payload


def _strict_int(value, what: str) -> int:
    """Non-bool integer pixels; reject fractions, NaN and infinities."""
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an integer, not a boolean")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number) or not number.is_integer():
            raise ValueError(f"{what} must be an integer pixel, got {value!r}")
        return int(number)
    raise ValueError(f"{what} must be an integer pixel, got {value!r}")


def _strict_id(key, what: str = "prompt ID") -> int:
    """Integer object IDs from a JSON key or list ``id``, without coercion."""
    if isinstance(key, bool):
        raise ValueError(f"{what} must be an integer, not a boolean")
    if isinstance(key, (int, np.integer)):
        return int(key)
    if isinstance(key, (float, np.floating)):
        return _strict_int(key, what)
    if isinstance(key, str):
        text = key.strip()
        if not text or (text[0] in "+-" and not text[1:].isdigit()) \
                or not text.lstrip("+-").isdigit():
            raise ValueError(f"{what} {key!r} is not an integer")
        return int(text)
    raise ValueError(f"{what} {key!r} is not an integer")


def prompt_mapping(value) -> Mapping:
    """Accept a mapping keyed by ID or a list of objects carrying ``id``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return value
    result: dict[str, Any] = {}
    for item in value:
        if not isinstance(item, Mapping) or "id" not in item:
            raise ValueError("prompt list items must be objects with an id")
        key = str(item["id"])
        if key in result:
            raise ValueError(f"prompt ID {key!r} is declared twice")
        result[key] = item
    return result


def parse_prompt_objects(payload, declared: Sequence[int], width: int, height: int,
                         *, expected_roles: Mapping[int, str] | None = None):
    """Pure parser: strict integer-pixel prompts covering exactly ``declared``.

    No I/O, no model, no mask math. Boxes and point coordinates are expressed in
    the decoded frames (the source RGB after the reader's ``max_width`` resize),
    never in native sensor pixels.
    """
    mapping = _prompt_mapping(payload)
    normalized: dict[int, dict[str, Any]] = {}
    for key, value in mapping.items():
        object_id = _strict_id(key)
        if object_id in normalized:
            raise ValueError(f"prompt ID {object_id} is declared twice")
        if not isinstance(value, Mapping):
            raise ValueError(f"prompt {object_id} must be an object")
        if "role" in value:
            role = value.get("role")
            if not isinstance(role, str) or role not in ("person", "object"):
                raise ValueError(
                    f"prompt {object_id} role must be 'person' or 'object'")
            if expected_roles is not None and expected_roles.get(object_id) != role:
                raise ValueError(
                    f"prompt {object_id} role {role!r} conflicts with the declared role")
        box = value.get("box")
        points = value.get("points")
        labels = value.get("labels")
        if box is None and points is None:
            raise ValueError(f"prompt {object_id} needs a box or points")
        item: dict[str, Any] = {"id": object_id, "label": value.get("label")}
        if box is not None:
            if isinstance(box, (str, bytes)) or len(box) != 4:
                raise ValueError(f"prompt {object_id} box must be [x1,y1,x2,y2]")
            coords = [_strict_int(v, f"prompt {object_id} box coordinate")
                      for v in box]
            x1, y1, x2, y2 = coords
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(
                    f"prompt {object_id} box is outside the {width}x{height} frames")
            item["box"] = coords
        if points is not None:
            if isinstance(points, (str, bytes)) or not points:
                raise ValueError(f"prompt {object_id} points must be non-empty")
            coords = []
            for point in points:
                if isinstance(point, (str, bytes)) or len(point) != 2:
                    raise ValueError(f"prompt {object_id} point must be [x,y]")
                x = _strict_int(point[0], f"prompt {object_id} point x")
                y = _strict_int(point[1], f"prompt {object_id} point y")
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(
                        f"prompt {object_id} point is outside the {width}x{height} frames")
                coords.append([x, y])
            if labels is None:
                point_labels = [1] * len(coords)
            else:
                if isinstance(labels, (str, bytes)) or len(labels) != len(coords):
                    raise ValueError(f"prompt {object_id} labels must be one 0/1 per point")
                point_labels = [_strict_int(v, f"prompt {object_id} label")
                                for v in labels]
                if any(value not in (0, 1) for value in point_labels):
                    raise ValueError(f"prompt {object_id} labels must be one 0/1 per point")
            item["points"] = coords
            item["labels"] = point_labels
        normalized[object_id] = item
    if set(normalized) != set(declared):
        raise ValueError(f"prompts IDs {sorted(normalized)} must exactly cover declared roles "
                         f"{sorted(declared)}")
    return normalized


def validate_camera_prompts_seed(seed, *, declared: Sequence[int], camera: str,
                                 frames: int, timestamps: Sequence[int], world: str,
                                 K: np.ndarray, T: np.ndarray,
                                 first_rgb_sha256: str, width: int, height: int,
                                 expected_roles: Mapping | None = None):
    """Reject a seed that was NOT annotated on the exact capture being tracked.

    Mirrors the ``seed_revision`` binding: same camera, roles, resized geometry,
    world frame, source clock and the exact first RGB frame. A seed is never
    trusted merely because its coordinates parse.
    """
    if not isinstance(seed, Mapping) or seed.get("schema") != CAMERA_PROMPTS_SCHEMA:
        raise ValueError("prompt seed has an unsupported schema")
    if seed.get("camera") != camera:
        raise ValueError("prompt seed belongs to a different camera")
    persons = sorted(_strict_id(v) for v in seed.get("person_ids", ()))
    objects = sorted(_strict_id(v) for v in seed.get("object_ids", ()))
    roles = {_strict_id(key): str(value)
             for key, value in (seed.get("roles") or {}).items()}
    if expected_roles is None:
        # Programmatic legacy caller: derive from the seed's own declaration.
        expected = {int(v): "person" for v in persons}
        expected.update({int(v): "object" for v in objects})
    else:
        # The caller (mask tracking) passes the exact config roles. Comparing
        # against the seed's own declaration alone would accept a person/object
        # swap for the same IDs.
        expected = {int(key): str(value) for key, value in expected_roles.items()}
        expected_persons = sorted(key for key, value in expected.items()
                                  if value == "person")
        expected_objects = sorted(key for key, value in expected.items()
                                  if value == "object")
        if persons != expected_persons or objects != expected_objects:
            raise ValueError("prompt seed person/object IDs differ from the declared roles")
    if roles != expected or set(expected) != set(declared):
        raise ValueError("prompt seed roles differ from the declared roles")
    if int(seed.get("width", -1)) != width or int(seed.get("height", -1)) != height:
        raise ValueError("prompt seed resolution differs; prompts are never rescaled")
    if int(seed.get("frames", -1)) != frames:
        raise ValueError("prompt seed frame count differs from the source clock")
    if list(seed.get("frame_indices", ())) != list(range(frames)):
        raise ValueError("prompt seed frame indices do not cover the source frames")
    if seed.get("coordinate_frame") != world:
        raise ValueError("prompt seed world frame differs from the tracking world")

    source = seed.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("prompt seed has no source identity; refusing an unknown capture")
    if source.get("camera") != camera:
        raise ValueError("prompt seed source camera differs from the tracking camera")
    if source.get("coordinate_frame") != world:
        raise ValueError("prompt seed source world frame differs from the tracking world")
    calibration = source.get("calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError("prompt seed has no source calibration; refusing unknown geometry")
    if calibration.get("camera") != camera:
        raise ValueError("prompt seed calibration camera differs")
    try:
        seed_K = np.asarray(calibration.get("K"), dtype=float)
        seed_T = np.asarray(calibration.get("T_world_camera"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("prompt seed calibration geometry is malformed") from exc
    if not np.array_equal(seed_K, K) or not np.array_equal(seed_T, T):
        raise ValueError("prompt seed resized K/T differs from the tracking calibration")
    if source.get("source_clock_sha256") != digest(timestamps):
        raise ValueError("prompt seed source clock differs from the tracking clock")
    if source.get("first_rgb_sha256") != first_rgb_sha256:
        raise ValueError("prompt seed first RGB frame differs from the tracking capture")
    return parse_prompt_objects(seed.get("prompts", {}), declared, width, height,
                                expected_roles=expected)


def _plain_camera(camera) -> str:
    if not isinstance(camera, str) or not camera.strip() or Path(camera).name != camera:
        raise ValueError("camera must be a plain non-empty camera ID")
    return camera


def _source_paths(ep: Episode, camera: str) -> list:
    return [
        ep.raw_dir / f"{camera}.mp4",
        ep.raw_dir / "timestamps.json",
        ep.raw_dir / "intrinsics.json",
        ep.raw_dir / "extrinsics.json",
        {"path": str(ep.meta_path),
         "json_fields": ["cameras", "source", "coordinate_frame", "calibration_preset",
                         "hocap_world_frame"]},
    ]


def _source_clock(reader: RecordedSceneReader, frames: int) -> list[int]:
    records = reader.timestamps
    if not records:
        raise ValueError("source timestamps.json is required to bind a prompt seed")
    if len(records) < frames:
        raise ValueError("source timestamps are shorter than the camera frame count")
    timestamps = [int(records[index]["sync_us"]) for index in range(frames)]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("source clock must be strictly increasing")
    return timestamps


def save_camera_mask_prompts(ep: Episode, *, camera: str, person_ids, object_ids=(),
                             prompts, source_episode: Episode | None = None,
                             max_width: int = 640, provenance: Any = "manual_annotation",
                             expected_first_rgb_sha256: str | None = None):
    """Write one immutable, captured-bound frame-0 prompt seed revision.

    Performs no model load, GPU allocation, mask creation or tracking. Returns
    ``{'run_id', 'path', 'prompts_json', 'roles', 'metadata'}``. Prompt
    coordinates are integer pixels in the decoded frame at ``max_width``.
    """
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    camera = _plain_camera(camera)
    persons, objects = _ids(person_ids, "person_ids"), _ids(object_ids, "object_ids")
    if set(persons) & set(objects):
        raise ValueError("person_ids and object_ids overlap")
    if not persons and not objects:
        raise ValueError("at least one person or object ID is required")
    if isinstance(max_width, bool) or not isinstance(max_width, int) \
            or not 0 < max_width <= 640:
        raise ValueError("max_width must be an integer in 1..640")
    declared_provenance = _provenance(provenance)
    if expected_first_rgb_sha256 is not None:
        if not isinstance(expected_first_rgb_sha256, str) \
                or not _SHA256.fullmatch(expected_first_rgb_sha256):
            raise ValueError("expected_first_rgb_sha256 must be a lowercase SHA-256 digest")
        expected_first_rgb_sha256 = expected_first_rgb_sha256.lower()

    source_ep = ep if source_episode is None else source_episode
    if not isinstance(source_ep, Episode):
        source_ep = Episode(Path(source_ep).expanduser().resolve())
    roles = {pid: "person" for pid in persons}
    roles.update({oid: "object" for oid in objects})
    declared = sorted(roles)

    source_inputs = _source_paths(source_ep, camera)
    source_pins = [artifact(ep, item) for item in source_inputs]

    with RecordedSceneReader(source_ep, (camera,)) as reader:
        if reader.coordinate_frame is None or not str(reader.coordinate_frame).strip():
            raise ValueError("source coordinate frame must be non-empty")
        world = str(reader.coordinate_frame).strip()
        frames = int(reader.frame_count(camera))
        if frames <= 0:
            raise ValueError("source camera has no frames")
        timestamps = _source_clock(reader, frames)
        frame = reader.read(camera, PROMPT_FRAME, max_width=max_width)
        if frame.camera_id != camera:
            raise ValueError("source reader returned a different camera")
        rgb = np.ascontiguousarray(frame.rgb)
        height, width = rgb.shape[:2]
        first_rgb_sha256 = hashlib.sha256(rgb.tobytes()).hexdigest()
        if expected_first_rgb_sha256 is not None \
                and first_rgb_sha256 != expected_first_rgb_sha256:
            raise ValueError(
                "annotated preview frame no longer matches source frame 0; "
                "reload the preview before saving prompts")
        K = np.asarray(frame.K, dtype=float).copy()
        T = np.asarray(frame.T_world_camera, dtype=float).copy()
        if not np.isfinite(K).all() or not np.isfinite(T).all():
            raise ValueError("source calibration is incomplete")

    normalized = parse_prompt_objects(prompt_mapping(prompts), declared, width, height,
                                      expected_roles=roles)
    stored_prompts = {}
    for object_id in declared:
        item = dict(normalized[object_id])
        item["role"] = roles[object_id]
        stored_prompts[str(object_id)] = item

    calibration = {"camera": camera, "K": K.tolist(), "T_world_camera": T.tolist(),
                   "coordinate_frame": world, "width": width, "height": height}
    source = {"episode": str(source_ep.root), "raw": str(source_ep.raw_dir),
              "camera": camera, "coordinate_frame": world,
              "frames": frames, "frame_indices": list(range(frames)),
              "prompt_frame": PROMPT_FRAME,
              "width": width, "height": height, "max_width": max_width,
              "calibration": calibration,
              "calibration_sha256": digest(calibration),
              "source_clock": {"count": frames, "first_us": timestamps[0],
                               "last_us": timestamps[-1], "values": timestamps},
              "source_clock_sha256": digest(timestamps),
              "first_rgb_sha256": first_rgb_sha256}
    scoped_source = {name: pin for name, pin in
                     zip(("rgb", "timestamps", "intrinsics", "extrinsics", "meta"),
                         source_pins)}
    metadata = {
        "schema": CAMERA_PROMPTS_SCHEMA,
        "kind": "camera_prompts_seed",
        "camera": camera,
        "person_ids": persons,
        "object_ids": objects,
        "roles": {str(key): value for key, value in roles.items()},
        "prompt_frame": PROMPT_FRAME,
        "width": width,
        "height": height,
        "max_width": max_width,
        "frames": frames,
        "frame_indices": list(range(frames)),
        "coordinate_frame": world,
        "source": source,
        "source_inputs": source_pins,
        "scoped_source_sha256": {
            name: pin.get("sha256") for name, pin in scoped_source.items()},
        "prompts": stored_prompts,
        "provenance": declared_provenance,
        "lineage": LINEAGE_BOUND,
        "preview_binding": ("client_sha256" if expected_first_rgb_sha256 is not None
                            else "programmatic_unverified"),
        "preview_first_rgb_sha256": expected_first_rgb_sha256,
        "reference_provided": True,
        "independence": "not_claimed",
        "mask_math": "not_performed",
        "model_weights": "not_used",
        "training": "not_performed",
        "synthesis_ready": False,
    }

    config = {"kind": "camera_prompts_seed", "camera": camera,
              "person_ids": persons, "object_ids": objects,
              "source_episode": str(source_ep.root), "max_width": max_width,
              "prompt_frame": PROMPT_FRAME, "provenance": declared_provenance,
              "expected_hashes": {str(item): pin.get("sha256")
                                  for item, pin in zip(source_inputs, source_pins)
                                  if isinstance(item, Path)}}
    with recording(ep, "camera_prompts", config=config, inputs=source_inputs) as run:
        run.add_inputs(source_inputs)
        metadata["run_id"] = run.run_id
        metadata_path = run.directory / "camera_prompts.json"
        atomic_json(metadata_path, metadata)
        readback = json.loads(metadata_path.read_text())
        if (readback.get("schema") != CAMERA_PROMPTS_SCHEMA
                or readback.get("camera") != camera
                or readback.get("roles") != metadata["roles"]
                or readback.get("source", {}).get("first_rgb_sha256") != first_rgb_sha256
                or readback.get("prompts") != metadata["prompts"]):
            raise RuntimeError("camera prompt seed readback differs")
        for item, pin in zip(source_inputs, source_pins):
            if isinstance(item, Path) and _file_sha256(item) != pin["sha256"]:
                raise RuntimeError(f"prompt seed source input changed: {item}")
        if any(artifact(ep, item) != pin for item, pin in zip(source_inputs, source_pins)):
            raise RuntimeError("source camera inputs changed before completion")
        run.complete([metadata_path], metrics={
            "kind": "camera_prompts_seed", "camera": camera,
            "person_ids": persons, "object_ids": objects, "frames": frames,
            "prompt_frame": PROMPT_FRAME, "max_width": max_width,
            "mask_math": "not_performed", "model_weights": "not_used",
            "training": "not_performed", "synthesis_ready": False})
    return {"run_id": run.run_id, "path": str(run.directory),
            "prompts_json": str(metadata_path),
            "roles": {str(key): value for key, value in roles.items()},
            "metadata": readback}


def read_camera_prompts_seed(path) -> Mapping:
    """Read and schema-check a prompt seed JSON file."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"prompt seed not found: {path}")
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping) \
            or payload.get("schema") != CAMERA_PROMPTS_SCHEMA:
        raise ValueError("not a versioned camera prompt seed")
    return payload


def camera_prompts_revision(ep: Episode, run_id: str) -> dict:
    """Read one completed, current ``camera_prompts`` revision by run ID."""
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id \
            or run_id in {".", ".."} or "\\" in run_id:
        raise ValueError("invalid camera_prompts run ID")
    load_run(ep, "camera_prompts", run_id)
    check = freshness(ep, "camera_prompts", run_id)
    if check["state"] != "current":
        raise ValueError(f"camera_prompts run {run_id} is not current: {check['reasons']}")
    directory = manifest_path(ep, "camera_prompts", run_id).parent
    metadata_path = directory / "camera_prompts.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"camera prompt seed not found: {metadata_path}")
    metadata = read_camera_prompts_seed(metadata_path)
    return {"run_id": run_id, "path": str(directory),
            "prompts_json": str(metadata_path), "metadata": metadata,
            "freshness": check}


def prompt_frame_preview(ep: Episode, camera: str, max_width: int = 640):
    """Encode frame 0 of one recorded camera for annotation.

    Uses :class:`RecordedSceneReader` and the existing pure pixel JPEG encoder.
    The returned metadata is the same geometry the prompt parser validates.
    """
    camera = _plain_camera(camera)
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise ValueError("max_width must be a positive integer")
    import cv2
    from viki.render import encode_jpeg

    with RecordedSceneReader(ep, (camera,)) as reader:
        observation = reader.read(camera, PROMPT_FRAME, max_width=max_width)
        rgb = np.ascontiguousarray(observation.rgb)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = rgb.shape[:2]
        metadata = {
            "schema": "viki_prompt_frame_v1",
            "camera": camera,
            "frame": PROMPT_FRAME,
            "width": width,
            "height": height,
            "max_width": max_width,
            "frames": int(reader.frame_count(camera)),
            "timestamp_us": int(observation.timestamp_us),
            "coordinate_frame": observation.coordinate_frame,
            "K": np.asarray(observation.K, dtype=float).tolist(),
            "T_world_camera": np.asarray(observation.T_world_camera, dtype=float).tolist(),
            "first_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        }
    return encode_jpeg(bgr), metadata


def prompt_frame_metadata(ep: Episode, camera: str, max_width: int = 640) -> dict:
    """Geometry-only frame-0 metadata; no bytes leave the perception helper."""
    _, metadata = prompt_frame_preview(ep, camera, max_width=max_width)
    return metadata
