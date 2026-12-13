"""Versioned import of reviewed per-camera instance masks.

This is an *import* stage only. It pins original mask bytes, copies the caller's
canonical boolean masks and records the source clock, calibration and RGB
digests read through :class:`RecordedSceneReader`. It never estimates poses,
tracks masks, restores images, trains a model or certifies mask quality.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from viki.contracts import Episode
from viki.runs import artifact, atomic_json, digest, freshness, load_run, manifest_path, recording
from viki.perception.recorded import RecordedSceneReader

_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORMATS = ("ids_masks", "person")
CAMERA_MASKS_SCHEMA = "viki_camera_masks_v1"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_digest(ids: np.ndarray, masks: np.ndarray) -> str:
    """Hash the exact canonical arrays, independent of NPZ container bytes."""
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    masks = np.ascontiguousarray(masks, dtype=np.bool_)
    h = hashlib.sha256()
    h.update(ids.tobytes())
    h.update(masks.tobytes())
    return h.hexdigest()


def _write_mask_frame(directory: Path, index: int, ids, masks):
    """Shared canonical writer for imported and tracked camera mask revisions."""
    ids = np.asarray(ids, dtype=np.int64)
    masks = np.asarray(masks, dtype=np.bool_)
    if ids.ndim != 1 or masks.ndim != 3 or masks.shape[0] != len(ids):
        raise ValueError("canonical masks must be ids (N,) and masks (N,H,W)")
    path = directory / f"{int(index):06d}.npz"
    np.savez_compressed(path, ids=ids, masks=masks)
    return path, _canonical_digest(ids, masks)


def _readback_mask_frame(path: Path, *, height: int, width: int, expected_ids,
                         expected_sha: str) -> None:
    """Shared readback: exact keys, dtypes, IDs and canonical values."""
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {"ids", "masks"}:
            raise RuntimeError(f"mask readback keys differ: {path}")
        ids = np.array(saved["ids"], copy=True)
        masks = np.array(saved["masks"], copy=True)
    expected_ids = np.asarray(expected_ids, dtype=np.int64)
    if ids.dtype.kind not in "iu" or not np.array_equal(ids, expected_ids):
        raise RuntimeError(f"mask IDs readback differs: {path}")
    if masks.dtype != np.dtype(np.bool_) or masks.shape != (len(expected_ids), height, width):
        raise RuntimeError(f"mask readback differs: {path}")
    if _canonical_digest(ids, masks) != expected_sha:
        raise RuntimeError(f"mask values readback differ: {path}")


def camera_mask_revision(ep: Episode, run_id: str) -> dict:
    """Read one completed, current ``camera_masks`` revision by its run ID.

    Public neighbour API: validates the run ID, freshness and schema, then
    returns the run path, canonical mask directory and metadata. It never
    imports or exposes writer internals, and never certifies mask quality.
    """
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id \
            or run_id in {".", ".."} or "\\" in run_id:
        raise ValueError("invalid camera_masks run ID")
    run = load_run(ep, "camera_masks", run_id)
    check = freshness(ep, "camera_masks", run_id)
    if check["state"] != "current":
        raise ValueError(f"camera_masks run {run_id} is not current: {check['reasons']}")
    directory = manifest_path(ep, "camera_masks", run_id).parent
    metadata_path = directory / "camera_masks.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"camera_masks metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema") != CAMERA_MASKS_SCHEMA:
        raise ValueError(f"unsupported camera_masks schema: {metadata.get('schema')!r}")
    mask_dir = directory / "masks"
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"camera_masks mask directory not found: {mask_dir}")
    return {"run_id": run_id, "path": str(directory), "masks": str(mask_dir),
            "metadata": metadata, "freshness": check}


def _resolved_file(value, name):
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    return path


def _provenance(value):
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("provenance must be declared and non-empty")
        return {"declared": value}
    if not isinstance(value, Mapping) or not value:
        raise ValueError("provenance must be a non-empty mapping or string")
    return dict(value)


def _ids(value, name):
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of integer mask IDs")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain only finite integer IDs, got {item!r}")
        result.append(int(item))
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not repeat an ID")
    return sorted(result)


def _sha_map(expected_hashes, paths):
    if not isinstance(expected_hashes, Mapping) or not expected_hashes:
        raise ValueError("expected_hashes must be a non-empty mapping of path to SHA-256")
    declared = {}
    for key, value in expected_hashes.items():
        path = Path(key).expanduser()
        if not path.is_absolute():
            raise ValueError("expected_hashes keys must be absolute paths")
        path = path.resolve()
        if not isinstance(value, str) or not _SHA256.fullmatch(value.lower()):
            raise ValueError(f"expected hash for {path} must be a SHA-256 hex digest")
        declared[path] = value.lower()
    missing = [str(path) for path in paths if path not in declared]
    unexpected = [str(path) for path in declared if path not in paths]
    if missing or unexpected:
        raise ValueError("expected_hashes must exactly cover every imported mask file and "
                         f"the optional prompts file; missing={missing} unexpected={unexpected}")
    return declared


def _require_unchanged(paths, hashes, when):
    changed = [str(path) for path in paths if _file_sha256(path) != hashes[path]]
    if changed:
        raise ValueError(f"imported mask input hash changed {when}: {changed}")


def _mask_path(directory: Path, index: int, prefix: str = ""):
    path = directory / f"{prefix}{index:06d}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing mask for source frame {index}: {path}")
    return path.resolve()


def _load_mask(path: Path, *, mask_format, width, height, declared, single_id):
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        if mask_format == "ids_masks":
            if keys != {"ids", "masks"}:
                raise ValueError(f"{path} must contain exactly ids and masks, got {sorted(keys)}")
            raw_ids = np.array(archive["ids"], copy=True)
            masks = np.array(archive["masks"], copy=True)
            if raw_ids.ndim != 1 or raw_ids.dtype.kind not in "iu":
                raise ValueError(f"{path} ids must be a 1-D integer array")
            if masks.dtype != np.dtype(np.bool_):
                raise ValueError(f"{path} masks must be boolean")
            if masks.ndim != 3 or masks.shape[1:] != (height, width):
                raise ValueError(f"{path} masks must be (N,{height},{width}), got {masks.shape}")
            ids = [int(v) for v in raw_ids]
        else:
            # The original clean person archive also carries objects, motion and
            # excluded fields. They are documented companions, not inputs here.
            if "person" not in keys:
                raise ValueError(f"{path} must contain a person field, got {sorted(keys)}")
            person = np.array(archive["person"], copy=True)
            if person.dtype != np.dtype(np.bool_):
                raise ValueError(f"{path} person must be boolean")
            if person.shape != (height, width):
                raise ValueError(f"{path} person must be {height}x{width}, got {person.shape}")
            ids = [single_id]
            masks = person[None, ...]
    if not ids:
        raise ValueError(f"{path} declares no mask IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} mask IDs are not unique: {ids}")
    unknown = sorted(set(ids) - set(declared))
    if unknown:
        raise ValueError(f"{path} has IDs with no declared role: {unknown}")
    if set(ids) != set(declared):
        raise ValueError(f"{path} mask IDs {sorted(ids)} do not align the declared union "
                         f"{sorted(declared)}")
    if masks.shape[0] != len(ids):
        raise ValueError(f"{path} ids and masks counts differ")
    # Preserve the caller's ID order exactly; never renumber implicitly.
    return np.asarray(ids, dtype=np.int64), masks


def import_camera_masks(ep: Episode, *, camera, mask_directory, person_ids, object_ids,
                        expected_hashes, provenance, prompts_json=None,
                        source_episode=None, max_width=640, mask_format="ids_masks",
                        single_id=None, filename_prefix=""):
    """Import one reviewed camera mask sequence as an immutable revision.

    ``mask_directory`` holds one ``<filename_prefix>NNNNNN.npz`` per source
    frame; the optional prefix imports existing ``camera-000000.npz`` trees.
    With ``mask_format='ids_masks'`` each archive has ``ids`` (unique integers)
    and ``masks`` (boolean ``(N,H,W)``). With ``mask_format='person'`` each
    archive has a boolean ``person`` (``H,W``) selected field; companion fields
    such as ``objects``, ``motion`` and ``excluded`` are permitted and ignored.
    ``single_id`` is required for person masks.
    """
    if mask_format not in _FORMATS:
        raise ValueError(f"mask_format must be one of {_FORMATS}")
    persons, objects = _ids(person_ids, "person_ids"), _ids(object_ids, "object_ids")
    overlap = set(persons) & set(objects)
    if overlap:
        raise ValueError(f"person_ids and object_ids overlap: {sorted(overlap)}")
    if not persons and not objects:
        raise ValueError("at least one declared person or object role is required")
    if not isinstance(filename_prefix, str) or any(c in filename_prefix for c in ("/", "\\")):
        raise ValueError("filename_prefix must be a plain file-name prefix")
    if mask_format == "person":
        if single_id is None or isinstance(single_id, bool) or not isinstance(single_id, (int, np.integer)):
            raise ValueError("person masks require an explicit integer single_id")
        single_id = int(single_id)
        if persons != [single_id] or objects:
            raise ValueError("person masks require person_ids == [single_id] and no object_ids")
    elif single_id is not None:
        raise ValueError("single_id applies only to mask_format='person'")
    roles = {pid: "person" for pid in persons}
    roles.update({oid: "object" for oid in objects})
    declared = sorted(roles)
    declared_provenance = _provenance(provenance)

    directory = Path(mask_directory).expanduser()
    if not directory.is_absolute():
        raise ValueError("mask_directory must be an absolute path")
    directory = directory.resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"mask directory not found: {directory}")
    prompts_path = _resolved_file(prompts_json, "prompts_json")

    source_ep = ep if source_episode is None else source_episode
    if not isinstance(source_ep, Episode):
        source_ep = Episode(Path(source_ep).expanduser().resolve())
    if source_ep.raw_dir != ep.raw_dir and source_ep.root != ep.root:
        # An explicitly supplied source must at minimum carry a recording.
        if not source_ep.raw_dir.is_dir():
            raise ValueError("source_episode has no raw recording")

    source_inputs = [
        source_ep.raw_dir / f"{camera}.mp4",
        source_ep.raw_dir / "timestamps.json",
        source_ep.raw_dir / "intrinsics.json",
        source_ep.raw_dir / "extrinsics.json",
        {"path": str(source_ep.meta_path),
         "json_fields": ["cameras", "source", "coordinate_frame", "calibration_preset",
                         "hocap_world_frame"]},
    ]
    source_pins = [artifact(ep, item) for item in source_inputs]

    with RecordedSceneReader(source_ep) as reader:
        if reader.coordinate_frame is None or not str(reader.coordinate_frame).strip():
            raise ValueError("source coordinate frame must be non-empty")
        world = str(reader.coordinate_frame).strip()
        frames = int(reader.frame_count(camera))
        if frames <= 0:
            raise ValueError("source camera has no frames")
        native_K, native_distortion, _native_T = reader.camera(camera)
        timestamps, rgb_hashes = [], []
        width = height = None
        K = T = None
        for index in range(frames):
            frame = reader.read(camera, index, max_width=max_width)
            if frame.camera_id != camera:
                raise ValueError("source reader returned a different camera")
            if width is None:
                height, width = frame.rgb.shape[:2]
                # Stored calibration must describe the decoded mask resolution,
                # not the native sensor matrix used before resizing.
                K = np.asarray(frame.K, dtype=float).copy()
                T = np.asarray(frame.T_world_camera, dtype=float).copy()
            elif frame.rgb.shape[:2] != (height, width):
                raise ValueError(f"source RGB shape changed at frame {index}")
            timestamps.append(int(frame.timestamp_us))
            rgb_hashes.append(hashlib.sha256(np.ascontiguousarray(frame.rgb).tobytes()).hexdigest())
    if width is None or K is None or T is None:
        raise ValueError("source camera produced no frames")
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("source clock must be strictly increasing")
    native_distortion = np.asarray(native_distortion)
    # Decoded RGB is already rectified: the processed calibration carries zero
    # distortion and keeps the raw coefficients under native_distortion. Applying
    # the native distortion again downstream would undistort twice.
    calibration = {"camera": camera, "K": K.tolist(),
                   "T_world_camera": T.tolist(),
                   "distortion": np.zeros_like(native_distortion).tolist(),
                   "rectified": True,
                   "native_K": np.asarray(native_K).tolist(),
                   "native_distortion": native_distortion.tolist(),
                   "coordinate_frame": world, "frames": frames,
                   "width": width, "height": height}

    # Resolve and pin every original mask before any canonical allocation.
    expected_names = {f"{filename_prefix}{index:06d}.npz" for index in range(frames)}
    present = {path.name for path in directory.glob("*.npz")
               if path.name.startswith(filename_prefix)}
    missing = sorted(expected_names - present)
    extra = sorted(present - expected_names)
    if missing or extra:
        raise ValueError("mask directory must contain exactly one mask per source frame; "
                         f"missing={missing} extra={extra}")
    mask_paths = [_mask_path(directory, index, filename_prefix) for index in range(frames)]
    mask_inputs = list(mask_paths) + ([prompts_path] if prompts_path else [])
    hashes = _sha_map(expected_hashes, mask_inputs)
    _require_unchanged(mask_inputs, hashes, "before allocation")
    inputs = list(source_inputs) + mask_inputs
    prompts_bytes = prompts_path.read_bytes() if prompts_path else None
    if prompts_bytes is not None:
        if not prompts_bytes.strip():
            raise ValueError("prompts_json must not be empty")
        try:
            json.loads(prompts_bytes.decode())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"prompts_json is not valid JSON: {exc}") from exc

    source = {"episode": str(source_ep.root), "raw": str(source_ep.raw_dir),
              "camera": camera, "coordinate_frame": world, "frames": frames,
              "calibration": calibration,
              "calibration_sha256": digest(calibration),
              "source_clock": {"count": frames, "first_us": timestamps[0],
                               "last_us": timestamps[-1], "values": timestamps},
              "source_clock_sha256": digest(timestamps),
              "rgb_sha256": rgb_hashes}
    config = {"backend": "reviewed_import", "camera_id": camera,
              "mask_directory": str(directory), "mask_format": mask_format,
              "filename_prefix": filename_prefix,
              "person_ids": persons, "object_ids": objects, "single_id": single_id,
              "provenance": declared_provenance,
              "expected_hashes": {str(path): hashes[path] for path in mask_inputs}}

    with recording(ep, "camera_masks", config=config, inputs=inputs) as run:
        run.add_inputs(inputs)
        mask_dir = run.directory / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        records, output_paths = [], []
        for index, source_path in enumerate(mask_paths):
            ids, masks = _load_mask(source_path, mask_format=mask_format, width=width,
                                    height=height, declared=declared, single_id=single_id)
            output, canonical_sha = _write_mask_frame(mask_dir, index, ids, masks)
            output_paths.append(output)
            records.append({"frame": index, "source": str(source_path),
                            "source_sha256": hashes[source_path],
                            "ids": ids.tolist(),
                            "canonical_sha256": canonical_sha,
                            "mask_fraction": float(masks.mean()),
                            "timestamp_us": timestamps[index]})
        if prompts_bytes is not None:
            (run.directory / "prompts.json").write_bytes(prompts_bytes)
            if _file_sha256(run.directory / "prompts.json") != hashes[prompts_path]:
                raise RuntimeError("prompts.json copy differs from the pinned hash")
            output_paths.append(run.directory / "prompts.json")

        metadata = {
            "schema": CAMERA_MASKS_SCHEMA,
            "backend": "reviewed_import",
            "mask_source": "original_npz_bytes",
            "regeneration": "not_performed",
            "mask_format": mask_format,
            "selected_field": "person" if mask_format == "person" else None,
            "filename_prefix": filename_prefix,
            "camera_id": camera,
            "coordinate_frame": world,
            "width": width,
            "height": height,
            "frames": frames,
            "person_ids": persons,
            "object_ids": objects,
            "single_id": single_id,
            "roles": {str(key): value for key, value in roles.items()},
            "source": source,
            "source_inputs": source_pins,
            "source_masks": {"directory": str(directory), "files": records},
            "prompts": ({"path": str(prompts_path), "sha256": hashes[prompts_path],
                         "copied": "prompts.json"} if prompts_path else None),
            "provenance": declared_provenance,
            "reviewed_input": "provided",
            "pose_estimation": "not_performed",
            "mask_tracking": "not_performed",
            "mask_quality": "unverified",
            "training": "not_performed",
            "model_weights": "not_used",
            "synthesis_ready": False,
            "grasp_success": "unverified",
        }
        metadata_path = run.directory / "camera_masks.json"
        atomic_json(metadata_path, metadata)

        # Read back exact expected paths and compare values with the original
        # mask load, not only with the shapes or ID lists we wrote.
        for index, (output, source_path) in enumerate(
                zip(output_paths[:len(mask_paths)], mask_paths)):
            record = records[index]
            _readback_mask_frame(output, height=height, width=width,
                                 expected_ids=np.asarray(record["ids"], dtype=np.int64),
                                 expected_sha=record["canonical_sha256"])
            original_ids, original_masks = _load_mask(
                source_path, mask_format=mask_format, width=width, height=height,
                declared=declared, single_id=single_id)
            with np.load(output, allow_pickle=False) as saved:
                ids = np.array(saved["ids"], copy=True)
                masks = np.array(saved["masks"], copy=True)
            if not np.array_equal(np.asarray(ids, dtype=np.int64), original_ids):
                raise RuntimeError(f"mask IDs differ from source: {output}")
            if not np.array_equal(masks, original_masks):
                raise RuntimeError(f"mask values differ from source: {output}")
        readback = json.loads(metadata_path.read_text())
        if (readback.get("schema") != CAMERA_MASKS_SCHEMA
                or readback.get("frames") != frames
                or readback.get("roles") != metadata["roles"]
                or readback.get("source_inputs") != metadata["source_inputs"]
                or readback.get("source_masks") != metadata["source_masks"]):
            raise RuntimeError("camera mask metadata readback differs")
        _require_unchanged(mask_inputs, hashes, "before completion")
        if any(artifact(ep, item) != pin for item, pin in zip(source_inputs, source_pins)):
            raise RuntimeError("source camera inputs changed before completion")
        run.complete(output_paths + [metadata_path], metrics={
            "backend": "reviewed_import", "regeneration": "not_performed",
            "frames": frames, "masks": frames,
            "reviewed_input": "provided", "mask_quality": "unverified",
            "pose_estimation": "not_performed", "mask_tracking": "not_performed",
            "synthesis_ready": False, "grasp_success": "unverified"})
        return {"run_id": run.run_id, "path": str(run.directory), "metadata": metadata}
