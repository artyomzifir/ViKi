"""Versioned photographic camera backgrounds.

The neural restoration path is retained unchanged for migration. The reviewed
import path copies an already photographed plate and measured depth; it never
regenerates RGB or depth.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from viki.contracts import Episode, strict_int64_vector
from viki.runs import recording, atomic_json, freshness, manifest_path
from .inpainting import create_restorer
from .resources import exclusive_scene_gpu

_SHA256 = re.compile(r"[0-9a-f]{64}")
_DECLARED_LAYER_KEYS = (
    "source", "clean_source", "source_rgb", "source_rgb_sha256",
    "mask_source_hash", "masks", "source_tracks_sha256",
    "object_ids", "object_representation", "object_mask", "person_id",
    "prompt_source", "prompts", "background_support_frames", "depth_policy",
    "hole_fraction", "independent_heldout_evaluation", "reserved_camera_demo",
    "background_reused_from",
)


@exclusive_scene_gpu
def restore_camera_background(ep, layers_dir, backend, *, model_dir='models/reconstruction',
                              initial_background_run=None, edit_mask=None, report=None):
    layers_dir = Path(layers_dir)
    source = layers_dir / 'layers.json'
    metadata = json.loads(source.read_text())
    plate = layers_dir / 'plate.png'
    mask = layers_dir / 'holes.png'
    rgb = cv2.cvtColor(cv2.imread(str(plate)), cv2.COLOR_BGR2RGB)
    holes = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE) > 0
    if rgb.shape[:2] != holes.shape:
        raise ValueError('background and removal mask dimensions differ')
    if backend not in {'lama', 'migan', 'flux_klein'}:
        raise ValueError('unsupported local restoration backend')
    inputs = [source, plate, mask]
    # A camera_plate run may carry measured background depth next to its
    # layers. It is copied and validated, never regenerated or filled.
    depth_source = None
    for name in ("depth.npz", "background_depth.npz"):
        candidate = layers_dir / name
        if candidate.is_file():
            depth_source = candidate
            break
    if depth_source is not None:
        inputs.append(depth_source)
    layers_bytes = source.read_bytes()
    starting_rgb = rgb
    active_mask = holes
    if initial_background_run:
        if freshness(ep, 'scene_background', initial_background_run)['state'] != 'current':
            raise ValueError('initial background is stale or incomplete')
        directory = manifest_path(ep, 'scene_background', initial_background_run).parent
        initial = json.loads((directory / 'background.json').read_text())
        if initial['camera'] != metadata['camera_calibration']:
            raise ValueError('initial background camera differs')
        starting_rgb = cv2.cvtColor(cv2.imread(str(directory / 'background.png')), cv2.COLOR_BGR2RGB)
        if starting_rgb.shape != rgb.shape or not np.array_equal(starting_rgb[~holes], rgb[~holes]):
            raise ValueError('initial background changed protected observed pixels')
        inputs += [directory / 'background.png', directory / 'background.json']
    if edit_mask:
        active_mask = cv2.imread(str(edit_mask), cv2.IMREAD_GRAYSCALE) > 0
        if active_mask.shape != holes.shape or np.any(active_mask & ~holes):
            raise ValueError('refinement mask must stay inside the original edit region')
        inputs.append(Path(edit_mask))
    emit = report or (lambda **_: None)
    with recording(ep, 'scene_background', config={'backend': backend,
                   'camera': metadata['camera'], 'layers_dir': str(layers_dir),
                   'initial_background_run': initial_background_run, 'edit_mask': edit_mask},
                   inputs=inputs) as run:
        if initial_background_run:
            run.add_dependency('scene_background', initial_background_run)
        restorer = create_restorer(backend, model_dir, report=emit)
        try:
            weights = getattr(restorer, 'weights_paths', [restorer.weights_path])
            run.add_inputs(weights)
            run.save()
            emit(stage='restore_camera_background', run_id=run.run_id, backend=backend)
            started = time.monotonic()
            restored = np.asarray(restorer(starting_rgb, active_mask))
            elapsed = time.monotonic() - started
            if restored.shape != rgb.shape or restored.dtype != np.uint8:
                raise ValueError('restoration changed image dimensions or dtype')
            if not np.array_equal(restored[~holes], rgb[~holes]):
                raise ValueError('restoration altered protected observed pixels')
            if not np.array_equal(restored[~active_mask], starting_rgb[~active_mask]):
                raise ValueError('restoration altered pixels outside its refinement mask')
            output = run.directory / 'background.png'
            if not cv2.imwrite(str(output), cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)):
                raise OSError('background image write failed')
            height, width = rgb.shape[:2]
            depth_m, valid, depth_meta = _depth(depth_source, width, height)
            if depth_source is not None:
                depth_meta['sha256'] = hashlib.sha256(depth_source.read_bytes()).hexdigest()
            depth_output = run.directory / 'background_depth.npz'
            np.savez_compressed(depth_output, depth_m=depth_m, valid=valid)
            (run.directory / 'layers.json').write_bytes(layers_bytes)
            value = {'backend': backend, 'camera': metadata['camera_calibration'],
                'coordinate_frame': metadata['coordinate_frame'], 'source_layers': str(source),
                'frames': metadata['frames'], 'timestamps_us': metadata['timestamps_us'],
                'model': restorer.metadata, 'inference_seconds': elapsed,
                'edited_fraction': float(holes.mean()), 'protected_pixels_unchanged': True,
                'active_edit_fraction': float(active_mask.mean()),
                'initial_background_run': initial_background_run,
                'background_policy': 'one static restored plate per calibrated camera',
                'depth': {'path': depth_meta['source'], 'sha256': depth_meta['sha256'],
                          'policy': depth_meta['policy'],
                          'valid_fraction': depth_meta['valid_fraction'],
                          'invalid_nan': True, 'inpainting': 'not_performed'},
                'source_layers_sha256': hashlib.sha256(layers_bytes).hexdigest(),
                'synthesis_ready': False}
            atomic_json(run.directory / 'background.json', value)
            readback = cv2.cvtColor(cv2.imread(str(output), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            if readback.shape != rgb.shape or not np.array_equal(readback, restored):
                raise RuntimeError('background PNG readback differs from restored RGB')
            with np.load(depth_output, allow_pickle=False) as saved:
                if not _exact(saved['depth_m'], depth_m) or not _exact(saved['valid'], valid):
                    raise RuntimeError('depth readback differs from its source')
            if (run.directory / 'layers.json').read_bytes() != layers_bytes:
                raise RuntimeError('layers readback differs from the source layers')
            run.complete([output, depth_output, run.directory / 'background.json',
                          run.directory / 'layers.json'], metrics={
                'backend': backend, 'inference_seconds': elapsed, 'edited_fraction': float(holes.mean()),
                'protected_pixels_unchanged': True,
                'depth_valid_fraction': float(valid.mean()), 'synthesis_ready': False})
            return {'run_id': run.run_id, 'path': str(run.directory), 'metadata': value}
        finally:
            restorer.close()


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


def _optional_file(path, name):
    path = Path(path)
    if not path.exists():
        return None
    return _resolved_file(path, name)


def _sha256_map(expected_hashes, paths):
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
        raise ValueError(f"expected_hashes must exactly cover the imported files; "
                         f"missing={missing} unexpected={unexpected}")
    return declared


def _require_unchanged(paths, hashes, when):
    changed = [str(path) for path in paths
               if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path]]
    if changed:
        raise ValueError(f"reviewed input hash changed {when}: {changed}")


def _provenance(value):
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("provenance must be declared and non-empty")
        return {"declared": value}
    if not isinstance(value, Mapping) or not value:
        raise ValueError("provenance must be a non-empty mapping or string")
    return dict(value)


def _clock(layers, key):
    if key not in layers:
        raise ValueError(f"layers.json is missing {key}")
    try:
        values = strict_int64_vector(layers[key], name=key)
    except ValueError as exc:
        raise ValueError(f"layers.json {key} must be explicit integer microseconds: {exc}") from exc
    if np.any(values[1:] <= values[:-1]):
        raise ValueError(f"layers.json {key} must be strictly increasing")
    return values


def _camera(layers):
    calibration = layers.get("camera_calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError("layers.json camera_calibration must be a mapping")
    camera = layers.get("camera")
    if not isinstance(camera, str) or not camera.strip():
        raise ValueError("layers.json camera must be a non-empty camera ID")
    if calibration.get("id") != camera:
        raise ValueError("layers.json camera and camera_calibration.id differ")
    width, height = calibration.get("width"), calibration.get("height")
    if (not isinstance(width, int) or isinstance(width, bool) or width <= 0
            or not isinstance(height, int) or isinstance(height, bool) or height <= 0):
        raise ValueError("camera width and height must be positive integers")
    try:
        K = np.asarray(calibration.get("K"), dtype=np.float64)
        T = np.asarray(calibration.get("T_world_camera"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("camera K and T_world_camera must be numeric") from exc
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("camera K must be a finite 3x3 matrix")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not (0 <= K[0, 2] < width) or not (0 <= K[1, 2] < height):
        raise ValueError("camera K has an invalid focal length or principal point")
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("camera T_world_camera must be a finite 4x4 transform")
    if not np.array_equal(T[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError("camera T_world_camera must be a rigid transform")
    rotation = T[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-5)):
        raise ValueError("camera T_world_camera rotation must be orthonormal with determinant 1")
    world = layers.get("coordinate_frame")
    if not isinstance(world, str) or not world.strip():
        raise ValueError("layers.json coordinate_frame must declare the world")
    frames = layers.get("frames")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
        raise ValueError("layers.json frames must be a positive integer")
    return camera, dict(calibration), world, frames


def _image(path, name, width, height):
    # Decode without conversion: a 16-bit plate or a grayscale mask must be
    # rejected rather than silently quantised to 8-bit by IMREAD_COLOR.
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"{name} is not a decodable image: {path}")
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must be 8-bit, got {image.dtype}; convert explicitly")
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"{name} must be RGB or RGBA, got shape {image.shape}")
    if image.shape[:2] != (height, width):
        raise ValueError(f"{name} must be {width}x{height}, got {image.shape[1]}x{image.shape[0]}")
    if image.shape[2] == 4:
        image = image[:, :, :3]
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _depth(path, width, height):
    if path is None:
        return (np.full((height, width), np.nan, np.float32),
                np.zeros((height, width), bool), {"policy": "unknown", "source": None,
                "sha256": None, "valid_fraction": 0.0, "inpainting": "not_performed"})
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"depth_m", "valid"}:
            raise ValueError("depth archive must contain exactly depth_m and valid")
        depth_m = np.array(archive["depth_m"], copy=True)
        valid = np.array(archive["valid"], copy=True)
    if depth_m.shape != (height, width) or valid.shape != (height, width):
        raise ValueError("depth archive dimensions must match the camera")
    if depth_m.dtype.kind != "f" or valid.dtype != np.dtype(np.bool_):
        raise ValueError("depth archive needs floating depth_m and boolean valid")
    if np.any(np.isinf(depth_m)):
        raise ValueError("depth archive contains infinite depth")
    if not np.isfinite(depth_m[valid]).all() or np.any(depth_m[valid] <= 0):
        raise ValueError("valid depth must be finite and positive")
    if not np.isnan(depth_m[~valid]).all():
        raise ValueError("invalid depth must remain NaN")
    return depth_m, valid, {"policy": "measured", "source": str(path), "sha256": None,
                            "valid_fraction": float(valid.mean()), "inpainting": "not_performed"}


def _exact(first, second):
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if first.dtype.kind == "f":
        return np.array_equal(first.view(np.uint8), second.view(np.uint8))
    return np.array_equal(first, second)


def import_camera_background(ep: Episode, *, layers_dir, background, depth=None,
                             provenance, expected_hashes):
    """Import a reviewed photographic camera background and measured depth.

    Every imported file must be absolute, resolved and covered by an exact
    caller-supplied SHA-256. No RGB or depth is generated.
    """
    layers_dir = Path(layers_dir).expanduser()
    if not layers_dir.is_absolute():
        raise ValueError("layers_dir must be an absolute path")
    layers_dir = layers_dir.resolve()
    layer_path = _resolved_file(layers_dir / "layers.json", "layers")
    background_path = _resolved_file(background, "background")
    depth_path = _resolved_file(depth, "depth")
    plate_path = _optional_file(layers_dir / "plate.png", "plate")
    holes_path = _optional_file(layers_dir / "holes.png", "holes")
    if (plate_path is None) != (holes_path is None):
        raise FileNotFoundError("plate.png and holes.png must both exist or neither")
    declared_provenance = _provenance(provenance)

    inputs = [layer_path] + ([depth_path] if depth_path else [])
    inputs += [background_path]
    inputs += [plate_path, holes_path] if plate_path else []
    inputs = list(dict.fromkeys(inputs))
    hashes = _sha256_map(expected_hashes, inputs)
    _require_unchanged(inputs, hashes, "before allocation")
    layer_bytes = layer_path.read_bytes()

    layers = json.loads(layer_bytes.decode())
    camera, calibration, world, frames = _camera(layers)
    source_clock = _clock(layers, "source_timestamps_us")
    action_clock = _clock(layers, "timestamps_us")
    if frames != len(source_clock) or frames != len(action_clock):
        raise ValueError("layers.json frames must equal both declared clocks")
    width, height = calibration["width"], calibration["height"]
    rgb = _image(background_path, "background", width, height)
    holes = None
    plate = None
    if plate_path:
        plate = _image(plate_path, "plate", width, height)
        holes_image = cv2.imread(str(holes_path), cv2.IMREAD_UNCHANGED)
        if holes_image is None:
            raise ValueError("holes.png is not a decodable mask")
        if holes_image.dtype != np.uint8:
            raise ValueError(f"holes.png must be 8-bit, got {holes_image.dtype}")
        if holes_image.ndim == 3 and holes_image.shape[2] == 1:
            holes_image = holes_image[:, :, 0]
        if holes_image.shape != (height, width):
            raise ValueError(f"holes.png must be a single-channel {width}x{height} mask, "
                             f"got {holes_image.shape}")
        holes = holes_image > 0
        if not np.array_equal(rgb[~holes], plate[~holes]):
            raise ValueError("imported background differs from plate outside holes")
    depth_m, valid, depth_meta = _depth(depth_path, width, height)
    if depth_path is not None:
        depth_meta["sha256"] = hashes[depth_path]

    declared = {key: layers[key] for key in _DECLARED_LAYER_KEYS if key in layers}
    observed = "declared" if ("source_rgb" in layers or "source_rgb_sha256" in layers
                              or plate is not None) else "unknown"
    reconstructed = "declared" if plate is not None else "unknown"
    mask_support = "declared" if "masks" in layers else "unknown"

    def stamps(clock):
        return {"count": int(len(clock)), "first_us": int(clock[0]),
                "last_us": int(clock[-1]), "values": clock.tolist()}

    config = {"backend": "reviewed_import", "camera_id": camera,
              "layers_dir": str(layers_dir), "background": str(background_path),
              "depth": str(depth_path) if depth_path else None,
              "plate": str(plate_path) if plate_path else None,
              "holes": str(holes_path) if holes_path else None,
              "provenance": declared_provenance,
              "expected_hashes": {str(path): hashes[path] for path in inputs}}
    with recording(ep, "scene_background", config=config, inputs=inputs) as run:
        run.add_inputs(inputs)
        output = run.directory / "background.png"
        if not cv2.imwrite(str(output), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError("background image write failed")
        depth_output = run.directory / "background_depth.npz"
        np.savez_compressed(depth_output, depth_m=depth_m, valid=valid)
        (run.directory / "layers.json").write_bytes(layer_bytes)
        if plate_path:
            for source_path, name in ((plate_path, "plate.png"), (holes_path, "holes.png")):
                # The source may have changed since preflight; the copy is only
                # acceptable if its bytes still match the caller's pinned hash.
                (run.directory / name).write_bytes(source_path.read_bytes())
                copied = hashlib.sha256((run.directory / name).read_bytes()).hexdigest()
                if copied != hashes[source_path]:
                    raise RuntimeError(f"{name} copy differs from the pinned hash")

        value = {
            "schema": "viki_camera_background_v2",
            "backend": "reviewed_import",
            "regeneration": "not_performed",
            "generator": None,
            "camera": calibration,
            "camera_id": camera,
            "coordinate_frame": world,
            "source_layers": str(layer_path),
            "source_layers_sha256": hashes[layer_path],
            "frames": frames,
            "source_clock": stamps(source_clock),
            "action_clock": stamps(action_clock),
            "background": {"path": str(background_path), "sha256": hashes[background_path],
                           "observed_rgb_support": observed,
                           "reconstructed_rgb_support": reconstructed},
            "rgb_support": {"observed": observed, "reconstructed": reconstructed},
            "mask_support": mask_support,
            "source_mask": layers.get("masks"),
            "removal_mask": ({"path": str(holes_path), "sha256": hashes[holes_path],
                              "hole_fraction": float(holes.mean())}
                             if holes is not None else None),
            "plate": ({"path": str(plate_path), "sha256": hashes[plate_path]}
                      if plate_path else None),
            "depth": {"path": depth_meta["source"], "sha256": depth_meta["sha256"],
                      "policy": depth_meta["policy"],
                      "valid_fraction": depth_meta["valid_fraction"],
                      "invalid_nan": True, "inpainting": "not_performed"},
            "declared": declared,
            "provenance": declared_provenance,
            "background_policy": "one reviewed photographic plate per calibrated camera",
            "synthesis_ready": False,
            "grasp_success": "unverified",
        }
        atomic_json(run.directory / "background.json", value)

        # Read every output back before publishing completion.
        readback = cv2.cvtColor(cv2.imread(str(output), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if readback.shape != rgb.shape or not np.array_equal(readback, rgb):
            raise RuntimeError("background PNG readback differs from imported RGB")
        with np.load(depth_output, allow_pickle=False) as saved:
            if not _exact(saved["depth_m"], depth_m) or not _exact(saved["valid"], valid):
                raise RuntimeError("depth readback differs from imported depth")
        pub = json.loads((run.directory / "background.json").read_text())
        if pub.get("backend") != "reviewed_import" or pub.get("camera") != calibration:
            raise RuntimeError("background metadata readback differs")
        if (run.directory / "layers.json").read_bytes() != layer_bytes:
            raise RuntimeError("layers readback differs from imported layers")
        # Re-hash every required input immediately before completion. A source
        # changed after preflight or during copying must leave this run
        # immutable and incomplete, never publish a snapshot of drifting bytes.
        _require_unchanged(inputs, hashes, "before completion")
        run.complete([output, depth_output, run.directory / "background.json",
                      run.directory / "layers.json"]
                     + ([run.directory / "plate.png", run.directory / "holes.png"]
                        if plate_path else []),
                     metrics={"backend": "reviewed_import", "regeneration": "not_performed",
                              "valid_fraction": float(valid.mean()),
                              "rgb_support": {"observed": observed,
                                              "reconstructed": reconstructed},
                              "synthesis_ready": False, "grasp_success": "unverified"})
        return {"run_id": run.run_id, "path": str(run.directory), "metadata": value}
