"""Optional labelled diagnostic compositions for a photographic render.

These are benchmark diagnostics, never dataset RGB.  The renderer core writes
label-free camera videos; this module reads those generated frames and the
recorded source RGB to build the archived 4x2 mosaic, reference stack and one
reference-and-render comparison.  It uses the recorded camera reader (not a
hard-coded JPEG directory) and the background's explicit ``source_rgb``
provenance, which may point at a capture episode other than the rendered one.

Reference pixels go through the fixed ``legacy_jpeg96`` benchmark profile so a
diagnostic series reproduces the archived reference JPEG round-trip exactly;
that compression is never applied to the label-free core RGB outputs.
"""
from __future__ import annotations

import json
import math
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import WORKSPACE_ROOT, Episode
from viki.perception import RecordedSceneReader
from viki.runs import file_hash, manifest_path

DIAGNOSTIC_PROFILE = "legacy_jpeg96"
DIAGNOSTIC_JPEG_QUALITY = 96

_DEPENDENT_FILES = ("intrinsics.json", "extrinsics.json", "timestamps.json")


def _json(path: Path):
    return json.loads(path.read_text())


def _workspace_path(name) -> Path:
    """Resolve an absolute or workspace-relative recorded path."""
    path = Path(name)
    if not path.is_absolute():
        return WORKSPACE_ROOT / path
    if path.exists():
        return path
    try:
        relative = path.relative_to("/app")
    except ValueError:
        return path
    return WORKSPACE_ROOT / relative


class _Source:
    """One camera's recorded capture, resolved from its declared source RGB."""

    def __init__(self, camera_id: str, reference: dict, background: dict):
        layers_path = reference["directory"] / "layers.json"
        layers = _json(layers_path)
        if "source_rgb" not in layers:
            raise ValueError(f"background for {camera_id} declares no source_rgb")
        path = _workspace_path(layers["source_rgb"])
        if not path.is_file():
            raise FileNotFoundError(f"declared source RGB is missing: {path}")
        expected = layers.get("source_rgb_sha256")
        if expected is None:
            raise ValueError(f"declared source RGB has no sha256 for {camera_id}")
        if file_hash(path) != expected:
            raise ValueError(f"declared source RGB changed for {camera_id}")
        if path.suffix != ".mp4" or path.parent.name != "raw":
            raise ValueError(f"source RGB is not a raw camera capture: {path}")
        if path.stem != camera_id:
            raise ValueError(
                f"source RGB {path.stem!r} does not feed rendered camera {camera_id!r}")
        root = path.parent.parent
        if not (root / "meta.json").is_file():
            raise ValueError(f"source RGB has no scoped episode metadata: {root}")
        self.camera_id = camera_id
        self.path = path
        self.sha256 = expected
        self.episode = Episode(root)
        self.layers_path = layers_path
        self.clock = layers.get("source_timestamps_us")
        if not isinstance(self.clock, list) or not self.clock:
            raise ValueError(f"background for {camera_id} declares no source clock")
        self.reserved = layers.get("reserved_camera_demo")
        self.background = background

    @property
    def dependencies(self) -> list[Path]:
        paths = [self.path, self.layers_path]
        paths += [self.episode.raw_dir / name for name in _DEPENDENT_FILES]
        return paths


def _sources(ep: Episode, recipe: dict, directory: Path):
    """Resolve every pinned camera source and the background calibration."""
    backgrounds = _json(directory / "backgrounds.json")["references"]
    sources = {}
    for camera_id, reference in backgrounds.items():
        run_dir = manifest_path(ep, "scene_background", reference["run_id"]).parent
        background = _json(run_dir / "background.json")
        sources[camera_id] = _Source(
            camera_id, {"directory": run_dir, **reference}, background)
    return sources


_META_FIELDS = ["source", "hocap_world_frame", "coordinate_frame", "cameras",
                "calibration_preset"]


def diagnostic_input_paths(ep: Episode, recipe: dict,
                           directory: Path) -> list[Path | dict]:
    """Return every source input a diagnostic render depends on.

    The render stage pins these as run inputs before it allocates the renderer,
    so a capture that changed after the recipe was saved cannot silently feed
    labelled diagnostic frames.  Each source episode's ``meta.json`` is pinned
    by a scoped field digest instead of its whole bytes, because the diagnostic
    render may mark stages on that same episode.  Nothing here is written.
    """
    sources = _sources(ep, recipe, directory)
    ordered, seen = [], set()
    for camera_id in sorted(sources):
        for path in sources[camera_id].dependencies:
            try:
                resolved = Path(path).resolve()
            except OSError:
                resolved = Path(path)
            if resolved not in seen:
                seen.add(resolved)
                ordered.append(Path(path))
    scoped = {}
    for camera_id in sorted(sources):
        source = sources[camera_id]
        scoped.setdefault(source.episode.root, {
            "path": str(source.episode.meta_path), "json_fields": list(_META_FIELDS)})
    return ordered + list(scoped.values())


def _legacy_jpeg96(bgr: np.ndarray) -> np.ndarray:
    """Fixed benchmark reference profile: encode and decode one 96-quality JPEG."""
    ok, buffer = cv2.imencode(
        ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, DIAGNOSTIC_JPEG_QUALITY])
    if not ok:
        raise OSError("legacy_jpeg96 encode failed")
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError("legacy_jpeg96 decode failed")
    return image


def _resized_intrinsics(K, source_shape, target_shape) -> np.ndarray:
    source_h, source_w = source_shape
    target_h, target_w = target_shape
    scale = np.array([target_w / source_w, target_h / source_h], float)
    resized = np.array(K, float, copy=True)
    resized[:2, :] *= scale[:, None]
    resized[:2, 2] += (scale - 1) / 2
    return resized


def _validate_registration(camera_id, frame, background, recipe, tile_shape):
    camera = background.get("camera") or {}
    for key in ("width", "height", "K", "T_world_camera"):
        if key not in camera:
            raise ValueError(f"background for {camera_id} declares no camera {key}")
    if frame.coordinate_frame != background.get("coordinate_frame"):
        raise ValueError(f"source {camera_id} world frame differs from its background")
    if recipe.get("coordinate_frame") not in (None, frame.coordinate_frame):
        raise ValueError(f"recipe coordinate frame differs for {camera_id}")
    expected_K = _resized_intrinsics(
        camera["K"], (camera["height"], camera["width"]), tile_shape)
    if not np.allclose(frame.K, expected_K, rtol=0, atol=1e-6):
        raise ValueError(f"resized intrinsics differ for {camera_id}")
    if not np.allclose(
            frame.T_world_camera, np.asarray(camera["T_world_camera"], float),
            rtol=0, atol=1e-9):
        raise ValueError(f"camera extrinsic differs for {camera_id}")


def _label(image, text):
    cv2.rectangle(image, (0, 0), (image.shape[1], 29), (18, 18, 18), -1)
    cv2.putText(image, text, (9, 20), cv2.FONT_HERSHEY_SIMPLEX, .5,
                (240, 240, 240), 1)


def _grid(tiles):
    count = len(tiles)
    columns = min(4, count)
    rows = math.ceil(count / columns)
    height, width = tiles[0].shape[:2]
    canvas = np.zeros((rows * height, columns * width, 3), np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        canvas[row * height:(row + 1) * height,
               column * width:(column + 1) * width] = tile
    return canvas


def _label_camera_frame(camera_id, frame_index, total, stamp, first_stamp,
                        tile, original, source):
    """Label real working copies in place; the caller owns both arrays."""
    label = camera_id
    if source.reserved:
        label += " | " + (source.reserved if isinstance(source.reserved, str)
                          else "reserved_camera_demo")
    for image in (tile, original):
        _label(image, label)
        cv2.rectangle(image, (0, image.shape[0] - 22),
                      (image.shape[1], image.shape[0]), (18, 18, 18), -1)
        cv2.putText(image,
                    f"frame {frame_index:03d}/{total - 1} | "
                    f"t={(int(stamp) - int(first_stamp)) / 1e6:.3f}s | "
                    "kinematic demo",
                    (9, image.shape[0] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1)


def write_diagnostic_frames(ep: Episode, recipe: dict, directory: Path,
                            rendered: dict, root: Path, camera_ids, *,
                            comparison_camera=None, report=None):
    """Write labelled diagnostic PNG series and return name -> directory.

    ``rendered`` maps camera ID to the label-free rendered PNG directory.  The
    source reference is read through :class:`RecordedSceneReader` from whichever
    capture episode its declared ``source_rgb`` belongs to, and its hash, clock,
    resized intrinsics and world frame are checked against the pinned
    background.  Only the reference RGB passes the fixed ``legacy_jpeg96``
    benchmark profile; rendered PNG tiles stay lossless.  Labels are drawn on
    real working copies of both.
    """
    with np.load(directory / "motion.npz", allow_pickle=False) as motion:
        frames = np.asarray(motion["source_frame_indices"], dtype=np.int64)
        stamps = np.asarray(motion["timestamps_us"], dtype=np.int64)
    if frames.size != stamps.size:
        raise ValueError("source frame indices do not cover every action timestamp")
    sources = _sources(ep, recipe, directory)
    comparison_camera = comparison_camera or recipe.get("comparison_camera")
    if comparison_camera is not None and comparison_camera not in camera_ids:
        raise ValueError("comparison camera is not selected by the recipe")

    names = ["mosaic", "reference"]
    if comparison_camera is not None:
        names.append("comparison")
    folders = {name: root / name for name in names}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    groups = {}
    for camera_id in camera_ids:
        groups.setdefault(sources[camera_id].episode.root, []).append(camera_id)

    with ExitStack() as stack:
        readers = {
            root_path: stack.enter_context(
                RecordedSceneReader(Episode(root_path), tuple(cameras)))
            for root_path, cameras in groups.items()
        }
        for index, stamp in enumerate(stamps):
            tiles, originals = [], []
            for camera_id in camera_ids:
                source = sources[camera_id]
                source_index = int(frames[index])
                if not 0 <= source_index < len(source.clock):
                    raise ValueError(
                        f"source clock does not cover {camera_id}/{source_index}")
                tile = cv2.imread(str(rendered[camera_id] / f"{index:06d}.png"))
                if tile is None:
                    raise ValueError(f"missing rendered frame {camera_id}/{index}")
                reader = readers[source.episode.root]
                frame = reader.read(camera_id, source_index,
                                    max_width=tile.shape[1])
                if frame.timestamp_us != int(source.clock[source_index]):
                    raise ValueError(f"source frame timestamp differs for {camera_id}")
                _validate_registration(
                    camera_id, frame, source.background, recipe, tile.shape[:2])
                original = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                original = _legacy_jpeg96(original)
                _label_camera_frame(
                    camera_id, index, len(stamps), stamp, stamps[0],
                    tile, original, source)
                tiles.append(tile)
                originals.append(original)
                if camera_id == comparison_camera:
                    comparison = np.concatenate((original, tile), 1)
                    if not cv2.imwrite(
                            str(folders["comparison"] / f"{index:06d}.png"),
                            comparison):
                        raise OSError("diagnostic comparison frame write failed")
            mosaic = _grid(tiles)
            reference = _grid(originals)
            for name, image in (("mosaic", mosaic), ("reference", reference)):
                if not cv2.imwrite(str(folders[name] / f"{index:06d}.png"), image):
                    raise OSError(f"diagnostic {name} frame write failed")
            if report is not None and index % 20 == 0:
                report(stage="diagnostic", frame=index, total=len(stamps))

    profile = {
        "schema": "viki_photographic_diagnostic_profile_v1",
        "profile": DIAGNOSTIC_PROFILE,
        "jpeg_quality": DIAGNOSTIC_JPEG_QUALITY,
        "camera_ids": list(camera_ids),
        "comparison_camera": comparison_camera,
        "dependencies": [str(item.get("path") if isinstance(item, dict) else item)
                         for item in diagnostic_input_paths(ep, recipe, directory)],
        "sources": {
            camera_id: {"path": str(source.path), "sha256": source.sha256,
                        "source_frame_indices": [int(v) for v in frames],
                        "source_clock": [int(v) for v in source.clock]}
            for camera_id, source in sources.items()
            if camera_id in camera_ids
        },
        "labelled_diagnostics": True,
        "core_rgb_outputs_compressed": False,
        "rendered_tile_lossless": True,
    }
    (root / "diagnostic_profile.json").write_text(json.dumps(profile, indent=2))
    return folders
