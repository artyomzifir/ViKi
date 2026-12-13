"""Optional labelled diagnostic compositions for a photographic render.

These are benchmark diagnostics, never dataset RGB.  The renderer core writes
nobody-labelled camera videos; this module reads those generated frames and
the declared source RGB to build the archived 4x2 mosaic, reference stack and
one reference-and-render comparison.  It uses the recorded camera reader (not
a hard-coded JPEG directory) and the background's explicit ``source_rgb``
provenance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.runs import file_hash, manifest_path


def _json(path: Path):
    return json.loads(path.read_text())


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


def write_diagnostic_frames(ep: Episode, recipe: dict, directory: Path,
                            rendered: dict, root: Path, camera_ids, *,
                            comparison_camera=None, report=None):
    """Write labelled diagnostic PNG series and return name -> directory.

    ``rendered`` maps camera ID to the label-free rendered PNG directory.  The
    source reference is read through :class:`RecordedSceneReader` at the
    recipe's archived ``source_frame_indices``; the background's declared
    ``source_rgb`` path and hash are checked first.
    """
    with np.load(directory / "motion.npz", allow_pickle=False) as motion:
        frames = np.asarray(motion["source_frame_indices"], dtype=np.int64)
        stamps = np.asarray(motion["timestamps_us"], dtype=np.int64)
    backgrounds = _json(directory / "backgrounds.json")["references"]
    sources = {}
    for camera_id in camera_ids:
        run_dir = manifest_path(ep, "scene_background",
                                backgrounds[camera_id]["run_id"]).parent
        layers = _json(run_dir / "layers.json")
        declared = Path(layers["source_rgb"])
        if not declared.is_absolute():
            declared = Path(__file__).resolve().parents[2] / declared
        recorded = ep.raw_dir / f"{camera_id}.mp4"
        if not recorded.is_file():
            raise FileNotFoundError(f"declared source RGB is missing: {recorded}")
        expected = layers.get("source_rgb_sha256")
        if expected is not None and file_hash(recorded) != expected:
            raise ValueError(f"declared source RGB changed for {camera_id}")
        clock = layers.get("source_timestamps_us")
        if not isinstance(clock, list):
            raise ValueError(f"background for {camera_id} declares no source clock")
        sources[camera_id] = {"declared": str(layers["source_rgb"]),
                              "sha256": expected, "clock": clock}
    comparison_camera = comparison_camera or recipe.get("comparison_camera")
    if comparison_camera is not None and comparison_camera not in camera_ids:
        raise ValueError("comparison camera is not selected by the recipe")
    folders = {name: root / name
               for name in ("mosaic", "reference", "comparison")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    with RecordedSceneReader(ep, tuple(camera_ids)) as reader:
        for index, stamp in enumerate(stamps):
            tiles, originals = [], []
            for camera_id in camera_ids:
                source_index = int(frames[index])
                tile = cv2.imread(
                    str(rendered[camera_id] / f"{index:06d}.png"))
                if tile is None:
                    raise ValueError(f"missing rendered frame {camera_id}/{index}")
                frame = reader.read(camera_id, source_index,
                                    max_width=tile.shape[1])
                clock = sources[camera_id]["clock"]
                if not 0 <= source_index < len(clock):
                    raise ValueError(
                        f"source clock does not cover {camera_id}/{source_index}")
                if frame.timestamp_us != int(clock[source_index]):
                    raise ValueError(f"source frame timestamp differs for {camera_id}")
                original = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                label = f"{camera_id}"
                for image in (tile.copy(), original.copy()):
                    _label(image, label)
                    cv2.rectangle(image, (0, image.shape[0] - 22),
                                  (image.shape[1], image.shape[0]),
                                  (18, 18, 18), -1)
                    cv2.putText(image,
                                f"frame {index:03d}/{len(stamps) - 1} | "
                                f"t={(int(stamp) - int(stamps[0])) / 1e6:.3f}s | "
                                "kinematic demo",
                                (9, image.shape[0] - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, .43,
                                (240, 240, 240), 1)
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
    result = {name: folder for name, folder in folders.items()
              if name != "comparison" or comparison_camera is not None}
    return result
