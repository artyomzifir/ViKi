"""Import the eight archived reviewed backgrounds and verify the exact copy.

The archived rig under ``data/rig_stack_20261203`` is read-only. This script
writes new ``scene_background`` runs into the selected episode; it never edits
the archive or a previous snapshot. Run it from the repository root:

    python3 scripts/import_reviewed_rig_backgrounds.py
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import Episode
from viki.reconstruction import import_camera_background
from viki.runs import file_hash, freshness
from rig_stack_common import CAMERAS, ROOT, SPLIT


def _expected(paths):
    return {str(path): file_hash(path) for path in paths}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--episode", type=Path, default=Path(SPLIT["episode"]))
    args = parser.parse_args()
    root, episode = args.root.resolve(), Episode(args.episode.resolve())
    results = []
    for camera in CAMERAS:
        layers_dir = root / camera / "inputs"
        background = root / camera / "background.png"
        depth = root / camera / "background_depth.npz"
        paths = [layers_dir / "layers.json", background, depth]
        for optional in ("plate.png", "holes.png"):
            if (layers_dir / optional).exists():
                paths.append(layers_dir / optional)
        expected = _expected(paths)
        value = import_camera_background(episode, layers_dir=layers_dir,
            background=background, depth=depth,
            provenance={"archive": str(root), "camera": camera,
                        "kind": "reviewed eight-camera photographic background"},
            expected_hashes=expected)
        directory = Path(value["path"])
        for name in ("plate.png", "holes.png"):
            source = layers_dir / name
            if not source.exists():
                continue
            if file_hash(directory / name) != expected[str(source)]:
                raise RuntimeError(f"{camera}: copied {name} differs from the pinned archive")
        imported = cv2.cvtColor(cv2.imread(str(directory / "background.png")), cv2.COLOR_BGR2RGB)
        archived = cv2.cvtColor(cv2.imread(str(background)), cv2.COLOR_BGR2RGB)
        if not np.array_equal(imported, archived):
            raise RuntimeError(f"{camera}: imported RGB differs from the archive")
        with np.load(directory / "background_depth.npz") as saved, \
                np.load(depth) as original:
            if not np.array_equal(saved["valid"], original["valid"]):
                raise RuntimeError(f"{camera}: depth validity differs")
            valid = original["valid"]
            if not np.array_equal(saved["depth_m"][valid], original["depth_m"][valid]):
                raise RuntimeError(f"{camera}: valid depth differs")
            if not np.isnan(saved["depth_m"][~valid]).all():
                raise RuntimeError(f"{camera}: invalid depth is not NaN")
        meta = json.loads((directory / "background.json").read_text())
        if (meta["backend"] != "reviewed_import" or meta["regeneration"] != "not_performed"
                or meta["synthesis_ready"] is not False or meta["grasp_success"] != "unverified"):
            raise RuntimeError(f"{camera}: readiness or generator provenance differs")
        if meta["camera"] != json.loads((layers_dir / "layers.json").read_text())["camera_calibration"]:
            raise RuntimeError(f"{camera}: camera calibration provenance differs")
        if freshness(episode, "scene_background", value["run_id"])["state"] != "current":
            raise RuntimeError(f"{camera}: imported run is not current")
        results.append({"camera": camera, "run_id": value["run_id"],
                        "rgb_pixels": int(imported.shape[0] * imported.shape[1]),
                        "depth_valid_fraction": float(meta["depth"]["valid_fraction"]),
                        "observed_rgb_support": meta["rgb_support"]["observed"],
                        "reconstructed_rgb_support": meta["rgb_support"]["reconstructed"]})
        print(json.dumps(results[-1]), flush=True)
    print(json.dumps({"stage": "reviewed_backgrounds_verified", "count": len(results),
                      "runs": results}), flush=True)


if __name__ == "__main__":
    main()
