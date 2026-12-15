import hashlib
import json

import cv2
import numpy as np
import pytest

from viki.contracts import Episode
from viki.reconstruction import import_camera_background


def _episode(tmp_path):
    ep = Episode(tmp_path / "episode")
    ep.raw_dir.mkdir(parents=True)
    return ep


def _inputs(tmp_path, *, depth=True, plate=True):
    directory = tmp_path / "reviewed"
    directory.mkdir()
    width, height = 8, 6
    rgb = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    holes = np.zeros((height, width), np.uint8)
    holes[2:4, 3:5] = 255
    plate_rgb = rgb.copy()
    plate_rgb[holes > 0] = 17
    cv2.imwrite(str(directory / "background.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if plate:
        cv2.imwrite(str(directory / "plate.png"), cv2.cvtColor(plate_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(directory / "holes.png"), holes)
    depth_m = np.full((height, width), np.nan, np.float32)
    valid = np.zeros((height, width), bool)
    depth_m[:2, :3] = 1.25
    valid[:2, :3] = True
    np.savez_compressed(directory / "background_depth.npz", depth_m=depth_m, valid=valid)
    clock = [0, 33333, 66666]
    layers = {
        "camera": "cam-a",
        "camera_calibration": {"id": "cam-a", "width": width, "height": height,
            "K": [[10.0, 0.0, 3.5], [0.0, 10.0, 2.5], [0.0, 0.0, 1.0]],
            "T_world_camera": np.eye(4).tolist()},
        "coordinate_frame": "lab",
        "frames": len(clock),
        "timestamps_us": clock,
        "source_timestamps_us": clock,
        "source_rgb_sha256": "a" * 64,
        "masks": {"path": "masks", "files": 3, "sha256": "b" * 64},
    }
    (directory / "layers.json").write_text(json.dumps(layers))
    paths = [directory / "layers.json", directory / "background.png"]
    if plate:
        paths += [directory / "plate.png", directory / "holes.png"]
    if depth:
        paths += [directory / "background_depth.npz"]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return directory, hashes, paths, rgb, depth_m, valid


def _call(ep, directory, hashes, **kwargs):
    return import_camera_background(ep, layers_dir=directory,
        background=directory / "background.png", depth=directory / "background_depth.npz",
        provenance={"source": "reviewed test plate"}, expected_hashes=hashes, **kwargs)


def test_reviewed_import_requires_exact_hashes_before_creating_a_run(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, *_ = _inputs(tmp_path)
    bad = dict(hashes)
    bad[str(paths[1])] = "0" * 64
    with pytest.raises(ValueError, match="hash changed"):
        _call(ep, directory, bad)
    assert not (ep.intermediates_dir / "runs" / "scene_background").exists()


def test_reviewed_import_preserves_rgb_depth_nan_and_provenance(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, rgb, depth_m, valid = _inputs(tmp_path)
    value = _call(ep, directory, hashes)
    run = value["path"]
    assert value["metadata"]["backend"] == "reviewed_import"
    assert value["metadata"]["regeneration"] == "not_performed"
    assert value["metadata"]["synthesis_ready"] is False
    assert value["metadata"]["grasp_success"] == "unverified"
    assert value["metadata"]["mask_support"] == "declared"
    result = cv2.cvtColor(cv2.imread(run + "/background.png"), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(result, rgb)
    with np.load(run + "/background_depth.npz") as saved:
        np.testing.assert_array_equal(saved["valid"], valid)
        np.testing.assert_array_equal(saved["depth_m"][valid], depth_m[valid])
        assert np.isnan(saved["depth_m"][~valid]).all()
    assert json.loads(open(run + "/background.json").read())["provenance"] == {
        "source": "reviewed test plate"}


def test_reviewed_import_rejects_background_changed_outside_holes(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, rgb, *_ = _inputs(tmp_path)
    rgb[0, 0] = 255
    cv2.imwrite(str(directory / "background.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    hashes[str(paths[1])] = hashlib.sha256((directory / "background.png").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="outside holes"):
        _call(ep, directory, hashes)


def test_reviewed_import_rejects_invalid_finite_depth(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, rgb, depth_m, valid = _inputs(tmp_path)
    depth_m[~valid] = 2.0
    np.savez_compressed(directory / "background_depth.npz", depth_m=depth_m, valid=valid)
    hashes[str(directory / "background_depth.npz")] = hashlib.sha256(
        (directory / "background_depth.npz").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="invalid depth must remain NaN"):
        _call(ep, directory, hashes)


def test_reviewed_import_without_depth_declares_unknown_nan(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, rgb, *_ = _inputs(tmp_path, depth=False)
    value = import_camera_background(ep, layers_dir=directory,
        background=directory / "background.png", provenance="reviewed",
        expected_hashes=hashes)
    assert value["metadata"]["depth"]["policy"] == "unknown"
    with np.load(value["path"] + "/background_depth.npz") as saved:
        assert np.isnan(saved["depth_m"]).all()
        assert not saved["valid"].any()


def _rewrite_png(path, array):
    assert cv2.imwrite(str(path), array)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_reviewed_import_accepts_rgba_and_drops_alpha(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, rgb, *_ = _inputs(tmp_path)
    bgra = np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                      np.full(rgb.shape[:2], 255, np.uint8)])
    hashes[str(paths[1])] = _rewrite_png(directory / "background.png", bgra)
    value = _call(ep, directory, hashes)
    result = cv2.cvtColor(cv2.imread(value["path"] + "/background.png"), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(result, rgb)


def test_reviewed_import_rejects_16bit_image(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, rgb, *_ = _inputs(tmp_path)
    wide = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.uint16) * 257
    hashes[str(paths[1])] = _rewrite_png(directory / "background.png", wide)
    with pytest.raises(ValueError, match="8-bit"):
        _call(ep, directory, hashes)


def test_reviewed_import_rejects_grayscale_image(tmp_path):
    ep = _episode(tmp_path)
    directory, hashes, paths, rgb, *_ = _inputs(tmp_path)
    hashes[str(paths[1])] = _rewrite_png(
        directory / "background.png", rgb[:, :, 0].copy())
    with pytest.raises(ValueError, match="RGB or RGBA"):
        _call(ep, directory, hashes)


def test_reviewed_import_rejects_plate_changed_after_preflight(tmp_path, monkeypatch):
    import viki.reconstruction.background as background_module
    ep = _episode(tmp_path)
    directory, hashes, paths, *_ = _inputs(tmp_path)
    real = background_module._image

    def mutate(path, name, width, height):
        image = real(path, name, width, height)
        if name == "plate":
            (directory / "plate.png").write_bytes(b"changed after preflight")
        return image

    monkeypatch.setattr(background_module, "_image", mutate)
    with pytest.raises(RuntimeError, match="copy differs from the pinned hash"):
        _call(ep, directory, hashes)


def test_reviewed_import_never_completes_when_input_changes_late(tmp_path, monkeypatch):
    import viki.reconstruction.background as background_module
    ep = _episode(tmp_path)
    directory, hashes, paths, *_ = _inputs(tmp_path)
    real = background_module.atomic_json

    def mutate(path, value):
        real(path, value)
        (directory / "plate.png").write_bytes(b"changed before completion")

    monkeypatch.setattr(background_module, "atomic_json", mutate)
    with pytest.raises(ValueError, match="changed before completion"):
        _call(ep, directory, hashes)
    manifests = list((ep.intermediates_dir / "runs" / "scene_background").glob(
        "*/manifest.json"))
    assert manifests
    assert all(json.loads(path.read_text())["state"] != "done" for path in manifests)
