import json

import cv2
import numpy as np
import pytest

from viki.render import composite_camera_layers


def test_obj_uv_orientation_and_bilinear_interpolation():
    from viki.render import sample_uv_texture
    texture=np.array([[[255,0,0],[0,255,0]],[[0,0,255],[255,255,255]]],np.uint8)
    values=sample_uv_texture(texture,np.array([[0,0],[1,1],[.5,.5]]))
    np.testing.assert_allclose(values,[[0,0,1],[0,1,0],[.5,.5,.5]])


def robot_layer(alpha):
    rgb = np.zeros((1, 2, 3), np.float32)
    rgb[..., 0] = alpha
    return {'rgb_premultiplied_linear': rgb, 'alpha': np.full((1, 2), alpha),
            'depth_m': np.ones((1, 2)), 'shadow': np.zeros((1, 2))}


def test_object_and_robot_overlap_follows_depth_with_partial_alpha():
    background = np.full((1, 2, 3), 255, np.uint8)
    obj = np.zeros_like(background)
    obj[..., 2] = 255
    result = composite_camera_layers(background, robot_layer(1.), obj,
        np.full((1, 2), .5), np.array([[.5, 2.]]))
    np.testing.assert_array_equal(result[0, 0], [186, 0, 186])
    np.testing.assert_array_equal(result[0, 1], [255, 0, 0])


def test_empty_layers_preserve_background_pixels():
    background = np.array([[[12, 45, 80], [197, 250, 1]]], np.uint8)
    result = composite_camera_layers(background, robot_layer(0.), background,
        np.zeros((1, 2)), np.full((1, 2), np.nan))
    np.testing.assert_array_equal(result, background)


def test_premultiplied_mesh_layers_follow_camera_depth():
    from viki.render import composite_mesh_layers
    bg=np.full((1,2,3),255,np.uint8)
    robot=robot_layer(1.)
    obj=robot_layer(.5)
    obj['rgb_premultiplied_linear'][...,0]=0
    obj['rgb_premultiplied_linear'][...,2]=.5
    obj['depth_m']=np.array([[.5,2.]])
    result=composite_mesh_layers(bg,robot,obj)
    np.testing.assert_array_equal(result[0,0],[186,0,186])
    np.testing.assert_array_equal(result[0,1],[255,0,0])


def test_background_stage_rejects_restorer_changes_outside_edit_mask(recorded_episode, tmp_path, monkeypatch):
    from viki.reconstruction import restore_camera_background
    import viki.reconstruction.background as module
    inputs = tmp_path / 'input'
    inputs.mkdir()
    image = np.full((16, 16, 3), 100, np.uint8)
    holes = np.zeros((16, 16), np.uint8)
    holes[5:10, 5:10] = 255
    cv2.imwrite(str(inputs / 'plate.png'), image)
    cv2.imwrite(str(inputs / 'holes.png'), holes)
    (inputs / 'layers.json').write_text(json.dumps({'camera': 'a'}))
    weights = inputs / 'weights.bin'
    weights.write_bytes(b'fixture')

    class ChangesEverything:
        weights_path = weights
        def __call__(self, rgb, mask):
            return np.zeros_like(rgb)
        def close(self):
            pass

    monkeypatch.setattr(module, 'create_restorer', lambda *a, **k: ChangesEverything())
    with pytest.raises(ValueError, match='protected observed pixels'):
        restore_camera_background(recorded_episode, inputs, 'migan')
    manifest = next((recorded_episode.intermediates_dir / 'runs/scene_background').glob('*/manifest.json'))
    assert json.loads(manifest.read_text())['state'] == 'error'
