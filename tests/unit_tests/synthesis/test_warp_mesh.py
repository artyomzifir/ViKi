"""Optional real-CUDA checks for calibrated geometry, UV and depth visibility."""
import numpy as np
import pytest


def test_cuda_texture_projection_and_measured_occlusion():
    wp = pytest.importorskip('warp')
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip('real CUDA device required; no CPU rendering fallback')
    from viki.synthesis.warp_mesh import CudaRigRenderer
    vertices = np.array([[-2, -2, 2], [2, -2, 2], [2, 2, 2], [-2, 2, 2]], np.float32)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    vertex_uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    texture = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], np.uint8)
    geometry = [(0, vertices, np.tile([0, 0, -1], (4, 1)).astype(np.float32), triangles,
        np.ones(3, np.float32), vertex_uv[triangles], texture, True)]
    camera = {'width': 32, 'height': 32, 'K': [[16, 0, 16], [0, 16, 16], [0, 0, 1]],
        'T_world_camera': np.eye(4)}
    backgrounds = np.tile(np.array([51, 102, 153], np.uint8), (2, 32, 32, 1))
    depths = np.full((2, 32, 32), np.nan, np.float32)
    depths[1] = 1  # Measured background lies in front of the mesh at z=2.
    renderer = CudaRigRenderer(geometry, [camera, camera], backgrounds, depths)
    image, measurements = renderer.render(np.eye(4)[None])
    # Independent analytical texture coordinates on the plane, including 2x SS.
    samples = []
    for dx, dy in [(-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)]:
        a, b = (8+dx)/32, (8+dy)/32
        colour = (1-a)*(1-b)*texture[0, 0]+a*(1-b)*texture[0, 1]+(1-a)*b*texture[1, 0]+a*b*texture[1, 1]
        samples.append((colour/255)**2.2)
    expected = np.rint(np.mean(samples, axis=0)**(1/2.2)*255)
    np.testing.assert_allclose(image[0, 8, 8], expected, atol=1)
    np.testing.assert_array_equal(image[1], backgrounds[1])
    assert measurements['visible_pixel_area'][0] > 900
    assert measurements['visible_pixel_area'][1] == 0
    assert measurements['clipped_supersamples'][1] > 3600
    # Refit must move the actual mesh, not retain its initial BVH geometry.
    moved = np.eye(4)[None]
    moved[0, 0, 3] = 20
    image, measurements = renderer.render(moved)
    np.testing.assert_array_equal(image, backgrounds)
    assert measurements['visible_pixel_area'] == [0, 0]
