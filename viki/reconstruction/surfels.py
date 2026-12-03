"""Measured-cloud surfel orientation and explicit 2DGS/3DGS rendering."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def visible_depth_support(world_points, depth, K, T_world_camera, tolerance_m=.02):
    """Count agreement and free-space conflicts; nearer occluders abstain."""
    points = (world_points - T_world_camera[:3, 3]) @ T_world_camera[:3, :3]
    in_front = points[:, 2] > .01
    uv = points @ K.T
    uv = np.rint(uv[:, :2] / np.maximum(uv[:, 2:], .01)).astype(np.int64)
    h, w = depth.shape
    inside = in_front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    reference = np.full(len(points), np.nan)
    reference[inside] = depth[uv[inside, 1], uv[inside, 0]]
    known = np.isfinite(reference) & (reference > 0)
    agreement = known & (np.abs(points[:, 2] - reference) <= tolerance_m)
    conflict = known & (points[:, 2] < reference - tolerance_m)
    return agreement, conflict


def measured_surfel_quaternions(xyz):
    """Orient local z along a PCA normal; leave the input metric cloud intact."""
    tree = cKDTree(xyz)
    quaternions = np.empty((len(xyz), 4), np.float32)
    for start in range(0, len(xyz), 8192):
        stop = min(start + 8192, len(xyz))
        _, indices = tree.query(xyz[start:stop], k=min(16, len(xyz)), workers=1)
        neighbours = xyz[indices]
        centred = neighbours - neighbours.mean(axis=1, keepdims=True)
        covariance = np.einsum('nki,nkj->nij', centred, centred)
        _, axes = np.linalg.eigh(covariance)
        normal = axes[:, :, 0]
        tangent = axes[:, :, 2]
        bitangent = np.cross(normal, tangent)
        basis = np.stack((tangent, bitangent, normal), axis=-1)
        xyzw = Rotation.from_matrix(basis).as_quat()
        quaternions[start:stop] = xyzw[:, [3, 0, 1, 2]]
    return quaternions


def render_gaussian_model(model, K, V, width, height, *, backend="3dgs",
                          sh_degree=None, distortion=False):
    """Use each model's native rasterizer for training and evaluation alike."""
    arguments = (model['means'], model['quats'],
                 model.get('scales', model.get('log_scales')).exp(),
                 model.get('opacities', model.get('opacity_logits')).sigmoid(),
                 model['sh'], V[None], K[None], width, height)
    if sh_degree is None:
        sh_degree = int(np.sqrt(model['sh'].shape[1]) - 1)
    options = dict(sh_degree=sh_degree, render_mode='RGB+ED',
                   near_plane=.01, far_plane=100.)
    if backend == "2dgs":
        from gsplat import rasterization_2dgs
        rgb, alpha, normal, surface_normal, spread, median, info = rasterization_2dgs(
            *arguments, packed=False, distloss=distortion, **options)
        info['surface_normals'] = surface_normal
        info['rendered_normals'] = normal
        info['depth_distortion'] = spread
        info['median_depth'] = median
        return rgb, alpha, info
    if backend != "3dgs":
        raise ValueError(f"unknown Gaussian backend: {backend}")
    from gsplat import rasterization
    return rasterization(*arguments, packed=True, **options)
