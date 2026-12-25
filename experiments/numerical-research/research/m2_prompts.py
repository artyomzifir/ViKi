"""RQ2 M2: table-plane depth background and automatic SAM prompts.

Only raw RGB-D images, camera intrinsics/extrinsics and the known table plane
(z = 0 in the HO-Cap tag_1 world frame) are used.  Reference HO-Cap masks and
object poses are never read here.
"""
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np

from viki.contracts import CalibrationExtrinsics
from viki.perception.auto_prompts import (
    AutoPromptConfig, _CameraSamples, _box_from_uv, _component_record,
    _effective_config, _interior_point, _select_prompt_components,
)
from viki.perception.cloud import _voxel_downsample_indices
from viki.perception.segmentation import PROMPT_SCHEMA

M2_METHOD = 'table_plane_depth_components_v2'
# Cameras that cannot see the table at all in the HO-Cap rig; they necessarily
# use the known world table plane rather than a RANSAC fit.
NO_TABLE_CAMERAS = ('037522251142', '115422250549')
# Shoulder cameras can be partly occluded by the operator, but usually see enough
# table to fit the plane.
OCCLUDED_SHOULDER_CAMERAS = ('108222250342', '117222250549')


def _frame_from_archive(archive, camera, frame):
    with tarfile.open(archive) as source:
        depth_member = source.extractfile(f'{camera}-{frame:06d}.depth.png')
        color_member = source.extractfile(f'{camera}-{frame:06d}.color.jpg')
        if depth_member is None or color_member is None:
            raise FileNotFoundError(f'missing HO-Cap RGB-D for {camera} frame {frame}')
        depth = cv2.imdecode(np.frombuffer(depth_member.read(), np.uint8),
                             cv2.IMREAD_UNCHANGED)
        color = cv2.imdecode(np.frombuffer(color_member.read(), np.uint8),
                             cv2.IMREAD_COLOR)
    if depth is None or depth.dtype != np.uint16:
        raise ValueError(f'invalid uint16 depth for {camera} frame {frame}')
    if color is None or color.shape[:2] != depth.shape:
        raise ValueError(f'RGB and depth sizes differ for {camera} frame {frame}')
    return depth, color


def _calibrations(ep):
    ep = Path(ep)
    intrinsics = json.loads((ep / 'raw/intrinsics.json').read_text())
    extrinsics = json.loads((ep / 'raw/extrinsics.json').read_text())
    meta = json.loads((ep / 'meta.json').read_text())
    result = {}
    for camera in meta['cameras']:
        entry = intrinsics[camera]
        color = entry.get('color') or entry
        K = np.array([[color['fx'], 0, color['cx']],
                      [0, color['fy'], color['cy']],
                      [0, 0, 1]], np.float64)
        dist = np.asarray(color.get('dist_coeffs') or [0, 0, 0, 0, 0], np.float64)
        ext = extrinsics[camera]
        T = CalibrationExtrinsics(
            rvec=np.asarray(ext['rvec'], np.float64),
            tvec=np.asarray(ext['tvec'], np.float64),
        ).transform_matrix
        result[camera] = (K, dist, T)
    return meta, result


def _backproject(pixels, depth_m, K, dist, T_world_cam):
    rays = cv2.undistortPoints(pixels[:, None], K, dist)[:, 0]
    points_camera = np.column_stack((rays[:, 0] * depth_m,
                                     rays[:, 1] * depth_m,
                                     depth_m))
    return points_camera @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def fit_table_plane(depth_mm, K, dist, T_world_cam, *, tolerance_m=0.008,
                    iterations=400, stride=4, min_inliers=400,
                    table_z_m=0.0, table_band_m=0.08, seed=0):
    """Fit the horizontal table plane in world coordinates with RANSAC.

    Returns the fitted unit normal/offset in world coordinates plus diagnostics.
    If the RGB-D frame has too few table inliers (some HO-Cap cameras have
    mostly invalid depth at frame 0), the calibrated known table plane is used.
    """
    depth_m = np.asarray(depth_mm, np.float64) / 1000.0
    rows, cols = np.nonzero(depth_m > 0)
    keep = (rows % stride == 0) & (cols % stride == 0)
    rows, cols = rows[keep], cols[keep]
    fallback = dict(normal=[0.0, 0.0, 1.0], offset=float(table_z_m),
                    method='fallback_known_table', inliers=0, samples=int(len(rows)),
                    z0=float(table_z_m), bounds=None)
    if len(rows) < 3:
        return fallback
    points = _backproject(np.column_stack((cols, rows)).astype(np.float64),
                          depth_m[rows, cols], K, dist, T_world_cam)
    random = np.random.default_rng(seed)
    best_count, best = 0, None
    total_iterations = min(int(iterations), max(100, len(points) * 2))
    for _ in range(total_iterations):
        sample = points[random.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal = normal / length
        offset = -normal @ sample[0]
        if abs(normal[2]) < 0.95:
            continue
        z0 = -offset / normal[2]
        if abs(z0 - table_z_m) > table_band_m:
            continue
        count = int((np.abs(points @ normal + offset) < tolerance_m).sum())
        if count > best_count:
            best_count, best = count, (normal, offset)
    if best is None or best_count < min_inliers:
        fallback['inliers'] = best_count
        return fallback
    normal, offset = best
    inliers = np.abs(points @ normal + offset) < tolerance_m
    center = points[inliers].mean(axis=0)
    _, _, vt = np.linalg.svd(points[inliers] - center, full_matrices=False)
    normal = vt[-1]
    normal = normal / np.linalg.norm(normal)
    if normal[2] < 0:
        normal, offset = -normal, -offset
    else:
        offset = -normal @ center
    if abs(normal[2]) < 0.95 or abs(-offset / normal[2] - table_z_m) > table_band_m:
        fallback['inliers'] = int(best_count)
        return fallback
    bounds = np.percentile(points[inliers][:, :2], [5, 95], axis=0)
    return dict(normal=normal.tolist(), offset=float(offset), method='ransac',
                inliers=int(inliers.sum()), samples=int(len(points)),
                z0=float(-offset / normal[2]), bounds=bounds.tolist())


def plane_depth_mm(shape, K, dist, T_world_cam, normal, offset, *, max_depth_m=10.0):
    """Intersect every camera ray with the world table plane; return depth in mm."""
    height, width = shape
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.column_stack((cols.ravel(), rows.ravel())).astype(np.float64)
    rays = cv2.undistortPoints(pixels[:, None], K, dist)[:, 0]
    directions = np.column_stack((rays[:, 0], rays[:, 1], np.ones(len(rays))))
    normal_world = np.asarray(normal, np.float64)
    rotation = T_world_cam[:3, :3]
    translation = T_world_cam[:3, 3]
    normal_camera = rotation.T @ normal_world
    offset_camera = float(offset + normal_world @ translation)
    denominator = directions @ normal_camera
    depth = np.full(len(rays), np.nan)
    valid = np.abs(denominator) > 1e-12
    depth[valid] = -offset_camera / denominator[valid]
    valid &= np.isfinite(depth) & (depth > 0) & (depth <= max_depth_m)
    result = np.zeros(len(rays), np.float32)
    result[valid] = (depth[valid] * 1000.0).astype(np.float32)
    return result.reshape(height, width)


def _camera_samples(archive, camera, frame, K, dist, T_world_cam, background_mm,
                    cfg):
    depth_mm, color = _frame_from_archive(archive, camera, frame)
    header = (cfg.depth_stride, cfg.depth_stride)
    z = depth_mm[::header[0], ::header[1]].astype(np.float64)
    bg = background_mm[::header[0], ::header[1]].astype(np.float64)
    rows, cols = np.nonzero(z > 0)
    if len(rows):
        actual = z[rows, cols]
        reference = bg[rows, cols]
        # Objects above the table are closer than the table plane.  Points
        # behind the plane are room background, not foreground.
        keep = (reference > 0) & (actual < reference - cfg.background_tolerance_mm)
        rows, cols, actual = rows[keep], cols[keep], actual[keep]
    if not len(rows):
        empty = dict(camera=camera, width=color.shape[1], height=color.shape[0],
                     xyz=np.empty((0, 3), np.float32), rgb=np.empty((0, 3), np.uint8),
                     uv=np.empty((0, 2), np.int32))
        return _CameraSamples(**empty)
    pixel_rows = rows * header[0]
    pixel_cols = cols * header[1]
    pixels = np.column_stack((pixel_cols, pixel_rows)).astype(np.float64)
    world = _backproject(pixels, actual / 1000.0, K, dist, T_world_cam).astype(np.float32)
    bgr = color[pixel_rows, pixel_cols]
    return _CameraSamples(camera=camera, width=int(color.shape[1]),
                          height=int(color.shape[0]), xyz=world,
                          rgb=bgr[:, ::-1].copy(), uv=np.column_stack((pixel_cols, pixel_rows)).astype(np.int32))


def _prompts_for_objects(cameras, source_camera, sample_labels, uv, components, cfg):
    records = {}
    camera_prompts = {}
    unavailable = []
    for camera_index, camera in enumerate(cameras):
        positive = {}
        for label in range(len(components)):
            rows = (source_camera == camera_index) & (sample_labels == label)
            projected = uv[rows]
            if len(projected) >= 10:
                positive[label] = projected
        prompts = []
        for label in range(1, len(components)):
            projected = positive.get(label)
            if projected is None:
                unavailable.append(dict(camera=camera.camera,
                                        object_id=int(label), reason='fewer than 10 projected samples'))
                continue
            point = _interior_point(projected, camera.width, camera.height)
            negatives = [_interior_point(other, camera.width, camera.height)
                         for other_label, other in sorted(positive.items())
                         if other_label != label]
            prompts.append({
                'frame': cfg.frame,
                'object_id': int(label),
                'box': _box_from_uv(projected, camera.width, camera.height, cfg),
                'points': [list(point)] + [list(item) for item in negatives],
                'point_labels': [1] + [0] * len(negatives),
            })
        camera_prompts[camera.camera] = prompts
    return camera_prompts, unavailable


def generate(ep, archive, *, work, config=None):
    """Build M2 prompts at frame 0 from the table-plane depth background."""
    cfg = replace(_effective_config(config or AutoPromptConfig()),
                  object_count=4, frame=0, frame_attempts=1,
                  # HO-Cap objects are often low-saturation; use geometry only.
                  min_object_saturation=0.0, component_radius_m=0.010)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    meta, calibrations = _calibrations(ep)
    cameras = []
    plane_fits = {}
    bounds = []
    for camera in meta['cameras']:
        K, dist, transform = calibrations[camera]
        depth_mm, _ = _frame_from_archive(archive, camera, cfg.frame)
        if camera in NO_TABLE_CAMERAS:
            plane = dict(normal=[0.0, 0.0, 1.0], offset=0.0,
                         method='fallback_known_table', inliers=0,
                         samples=int((depth_mm > 0).sum()), z0=0.0)
        else:
            plane = fit_table_plane(depth_mm, K, dist, transform)
        plane['expected_no_table'] = camera in NO_TABLE_CAMERAS
        plane['occluded_shoulder'] = camera in OCCLUDED_SHOULDER_CAMERAS
        background = plane_depth_mm(depth_mm.shape, K, dist, transform,
                                    plane['normal'], plane['offset'])
        plane_fits[camera] = plane
        if plane.get('bounds') is not None:
            bounds.append(np.asarray(plane['bounds'], np.float64))
        cameras.append(_camera_samples(archive, camera, cfg.frame, K, dist,
                                       transform, background, cfg))
    if bounds:
        low = np.min([b[0] for b in bounds], axis=0) - 0.05
        high = np.max([b[1] for b in bounds], axis=0) + 0.05
    else:
        low, high = np.array([-1.1, -0.6]), np.array([1.1, 1.0])
    filtered = []
    for item in cameras:
        keep = ((item.xyz[:, 2] >= 0.0) & (item.xyz[:, 2] <= 0.6)
                & (item.xyz[:, 0] >= low[0]) & (item.xyz[:, 0] <= high[0])
                & (item.xyz[:, 1] >= low[1]) & (item.xyz[:, 1] <= high[1]))
        filtered.append(replace(item, xyz=item.xyz[keep], rgb=item.rgb[keep], uv=item.uv[keep]))
    cameras = filtered
    xyz = np.concatenate([item.xyz for item in cameras])
    rgb = np.concatenate([item.rgb for item in cameras])
    source_camera = np.concatenate([
        np.full(len(item.xyz), index, np.int16) for index, item in enumerate(cameras)
    ])
    uv = np.concatenate([item.uv for item in cameras])
    voxel_rows = _voxel_downsample_indices(xyz, cfg.voxel_m)
    voxel_xyz, voxel_rgb, voxel_camera = xyz[voxel_rows], rgb[voxel_rows], source_camera[voxel_rows]
    operator, objects, all_components, rescued = _select_prompt_components(
        voxel_xyz, voxel_rgb, voxel_camera, len(cameras), cfg)
    selected = [operator, *objects]
    voxel_labels = np.full(len(voxel_xyz), -1, np.int16)
    for label, component in enumerate(selected):
        voxel_labels[component.rows] = label
    from scipy.spatial import cKDTree
    distance, nearest = cKDTree(voxel_xyz).query(xyz, k=1)
    sample_labels = voxel_labels[nearest]
    sample_labels[distance > cfg.voxel_m * np.sqrt(3.0) + 1e-9] = -1
    camera_prompts, unavailable = _prompts_for_objects(
        cameras, source_camera, sample_labels, uv, selected, cfg)
    objects_manifest = [{'id': index, 'label': cfg.object_label}
                        for index in range(1, len(objects) + 1)]
    records = [_component_record(operator, object_id=1, role='operator')]
    records.extend(_component_record(component, object_id=index, role='object_candidate')
                   for index, component in enumerate(objects, 1))
    manifest = {
        'schema': PROMPT_SCHEMA,
        'objects': objects_manifest,
        'cameras': camera_prompts,
        'auto_annotation': {
            'method': M2_METHOD,
            'calibration_preset': None,
            'seed_frame': int(cfg.frame),
            'plane_model': 'world table plane z=0 (model assumption), RANSAC fit on depth',
            'plane_fits': plane_fits,
            'workspace_bounds': {'xy_low': low.tolist(), 'xy_high': high.tolist(),
                                 'z_m': [0.0, 0.6]},
            'parameters': asdict(cfg),
            'foreground_samples': int(len(xyz)),
            'voxel_samples': int(len(voxel_xyz)),
            'retained_components': int(len(all_components)),
            'components': records,
            'unavailable_camera_objects': unavailable,
            'limitation': 'automatic seed-frame prompts; task role is unknown',
        },
    }
    destination = work / 'm2_prompts.json'
    destination.write_text(json.dumps(manifest, indent=2) + '\n')
    return destination, manifest


def prompts_for_sam(manifest, camera):
    """Convert one camera's M2 prompts into the SAM video prompt mapping."""
    result = {}
    for prompt in manifest.get('cameras', {}).get(camera, []):
        result[int(prompt['object_id'])] = {
            'box': prompt.get('box'),
            'points': prompt.get('points'),
            'labels': prompt.get('point_labels'),
        }
    return result
