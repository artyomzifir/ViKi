"""Fuse the frozen seven-view measured background into a TSDF baseline.

Run inside scene-worker with open3d-cpu==0.19.0. No colour inpainting or held-out
camera image contributes geometry. Integrates every fit observation by default.
"""
import argparse
import json
from pathlib import Path
import time
from functools import lru_cache

import cv2
import numpy as np
import open3d as o3d

from viki.contracts import Episode
from viki.reconstruction import reconstruction_artifact
from viki.perception import RecordedSceneReader
from viki.runs import recording, atomic_json
from viki.reconstruction.sampling import split_observations
from viki.reconstruction.surfels import visible_depth_support


def raycast(mesh, frame):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    h, w = frame.depth_m.shape
    yy, xx = np.indices((h, w))
    directions = np.stack((xx, yy, np.ones_like(xx)), -1) @ np.linalg.inv(frame.K).T
    directions = directions @ frame.T_world_camera[:3, :3].T
    origins = np.broadcast_to(frame.T_world_camera[:3, 3], directions.shape)
    rays = o3d.core.Tensor(np.concatenate((origins, directions), -1).astype(np.float32))
    hit = scene.cast_rays(rays)
    depth = hit['t_hit'].numpy()
    valid = np.isfinite(depth)
    rgb = np.zeros((h, w, 3), np.float32)
    face = hit['primitive_ids'].numpy()[valid]
    uv = hit['primitive_uvs'].numpy()[valid]
    weights = np.column_stack((1 - uv.sum(-1), uv))
    vertices = np.asarray(mesh.triangles)[face]
    rgb[valid] = (np.asarray(mesh.vertex_colors)[vertices] * weights[..., None]).sum(1)
    return rgb, np.where(valid, depth, 0), valid


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--voxel-m', type=float, default=.005)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--multiview-filter', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.stride < 1 or not .001 <= args.voxel_m <= .03:
        raise ValueError('invalid stride or voxel size')
    root = Path('data/datasets/hocap_full_rig_shadow_20261123')
    split = json.loads((root / 'split.json').read_text())
    ep = Episode(Path(split['episode']))
    clean = json.loads((root / 'clean_result.json').read_text())
    source = reconstruction_artifact(ep, clean['run_id'], 'scene.json')
    metadata = json.loads(source.read_text())
    training, _ = split_observations(metadata['observations'])
    selected = [r for r in training if r['frame'] % args.stride == 0]
    lookup = {(r['camera'], r['frame']): r for r in training}

    @lru_cache(maxsize=8)
    def measured_depth(camera, index):
        record = lookup[(camera, index)]
        with np.load(source.parent / record['path'], allow_pickle=False) as a:
            z = a['depth_m'].copy()
            z[~(a['depth_valid'] & np.isin(a['support_kind'], [1, 2]))] = np.nan
            return z, a['K'], a['T_world_camera']

    rejected, tested = 0, 0
    args.out.mkdir(parents=True, exist_ok=True)
    with recording(ep, 'scene_surface', config={
        'method': 'measured_tsdf', 'source_run_id': clean['run_id'],
        'voxel_m': args.voxel_m, 'sdf_trunc_m': 4 * args.voxel_m,
        'frame_stride': args.stride, 'multiview_filter': args.multiview_filter,
        'filter_policy': '20mm depth agreement >=1, free-space conflicts <= agreements; occluders abstain', 'open3d_version': o3d.__version__,
        'depth_reference': 'capture or measured temporal support; generated RGB excluded',
    }, inputs=[source, source.parent / 'observations']) as run:
        run.add_dependency('scene_clean', clean['run_id'])
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=args.voxel_m, sdf_trunc=4 * args.voxel_m,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        started = time.monotonic()
        for i, record in enumerate(selected):
            with np.load(source.parent / record['path'], allow_pickle=False) as a:
                z = a['depth_m'].copy()
                valid = a['depth_valid'] & np.isin(a['support_kind'], [1, 2])
                if args.multiview_filter:
                    yy, xx = np.indices(z.shape)
                    pixels = np.column_stack((xx[valid], yy[valid], np.ones(valid.sum())))
                    local = (pixels @ np.linalg.inv(a['K']).T) * z[valid, None]
                    world = local @ a['T_world_camera'][:3, :3].T + a['T_world_camera'][:3, 3]
                    agrees = np.zeros(len(world), np.int32)
                    conflicts = np.zeros(len(world), np.int32)
                    for camera in split['fit_cameras']:
                        if camera == record['camera']:
                            continue
                        ref_z, ref_K, ref_T = measured_depth(camera, record['frame'])
                        agree, conflict = visible_depth_support(world, ref_z, ref_K, ref_T)
                        agrees += agree
                        conflicts += conflict
                    keep = (agrees >= 1) & (conflicts <= agrees)
                    tested += len(keep)
                    rejected += int((~keep).sum())
                    mask = valid.copy()
                    mask[valid] = keep
                    valid = mask
                z[~valid] = 0
                rgb = o3d.geometry.Image(np.ascontiguousarray(a['rgb']))
                depth = o3d.geometry.Image(z.astype(np.float32))
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    rgb, depth, depth_scale=1., depth_trunc=8., convert_rgb_to_intensity=False)
                K = a['K']; h, w = z.shape
                intrinsics = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
                volume.integrate(rgbd, intrinsics, np.linalg.inv(a['T_world_camera']))
            if i % 100 == 0:
                print(json.dumps({'stage': 'integrate_tsdf', 'frame': i, 'total': len(selected)}), flush=True)
        mesh = volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        path = run.directory / 'surface.ply'
        o3d.io.write_triangle_mesh(str(path), mesh)
        summary = {'method': 'measured_tsdf', 'observations': len(selected),
            'vertices': len(mesh.vertices), 'triangles': len(mesh.triangles),
            'integration_seconds': time.monotonic() - started, 'filtered_samples': rejected,
            'tested_samples': tested, 'synthesis_ready': False}
        (run.directory / 'renders').mkdir()
        for episode in (ep, Episode(Path(split['evaluation_episode']))):
            with RecordedSceneReader(episode) as reader:
                for camera in reader.camera_ids:
                    frame = reader.read(camera, 0, max_width=640)
                    rgb, depth, valid = raycast(mesh, frame)
                    np.savez_compressed(run.directory / f'renders/{camera}.npz',
                                        rgb=rgb, depth=depth, alpha=valid.astype(np.float32))
                    pixels = np.uint8(rgb.clip(0, 1) * 255)
                    cv2.imwrite(str(run.directory / f'renders/{camera}.jpg'), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
        atomic_json(run.directory / 'surface.json', summary)
        run.complete([path, run.directory / 'surface.json', run.directory / 'renders'], metrics=summary)
        result = {'run_id': run.run_id, 'path': str(run.directory), 'metrics': summary}
        (args.out / 'surface.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
