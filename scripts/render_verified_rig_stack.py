"""Render the frozen checked control in eight calibrated cameras using CUDA."""
import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import numpy as np
import pinocchio as pin
from viki.retarget.solver import PinocchioKinematics
from viki.retarget.frames import base_transform
from viki.runs import atomic_json, file_hash
from viki.synthesis.robot_layers import MeshLayerRenderer
from viki.synthesis.warp_mesh import CudaRigRenderer
from rig_stack_common import CAMERAS, CONTROL, ROOT, SOURCE


def encode(folder, output, stamps):
    listing = folder/'frames.ffconcat'
    durations = np.r_[np.diff(stamps)/1e6, 1/30]
    listing.write_text('ffconcat version 1.0\n'+''.join(
        f'file {i:06d}.png\noption framerate 1000000\nduration {dt:.6f}\n'
        for i, dt in enumerate(durations)))
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(listing),
        '-fps_mode', 'vfr', '-enc_time_base', '1:1000000', '-c:v', 'libx264', '-threads', '2',
        '-x264-params', 'fps=30/1', '-bf', '0', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-video_track_timescale', '1000000', '-movflags', '+faststart', str(output)], check=True)
    decoded = subprocess.run([ff, '-hide_banner', '-i', str(output), '-vf', 'showinfo', '-f', 'null', '-'],
        capture_output=True, text=True, check=True)
    pts = np.array([int(n) for n in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:', decoded.stderr)], np.int64)
    if not np.array_equal(pts, stamps-stamps[0]):
        raise ValueError(f'encoded action PTS differ: {output}')
    return {'path': str(output), 'sha256': file_hash(output), 'decoded_frames': len(pts),
        'exact_microsecond_action_pts': True}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--control', type=Path, default=CONTROL)
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--comparison-camera', choices=CAMERAS)
    args = parser.parse_args()
    control, root = args.control, args.out
    report = json.loads((control/'report.json').read_text())
    if not report['accepted_kinematic_control']:
        raise ValueError('control is not accepted')
    with np.load(control/'candidate.npz') as a:
        commands = a['commands'].copy()
        names = tuple(str(n) for n in a['joint_names'])
        stamps = a['timestamps'].copy()
        base = base_transform(a['base_position'], a['base_rpy_deg'])
    camera_rows = [json.loads((root/c/'inputs/layers.json').read_text()) for c in CAMERAS]
    if any(r['timestamps_us'] != stamps.tolist() or r['coordinate_frame'] != 'hocap_tag_1' for r in camera_rows):
        raise ValueError('camera layers and control clocks/world differ')
    cameras = [r['camera_calibration'] for r in camera_rows]
    model = pin.buildModelFromUrdf(report['new_urdf'])
    robot = SimpleNamespace(model=model,
        visual_model=pin.buildGeomFromUrdf(model, report['new_urdf'], pin.GeometryType.VISUAL))
    kin = PinocchioKinematics(robot, 'rh_palm', actuated_joint_names=names, reference_q=commands[0],
        collision_pairs=0, collision_min_distance_m=.001)
    placements = np.asarray([base@kin.joint_placements(row) for row in commands])
    motion = SimpleNamespace(robot_visuals=kin.visual_geometries(), robot_joint_placements=placements)
    # The existing loader only parses CAD/materials here. Its CPU render method
    # is never called: all rays and shading use CudaRigRenderer below.
    robot_meshes = MeshLayerRenderer(motion, cameras[0])
    assets = json.loads((SOURCE/'supplied_meshes/assets.json').read_text())
    with np.load(SOURCE/'supplied_meshes/tracks.npz') as a:
        object_poses = a['poses_world'][:len(commands)].copy()
        valid = a['valid'][:len(commands)].copy()
        object_names = [str(n) for n in a['object_ids']]
        source_stamps = a['timestamps_us'][:len(commands)].copy()
        if str(a['world_frame']) != 'hocap_tag_1':
            raise ValueError('object world differs')
    with np.load(control/'candidate.npz') as a:
        if not np.array_equal(source_stamps, a['source_timestamps']):
            raise ValueError('object source clock differs from retiming map')
    if not valid.all():
        raise ValueError('this rig demonstration requires valid object poses throughout')
    visuals = [{'parent_joint': object_names.index(o['id']), 'mesh_path': o['mesh'],
        'placement': o.get('T_track_mesh', np.eye(4).tolist()), 'scale': [1, 1, 1]} for o in assets['objects']]
    objects = SimpleNamespace(robot_visuals=visuals, robot_joint_placements=object_poses)
    object_meshes = MeshLayerRenderer(objects, cameras[0], mesh_root=assets['mesh_root'], unlit=True)
    parent_offset = placements.shape[1]
    geometry = [(*g, False) for g in robot_meshes.geometry]
    geometry += [(g[0]+parent_offset, *g[1:], True) for g in object_meshes.geometry]
    poses = np.concatenate((placements, object_poses), axis=1)
    backgrounds = [cv2.cvtColor(cv2.imread(str(root/c/'background.png')), cv2.COLOR_BGR2RGB) for c in CAMERAS]
    depths = []
    for camera in CAMERAS:
        with np.load(root/camera/'background_depth.npz') as a:
            depths.append(a['depth_m'].copy())
    renderer = CudaRigRenderer(geometry, cameras, backgrounds, depths)
    atomic_json(root/'renderer.json', {**renderer.metadata,
        'mesh_inputs': [{'path': str(p), 'sha256': file_hash(p)} for p in sorted(set(robot_meshes.mesh_inputs+object_meshes.mesh_inputs))]})
    print(json.dumps(renderer.metadata), flush=True)
    atomic_json(root/'render_status.json', {'state': 'running', 'frames': len(commands), 'backend': renderer.metadata})
    folders = [root/c/'render_frames' for c in CAMERAS]
    mosaic_folder = root/'stack_frames'
    reference_folder = root/'reference_stack_frames'
    comparison_folder = root/'comparison_frames'
    for f in [*folders, mosaic_folder, reference_folder, *([comparison_folder] if args.comparison_camera else [])]:
        f.mkdir(exist_ok=True)
    stats = []
    started = time.monotonic()
    preview_indices = sorted({0, len(commands)//2, len(commands)-1,
        *(int((p['lift_start']+p['lift_end'])//2) for p in report.get('phases', []))})
    indices = preview_indices if args.probe else range(len(commands))
    for i in indices:
        images, measurements = renderer.render(poses[i])
        stats.append({'frame': i, **measurements})
        tiles, originals = [], []
        for j, camera in enumerate(CAMERAS):
            bgr = cv2.cvtColor(images[j], cv2.COLOR_RGB2BGR)
            if not args.probe:
                if not cv2.imwrite(str(folders[j]/f'{i:06d}.png'), bgr):
                    raise OSError('camera frame write failed')
            tile = bgr.copy()
            original = cv2.imread(str(root/camera/f'original_frames/{i:06d}.jpg'))
            if original is None:
                raise ValueError(f'missing source camera frame {camera}/{i}')
            label = camera + (' | reserved demo' if j == 7 else '')
            for image in (tile, original):
                cv2.rectangle(image, (0, 0), (640, 29), (18, 18, 18), -1)
                cv2.putText(image, label, (9, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1)
                cv2.rectangle(image, (0, 458), (640, 480), (18, 18, 18), -1)
                cv2.putText(image, f'frame {i:03d}/{len(commands)-1} | t={(stamps[i]-stamps[0])/1e6:.3f}s | kinematic demo',
                    (9, 473), cv2.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1)
            tiles.append(tile); originals.append(original)
            if camera == args.comparison_camera:
                comparison = np.concatenate((original, tile), 1)
                if args.probe or i in preview_indices:
                    cv2.imwrite(str(root/f'comparison-{i:06d}.jpg'), comparison)
                if not args.probe:
                    cv2.imwrite(str(comparison_folder/f'{i:06d}.png'), comparison)
        stack = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:], 1)], 0)
        reference = np.concatenate([np.concatenate(originals[:4], 1), np.concatenate(originals[4:], 1)], 0)
        if i in preview_indices:
            cv2.imwrite(str(root/f'stack-{i:06d}.jpg'), stack)
            cv2.imwrite(str(root/f'reference-{i:06d}.jpg'), reference)
        if not args.probe:
            cv2.imwrite(str(mosaic_folder/f'{i:06d}.png'), stack)
            cv2.imwrite(str(reference_folder/f'{i:06d}.png'), reference)
        if i % 20 == 0 or i == len(commands)-1:
            print(json.dumps({'stage': 'cuda_render', 'frame': i, 'total': len(commands),
                'elapsed_seconds': round(time.monotonic()-started, 2)}), flush=True)
    atomic_json(root/'render_measurements.json', stats)
    if args.probe:
        return
    outputs = []
    for camera, folder in zip(CAMERAS, folders):
        outputs.append(encode(folder, root/camera/'synthetic.mp4', stamps))
        shutil.rmtree(folder)
        print(json.dumps({'stage': 'encoded_and_verified', 'camera': camera}), flush=True)
    outputs.append(encode(mosaic_folder, root/'eight_camera_stack.mp4', stamps))
    shutil.rmtree(mosaic_folder)
    outputs.append(encode(reference_folder, root/'eight_camera_reference.mp4', stamps))
    shutil.rmtree(reference_folder)
    if args.comparison_camera:
        outputs.append(encode(comparison_folder, root/'reference_and_robot.mp4', stamps))
        shutil.rmtree(comparison_folder)
    shutil.copyfile(control/'candidate.npz', root/'commands.npz')
    manifest = json.loads((root/'rig_manifest.json').read_text())
    manifest.update({'state': 'complete', 'renderer': renderer.metadata, 'outputs': outputs,
        'action_span_seconds': float((stamps[-1]-stamps[0])/1e6), 'camera_layout': '4 columns x 2 rows',
        'all_camera_pts_equal_action_pts': True, 'background_runs': [json.loads((root/c/'background.json').read_text()) for c in CAMERAS]})
    atomic_json(root/'rig_manifest.json', manifest)
    atomic_json(root/'render_status.json', {'state': 'complete', 'frames': len(commands), 'outputs': outputs})
    print(json.dumps({'stage': 'complete', 'video': str(root/'eight_camera_stack.mp4')}), flush=True)


if __name__ == '__main__':
    main()
