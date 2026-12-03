"""Reuse the reviewed eight-camera photographic rig for the complete recording."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from rig_stack_common import CAMERAS, ROOT, rgb_frames
from viki.runs import atomic_json, file_hash

OUT = Path('data/rig_stack_full_20261203')
CONTROL = Path('data/full_shadow_20261203/control')


def camera_frames(camera):
    source, target = ROOT/camera, OUT/camera
    target.mkdir(parents=True, exist_ok=True)
    for name in ['camera.json', 'background.png', 'background.json', 'background_depth.npz']:
        shutil.copyfile(source/name, target/name)
    originals = target/'original_frames'
    originals.mkdir(exist_ok=True)
    info = json.loads((source/'camera.json').read_text())
    count = info['source_frames']
    if len(list(originals.glob('*.jpg'))) != count:
        for i, rgb in rgb_frames(info):
            if not cv2.imwrite(str(originals/f'{i:06d}.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise OSError('source camera frame write failed')
    print(json.dumps({'stage': 'full_source_frames', 'camera': camera, 'frames': count}), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage', choices=['frames', 'metadata', 'all'], default='all')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage in ['frames', 'all']:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(camera_frames, CAMERAS))
    if args.stage == 'frames':
        return
    report = json.loads((CONTROL/'report.json').read_text())
    if not report['accepted_kinematic_control']:
        raise ValueError('full control did not pass; do not mark render inputs accepted')
    with np.load(CONTROL/'candidate.npz') as a:
        stamps, source_stamps = a['timestamps'].tolist(), a['source_timestamps'].tolist()
    for camera in CAMERAS:
        source, target = ROOT/camera, OUT/camera
        layers = json.loads((source/'inputs/layers.json').read_text())
        if json.loads((target/'camera.json').read_text())['source_frames'] != len(stamps):
            raise ValueError('camera recording length differs from full plan')
        layers.update({'frames': len(stamps), 'timestamps_us': stamps, 'source_timestamps_us': source_stamps,
            'background_reused_from': str(source/'background.json')})
        (target/'inputs').mkdir(exist_ok=True)
        atomic_json(target/'inputs/layers.json', layers)
    manifest = json.loads((ROOT/'rig_manifest.json').read_text())
    for key in ['outputs', 'renderer', 'background_runs', 'action_span_seconds', 'all_camera_pts_equal_action_pts']:
        manifest.pop(key, None)
    manifest.update({'state': 'prepared', 'frames': len(stamps), 'control': str(CONTROL/'candidate.npz'),
        'control_sha256': file_hash(CONTROL/'candidate.npz'), 'control_report': report,
        'source_rig_stack': str(ROOT/'rig_manifest.json'), 'full_source_recording': True})
    atomic_json(OUT/'rig_manifest.json', manifest)


if __name__ == '__main__':
    main()
