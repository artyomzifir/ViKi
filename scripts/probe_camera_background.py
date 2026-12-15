"""Demonstrate a calibrated photographic background from a known fit camera."""
import argparse
import json
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.reconstruction import reconstruction_artifact
from viki.runs import atomic_json, artifact


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--camera', default='117222250549')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path('data/datasets/hocap_full_rig_shadow_20261123')
    split = json.loads((root / 'split.json').read_text())
    if args.camera not in split['fit_cameras']:
        raise ValueError('demo requires one of the seven fit cameras')
    ep = Episode(Path(split['episode']))
    clean = json.loads((root / 'clean_result.json').read_text())
    source = reconstruction_artifact(ep, clean['run_id'], 'scene.json')
    scene = json.loads(source.read_text())
    records = sorted([r for r in scene['observations'] if r['camera'] == args.camera], key=lambda r: r['frame'])
    args.out.mkdir(parents=True, exist_ok=True)
    meta = next(c for c in scene['cameras'] if c['id'] == args.camera)
    width, height = meta['width'], meta['height']
    prepared = reconstruction_artifact(ep, scene['source_run_id'], 'scene.json')
    with tempfile.TemporaryDirectory(dir=args.out, prefix='rgb-background-') as working:
        rgb = np.memmap(Path(working) / 'rgb', mode='w+', dtype=np.uint8,
                        shape=(len(records), height, width, 3))
        person = np.memmap(Path(working) / 'person', mode='w+', dtype=bool,
                           shape=(len(records), height, width))
        for i, record in enumerate(records):
            with np.load(prepared.parent / record['path'], allow_pickle=False) as a:
                rgb[i] = a['rgb']
            with np.load(source.parent / record['mask_path'], allow_pickle=False) as a:
                person[i] = a['person']
        background = np.zeros((height, width, 3), np.uint8)
        support = np.zeros((height, width), bool)
        for top in range(0, height, 8):
            bottom = min(top + 8, height)
            valid = ~person[:, top:bottom]
            colours = rgb[:, top:bottom]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                median = np.nanmedian(np.where(valid[..., None], colours, np.nan), axis=0)
            distance = np.where(valid, np.abs(colours.astype(float) - median).sum(-1), np.inf)
            chosen = distance.argmin(0)
            yy, xx = np.indices(chosen.shape)
            background[top:bottom] = colours[chosen, yy, xx]
            support[top:bottom] = valid.any(0)
        with np.load(source.parent / records[0]['path'], allow_pickle=False) as a:
            background[~support] = a['rgb'][~support]
        del rgb, person
    cv2.imwrite(str(args.out / 'background.png'), cv2.cvtColor(background, cv2.COLOR_RGB2BGR))
    fps = json.loads(ep.meta_path.read_text())['fps']
    writer = cv2.VideoWriter(str(args.out / 'camera_background.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 2, height))
    if not writer.isOpened():
        raise RuntimeError('video encoder unavailable')
    fractions = []
    try:
        with RecordedSceneReader(ep, (args.camera,)) as reader:
            for i, record in enumerate(records):
                original = reader.read(args.camera, record['frame'], max_width=width)
                with np.load(source.parent / record['path'], allow_pickle=False) as a:
                    cleaned = background.copy()
                    fractions.append({'frame': record['frame'],
                        'current_rgb_fraction': float(a['observed_rgb'].mean()),
                        'generated_rgb_fraction': float((a['support_kind'] == 3).mean()),
                        'metric_depth_fraction': float(a['depth_valid'].mean())})
                panel = np.concatenate((original.rgb, cleaned), axis=1)
                cv2.putText(panel, 'recorded RGB', (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 0, 0), 2)
                cv2.putText(panel, 'calibrated cleaned background', (width + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 0, 0), 2)
                writer.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
                if i in (0, len(records) // 2, len(records) - 1):
                    cv2.imwrite(str(args.out / f'comparison-{i:06d}.jpg'), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    atomic_json(args.out / 'background.json', {'representation': 'calibrated_image_background',
        'camera': meta, 'coordinate_frame': scene['coordinate_frame'], 'fps': fps,
        'timestamps_us': [r['timestamp_us'] for r in records], 'frames': len(records),
        'background_policy': 'static per-pixel RGB temporal medoid excluding person; source clean fallback where never observed',
        'observed_background_fraction': float(support.mean()),
        'evaluation_role': 'known-camera photographic demonstration including all frames; no novel-view score',
        'source': artifact(ep, source), 'source_observations': artifact(ep, source.parent / 'observations'),
        'camera_policy': 'same calibrated camera, no displacement',
        'occlusion_depth_policy': 'measured current/temporal depth from source observations, unknown remains unknown',
        'composition_status': 'background demonstration only; existing mask/inpainting defects retained',
        'fractions': fractions})
    print(json.dumps({'frames': len(records), 'camera': args.camera, 'out': str(args.out)}), flush=True)


if __name__ == '__main__':
    main()
