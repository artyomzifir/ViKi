"""Track person/objects in a known camera and build masks for image restoration.

Box/point prompts are recorded from the visible first frame. No reference
labels or object poses are read. Objects remain separate recorded RGB-D layers.
"""
import argparse
import json
from pathlib import Path
import tempfile
import warnings

import cv2
import numpy as np

from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.reconstruction import reconstruction_artifact
from viki.reconstruction.resources import scene_gpu_lease
from viki.runs import atomic_json, artifact

CAMERA = '117222250549'
PROMPTS = {
    1: {'label': 'blue_bottle', 'box': [165, 150, 223, 242]},
    2: {'label': 'orange_jar', 'box': [234, 151, 279, 225]},
    3: {'label': 'white_bottle', 'box': [289, 196, 323, 255]},
    4: {'label': 'red_package', 'box': [210, 235, 300, 290]},
    5: {'label': 'person', 'box': [0, 306, 316, 479],
        'points': [[15, 438], [110, 447], [220, 369], [39, 373]]},
}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--camera', default=CAMERA)
    p.add_argument('--prompts-json', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=['decode', 'track', 'plate'], required=True)
    args = p.parse_args()
    camera = args.camera
    prompts = {int(k): v for k, v in json.loads(args.prompts_json.read_text()).items()} if args.prompts_json else PROMPTS
    root = Path('data/datasets/hocap_full_rig_shadow_20261123')
    split = json.loads((root / 'split.json').read_text())
    ep = Episode(Path(split['episode']))
    assert camera in split['fit_cameras']
    clean = json.loads((root / 'clean_result.json').read_text())
    source = reconstruction_artifact(ep, clean['run_id'], 'scene.json')
    metadata = json.loads(source.read_text())
    prepared = reconstruction_artifact(ep, metadata['source_run_id'], 'scene.json')
    rows = sorted([r for r in metadata['observations'] if r['camera'] == camera], key=lambda r: r['frame'])
    args.out.mkdir(parents=True, exist_ok=True)
    images = args.out / 'frames'
    masks = args.out / 'masks'
    images.mkdir(exist_ok=True)
    masks.mkdir(exist_ok=True)
    atomic_json(args.out / 'prompts.json', prompts)
    if args.stage == 'decode':
        for i, row in enumerate(rows):
            with np.load(prepared.parent / row['path']) as a:
                cv2.imwrite(str(images / f'{i:06d}.jpg'), cv2.cvtColor(a['rgb'], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 96])
            if i % 100 == 0:
                print(json.dumps({'stage': 'decode', 'frame': i, 'total': len(rows)}), flush=True)
    elif args.stage == 'track':
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        with scene_gpu_lease(), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            model = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',
                'models/reconstruction/sam2.1_hiera_small.pt', device='cuda', apply_postprocessing=False)
            state = model.init_state(str(images), offload_video_to_cpu=True, offload_state_to_cpu=True)
            for object_id, prompt in prompts.items():
                points = prompt.get('points')
                model.add_new_points_or_box(state, frame_idx=0, obj_id=object_id,
                    box=np.array(prompt['box']), points=np.array(points) if points else None,
                    labels=np.ones(len(points), np.int32) if points else None)
            for index, ids, logits in model.propagate_in_video(state):
                values = (logits[:, 0] > 0).cpu().numpy()
                np.savez_compressed(masks / f'{index:06d}.npz', ids=np.array(ids), masks=values)
                if index % 100 == 0:
                    print(json.dumps({'stage': 'sam2_tracking', 'frame': index, 'total': len(rows)}), flush=True)
    else:
        h, w = metadata['cameras'][0]['height'], metadata['cameras'][0]['width']
        with tempfile.TemporaryDirectory(dir=args.out, prefix='plate-') as working:
            rgb = np.memmap(Path(working) / 'rgb', mode='w+', dtype=np.uint8, shape=(len(rows), h, w, 3))
            excluded = np.memmap(Path(working) / 'excluded', mode='w+', dtype=bool, shape=(len(rows), h, w))
            person_union = np.zeros((h, w), bool)
            object_union = np.zeros((h, w), bool)
            for i, row in enumerate(rows):
                with np.load(prepared.parent / row['path']) as a:
                    rgb[i] = a['rgb']
                with np.load(masks / f'{i:06d}.npz') as a:
                    person = a['masks'][a['ids'] == 5].any(0)
                    objects = a['masks'][a['ids'] != 5].any(0)
                with np.load(source.parent / row['mask_path']) as a:
                    person |= a['person']
                person_union |= person
                object_union |= objects
                excluded[i] = cv2.dilate((person | objects).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
            plate = np.zeros((h, w, 3), np.uint8)
            support = np.zeros((h, w), bool)
            for top in range(0, h, 8):
                bottom = min(h, top + 8)
                valid = ~excluded[:, top:bottom]
                colours = rgb[:, top:bottom]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    med = np.nanmedian(np.where(valid[..., None], colours, np.nan), axis=0)
                delta = np.where(valid, np.abs(colours.astype(float) - med).sum(-1), np.inf)
                index = delta.argmin(0)
                yy, xx = np.indices(index.shape)
                plate[top:bottom] = colours[index, yy, xx]
                support[top:bottom] = valid.any(0)
            holes = ~support
            # Expand object removal beyond observed silhouette to cover contact shadows.
            holes |= cv2.dilate(object_union.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
            holes = cv2.dilate(holes.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            plate[holes] = rgb[0][holes]
            cv2.imwrite(str(args.out / 'plate.png'), cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(args.out / 'holes.png'), holes.astype(np.uint8) * 255)
            preview = plate.copy()
            preview[holes] = (preview[holes] * .4 + np.array([180, 0, 0]) * .6).astype(np.uint8)
            cv2.imwrite(str(args.out / 'mask_preview.jpg'), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
            atomic_json(args.out / 'layers.json', {'camera': camera,
                'camera_calibration': next(c for c in metadata['cameras'] if c['id'] == camera),
                'coordinate_frame': metadata['coordinate_frame'], 'frames': len(rows),
                'timestamps_us': [r['timestamp_us'] for r in rows], 'person_id': 5,
                'object_ids': [1, 2, 3, 4], 'prompts': prompts,
                'prompt_source': 'boxes/points chosen from visible first-frame RGB',
                'source': artifact(ep, prepared), 'clean_source': artifact(ep, source),
                'masks': artifact(ep, masks), 'hole_fraction': float(holes.mean()),
                'object_representation': 'recorded RGB-D layers for this calibrated camera'})
            del rgb, excluded
        print(json.dumps({'stage': 'plate_ready', 'out': str(args.out)}), flush=True)


if __name__ == '__main__':
    main()
