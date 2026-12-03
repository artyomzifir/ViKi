"""CUDA LaMa refinement with broad object masks and protected previous pixels."""
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from prepare_rig_stack import foreground_projectors, project_mask
from rig_stack_common import CAMERAS, ROOT, SPLIT
from viki.contracts import Episode
from viki.runs import atomic_json, file_hash
from viki.synthesis import restore_camera_background


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU neural fallback is disabled')
    vertices, poses = foreground_projectors()
    ep = Episode(Path(SPLIT['episode']))
    for camera in CAMERAS:
        if camera == '108222250342':
            continue  # Retain the previously reviewed photographic plate.
        folder = ROOT/camera
        initial_file = folder/'background_initial.json'
        if not initial_file.exists():
            shutil.copyfile(folder/'background.json', initial_file)
            shutil.copyfile(folder/'background.png', folder/'background_initial.png')
        initial = json.loads(initial_file.read_text())
        original, target = folder/'inputs', folder/'inputs_refined'
        target.mkdir(exist_ok=True)
        info = json.loads((folder/'camera.json').read_text())
        obj = project_mask(vertices, poses[0], info)
        yy, xx = np.where(obj)
        edit = np.zeros(obj.shape, np.uint8)
        if len(xx):
            x0, x1 = max(0, int(xx.min())-24), min(info['width'], int(xx.max())+25)
            y0, y1 = max(0, int(yy.min())-24), min(info['height'], int(yy.max())+25)
            edit[y0:y1, x0:x1] = 255
        holes = cv2.imread(str(original/'holes.png'), 0) | edit
        shutil.copyfile(original/'plate.png', target/'plate.png')
        cv2.imwrite(str(target/'holes.png'), holes)
        cv2.imwrite(str(target/'edit.png'), edit)
        metadata = json.loads((original/'layers.json').read_text())
        metadata['refinement'] = 'Broad object cluster mask; previous pixels outside edit remain unchanged'
        atomic_json(target/'layers.json', metadata)
        result = restore_camera_background(ep, target, 'lama',
            initial_background_run=initial['run_id'], edit_mask=target/'edit.png')
        shutil.copyfile(Path(result['path'])/'background.png', folder/'background.png')
        atomic_json(folder/'background.json', {'run_id': result['run_id'], 'camera': camera,
            'source': str(Path(result['path'])/'background.png'), 'sha256': file_hash(folder/'background.png'),
            'backend': 'lama', 'refinement': metadata['refinement']})
        print(json.dumps({'stage': 'refined_background', 'camera': camera}), flush=True)


if __name__ == '__main__':
    main()
