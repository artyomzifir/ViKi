"""Preview exact robot layers over one restored background and recorded objects."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.render import composite_camera_layers

p = argparse.ArgumentParser(__doc__)
p.add_argument('--backend', default='migan')
p.add_argument('--root', type=Path, default=Path('data/fixed_camera_removal_20261202'))
a = p.parse_args()
root = a.root
split = json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
layers = json.loads((root / 'inputs/layers.json').read_text())
robot = json.loads((root / 'robot_preview.json').read_text())
restored = json.loads((root / f'{a.backend}.json').read_text())
bg = cv2.cvtColor(cv2.imread(str(Path(restored['path']) / 'background.png')), cv2.COLOR_BGR2RGB)
with RecordedSceneReader(Episode(Path(split['episode'])), (layers['camera'],)) as reader:
    for i in [0, 415, 830]:
        frame = reader.read(layers['camera'], i)
        with np.load(Path(robot['path']) / f'robot/{i:06d}.npz') as f:
            render = {k: f[k] for k in f.files}
        with np.load(root / f'inputs/masks/{i:06d}.npz') as f:
            mask = f['masks'][f['ids'] != 5].any(0)
            human = f['masks'][f['ids'] == 5].any(0)
        mask &= ~human
        depth = frame.depth_m.copy()
        valid = mask & frame.depth_valid
        fallback = float(np.median(depth[valid])) if valid.any() else 1.
        depth[~frame.depth_valid] = fallback
        image = composite_camera_layers(bg, render, frame.rgb, mask.astype(np.float32), depth)
        cv2.imwrite(str(root / f'{a.backend}_composite-{i:06d}.jpg'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(i, 'robot pixels', int((render['alpha'] > .01).sum()), flush=True)
