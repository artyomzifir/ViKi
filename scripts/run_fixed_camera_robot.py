"""Render exact UR10/Shadow layers once for all photographic background variants."""
import argparse
import json
from pathlib import Path

from viki.contracts import Episode
from viki.synthesis import render_camera_robot

p = argparse.ArgumentParser(__doc__)
p.add_argument('--preview', action='store_true')
p.add_argument('--root', type=Path, default=Path('data/fixed_camera_removal_20261202'))
p.add_argument('--plan', default='ur10-shadow-vendor-mount')
a = p.parse_args()
root = a.root
split = json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
result = render_camera_robot(Episode(Path(split['episode'])), root / 'inputs', a.plan,
    frames=[0, 415, 830] if a.preview else None, table_bounds=[[-.6, -.35], [.6, .35]],
    report=lambda **v: print(json.dumps(v), flush=True))
(root / ('robot_preview.json' if a.preview else 'robot_layers.json')).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
