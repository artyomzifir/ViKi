"""Encode a full source/LaMa/MI-GAN/FLUX photographic robot comparison."""
import argparse
import json
from pathlib import Path

from viki.contracts import Episode
from viki.synthesis import compose_camera_video

p = argparse.ArgumentParser(__doc__)
p.add_argument('--root', type=Path, default=Path('data/fixed_camera_removal_20261202/view108'))
p.add_argument('--flux-result', default='flux_klein')
p.add_argument('--output-name', default='composition')
a = p.parse_args()
split = json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
robot = json.loads((a.root / 'robot_layers.json').read_text())
objects = json.loads((a.root / 'object_mesh_layers.json').read_text())
backgrounds = {name: json.loads((a.root / f'{name}.json').read_text())['run_id']
               for name in ['lama', 'migan', 'flux_klein']}
backgrounds['flux_klein'] = json.loads((a.root / f'{a.flux_result}.json').read_text())['run_id']
result = compose_camera_video(Episode(Path(split['episode'])), a.root / 'inputs', robot['run_id'], backgrounds,
                             object_run_id=objects['run_id'],
                             report=lambda **v: print(json.dumps(v), flush=True))
(a.root / f'{a.output_name}.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
