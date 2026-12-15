"""Run one pinned local remover on the shared fixed-camera background mask."""
import argparse
import json
from pathlib import Path

from viki.contracts import Episode
from viki.synthesis import restore_camera_background

p = argparse.ArgumentParser(__doc__)
p.add_argument('--backend', choices=['lama', 'migan', 'flux_klein'], required=True)
p.add_argument('--root', type=Path, default=Path('data/fixed_camera_removal_20261202'))
p.add_argument('--initial-background-run')
p.add_argument('--edit-mask', type=Path)
p.add_argument('--output-name')
a = p.parse_args()
root = a.root
split = json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
result = restore_camera_background(Episode(Path(split['episode'])), root / 'inputs', a.backend,
                                  initial_background_run=a.initial_background_run, edit_mask=a.edit_mask,
                                  report=lambda **v: print(json.dumps(v), flush=True))
(root / f'{a.output_name or a.backend}.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ['run_id', 'path']}), flush=True)
