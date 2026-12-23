"""Re-evaluate saved RQ3 commands with independent FK, without solving IK."""
import argparse
import json
from pathlib import Path

import numpy as np

from research import arm
from research.arm_metrics import score
from research.rq3 import transform
from research.rq3_config import ROOT, load_input, local_path
from research.rq3_report import checked_result
from research.smoke import episode_path
from research.storage import digest, write_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='fresh output directory under data/')
    p.add_argument('--dataset', type=Path, default=ROOT/'data/datasets/hocap_eightview')
    args = p.parse_args(argv)
    output = args.out.resolve()
    if not output.is_relative_to((ROOT/'data').resolve()) or output.exists():
        p.error('--out must be a new directory under data/')
    original = checked_result(args.condition_dir.resolve())
    settings = original['full_protocol']
    ep = episode_path(args.dataset, settings['episode'])
    data = load_input(ep, settings, original['source'])
    _, kin = arm.kinematics(original['arm'], settings['bases'][original['arm']],
                             tracking_frame=settings['tracking_frames'][original['arm']])
    source = Path(original['checks_path']).parent / 'arm.npz'
    with np.load(source, allow_pickle=False) as archive:
        arrays = {k:archive[k].copy() for k in archive.files}
    geometry = json.loads(local_path(settings['geometry']).read_text())['models'][original['arm']]
    result, checks = score(kin, arrays, settings['acceptance'],
        reference=transform(ep, data['reference'], settings['bases'][original['arm']]),
        vi=transform(ep, data['vi'], settings['bases'][original['arm']]),
        observed=data['observed'] if original['source']=='P2' else arrays['valid'],
        reach_bound=geometry['conservative_reach_m'])
    output.mkdir(parents=True)
    write_json(output/'metrics.json', result)
    np.savez_compressed(output/'checks.npz', **checks)
    write_json(output/'provenance.json', dict(source=str(source.relative_to(ROOT)),sha256=digest(source),IK_executed=False))
    print(dict(output=str(output), IK_executed=False))


if __name__ == '__main__':
    main()
