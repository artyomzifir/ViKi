"""Bounded placement diagnostic for iiwa14, using the existing RQ3 adapter."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from research.arm import asset_paths, default_tracking_frame, run
from research.smoke import episode_path
from research.storage import output_hashes, run_store, write_csv, write_json

ROOT = Path(__file__).resolve().parents[2]


def candidates():
    """Fixed geometric alternatives. Same table height, targets and IK budget."""
    positions = {
        'original': [0.0, -0.45, 0.0],
        'farther': [0.0, -0.85, 0.0],
        'left': [-0.7, -0.3, 0.0],
        'right': [0.3, -0.3, 0.0],
        'near55': [0.0, -0.55, 0.0],
        'near57': [0.0, -0.57, 0.0],
        'near60': [0.0, -0.60, 0.0],
        'mid65': [0.0, -0.65, 0.0],
    }
    return [dict(name=f'{name}-yaw{yaw}', base=dict(position_m=position, rpy_deg=[0.0, 0.0, float(yaw)]))
            for name, position in positions.items() for yaw in (0, 90, 180, -90)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', default='subject_1-20231025_165502')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--candidate', action='append', choices=[c['name'] for c in candidates()],
                        help='repeat to restrict the probe to named placements')
    parser.add_argument('--frame',
                        help='flange frame whose z axis is the approach direction')
    parser.add_argument('--arm', default='iiwa14', choices=('ur10', 'iiwa14'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 4 <= args.frames <= 16 or args.start_frame < 0:
        parser.error('placement check is limited to 4–16 frames')
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / 'data'):
        parser.error('diagnostics must be written under data/')
    ep = episode_path(ROOT / 'data/datasets/hocap_eightview', args.episode)
    with np.load(ep / 'cln.npz') as data:
        if args.start_frame + args.frames > len(data['timestamps']):
            parser.error('window exceeds source recording')
        span = slice(args.start_frame, args.start_frame + args.frames)
        points = data['smoothed_points'][span]
        times = data['timestamps'][span]
        confidence = data['omega'][span]
    placements=[c for c in candidates() if not args.candidate or c['name'] in args.candidate]
    specification = dict(mode='placement_check', episode=args.episode,
                         frames=args.frames, start_frame=args.start_frame, candidates=placements,
                         arm=args.arm, method='B4', ablation='C0', max_iterations=40,
                         tracking_frame=args.frame or default_tracking_frame(args.arm))
    inputs = [ep / 'cln.npz', ep / 'meta.json', *asset_paths([args.arm])]
    with run_store(out, specification, ROOT, inputs) as manifest:
        if manifest['attempts'][-1]['reused_outputs']:
            print('Reused verified placement diagnostics', flush=True)
            return
        write_json(out / 'protocol.json', specification)
        artifacts = out / 'artifacts'
        artifacts.mkdir(exist_ok=True)
        rows = []
        for candidate in placements:
            began = time.monotonic()
            try:
                arrays, info, _ = run(ep, points, times, args.arm, 'B4', 'C0',
                                     candidate['base'], confidence=confidence,
                                     tracking_frame=args.frame)
                np.savez_compressed(artifacts / (candidate['name'] + '.npz'), **arrays)
                row = dict(candidate=candidate['name'], status='computed', **info,
                           seconds=time.monotonic() - began)
                print(candidate['name'], 'position_mm', round(info['position_rmse_mm'], 3),
                      'angle_deg', round(info['orientation_rmse_deg'], 3),
                      'converged', info['solver_converged'], 'valid', info['kinematic_valid'], flush=True)
            except (ValueError, RuntimeError) as exc:
                row = dict(candidate=candidate['name'], base=candidate['base'],
                           status='failed', reason=str(exc))
                print(candidate['name'], row['reason'], flush=True)
            rows.append(row)
            write_json(out / 'results.json', rows)
            write_csv(out / 'results.csv', rows)
        manifest['outputs'] = output_hashes(out)


if __name__ == '__main__':
    main()
