"""Generate RQ3.5 weight-grid protocols and one combined index. No IK executed."""
import argparse
import csv
import json
from pathlib import Path

from research.rq3_config import ROOT
from research.rq3_protocols import DEFAULT_BASES, generate
from research.rq3_weights import WEIGHT_FIELDS, grid_combinations, validate_weights
from research.storage import digest, write_csv, write_json


DEFAULT_GRID = ROOT / 'experiments/numerical-research/RQ-3/weights_grid.json'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT / 'data/datasets/hocap_eightview')
    p.add_argument('--out', type=Path, required=True,
                   help='fresh grid directory under data/; one subdirectory per weight combo')
    p.add_argument('--grid', type=Path, default=DEFAULT_GRID)
    p.add_argument('--bases', type=Path, default=DEFAULT_BASES)
    p.add_argument('--subset', choices=['D9', 'E19', 'H28'], default='D9')
    p.add_argument('--episode', action='append', dest='episodes')
    p.add_argument('--method', action='append', choices=['B1', 'B2', 'B3', 'B4'])
    p.add_argument('--ablation', action='append', choices=[f'C{i}' for i in range(8)])
    p.add_argument('--qp-tolerance', type=float, default=1e-7)
    args = p.parse_args(argv)

    out = args.out.resolve()
    if not out.is_relative_to((ROOT / 'data').resolve()):
        p.error('grid output must stay under project data/')
    if (out / 'index.csv').exists():
        p.error('grid directory exists; choose a fresh --out')
    spec = json.loads(args.grid.read_text())
    combos = grid_combinations(spec)
    methods = args.method or ['B3', 'B4']
    ablations = args.ablation or ['C0']
    fixed_spec = spec.get('fixed', {})
    fixed = validate_weights({k: v for k, v in fixed_spec.items() if k in WEIGHT_FIELDS})
    solver_options = {'qp_tolerance': args.qp_tolerance,
                      'velocity_repair_max_excess_rad_s': 1e-3}
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    summaries = []
    for combo in combos:
        combo_out = out / combo['combo_id']
        summary = generate(args.dataset, combo_out, phase='matrix', subset=args.subset,
            episodes=args.episodes, start=0, bases=args.bases, results=out / 'results' / combo['combo_id'],
            solver_options=solver_options, weight_overrides=combo['weight_overrides'],
            methods=methods, ablations=ablations, root=ROOT)
        summaries.append(dict(combo_id=combo['combo_id'], **summary))
        with (combo_out / 'index.csv').open() as stream:
            for row in csv.DictReader(stream):
                row['combo_id'] = combo['combo_id']
                row['weight_overrides'] = json.dumps(combo['weight_overrides'], sort_keys=True)
                for name, value in {**fixed, **combo['weight_overrides']}.items():
                    row[f'weight_{name}'] = value
                rows.append(row)
    write_csv(out / 'index.csv', rows)
    grid = dict(schema='viki_rq3_weight_grid_run_v1', spec=spec, fixed_weights=fixed,
                spec_path=str(args.grid.resolve()), spec_sha256=digest(args.grid.resolve()),
                subset=args.subset, methods=methods, ablations=ablations,
                solver_options=solver_options, combinations=len(combos),
                requests=len(rows), baseline_combo=next(
                    (c['combo_id'] for c in combos if all(
                        c['weight_overrides'].get(k) == v for k, v in
                        {'velocity': 2e-3, 'acceleration': 2e-5, 'posture': 1e-4}.items())), None),
                combos=[c['combo_id'] for c in combos])
    write_json(out / 'grid.json', grid)
    write_json(out / 'summary.json', dict(combinations=len(combos), requests=len(rows),
                                         baseline_combo=grid['baseline_combo'],
                                         subsets=[s for s in summaries]))
    print(json.dumps({k: grid[k] for k in ('combinations', 'requests', 'baseline_combo',
                                           'methods', 'ablations', 'spec_sha256')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
