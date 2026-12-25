"""Generate immutable RQ3 protocols and an index. Does not execute IK."""
import argparse
from pathlib import Path

from research.rq3_config import ROOT
from research.rq3_protocols import DEFAULT_BASES, generate


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT / 'data/datasets/hocap_eightview')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--results', type=Path, help='new result version directory when changing a pinned protocol')
    p.add_argument('--phase', choices=['matrix', 'perception'], default='matrix')
    p.add_argument('--subset', choices=['D9', 'E19', 'H28'], default='H28')
    p.add_argument('--episode', action='append', dest='episodes')
    p.add_argument('--frames', type=int, help='4–16 frames; omitted means full episode')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--bases', type=Path, default=DEFAULT_BASES)
    p.add_argument('--selection', type=Path)
    p.add_argument('--diagnostic-method', choices=['B1','B2','B3','B4'], help='D9 short-window 3.4 check; never selects a winner')
    p.add_argument('--diagnostic-ablation', default='C0')
    p.add_argument('--common', action='store_true', help='additional matched-confidence controls')
    p.add_argument('--qp-tolerance', type=float, help='explicit OSQP eps_abs/eps_rel tolerance')
    p.add_argument('--velocity-repair-max-excess', type=float,
                   help='largest pre-projection velocity excess attributed to QP roundoff (rad/s)')
    p.add_argument('--weight', action='append', metavar='NAME=VALUE',
                   help='explicit BatchWeights override; repeat for several fields')
    p.add_argument('--method', action='append', dest='methods', choices=['B1', 'B2', 'B3', 'B4'])
    p.add_argument('--ablation', action='append', dest='ablations', choices=[f'C{i}' for i in range(8)])
    args = vars(p.parse_args(argv))
    weight_text = args.pop('weight') or []
    weight_overrides = {}
    for item in weight_text:
        name, sep, value = item.partition('=')
        if not sep:
            p.error('--weight requires NAME=VALUE')
        weight_overrides[name] = float(value)
    if weight_overrides:
        args['weight_overrides'] = weight_overrides
    qp_tolerance = args.pop('qp_tolerance')
    repair_excess = args.pop('velocity_repair_max_excess')
    solver_options = {}
    if qp_tolerance is not None:
        solver_options['qp_tolerance'] = qp_tolerance
    if repair_excess is not None:
        solver_options['velocity_repair_max_excess_rad_s'] = repair_excess
    if solver_options:
        args['solver_options'] = solver_options
    print(generate(**args))


if __name__ == '__main__':
    main()
