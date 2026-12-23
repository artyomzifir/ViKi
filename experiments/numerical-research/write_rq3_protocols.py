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
    args = vars(p.parse_args(argv))
    print(generate(**args))


if __name__ == '__main__':
    main()
