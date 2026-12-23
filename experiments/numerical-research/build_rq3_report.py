"""Verify and aggregate RQ3 numerical artifacts without re-running IK."""
import argparse
from pathlib import Path

from research.rq3_report import report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, action='append', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=10000)
    args = p.parse_args(argv)
    if args.bootstrap < 100:
        p.error('at least 100 bootstrap repetitions')
    print(report(args.index, args.out, repetitions=args.bootstrap))


if __name__ == '__main__':
    main()
