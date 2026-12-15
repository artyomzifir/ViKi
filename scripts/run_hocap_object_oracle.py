"""HO-Cap object tracking with published masks as oracle input."""

from __future__ import annotations

import argparse
from pathlib import Path

from viki.benchmark import run_oracle_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--keep-cloud", action="store_true")
    args = parser.parse_args()
    run_oracle_sequence(args.archives, args.episode, args.out, frames=args.frames,
                        stride=args.stride, keep_cloud=args.keep_cloud)


if __name__ == "__main__":
    main()
