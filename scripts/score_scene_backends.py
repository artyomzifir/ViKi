"""Score native 3DGS/2DGS and TSDF against the exact saved evaluation masks."""
import argparse
from pathlib import Path

from viki.benchmark import run_scene_backend_comparison


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run_scene_backend_comparison(args.out)


if __name__ == '__main__':
    main()
