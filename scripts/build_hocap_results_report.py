"""Build a lossless, reproducible HO-Cap batch-results diary from episode JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from viki.benchmark import build_results_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(build_results_report(args.dataset), encoding="utf-8")


if __name__ == "__main__":
    main()
