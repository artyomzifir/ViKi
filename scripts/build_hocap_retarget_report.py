"""Render the resumable HO-Cap retarget status into a lossless Markdown diary."""

from __future__ import annotations

import argparse
from pathlib import Path

from viki.benchmark import build_retarget_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("status", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(build_retarget_report(args.status), encoding="utf-8")


if __name__ == "__main__":
    main()
