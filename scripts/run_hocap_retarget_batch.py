"""Resume the 28-scene HO-Cap hand-only retarget batch, one process per scene."""

from __future__ import annotations

import argparse
from pathlib import Path

from viki.benchmark import run_retarget_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--require-smoke", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    run_retarget_batch(args.dataset, workers=args.workers,
                       require_smoke=args.require_smoke,
                       preflight_only=args.preflight_only)


if __name__ == "__main__":
    main()
