"""Resume the compact, eight-view HO-Cap oracle-mask object benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from viki.benchmark import run_object_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--idle-timeout-minutes", type=float, default=60.0)
    args = parser.parse_args()
    run_object_batch(args.archives, args.plan, args.dataset,
                     poll_seconds=args.poll_seconds,
                     idle_timeout_minutes=args.idle_timeout_minutes)


if __name__ == "__main__":
    main()
