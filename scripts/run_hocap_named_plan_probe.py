"""One isolated HO-Cap target, two arms × two physical grippers, durable report.

Every path is explicit: nothing is prepared or written until ``parse_args``
has succeeded, so ``--help`` and a bare invocation touch no filesystem.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from viki.benchmark import run_named_plan_probe


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the isolated HO-Cap named plan probe (2 robots × 2 grippers)."
    )
    parser.add_argument("--source", type=Path, required=True,
                        help="HO-Cap episode directory holding cln.npz")
    parser.add_argument("--root", type=Path, required=True,
                        help="working episode directory; must not already exist")
    parser.add_argument("--report", type=Path, required=True,
                        help="report directory to create and write report.json into")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_named_plan_probe(
        source=args.source,
        root=args.root,
        report=args.report,
        runner_path=Path(__file__),
    )


if __name__ == "__main__":
    main()
