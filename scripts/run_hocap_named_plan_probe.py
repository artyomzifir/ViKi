"""One isolated HO-Cap target, two arms × two physical grippers, durable report."""

from __future__ import annotations

from pathlib import Path

from viki.benchmark import run_named_plan_probe


def main() -> None:
    run_named_plan_probe(runner_path=Path(__file__))


if __name__ == "__main__":
    main()
