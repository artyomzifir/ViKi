"""Shared CLI for the numerical-research experiment entry points."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path


def run_cli(
    experiment: Callable[[Path], None], *, description: str, results_dir: Path,
) -> None:
    """Pass an experiment its fixed output directory after parsing CLI options."""
    parser = argparse.ArgumentParser(
        description=description,
        epilog=f"Results directory: {results_dir}",
    )
    parser.parse_args()
    results_dir.mkdir(parents=True, exist_ok=True)
    try:
        experiment(results_dir)
    except NotImplementedError as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
