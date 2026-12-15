"""Shared support for archived scripts migrated to the public ViKi pipeline.

A migrated driver owns no optimizer, retiming, plate, video or composite code:
it parses only its historical flags (so they fail explicitly) and forwards the
public arguments to :func:`viki.cli.main`. Historical flags are never mapped
onto a silent default episode, camera, candidate or background.
"""
from __future__ import annotations

import argparse
from pathlib import Path

HISTORICAL_COMMIT = "da4f06f"


def historical_source(script: str | Path) -> str:
    """The exact archived source of a migrated script."""
    return f"git show {HISTORICAL_COMMIT}:scripts/{Path(script).name}"


def driver(description: str, *, legacy: dict[str, dict] | None = None,
           new: dict[str, dict] | None = None) -> argparse.ArgumentParser:
    """A driver parser: public flags stay unknown and are forwarded verbatim."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--episode", type=Path,
                        help="recorded episode for the public operation")
    for flag, kwargs in (new or {}).items():
        parser.add_argument(flag, **kwargs)
    for flag, kwargs in (legacy or {}).items():
        parser.add_argument(flag, help=argparse.SUPPRESS, **kwargs)
    return parser


def parse(parser: argparse.ArgumentParser, argv, *, script, operation: str,
          example: str, new: tuple[str, ...] = ()):
    """Return ``(episode, public_arguments)`` or exit with a mapped error."""
    args, forwarded = parser.parse_known_args(argv)
    # Drop only the end-of-options marker; every following public flag is kept.
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    used = [flag.replace("_", "-") for flag, value in vars(args).items()
            if flag not in ("episode", *new)
            and value is not None and value is not False
            and not (isinstance(value, list) and not value)]
    if used:
        parser.error(
            "archived flag(s) --" + ", --".join(sorted(used)) +
            " cannot be mapped faithfully to the public pipeline, and no "
            "episode, camera, candidate or background is substituted.\n"
            f"public replacement: {operation}\n"
            f"  {example}\n"
            f"historical source: {historical_source(script)}\n"
            "migration table: scripts/README.md")
    if args.episode is None:
        parser.error("--episode is required: this driver never falls back to a "
                     "hardcoded recording")
    return args.episode, forwarded


def run(argv) -> int:
    """Forward one invocation to the root CLI."""
    from viki.cli import main
    return main(argv)
