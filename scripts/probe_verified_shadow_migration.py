"""Migrated driver: the 190-frame Shadow migration regression protocol.

The historical script loaded the frozen assembly and solved framewise IK with
its own optimizer and timing code. That is now the public articulated method
``shadow-verified-continuation-v1`` with a required pinned prefix:

    python3 scripts/probe_verified_shadow_migration.py --episode EPISODE \
        -- --method shadow-verified-continuation-v1 --plan NAME \
           --config-json path/to/articulated_config.json

An already accepted external control is registered instead with
``viki import-control``. The historical frozen source is not a default; the
config pins the prefix control, its report and the assembly URDF explicitly.
"""
from pathlib import Path

from _migration import driver, parse, run

EXAMPLE = (
    "viki retarget EPISODE --method shadow-verified-continuation-v1 --plan NAME "
    "--config-json path/to/articulated_config.json "
    "(or viki import-control EPISODE --control ... --report ... --urdf ... --plan ... --sha256 ...)")
LEGACY = {
    "--collision-aware": {"action": "store_true"},
    "--seed": {"type": Path},
    "--out": {"type": Path},
}


def main(argv=None) -> int:
    parser = driver(__doc__, legacy=LEGACY)
    episode, forwarded = parse(parser, argv, script=__file__,
                               operation=EXAMPLE, example=EXAMPLE)
    return run(["retarget", str(episode), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
