"""Migrated driver: clearance refinement is part of the articulated retarget.

The historical script edited a finished checkpoint in place. That limited
refinement and its re-validation now live in ``viki.retarget.refinement`` and
``viki.retarget.validation`` and run inside the retarget method, so rerun:

    python3 scripts/refine_full_shadow_clearance.py --episode EPISODE \
        -- --method shadow-anatomical-object-v1 --plan NAME \
           --config-json path/to/articulated_config.json
"""
from _migration import driver, parse, run

EXAMPLE = (
    "viki retarget EPISODE --method shadow-anatomical-object-v1 --plan NAME "
    "--config-json path/to/articulated_config.json")


def main(argv=None) -> int:
    parser = driver(__doc__, legacy={"--frames": {
        "type": int, "nargs": "+"}})
    episode, forwarded = parse(parser, argv, script=__file__,
                               operation=EXAMPLE, example=EXAMPLE)
    return run(["retarget", str(episode), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
