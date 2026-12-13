"""Migrated driver: full-record Shadow control through the public retarget API.

The historical script implemented the finger fit, object-relative palm targets,
framewise constrained IK, retiming and validation itself. Those algorithms now
live in ``viki.retarget`` (hand fit, object targets, framewise solve, timing,
validation) and are exposed as the articulated retarget method
``shadow-anatomical-object-v1``. Run:

    python3 scripts/retarget_full_shadow_control.py --episode EPISODE \
        -- --method shadow-anatomical-object-v1 --plan NAME \
           --config-json path/to/articulated_config.json

Every other argument is forwarded unchanged to ``viki retarget``. The
configuration must name ``assembly_urdf``, ``fitting_urdf``, ``base_position``,
``base_rpy_deg`` and the optional object track/prefix pins; nothing is inferred.
"""
from _migration import driver, parse, run

EXAMPLE = (
    "viki retarget EPISODE --method shadow-anatomical-object-v1 --plan NAME "
    "--config-json path/to/articulated_config.json")


def main(argv=None) -> int:
    parser = driver(__doc__, legacy={"--stage": {
        "choices": ["fingers", "solve", "all"]}})
    episode, forwarded = parse(parser, argv, script=__file__,
                               operation=EXAMPLE, example=EXAMPLE)
    return run(["retarget", str(episode), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
