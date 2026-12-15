"""Migrated driver: compose one accepted Shadow control into a camera video.

The historical script rendered robot and object layers, composited pixels and
encoded a VFR video inline. The public path is ``viki scene-compose``:
archived robot and object runs plus one or more restored backgrounds.

    python3 scripts/render_verified_shadow_control.py --episode EPISODE \
        -- --layers DIR --robot-run ID --object-run ID \
           --backgrounds-json path/to/backgrounds.json

``backgrounds.json`` maps a background name to its ``scene_background`` run; a
single selected background is sufficient for one view.
"""
from _migration import driver, parse, run

EXAMPLE = ("viki scene-compose EPISODE --layers DIR --robot-run ID "
           "--object-run ID --backgrounds-json path/to/backgrounds.json")


def main(argv=None) -> int:
    parser = driver(__doc__)
    episode, forwarded = parse(parser, argv, script=__file__,
                               operation=EXAMPLE, example=EXAMPLE)
    return run(["scene-compose", str(episode), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
