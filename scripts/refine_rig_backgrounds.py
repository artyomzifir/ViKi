"""Migrated driver: refine one restored background through the public API.

The historical script projected object meshes, wrote an edit mask and called
``restore_camera_background`` itself. The projection/mask policy now belongs to
the caller-side ``layers_dir`` and ``edit_mask`` inputs, and the restoration is
the public operation:

    python3 scripts/refine_rig_backgrounds.py --episode EPISODE \
        -- --config-json path/to/background_restore.json

The config names ``backend``, ``layers_dir``, ``initial_background_run`` and
``edit_mask``; all other arguments are forwarded unchanged.
"""
from _migration import driver, parse, run

EXAMPLE = ("viki offline background_restore EPISODE --config-json "
           "path/to/background_restore.json")


def main(argv=None) -> int:
    parser = driver(__doc__)
    episode, forwarded = parse(parser, argv, script=__file__,
                               operation=EXAMPLE, example=EXAMPLE)
    return run(["offline", "background_restore", str(episode), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
