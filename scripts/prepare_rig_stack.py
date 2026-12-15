"""Migrated driver: per-camera masks, plate and background restoration.

The historical script carried its own SAM2 video tracking, mesh projection and
medoid plate. Both now live in public code: masks in ``viki.perception`` /
``viki.offline mask_track``, the plate and measured depth in
``viki.reconstruction.prepare_camera_plate``, and RGB restoration in
``viki.reconstruction.restore_camera_background``. Run one operation per
camera and forward the public configuration:

    python3 scripts/prepare_rig_stack.py --operation mask_track --episode EPISODE \
        --config-json path/to/mask_track.json
    python3 scripts/prepare_rig_stack.py --operation camera_plate --episode EPISODE \
        --config-json path/to/camera_plate.json
    python3 scripts/prepare_rig_stack.py --operation background_restore --episode EPISODE \
        --config-json path/to/background_restore.json
"""
from pathlib import Path

from _migration import driver, parse, run

OPERATIONS = ("mask_track", "camera_plate", "background_restore")
EXAMPLE = (
    "viki offline mask_track EPISODE --config-json path/to/mask_track.json; "
    "viki offline camera_plate EPISODE --config-json path/to/camera_plate.json; "
    "viki offline background_restore EPISODE --config-json path/to/background_restore.json")
LEGACY = {
    "--stage": {"choices": ["track", "plates", "restore", "all"]},
    "--workers": {"type": int},
    "--cameras": {"nargs": "+"},
}


def main(argv=None) -> int:
    parser = driver(__doc__, legacy=LEGACY, new={
        "--operation": {"choices": OPERATIONS, "required": True}})
    episode, forwarded = parse(parser, argv, script=__file__,
                               operation=EXAMPLE, example=EXAMPLE,
                               new=("operation",))
    operation = parser.parse_known_args(argv)[0].operation
    return run(["offline", operation, str(episode), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
