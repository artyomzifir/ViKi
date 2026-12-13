"""Migrated driver: fixed-camera masks and photographic plate.

The historical decode/track/plate stages were replaced by public operations.
Run one operation per call, for example:

    python3 scripts/prepare_fixed_camera_layers.py --operation mask_track \
        --episode EPISODE --config-json path/to/mask_track.json
    python3 scripts/prepare_fixed_camera_layers.py --operation camera_plate \
        --episode EPISODE --config-json path/to/camera_plate.json

The ``mask_track`` config names the camera, person/object ids, prompt seed and
SAM checkpoint; ``camera_plate`` names ``camera_id``, ``camera_masks_run`` and
any object mesh/track pins. Remaining arguments are forwarded unchanged.
"""
from pathlib import Path

from _migration import driver, parse, run

OPERATIONS = ("mask_track", "camera_plate")
EXAMPLE = (
    "viki offline mask_track EPISODE --config-json path/to/mask_track.json "
    "(then viki offline camera_plate EPISODE --config-json path/to/camera_plate.json)")
LEGACY = {
    "--stage": {"choices": ["decode", "track", "plate"]},
    "--camera": {},
    "--prompts-json": {"type": Path},
    "--out": {"type": Path},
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
