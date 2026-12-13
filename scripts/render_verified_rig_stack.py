"""Migrated driver: render a pinned photographic recipe in calibrated cameras.

The historical script assembled geometry, drove the CUDA renderer and encoded
videos itself. Batch orchestration and the verified VFR encode now live in
``viki.synthesis.render_photographic_recipe`` / ``encode_action_video``. Run:

    python3 scripts/render_verified_rig_stack.py --episode EPISODE \
        -- --config-json '{"recipe_run_id": "...", "keep_frames": false}'

Create the recipe first with ``viki offline photographic_recipe``. Every other
argument is forwarded unchanged.
"""
from pathlib import Path

from _migration import driver, parse, run

EXAMPLE = ("viki offline photographic_render EPISODE --config-json "
           "'{\"recipe_run_id\": \"...\", \"keep_frames\": false}'")
LEGACY = {
    "--probe": {"action": "store_true"},
    "--control": {"type": Path},
    "--out": {"type": Path},
    "--comparison-camera": {},
}


def main(argv=None) -> int:
    parser = driver(__doc__, legacy=LEGACY)
    episode, forwarded = parse(parser, argv, script=__file__,
                               operation=EXAMPLE, example=EXAMPLE)
    return run(["offline", "photographic_render", str(episode), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
