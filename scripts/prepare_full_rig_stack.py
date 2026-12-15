"""Migrated driver: a full-length photographic recipe and its render.

The historical script copied short-rig artifacts and rewrote metadata for the
complete recording. The public replacement is a versioned photographic recipe
followed by its render:

    python3 scripts/prepare_full_rig_stack.py --operation photographic_recipe \
        --episode EPISODE --config-json path/to/recipe.json
    python3 scripts/prepare_full_rig_stack.py --operation photographic_render \
        --episode EPISODE --config-json '{"recipe_run_id": "..."}'

The recipe config names ``plan_id``, ``backgrounds`` (camera -> scene_background
run) and ``object_assets_path``. Remaining arguments are forwarded unchanged.
"""
from pathlib import Path

from _migration import driver, parse, run

OPERATIONS = ("photographic_recipe", "photographic_render")
EXAMPLE = (
    "viki offline photographic_recipe EPISODE --config-json path/to/recipe.json; "
    "viki offline photographic_render EPISODE --config-json '{\"recipe_run_id\": \"...\"}'")
LEGACY = {"--stage": {"choices": ["frames", "metadata", "all"]}}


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
