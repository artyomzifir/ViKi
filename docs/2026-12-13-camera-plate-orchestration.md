# Camera plate orchestration — implementation ledger (2026-12-13)

## What was added

- `viki/reconstruction/camera_plate.py`: `CameraPlateConfig`,
  `PersonMaskRevision`, `CameraPlateResult`, `validate_camera_plate_config`,
  `prepare_camera_plate(ep, config, report=None)` and the pure
  `projected_object_silhouette` (archived convex-hull + 25 px removal policy).
- `viki.reconstruction` exports the new public API; the stage registry
  already carried the `camera_plate` stage name (`viki/episode.py::_STAGES`),
  and `viki/cli.py` gained `viki camera-plate`.
- `viki.reconstruction.photographic` numeric functions now return the
  documented `PlateResult` / `DepthResult` NamedTuples. Same unpacking math and
  same values; no algorithm change.
- `viki.reconstruction.background.restore_camera_background` consumes a
  `camera_plate` layers directory: it copies `depth.npz` (or an existing
  `background_depth.npz`) and `layers.json` into its own run, records the
  depth hash and policy, and writes all-NaN unknown depth when the source has
  none. Restoration never generates metric depth.

## Verified so far

- Root implementation check on commit `f838412` matched the old inline formula
  on RGB samples for both rig and fixed-camera policies, and on actual depth
  samples `0, middle, last` for all eight cameras exactly (valid values and
  NaN positions). That check covered the pure functions, **not** a full plate
  regeneration through this orchestration.
- All eight reviewed background imports completed; `camera_masks` run IDs,
  source episodes, directories and prefixes are listed in
  `data/datasets/integration_acceptance_20261213/episodes/shadow_continuation/mask-revisions-acceptance.json`.
  Those pinned reviewed imports remain the accepted all-eight artifact; this
  orchestration does not retroactively claim them as regenerated.

## Not run here

- The unit tests in `tests/unit_tests/reconstruction/test_camera_plate.py`
  were **not executed** in this change (no full-suite run, no host imports).
- No full eight-camera plate regeneration was attempted. The GPU renderer held
  the scene lease; this stage is CPU-only and the restore path (GPU) was only
  code-reviewed.

## Next step

Run `viki camera-plate` for one fit camera plus one other (for example the
first-fit camera `105322251564`) without reviewed overrides, compare its
`plate.png`/`depth.npz` against the archived values where the same inputs are
available, then apply it to the remaining cameras. Camera `108222250342` keeps
its explicitly reviewed plate/hole override via `import_camera_background`;
camera `117222250549` keeps its extra reviewed person masks as additional
`--person-mask-run` revisions. Neither is a code branch.

## Known limitations

- Mask quality is inherited, not re-estimated: the stage records
  `mask_quality` by provenance only and never certifies it.
- Supplied object hulls widen removal by the archived 25 px; this can remove
  background pixels beside the object and never restores them.
- Hole pixels keep frame 0's colour as a legacy fill and stay marked in
  `holes.png`; `synthesis_ready` remains `false`.
