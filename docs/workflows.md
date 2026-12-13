# Offline operation requests (`viki.workflows`)

`viki/workflows.py` is the canonical, data-only boundary for offline work.
A **request** describes one operation completely; it holds no request ID, no
wall-clock timestamp, no callable and no shell fragment.

Schema: `viki_offline_request_v1`.

```
schema        "viki_offline_request_v1"
kind          implemented operation (see registry below)
episode       absolute episode-root path
lane          capability lane: "cpu" or "gpu"
plan          {"requested": original active/named plan or null,
               "run_id": exact resolved retarget run ID pinned at normalize}
config        strict, normalized config in plain JSON
inputs        ordered pins [{name?, path, sha256}] for every declared input
upstream      pinned [{stage, run_id}] dependencies
details       adapter metadata (counts, provenance); never fingerprint identity
dependencies  executor id, Python and pinned package versions
fingerprint   SHA-256 over kind/episode/lane/plan run/config/inputs/upstream/deps
```

The fingerprint deliberately excludes the original plan name, clock values and
other informational metadata. The exact plan run ID is what is pinned.

## Registry (implemented only)

| kind | lane | entry point |
|---|---|---|
| `articulated_retarget` | cpu | `viki.retarget.retarget_articulated_episode` |
| `mask_import` | cpu | `viki.perception.import_camera_masks` |
| `mask_track` | gpu | `viki.perception.track_camera_masks` |
| `camera_plate` | cpu | `viki.reconstruction.prepare_camera_plate` |
| `background_import` | cpu | `viki.reconstruction.import_camera_background` |
| `background_restore` | gpu | `viki.reconstruction.restore_camera_background` |
| `photographic_recipe` | cpu | `viki.synthesis.save_photographic_recipe` |
| `photographic_render` | gpu | `viki.synthesis.render_photographic_recipe` |
| `replay` | cpu | `viki.replay.replay_episode` |
| `trajectory_export` | cpu | `viki.export.export_trajectories` |

Known-but-unimplemented stages raise `OperationNotImplemented`
(`NEXT_SMALL_TASK`); unknown kinds, config fields or request keys are rejected.
`list_capabilities()` advertises only the table above.

## Pinning rules

- Config is parsed through each stage's public factory/parser (`config_from_articulated_options`,
  `parse_camera_mask_tracking_config`, `CameraPlateConfig`, `PhotographicRecipeConfig`,
  explicit reviewed-import kwargs). Unknown config fields are rejected.
- Active/named plans resolve to their exact run ID; the requested name is kept
  informationally in `plan.requested` and is not part of the fingerprint.
- `mask_import` pins every `<prefix>NNNNNN.npz`, optional prompts, the source
  camera `timestamps.json`/`intrinsics.json`/`extrinsics.json`/RGB recording and
  a scoped `meta.json` digest; caller `expected_hashes` must cover the files.
- `mask_track` pins the SAM checkpoint (hash must equal the declared pin),
  prompts or seed-revision mask files, source camera files and scoped metadata.
- `camera_plate` pins every camera-mask revision (`camera_masks.json` + masks),
  source camera files and object mesh/MTL/texture + track files.
- `background_import` pins layers/background/depth/plate/holes and verifies the
  caller's `expected_hashes`.
- `background_restore` pins layers, initial background outputs, edit mask and
  every file under `model_dir`. If no weights are present the request is
  rejected at normalize **by file presence** — a CPU web worker is never asked
  to import Torch.
- `photographic_recipe` pins the plan, every selected background run and object
  assets/tracks/meshes through the public pure `collect_visual_inputs` helper;
  no Open3D parse happens during normalization.
- `photographic_render` pins the recipe run's manifest outputs, mesh inputs and
  all referenced background files.
- `replay` / `trajectory_export` pin the resolved retarget plan run
  (`manifest.json` + `plan.h5`).

## Execution

`execute_operation(request, report=None)` revalidates the fingerprint, then
re-normalizes with the same adapter and compares pins, upstream runs and
dependencies immediately before dispatch. A rewritten request, changed config,
new plan registration or stale file fails before an accepted `Run` exists.
`report` stays a local programmatic callback and is never serialized.

GPU operations verify the executing interpreter really is their worker
(`torch`/`sam2`/`warp` importable, CUDA available for rendering); a CPU web
process normalizes them but never executes them.

`request_to_json` / `request_from_json` round-trip requests with sorted keys,
tuples as arrays and paths as strings.

Not wired into CLI, the job queue or HTTP yet; those callers will normalize
before enqueueing and execute in the worker so direct, queued and HTTP paths
share the exact same effective configuration and pins.

## Verified baseline (recorded evidence, no algorithm change)

Root final R1 full render `20261213T141928-0a498e68a7d6`: 639.362 s, peak RSS
854644 KiB; all 11 videos and 831 decoded frames across 8 cameras bitwise equal
to archived goldens (max delta 0, RMSE 0); 831×30 float32 controls share names
and both clocks exactly; two fully regenerated camera plates (105/043) are
bitwise identical to the old plates in RGB, person masks, 4 object hulls,
holes and depth (143.626 s). R2 original subject passed; subject 2 failed the
strict gates and remains experimental. Read back from `ep.root`:
`batch-render-readback.json`, `batch-render-golden-comparison.json`,
`camera-plate-acceptance.json`.

## Ledger

- 2026-12-13 — added `viki.workflows` and the public
  `articulated_input_preflight` helper; the articulated stage now uses it.
- 2026-12-13 — registered mask/plate/background/photographic/replay/export
  adapters, exact-run plan pinning, GPU lane checks and the pure
  `collect_visual_inputs` recipe path. No queue/CLI/UI changes.
