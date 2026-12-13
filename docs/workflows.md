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

Plan identity has two cases:

- **Input plan** (`plan.run_id` pinned): the exact run ID is the identity and
  the requested active/name alias is informational only. Aliases pointing at
  the same run produce the same fingerprint; execution re-normalizes with the
  pinned run ID, so an active/name flip never rejects an already-queued request.
  Normalized configs (`replay`, `trajectory_export`, `object_relative`,
  `photographic_recipe`) store the resolved run ID, not the original name.
- **Output plan** (`plan.run_id` is null, e.g. `articulated_retarget`,
  `default_retarget`): the plan name selects the run that will be created, so
  it is part of the fingerprint. Two identical solves under different names are
  different requests.

Clock values and other informational metadata are excluded.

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
| `scene_prepare` | cpu | `viki.reconstruction.prepare_scene_inputs` |
| `scene_clean` | cpu | `viki.reconstruction.clean_scene_inputs` |
| `scene_train` | gpu | `viki.reconstruction.train_gaussian_scene` |
| `scene_eval` | gpu | `viki.reconstruction.evaluate_gaussian_scene` |
| `scene_objects` | cpu | `viki.reconstruction.build_scene_objects` |
| `extract` | cpu (gpu for CUDA provider) | `viki.perception.extract_episode` |
| `prepare` | cpu | `viki.prepare.prepare_episode` |
| `default_retarget` | cpu | `viki.retarget.retarget_episode` |
| `object_relative` | cpu | `viki.obect_centric.build_object_relative_episode` |
| `cloud` | cpu | `viki.perception.build_cloud` |
| `hand_fit` | cpu | `viki.perception.refine_cln` |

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

## Legacy offline stages

`scene_prepare/clean/train/eval/objects` keep the legacy `viki_scene_job_v1`
field names (`source_run_id`, `resume_run_id`, `evaluation_episode`,
`evaluation_role`, `force`) in normalized data, build the same frozen config
DTOs through the public validators and call the same stage functions as
`OfflineJobStore._execute`. The job store still owns its queue/JSON and can
delegate its dispatch here later; this commit does not change it.

`extract` normalizes the `extract_episode` keyword signature, pins the raw
recording, and is classified `gpu` only when a config value names CUDA —
MediaPipe stays on the CPU lane. `prepare` pins `rec.npz` and validates the
profile through the public registry. `default_retarget` passes the exact same
`options`/`robot` to `config_from_options` and `retarget_episode` as the CLI.
`object_relative` pins the exact plan run plus cln and object models. `cloud`
and `hand_fit` pin the raw recording / cln. No live hardware stages are
registered.

## Ledger

- 2026-12-13 — added `viki.workflows` and the public
  `articulated_input_preflight` helper; the articulated stage now uses it.
- 2026-12-13 — registered mask/plate/background/photographic/replay/export
  adapters, exact-run plan pinning, GPU lane checks and the pure
  `collect_visual_inputs` recipe path. No queue/CLI/UI changes.
- 2026-12-13 — shared legacy scene/perception/retarget adapters with
  `OfflineJobStore` semantics and public factories; no queue/CLI change.
- 2026-12-13 — plan identity fix: input plans pin one exact run and keep the
  alias informational; output plan names are semantic and fingerprinted.
  Focused tests added under `tests/unit_tests/workflows/` (not run here).
