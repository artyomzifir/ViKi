# Archived experiment drivers

Working algorithms that used to live in these scripts now live in the public
packages (`viki.perception`, `viki.reconstruction`, `viki.retarget`,
`viki.synthesis`) and are reached through `viki.cli` / `viki.workflows`.
The scripts below are thin migration drivers: historical flags fail with the
public replacement command instead of falling back to a hardcoded episode,
camera, candidate or background. Historical sources are reproducible with
`git show da4f06f:<path>`; the exact-source snapshots and the 134-entry fixture
under `viki/benchmark/fixtures/` are not modified.

Run every driver from the repository root (it imports `_migration.py` by path).

| Script | Historical commit | Old entry point | Public replacement |
|---|---|---|---|
| `retarget_full_shadow_control.py` | `da4f06f` | `--stage fingers\|solve\|all` | `viki retarget EPISODE --method shadow-anatomical-object-v1 --plan NAME --config-json CFG` |
| `refine_full_shadow_clearance.py` | `da4f06f` | `--frames N...` (in-place checkpoint edit) | rerun `viki retarget EPISODE --method shadow-anatomical-object-v1 --plan NAME --config-json CFG` (refinement + revalidation are inside the method) |
| `probe_verified_shadow_migration.py` | `da4f06f` | `--collision-aware --seed --out` | `viki retarget EPISODE --method shadow-verified-continuation-v1 --plan NAME --config-json CFG`; an accepted external control uses `viki import-control EPISODE --control NPZ --report JSON --urdf URDF --plan NAME --sha256 SHA` |
| `prepare_fixed_camera_layers.py` | `da4f06f` | `--stage decode\|track\|plate --camera --prompts-json --out` | `viki offline mask_track EPISODE --config-json MASK_CFG` then `viki offline camera_plate EPISODE --config-json PLATE_CFG` |
| `prepare_rig_stack.py` | `da4f06f` | `--stage track\|plates\|restore\|all --workers --cameras` | `viki offline mask_track EPISODE --config-json MASK_CFG`; `viki offline camera_plate EPISODE --config-json PLATE_CFG`; `viki offline background_restore EPISODE --config-json BG_CFG` |
| `refine_rig_backgrounds.py` | `da4f06f` | (no flags; hardcoded rig paths) | `viki offline background_restore EPISODE --config-json BG_CFG` with `initial_background_run` + `edit_mask` |
| `prepare_full_rig_stack.py` | `da4f06f` | `--stage frames\|metadata\|all` | `viki offline photographic_recipe EPISODE --config-json RECIPE_CFG` then `viki offline photographic_render EPISODE --config-json '{"recipe_run_id":"..."}'` |
| `render_verified_rig_stack.py` | `da4f06f` | `--probe --control --out --comparison-camera` | `viki offline photographic_render EPISODE --config-json '{"recipe_run_id":"...","keep_frames":false}'` |
| `render_verified_shadow_control.py` | `da4f06f` | (no flags; hardcoded control/camera) | `viki scene-compose EPISODE --layers DIR --robot-run ID --object-run ID --backgrounds-json JSON` |
| `rig_stack_common.py` | `da4f06f` | import-time constants + decode helpers | lazy accessors only; `camera_info(camera, episode=...)` wraps the public `RecordedSceneReader` |

## Operation configs

* `mask_track`: `camera`, `person_ids`, `object_ids`, `source_episode`,
  `prompts_json`, `provenance`, `max_width`, `checkpoint`, `checkpoint_sha256`.
* `camera_plate`: `camera_id`, `camera_masks_run`, optional `camera_episode`,
  `person_ids`, `additional_person_masks`, `object_meshes` (`[id, path]`),
  `object_tracks`, `object_ids`, dilation/max-width/depth-frame fields, `plate`.
* `background_restore`: `layers_dir`, `backend` (`lama`, `migan`,
  `flux_klein`), optional `model_dir`, `initial_background_run`, `edit_mask`.
* `photographic_recipe`: `plan_id`, `backgrounds` (camera -> background run),
  `object_assets_path`, optional `renderer_profile`, `comparison_camera`,
  `diagnostics`.
* `photographic_render`: `recipe_run_id`, optional `keep_frames`.
* Articulated retarget config: `method`, `assembly_urdf`, `fitting_urdf`,
  `base_position`, optional `base_rpy_deg`, object-track pins and prefix pins.

## Retained artifacts

Failed reports, protected baselines, archived weights/configs and the original
gate results are retained unchanged. `experiments/shadow_hand_fit.py` and
`experiments/shadow_timing.py` stay thin compatibility re-exports of the public
retarget implementations; Tesollo and embodiment profiles remain clearly
experimental.

`compose_camera_video` accepts one selected background for a single view; a
LaMa/MI-GAN/FLUX three-backend comparison belongs to the benchmark reports and
is no longer a hard requirement.

Verification is recorded in
[`../docs/2026-12-13-integration-acceptance.md`](../docs/2026-12-13-integration-acceptance.md):
19 `--help` checks passed, public `--` forwarding and refusal of the legacy
`--frames 0` form pass, and the single-background composite actually produced 4
MP4 from 4 frames with full decoding (`single-background-acceptance.json`).
Final test counts live in that report rather than being duplicated here.


## HO-Cap experiment drivers

The following drivers are now argument parsing plus one public call; the
algorithms, protocols and report text live in `viki/benchmark/`:

| Script | Public call |
|---|---|
| `run_hocap_batch.py` | `viki.benchmark.run_batch` |
| `build_hocap_results_report.py` | `viki.benchmark.build_results_report` |
| `build_hocap_retarget_report.py` | `viki.benchmark.build_retarget_report` |
| `build_hocap_paper_tables.py` | `viki.benchmark.build_tables` |
| `run_hocap_object_oracle.py` | `viki.benchmark.run_oracle_sequence` (oracle masks only) |
| `run_hocap_object_batch.py` | `viki.benchmark.run_object_batch` |
| `run_hocap_retarget_batch.py` | `viki.benchmark.run_retarget_batch` |
| `run_hocap_named_plan_probe.py` | `viki.benchmark.run_named_plan_probe` |
| `score_scene_backends.py` | `viki.benchmark.run_scene_backend_comparison` |
| `compare_scene_backends.py` | `viki.benchmark.run_scene_training_orchestrator` |

`run_hocap_named_plan_probe.py` no longer launches `pytest` (tests run from the
repository top level). Its CLI now **requires** `--source`, `--root` and
`--report`; `--help` and a bare invocation do no work, existing destinations are
refused, and it never runs the test suite. It makes no claim of routine
four-case probe success.
