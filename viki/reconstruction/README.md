# Reconstruction

Recorded RGB-D → metric inputs → foreground-filtered observations → trained
Gaussians. Heavy imports are lazy; web/test remain torch-free. The dedicated
CUDA scene-worker supplies torchvision, LaMa and gsplat.

```bash
docker compose build scene-worker
docker compose up -d web scene-worker
docker compose run --rm cli scene-inspect <episode>
docker compose run --rm cli scene-prepare <episode> --max-frames 24 --max-width 640 --enqueue
docker compose run --rm cli scene-runs <episode>
docker compose run --rm cli scene-clean <episode> --source-run <prepared_run> --enqueue
docker compose run --rm cli scene-train <episode> --source-run <cleaned_run> --enqueue
docker compose run --rm cli camera-plate <episode> --camera <id> --masks-run <camera_masks_run>
```

The returned job/run IDs appear in Scene Studio and `/api/scene-studio/jobs`.
`--enqueue` needs no GPU libraries in the submitting process. Direct GPU CLI
execution uses the tools service `scene-gpu` and the same process lease as the
worker: both are the `gpu-runtime` stage of `docker/Dockerfile` and share one
image. The first gsplat invocation compiles CUDA kernels, cached in
`data/.cache/torch_extensions`. Python headers and nvcc are included. GPU
architecture is detected at runtime; `VIKI_SCENE_CUDA_ARCH_LIST` overrides it.

## Public API and artifacts

Public functions: `prepare_scene_inputs`, `clean_scene_inputs`,
`train_gaussian_scene`, their configuration validators, `list_reconstructions`,
`reconstruction_artifact`, `recorded_preview`, `restore_camera_background`,
`create_restorer`, `import_camera_background`, `prepare_camera_plate`,
`validate_camera_plate_config`.

Photographic background policies exposed by `viki.reconstruction`:
`temporal_medoid_plate(rgb, excluded, *, hole_dilation=9, tile_rows=8,
object_union=None, object_shadow_dilation=25)` returns
`PlateResult(plate, holes, support)`; `measured_background_depth(depth,
foreground_union, camera, *, min_samples=2, temporal_spread_m=.02,
local_spread_m=.01, table_bounds=..., table_z_m=0., table_tolerance_m=.02)`
returns `DepthResult(depth_m, valid)`; `default_plate_config()` returns the
frozen `PhotographicPlateConfig`. The plate mask is `~support`, optionally
unioned with the object silhouette widened by 25 px, then dilated by
`hole_dilation` exactly once. Unknown measured depth stays NaN.

All stages write immutable `intermediates/runs/<stage>/<run_id>/` directories
with manifests, source/config/environment fingerprints and explicit readiness.
Original recordings are retained; the recording's named world and metric scale
are preserved.

- `reconstruction`: `inputs.json`, rectified `observations/*.npz`, `seed.ply`,
  **untrained** `gaussians_init.ply`, previews and `scene.json`. Sampling is uniform
  per camera including endpoints. `RecordedSceneReader` applies stored depth
  registration, colour-camera z-buffering and rectification; resizing adjusts K
  at pixel centres. Unknown registration is rejected. Missing depth stays NaN.
- `scene_clean`: new observations, person/object/motion masks, RGB/mask previews,
  `seed.npz`, seed PLYs and `scene.json`. Model URLs and file hashes are retained
  in provenance. Weights are downloaded into `models/reconstruction/`.
- `scene_train`: optimized `gaussians.ply`, `model.npz`, real `checkpoint.pt`
  (parameters, Adam state, step), `evaluation.json`, render previews and
  `scene.json`.

## Cleaning and measured support

The current baseline assumes static cameras. Torchvision DeepLabV3 masks person
and its supported bottle category. Temporal depth differences exclude foreground
closer than a far-depth reference, with mask dilation. Real unmasked frames
supply background RGB/depth first; LaMa restores only RGB never observed in
reference frames. `--inpaint-backend telea` selects interpolation instead.
Observed RGB is preserved even where sensor depth is absent.

`--inpaint-backend migan|flux_klein` selects the local MI-GAN ONNX pipeline or
FLUX.2 Klein Base 4B with object-removal LoRA. They also appear in Scene Studio's
cleaning selector. Weights remain external, with pinned revisions and hashes in
manifests. The CUDA image supplies the diffusion dependencies; FLUX uses BF16
and CPU offload. These alternatives are not automatically better than LaMa.
For a fixed photographed camera, compare them through
[the synthesis background path](../synthesis/README.md#fixed-camera-photographic-composition)
before treating generated RGB as scene evidence.

Observations add `rgb_weight`, `depth_weight`, `support_kind` and `observed_rgb`.
Support values: 1 current RGB-D, 2 temporal depth, 3 generated RGB, 4 current RGB
without depth, 5 temporal RGB without depth. `observed_rgb` is authoritative for
current colour provenance: current RGB may coexist with temporal depth.
Generated RGB defaults to weight 0.05 and supplies no metric depth. Temporal
depth defaults to weight 0.7. Unknown metric depth remains NaN with zero weight.

The middle sampled frame of each camera is held out when at least three exist.
It is excluded **before completion, geometry seeding and optimization**. With
fewer frames there is no temporal holdout. Held-out RGB/depth does not seed or
complete training observations.

## Training, resume and evaluation

The bounded gsplat baseline optimizes a fixed depth-initialized population:
means, anisotropic scales, rotation, opacity and SH colour. Loss combines RGB,
positively weighted measured depth and depth-derived normal agreement.
`--adaptive` enables gsplat clone/split/prune, masked SSIM, progressive SH and
measured CUDA memory budgeting; `max_gaussians` then limits initialization only.
Optional measured-anchor regularization follows clone/split/prune. Checkpoints
retain Adam, strategy, view order and RNG state. This does not establish
novel-view quality: both full-rig variants failed the reserved-camera test in
[the full-episode report](../../docs/2026-11-23-full-rig-shadow-validation.md).

```bash
docker compose run --rm cli scene-train <episode> --source-run <cleaned_run> \
  --iterations 3000 --checkpoint-every 50 --resume-run <interrupted_run> --enqueue
```

Resume requires identical source/training configuration and a failed or
interrupted run with a checkpoint. It restores parameters, Adam and step into a
new run, reporting `resumed_from_step` and `optimizer_restored`. The previous run
is retained. Cancellation may lose work since the last checkpoint. Restart
reconciliation marks abandoned worker jobs/runs interrupted and keeps checkpoints.

Evaluation reports observed-pixel RGB PSNR, depth RMSE against recorded depth,
coverage, and train/temporal-holdout splits. Generated RGB and completed depth are
excluded from validation references. Same-camera temporal validation does not
establish novel-camera accuracy or successful foreground removal.

DeepLab's limited object vocabulary and temporal masks do not separate every
manipulated object. Static objects may remain in the background. Mask errors,
unknown geometry, floaters and disagreement between independent inpainted views
remain possible. No empty-scene reshoot is required. `trained_gaussians=true`
means optimization finished; `synthesis_ready=false` remains until object motion,
composition, lighting/occlusion and final rendering are validated. See the real
[HO-Cap experiment](../../docs/2026-11-23-neural-scene-reconstruction.md).

## Camera plates from pinned mask revisions

`prepare_camera_plate(ep, config, report=None)` builds one immutable
`camera_plate` run from a recorded camera and explicitly selected, current
`camera_masks` revisions: `plate.png`, `holes.png`, `depth.npz`
(`depth_m`, `valid`), `camera.json`, `preview.png` and `layers.json`.
`CameraPlateConfig` is frozen and strict: camera ID, primary mask revision,
optional extra person-mask revisions (unioned), an optional supplied object
mesh per object plus an explicit pose track with declared provenance, the
archived convex-hull removal policy, and a `PhotographicPlateConfig`. Nothing
about a rig is assumed — no camera ID, count or world is read from the code.

Supplied object geometry is one mesh file per declared object ID (`.obj`,
`.ply`, `.stl` or any other pinned Trimesh format, loaded with
`trimesh.load(path, force="mesh")` exactly as the archived rig script; `.npz`
with a `vertices` array remains an explicit alternative) plus a pose track whose
`poses_world`, `object_ids`, `timestamps_us` and `world_frame` must match the
recording's world and source clock exactly. Mesh vertices are object-local; the
track pose places them in that world frame. Only the projected convex hull is
used, for removal.

Every frame of the source recording is read through `RecordedSceneReader` at
the mask revision's rectified resolution (or an explicit `max_width`, which must
match — masks are never resampled). RGB and the removal mask are streamed into
memmaps; the temporal medoid, the mobile-person dilation and the optional
projected object hulls follow the archived functions exactly. The measured
depth uses source sample indices `0`, `middle`, `last`, and unknown depth stays
`NaN`. Provided object meshes/tracks only *remove* pixels: no object pose or
contact geometry is estimated.

Preflight fails before allocation if a mask frame is missing or the mask
revision's camera, calibration, world or source clock differs from the
recording. The run pins the mask files, source RGB, calibration files, mesh and
track hashes with provenance, depends on each mask revision, and completes only
after reading every artifact back. The recording stays read-only and progress is
reported once per frame.

Distinct reviewed material stays explicit: a plate/hole pair supplied from an
older camera is imported with `import_camera_background`, not produced by a
special camera branch here. `restore_camera_background` accepts a
`camera_plate` run directory directly and copies its measured depth and
`layers.json` into its own versioned run; absent depth is recorded as unknown
all-NaN and is never invented.

## Reviewed photographic backgrounds

`import_camera_background(ep, *, layers_dir, background, depth=None,
provenance, expected_hashes)` copies an already reviewed photographic plate and
measured depth into an immutable `scene_background` run. It does **not** run a
generator. Every input path must be absolute and resolved, `provenance` must be
non-empty, and `expected_hashes` must exactly cover every imported file
(`layers.json`, background, optional depth, and both or neither of `plate.png`
and `holes.png`) before a run directory is allocated. `layers.json` must carry
the camera ID, positive dimensions, finite intrinsics and rigid
`T_world_camera`, a named world, both source and action clocks, and a frame
count matching both. No camera count or world name is assumed.

The output contains `background.png`, `background_depth.npz` (`depth_m`,
boolean `valid`), `background.json` and the imported `layers.json`. Valid depth
must be finite and positive; invalid depth stays NaN; absent depth is saved as
all-NaN unknown. Inpainting never creates measured depth. When plate/holes are
present, the background must equal the plate outside holes and both files are
pinned by hash. Metadata records `backend=reviewed_import`,
`regeneration=not_performed`, observed/reconstructed RGB and mask support as
`declared` or `unknown`, `synthesis_ready=false`, `grasp_success=unverified`.
The run completes only after output readback. `scripts/import_reviewed_rig_backgrounds.py`
imports the eight archived rig plates; `viki.synthesis.restore_camera_background`
remains a compatibility re-export of the unchanged neural restoration path.

## Separate object assets

`scene-objects` consumes an existing `object_models.npz` from perception or
supplied data, and cleaned/trained scene inputs. It **does not estimate new
object poses**. Missing tracks first require the existing scene/object-model
perception pipeline; automatic scheduling of that prerequisite is pending.

```bash
docker compose run --rm cli scene-objects <episode> --source-run <clean_or_trained_run> --object-id 2 --enqueue
docker compose run --rm cli scene-clean <episode> --source-run <original_prepared_run> --object-run <object_asset_run> --enqueue
docker compose run --rm cli scene-train <episode> --source-run <new_clean_run> --enqueue
docker compose run --rm cli scene-recipe <episode> --reconstruction <new_trained_run> --object-run <object_asset_run> --plan <plan>
```

`scene-runs` lists object assets alongside reconstruction and recipe history.
The existing model is a selection prior. Canonical geometry/colour are rebuilt
from original registered RGB-D, transformed by inverse object pose. Person masks,
confidence threshold, contact exclusion, boundary erosion, temporal voxel
support and metric triangle-edge limits filter observations. Held-out RGB-D
samples are excluded; supplied tracks/priors are not independently held out or
re-estimated. The stage preserves oracle/reference/future-geometry provenance.

`scene_objects/<run>/` contains `objects.json`, coloured observed `object.ply`,
`surface.npz` (local XYZ/RGB/faces/distinct-time support), `tracks.npz`, diagnostics,
previews and manifest. The mesh is open and not a complete physical collision
model. Unseen surfaces are not fabricated. Different camera observations at one
time count as one temporal support sample. Point/working-set budgets fail
explicitly; adjust voxel size/frame sampling instead of silently truncating.

Recleaning excludes the object's projected support envelope, including measured
points admitted beyond the prior boundary. Nearer measured occluders remain
separate. An untrusted object pose provides no certified object-free pixels for
that observation; other reference frames supply completion. Generated colour
still supplies no metric depth. Object/background dependencies are pinned so a
recipe cannot silently overlay a moving object on an incompatible baked copy.

Public API additionally exports `build_scene_objects`,
`validate_object_asset_config`, `list_object_assets`, `object_asset_artifact`,
and `load_object_asset_motion`. The public perception API supplies validated
`RecordedObjectTrack` and track inspection. See the
[object experiment](../../docs/2026-11-23-object-assets-and-motion.md).

## Full recordings and a reserved camera

`scene-prepare --max-frames 0` reads every frame. `--seed-every 30` changes only
initial point-cloud accumulation; every frame is still written as an observation.
Preparation depends on recording/calibration, not on a concurrent hand stage.
Default rig inspection flags missing declared RGB cameras or incomplete depth.
An explicit camera subset remains possible and is recorded in configuration.

```bash
viki scene-prepare EP --max-frames 0 --cameras CAM1 CAM2 CAM3 CAM4 CAM5 CAM6 CAM7 --seed-every 30
viki scene-clean EP --source-run PREP --person-backend sam2 --keep-static-objects --seed-max-points 1000000 --seed-every 30 --enqueue
viki scene-train EP --source-run CLEAN --adaptive --iterations 30000 --max-gaussians 1000000 --sh-degree 3 --enqueue
viki scene-evaluate EP --source-run TRAIN --evaluation-episode RESERVED_RECORDING --enqueue
```

SAM 2.1 refines automatic DeepLab person component boxes and interior points;
its result is unioned with the semantic mask. No manual labels are required.
`--keep-static-objects` preserves stationary props; the person and temporal
nearer-depth masks still exclude dynamic foreground. Temporal statistics use
all fit reference times in spatial tiles with a dilation halo, backed by temporary
memory-mapped arrays. They no longer require the whole sequence in RAM.

`--adaptive` enables gsplat 1.5.3's clone/split/prune strategy, RGB L1 + local
SSIM, measured-depth/normal supervision and progressive SH activation. Here
`--max-gaussians` limits **initial seeds**, not the trained population. Growth
uses a measured CUDA working-set budget (`--gpu-memory-fraction`, default .85)
and reserves transient split/Adam memory. Checkpoints include every per-parameter
Adam, population-strategy state, RNG and view permutation. The fixed baseline
remains available. There is no 50,000-step ceiling. Compose GPU services default
to a 20 GiB host-memory limit, configurable through `VIKI_SCENE_MEMORY`; this is a
resource limit, not a quality certificate.

Evaluation refuses camera overlap and fits nothing. It compares the frozen model
with every frame of the reserved RGB-D recording; test-only semantic/SAM masks
and temporal depth exclude estimated human/dynamic foreground. RGB PSNR, depth
RMSE and coverage are therefore **masked self-consistency measures against the
recording**, not person-free ground truth or robot-render accuracy. The reserved
camera must not have contributed to earlier priors, inpainting or model selection.
`scene_eval/<run>/evaluation.json` and comparison images retain the exact protocol.
API additions: queued `POST /api/scene-studio/evaluate`,
`GET /api/scene-studio/evaluations`; existing prepare/clean/train routes accept
the new options. The Scene Studio controls expose full-frame processing, SAM
refinement and adaptive training.

Adaptive training additionally reprojects the **fit-only** measured static seed
cloud into unknown target pixels before using generated RGB. A z-buffer keeps
the nearest measured surface; captured RGB and existing measured depth are
preserved. Projected depth has separate support kind 6 and is excluded from
capture-time depth references. `cross_view_support.json` records camera coverage.
This is sparse point reprojection, not a fabricated complete surface or a
multi-view neural inpainting guarantee.

## Experimental surface reconstruction

`scene-train --backend 2dgs --adaptive` selects gsplat 1.5.3's native oriented
2D disk renderer. The same cleaned metric RGB-D inputs, seed, camera poses,
training split, depth/normal losses and resource budget are retained. PCA normals
initialize disk orientation from measured seeds. Distortion starts at step 3000
and surface-normal consistency at 7000, with configurable
`--distortion-weight` (.01) and `--surface-normal-weight` (.05). Cloning/splitting
uses `gradient_2dgs`. Checkpoint recovery pins the backend as well as losses.

Evaluation renders the native selected representation and saves each foreground
mask and float RGB/depth/alpha render for reproducible comparisons. Scene Studio
exposes the backend. Its Spark viewport displays a thin-volume approximation
for 2DGS, labelled explicitly. Native validation images use the disk renderer.
`model.npz` and `checkpoint.pt` retain native training parameters.

`scripts/compare_scene_backends.py` runs the full seven-camera comparison against
the fixed November 23 cleaning artifact. The reserved eighth camera is now a
development view because earlier results influenced method selection.
`scripts/probe_scene_tsdf.py` additionally integrates all measured fit frames into
a 5 mm TSDF surface with Open3D CPU 0.19.0. It writes a separate `scene_surface`
run and calibrated unlit mesh renders. Install `open3d-cpu==0.19.0` in the scene
image to run this diagnostic. TSDF excludes generated RGB-only samples and the
temporal holdout. These experiments retain residual foreground errors in the
frozen masks and do not establish successful person/object removal.
