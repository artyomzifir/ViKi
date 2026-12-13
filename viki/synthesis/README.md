# Scene preparation and synthesis

Durable preparation/cleaning/training jobs, immutable camera/exposure recipes
and archived robot motion previews. Validated dataset synthesis is pending;
drafts retain `synthesis_ready=false`. The fixed-camera experiment below exports
RGB videos and preserves the action clock without asserting a successful grasp.

Public API: `SceneJobStore` (a compatibility alias of the neutral
`viki.jobs.OfflineJobStore`; the disk queue itself lives in
[`viki/jobs.py`](../jobs.py)), `save_scene_recipe`, `list_scene_recipes`,
`scene_plan_motion`, `load_visual_geometry`, and the photographic batch
recipe reader/writer `save_photographic_recipe` / `load_photographic_recipe` /
`list_photographic_recipes`.

## Photographic batch recipes

`PhotographicRecipeConfig` is the strict preflight-only config: a named current
plan, one current reviewed `scene_background` run per recorded camera, and one
`viki_supplied_mesh_tracks_v1` object manifest. Saving pins the archived motion
and object poses on the plan's exact source→action clock
(`source_timestamps_us` / `source_frame_indices`); it never reruns IK/FK,
estimates, interpolates or extrapolates. Requiring the supplied object clock to
equal the plan source clock at those indices is a hard check. Loading refuses a
stale plan, background, asset, mesh or output rather than repairing it.

This path requires **no global Gaussian-splatting (GS) requirement**: fixed
cameras consume the photographed background, and supplied object meshes provide
surfaces hidden in the recording. Recipes keep `synthesis_ready=false`.


`load_visual_geometry(visuals, *, models_dir='models', mesh_root=None,
material_overrides=())` is the single CAD/material/primitive parser shared by
the CPU layer renderer and the CUDA batch: it returns `(geometry, mesh_inputs)`
where each geometry entry is `(parent_joint, vertices, normals, triangles,
colour, triangle_uvs, texture)`. It imports Open3D lazily, rejects a mesh path
outside the resolved model root and a mesh file that does not exist, and does
not allocate camera rays, so the Warp backend can consume it without the CPU
renderer. `MeshLayerRenderer` adds its own Open3D import, ray grids and
`RaycastingScene` on top; the extraction did not change geometry, dtypes, UVs,
materials, normal transforms or ordering.

## Exact action-clock video encoding

`encode_action_video(frame_directory, output, timestamps_us, *,
last_duration_us=33333, nominal_fps=30)` is the shared encoder for rendered
frame series; `validate_action_video(path, timestamps_us, *,
expected_last_duration_us=None)` is its independent check. Frame files must be
contiguous `000000.png`…, and stamps come from the shared
`strict_int64_vector` check plus exact Python-integer span/adjacency tests:
nested, unsigned-above-int64, boolean, float, empty, non-increasing and
int64-span-overflow inputs are rejected rather than flattened or wrapped.
Encoding keeps the archived recipe — ffconcat with per-file `framerate
1000000` and integer-microsecond segment durations, `-fps_mode vfr`,
`-enc_time_base 1:1000000`, x264 `-bf 0`, CRF 20, yuv420p,
`video_track_timescale 1000000`, `+faststart` — writes the PTS origin at 0,
and records the final hold (`last_duration_us`, default 33333 µs) in the
manifest. ffmpeg's concat demuxer does not turn that trailing hold into a final
packet duration: it leaves the last packet at 1 µs. The encoder therefore
remuxes the encoded stream with `-c:v copy` and
`setts=duration=if(eq(N,<last index>),<hold>,DURATION)`, which rewrites only
the terminal packet duration and leaves every PTS and every other packet
untouched. Validation then runs with `expected_last_duration_us=<hold>`, so a
fresh encode fails rather than publishing unless the measured terminal hold is
exactly the requested one; `last_packet_hold_matches_requested` is true for new
output. Passing `expected_last_duration_us` to `validate_action_video` stays
opt-in and is how the archived legacy 1 µs outputs (and any other known output)
are inspected: without it the duration is reported, not asserted.

The frames are encoded to an intermediate temporary sibling, remuxed to a
second temporary sibling, and only that remuxed file is validated before
publication. Publication is an atomic hard link (`os.link`) followed by
unlinking the temporary, so a destination that appeared in the meantime makes
the link fail instead of being overwritten. The source PNG frames are only
symlinked and never modified. Validation decodes every frame and compares
exact integer PTS (`settb=1/1000000` with `-copyts`); packet timing comes from a stream copy
(`framecrc`), whose rational timebase is parsed exactly, and a requested
microsecond duration is converted as `Fraction(us, 1_000_000) / timebase`.
Both PTS digests are hashed over the origin-normalized action array, so a
shifted action clock still compares equal. Existing outputs are
refused. Packet count is reported, never equated with decoded frame count.

## Fixed-camera photographic composition

`restore_camera_background` (a compatibility re-export; the implementation now
lives in `viki.reconstruction.background`), `load_plan_motion`, `render_camera_robot`,
`render_camera_objects` and `compose_camera_video` also support a photographed background without a trained
GS. This path requires one exact captured camera: it does not support a moved
camera or scene relighting. Complete object meshes may provide surfaces hidden
in the recording.

```bash
docker compose run --rm scene-gpu scene-background <episode> --layers <layers_dir> --backend migan
docker compose run --rm scene-gpu scene-render-robot <episode> --layers <layers_dir> --plan <plan>
docker compose run --rm scene-gpu scene-render-objects <episode> --layers <layers_dir> --assets-json <assets.json>
docker compose run --rm scene-gpu scene-compose <episode> --layers <layers_dir> --robot-run <run> --object-run <mesh_run> --backgrounds-json <mapping.json>
```

`layers_dir` contains `layers.json` (camera ID, camera calibration, named world,
frame count and integer timestamps), `plate.png`, `holes.png`, and per-frame
`masks/000000.npz` with `ids` and boolean `masks`. The current experiment schema
uses IDs 1–4 for props and 5 for the person. The preparation script and prompt
files are retained in the linked experiment report; this is not yet a general
mask authoring UI. Restoration preserves observed pixels outside `holes.png`
exactly. `--initial-background-run` plus `--edit-mask` performs a versioned local
refinement; its mask must stay inside the original edit region.

`scene_background` runs save `background.png`, model revisions/hashes, inference
time and calibration. Robot renders save CAD-derived linear premultiplied RGBA,
camera depth and approximate shadows per frame, plus `commands.npz`. The latter
contains the archived robot q, continuous hand commands and their exact clock.
There is no new IK solve. Camera/world/time mismatches and stale runs are rejected.

Composition compares LaMa, MI-GAN and FLUX Klein with the same textured object
meshes and robot motion. Object assets declare `mesh_root`, an `objects` list of
`{id, mesh, T_track_mesh?}`, `tracks` and explicit `pose_provenance`. The NPZ track
contains `poses_world`, `valid`, `object_ids`, `timestamps_us` and `world_frame`.
UV textures and full triangle geometry determine visibility and camera depth;
optional tabletop shadows use a bounded world z=0 proxy. The supplied object
track is not reestimated by this renderer. Assets, clocks, camera calibration
and named worlds are validated and hashed. The old sprite prototype was
rejected and is not the current composition path.

All H.264 outputs must have every source frame before their run completes.
Reports and videos retain the archived plan's tracking error, with
`grasp_success=unverified` and `synthesis_ready=false`. Results and limitations:
[fixed-camera comparison](../../docs/2026-12-02-fixed-camera-removal-composition.md).

The eight-camera regression demonstration uses `scripts/prepare_rig_stack.py`,
`scripts/refine_rig_backgrounds.py` and `scripts/render_verified_rig_stack.py`.
Its optional `CudaRigRenderer` uses NVIDIA Warp 1.10.1 (Apache-2.0) with an
explicit CUDA device and no CPU rendering fallback. CAD parsing runs on the
host; mesh transforms, ray visibility, UV sampling and lighting run on CUDA.
One shared BVH resolves robot/object occlusion before 2x supersampling. Reliable
measured background depth can hide inserted geometry; unknown depth stays
unknown. The tabletop shadow receiver remains an approximate bounded plane.
All eight MP4 files and the 4x2 stack preserve and verify integer action PTS.
The reserved camera supplies RGB for this photographic demo, so this output is
not an independent held-out reconstruction evaluation. It uses the checked
190-frame control, supplied object poses, and retains `synthesis_ready=false`.

The full-episode extension is separate from that checked prefix:

```bash
python3 scripts/retarget_full_shadow_control.py
python3 scripts/prepare_full_rig_stack.py
python3 scripts/render_verified_rig_stack.py --control data/full_shadow_20261203/control --out data/rig_stack_full_20261203 --comparison-camera 108222250342
```

Run these inside the CUDA scene container. The extension retains the same
assembly/base, direction-based anatomical finger fit, 1-mm self-clearance,
framewise constrained IK weights and per-segment speed retiming. The first
190 commands and their action timestamps are checked bitwise. Later palm
targets use the fitted hand with object-relative lift phases for each of the
four props. Frozen object-specific finger/palm polishing residuals are not
copied to differently shaped props. Whole-path checks cover every state and
the saved segment speeds, including the prefix seam. This remains a kinematic
demonstration with supplied object motion, without scene-object contact or
physics validation. `prepare_full_rig_stack.py` reuses the exact reviewed
background images, depth and calibrations and decodes all source RGB frames.
`--comparison-camera` also exports original/robot side by side for that view.

```bash
docker compose up -d scene-worker
docker compose run --rm cli scene-recipe <episode> --reconstruction <run_id>
docker compose run --rm cli scene-recipe <episode> --reconstruction <trained_run> --plan <named_plan_or_run>
```

Normal Compose up starts the separate CUDA worker alongside web. Requests in
`SCENE_JOBS_DIR` (default `data/scene_jobs`) persist before execution. Web restart
does not interrupt the worker. One process owns the queue; an additional OS
lease (`viki.resources.scene_gpu_lease`, re-exported by
`viki.reconstruction.resources`) prevents direct scene GPU operations
overlapping it, including direct `segment_episode_sam2` runs. The lease is
reentrant on the same thread (nested GPU stages) and exclusive across threads
and processes; direct SAM 2 mask tracking already used the same wrapper.

Root acceptance corrected two measured leaks in the first version: a forked
child inherited the thread-local depth and skipped the OS lock, and the default
lease followed the caller's CWD. The depth now only counts when its stored
owner PID is the current PID, so a fork child starts at depth 0 and is blocked
by the parent's `flock`. `scene_gpu_lease` resolves `SCENE_JOBS_DIR` through
`normalize_workspace_path` (workspace-relative, `/app/data/scene_jobs` in the
container), so a run from `/tmp` contends with the active render on the same
lock file. An explicit `gpu_lease(directory)` still uses the caller's directory. RAM/CPU ceilings are configured in Compose. Queued and
running jobs support cancellation. Restart reconciles abandoned running jobs and
manifests as interrupted, retaining checkpoints. Training resume restores actual
parameters, optimizer and step; cleaning restarts. See
[reconstruction](../reconstruction/README.md).

Recipes live in `intermediates/runs/scene_prepare/<run_id>/recipe.json`. OpenCV
camera matrices use metres in the scene world. IDs are unique and poses rigid.
Exposure is stored in EV; it does not imply relighting. Exact upstream runs are
pinned and their staleness propagates.

An optional plan requires a trained scene and a current versioned plan in the
**same named world frame**, or a rig/calibration pair with archived
`T_calibration_rig`. In that case its inverse is applied once to the saved
placements. Other frame mismatches fail until explicit alignment exists.
`scene_plan_motion` returns `ScenePlanMotion`: integer microsecond timestamps,
q, continuous gripper commands, world joint placements and URDF visuals. No IK
or forward kinematics is rerun. Placements already include base transform and
gripper linkage; `T_scene_plan` records any world conversion. The demonstration interval excludes `q_approach`, which lacks
matching archived visual placements in this plan format.

For schema-v10 plans the DTO also carries the archived `arm_joint_names`,
`hand_joint_names`, `source_timestamps_us`, `source_frame_indices` and
`timeline_provenance`. Names must cover exactly the q and gripper-command
columns, be non-empty, unique and disjoint; the source clock and frame indices
are validated by the shared `validate_command_timeline` and the archived
source->action mapping is preserved, never rebuilt from row order. Legacy v9
plans keep empty names and clocks with `timeline_provenance = "unknown"`;
nothing is inferred from column order or from the action clock. The recipe's
`motion.npz` and its metadata copy the same fields when they are available.

The DTO and recipe also retain `tracking_metrics` and `solver_status` from the
plan. Scene Studio shows palm/TCP tracking RMS alongside playback. Constraint
feasibility, optimizer convergence and faithful tracking are separate results;
the full Shadow experiment demonstrates why all must remain visible.

Recipes with a robot copy `motion.npz` and `robot_visuals.json` and add the exact
plan dependency. Changing the active plan does not alter a saved composition;
changing source plan/mesh files makes it stale.

Scene Studio previews initialized/trained Gaussians with Spark, virtual camera
frusta and the selected robot/gripper assembly. It provides scrubbing/playback,
camera capture/removal, exposure and recipe save/restore including the pinned
motion after reload. Three.js r180 and Spark 2.4.0 are vendored with notices and
source hashes. Robot preview has fixed neutral illumination. Independent object
motion, contact shadows, validated occlusion, relighting and the recipe-driven
batch renderer remain pending. A preview recipe does not mark them complete.

## Recorded object motion

An optional `object_run_id` requires a trained background explicitly prepared
without that exact asset. Recipes automatically inherit the background's pinned
object asset, copy `object_motion.npz` and add its dependency. Object and scene
worlds must match; every selected plan timestamp must exist in the object track.
Missing times are rejected rather than extrapolated. Low-confidence object
poses are hidden in preview and counted in `validation.json`.

The object follows the recorded track independently of the robot. No attachment,
snap or kinematic correction is inferred. A geometric TCP-to-observed-surface
distance diagnostic is saved when the plan archives achieved TCP positions. It
is not grasp error (TCP can be inside an object) and does not establish physical
success. Recipes retain object asset limitations in `pending`, and
`grasp_success=unverified` / `synthesis_ready=false`.

Scene Studio's Object assets section provides object/asset selection, measured
surface reconstruction, background rebuild, PLY download and motion preview.
With a robot loaded its timestamp slider drives both tracks; otherwise a
separate object slider inspects the recorded motion. Recipe reload restores both.

## Batch photographic render API

`render_photographic_recipe(ep, recipe_run_id, *, report=None, keep_frames=False)`
renders one pinned recipe into a `scene_render` run and returns its manifest.
`keep_frames` is a strict bool (strings are rejected). The call takes the public
`scene_gpu_lease` for the whole run — renderer lifetime, frame decoding and
video encoding — so the next GPU job waits for encoder completion, not just the
last render call. `renderer.json` and `diagnostic_profile.json` are recorded
run outputs; the labelled diagnostic series uses the fixed `legacy_jpeg96`
profile and never compresses the label-free RGB videos. Output videos hold the
last action state for `33333` µs. Readiness stays `physical_verified=false`,
`grasp_success=unverified`, `synthesis_ready=false`; root on-rig acceptance of
the full 8-camera batch is still pending.
