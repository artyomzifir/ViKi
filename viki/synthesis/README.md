# Scene preparation and synthesis

Durable preparation/cleaning/training jobs, immutable camera/exposure recipes
and archived robot motion previews. Final RGB/action synthesis is pending;
drafts retain `synthesis_ready=false`.

Public API: `SceneJobStore`, `save_scene_recipe`, `list_scene_recipes`,
`scene_plan_motion`.

```bash
docker compose up -d scene-worker
docker compose run --rm cli scene-recipe <episode> --reconstruction <run_id>
docker compose run --rm cli scene-recipe <episode> --reconstruction <trained_run> --plan <named_plan_or_run>
```

Normal Compose up starts the separate CUDA worker alongside web. Requests in
`SCENE_JOBS_DIR` (default `data/scene_jobs`) persist before execution. Web restart
does not interrupt the worker. One process owns the queue; an additional OS
lease prevents direct scene GPU operations overlapping it. This lease does not
yet coordinate SAM jobs. RAM/CPU ceilings are configured in Compose. Queued and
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
