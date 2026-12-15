# viki.server — HTTP/WS transport

Thin FastAPI wrapper over the pipeline packages and a static web UI. **No domain
logic and no live pipeline** — there is no skeleton worker, no 3-D WebSocket
stream. Scenes are recorded, then extracted / prepared / retargeted offline.

## Assembly (`app.py`)

`lifespan` builds exactly two long-lived objects: `CameraManager` and
`CalibrationManager` (on `app.state`). `deps.py` hands them to routes via
`Depends(get_manager)` / `Depends(get_calibrator)`.

## Routes

| router | endpoints | drives |
|---|---|---|
| `cameras.py` | device list, start/stop, info, colour/depth MJPEG | `CameraManager`, `render` |
| `calibration.py` | intrinsics/extrinsics capture + solve + board preview | `CalibrationManager` |
| `skeleton.py` | `POST /skeleton/capture_base/{id}` — static background depth for offline scene subtraction | — |
| `recording.py` | `POST /record/start` → `SceneRecorder` in a background job | `cameras.record` |
| `pipeline.py` | episode geometry/cloud/object-model diagnostics, batch `POST /pipeline/{perceive,retarget}`, retarget robot/plan scene APIs, and jobs | `perception`, `prepare`, `retarget`, `episode` |
| `label.py` | `GET/POST /label` | `viki.labeling` |
| `export.py` | `POST /export` job | `viki.export` |
| `system.py` | config get/set/reset, restart | `viki.config` |

## Jobs

`jobs.py` — a minimal in-process registry (`submit` / `get` / `all_jobs`). Not
durable: active jobs and logs are lost on restart; only queued jobs can be
cancelled. Durable worker state is needed for long reconstruction runs.
`pipeline` / `export` return a `job_id`; poll `…/jobs/{job_id}`.

Stage-run manifests are separate from this queue: they start when a stage is
invoked and retain its inputs/configuration, result or error on disk. They do
not persist queued web jobs or implement worker resume.

Named-plan endpoints under `/api/pipeline`:

| endpoint | purpose |
|---|---|
| `GET /episode/{id}/plans` | Plan names, revisions, selected run and provenance |
| `POST /episode/{id}/plans/select` | Select `{"plan_id": "name-or-run-id"}` |
| `GET /episode/{id}/runs` | Stage-run history and current freshness |
| `GET /episode/{id}/retarget?plan_id=...` | Inspect a particular plan, including stale diagnostics |

`POST /retarget` and `POST /api/export` accept optional `plan_id`. Retarget
interprets it as a name for a new calculation; export resolves a saved name or
run ID. Retarget UI selects the active plan; Viewer can inspect history without
changing that selection. Export defaults to the selected plan and permits an
explicit override.

## Frontend

`static/` — plain ES-module HTML/JS, no build step, served at `/`. Panels:
cameras, calibration, **episodes** (`episodes.js` — list, per-stage job buttons,
label form, record) and **3-D viewer** (`viewer.js` + `scene3d.js` — a three.js
orbit view of point clouds, hand/robot trajectories and object-model filter
diagnostics). The object layers use `/pipeline/episode/{id}/object-model` for
canonical core/shell + pose tracks and the binary `.../object-model/{frame}`
endpoint for accepted/rejected/reassigned/ambiguous observations. No live
skeleton panel. A different UI engine would talk to the same routes.

## Scene Studio

The **Scene Studio** tab prepares recorded RGB-D, runs neural foreground masking
and LaMa restoration, trains depth-supervised Gaussians, previews archived
robot/gripper motion with Spark and saves camera/exposure/plan drafts. Object
motion, validated lighting/occlusion and final synthesis remain pending.

| Method | Route under `/api/scene-studio` | Purpose |
|---|---|---|
| GET | `/inspect?episode=...` | Recorded camera/depth capabilities |
| GET | `/preview?episode=...&camera=...&frame=0&channel=rgb\|depth` | Registered frame preview |
| POST | `/prepare` | Persist a preparation request; return HTTP 202 and job |
| POST | `/clean` | Queue foreground filtering and RGB restoration; HTTP 202 |
| POST | `/train` | Queue depth-supervised training, optionally resume; HTTP 202 |
| GET | `/runs?episode=...` | Reconstruction input history and freshness |
| GET | `/artifacts/{run_id}/{name}?episode=...` | Completed scene metadata/seed/preview |
| GET | `/jobs?episode=...` | Persistent jobs and worker heartbeat |
| GET | `/jobs/{id}` | Persistent state/progress/result/error |
| POST | `/jobs/{id}/cancel` | Cancel queued or request cooperative cancellation |
| GET | `/recipes?episode=...` | Saved camera draft revisions |
| POST | `/recipes` | Save a camera/exposure draft; return HTTP 201 |
| GET | `/plans?episode=...` | Named plans and freshness |
| GET | `/motion?episode=...&reconstruction_run_id=...&plan_id=...` | Archived robot/gripper poses in the scene world |

`/clean` accepts `inpaint_backend: lama|telea` (default LaMa). `/train` accepts
iterations, maximum population, positive depth weight, normal weight, SH degree,
seed, checkpoint interval and optional `resume_run_id`. Resume must match the
source and training configuration. `/recipes` optionally accepts `plan_id` and
pins its exact run, saving motion arrays alongside the recipe. A plan/scene
coordinate-frame mismatch without a stored rig/calibration alignment fails with
HTTP 422. The saved `T_calibration_rig` is inverted once for rig-scene placement.
Worker heartbeat reports backend
capabilities; the frontend enables only supported operations. Artifact downloads
include trained `gaussians.ply`, `evaluation.json` and validation previews.

All episode selectors are restricted to configured datasets/episodes roots.
Handlers delegate to public perception/reconstruction/synthesis APIs. The queue
client is constructed in app lifespan and injected through deps; the worker runs
in a separate Compose service, without loading a model in an HTTP handler.

Object assets use the same durable queue:

| Method | Route under `/api/scene-studio` | Purpose |
|---|---|---|
| GET | `/objects?episode=...` | Available recorded tracks and object asset history |
| POST | `/objects` | Queue a measured object surface; `source_run_id`, optional `object_id` and bounded geometry/confidence settings |
| GET | `/object-assets/{run}/motion?episode=...` | Exact timestamps, world poses, confidence and validity |
| GET | `/object-assets/{run}/{name}?episode=...` | `objects.json`, `object.ply`, `evaluation.json`, or preview JPEG |

`/clean` accepts optional `object_run_id` to remove the selected object's support
from its original prepared observations. `/recipes` accepts/inherits
`object_run_id` only when the trained background pins that same asset. World or
clock incompatibility returns HTTP 422. Surface assets remain separate from the
background run selector. Model/prior provenance and open-surface limitations
are exposed in metadata; unknown object poses are hidden without extrapolation.
