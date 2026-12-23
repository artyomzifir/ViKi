# AGENTS.md

Guidance for coding agents (and humans) working in this repository.

It has two parts:

1. **[Using the project](#part-1--using-the-project)** — how to run ViKi and get a
   dataset out of it.
2. **[Developing the project](#part-2--developing-the-project)** — how the code is
   laid out and the rules that keep it that way.

The user-facing overview lives in [`README.md`](README.md); hardware bring-up in
[`SETUP_GUIDE.md`](SETUP_GUIDE.md). Don't duplicate either here.

---

## What this is

ViKi turns multi-view RGB-D video of a human doing a manipulation task into
versioned robot trajectories for dataset research. One directory per arrow; each
stage writes a durable artifact into an **episode directory**.

Hand/object chain — the supported pipeline:

```
record     cameras/      live RGB-D  ->  episodes/<id>/raw/
extract    perception/   raw/        ->  rec.npz     per-camera hand landmark trajectories
prepare    prepare/      rec.npz     ->  cln.npz     fused + smoothed + palm pose + gripper
segment    perception/   raw/        ->  intermediates/segmentation/  masks + semantic cloud
object     perception/   segmentation -> object_models.npz  rigid core/shell + pose/confidence
retarget   retarget/     cln.npz     ->  plan.h5     targets -> adapter -> TCP -> robot joints
object-rel object_centric.py  object_models.npz + cln.npz + plan.h5 -> intermediates/object_relative.npz
dry-run    replay/       plan.h5     ->  replay.h5   optional offline plan copies
label      labeling.py   ->  meta.json["labels"]     task / phase segments / outcome
export     export/       episodes/*  ->  datasets/<name>/
```

Scene branch — experimental, additive, never an implicit input to IK:

```
scene-prepare  reconstruction/  raw/ + calibration  ->  metric observations -> cleaned RGB-D
scene-train    reconstruction/  cleaned RGB-D       ->  depth-supervised Gaussians (+ reserved-camera eval)
scene-objects  reconstruction/  cleaned scene       ->  measured object surface + supplied SE(3) track
camera-plate   reconstruction/  pinned mask run     ->  photographic background plate per fixed camera
scene-render-* synthesis/       trained asset + named plan + object track -> calibrated renders
```

**There is no live pipeline.** Record scenes first, then extract/prepare/retarget
offline. `data/` and `models/` are gitignored — no recordings, calibration, URDFs
or weights are in the repository.

---

# Part 1 — Using the project

## Everything runs in Docker

The app talks to hardware SDKs (`pyrealsense2`, `libk4a.so`) installed in the
image, not on the host. Run and test through Docker Compose.

```bash
sudo ./scripts/host_setup.sh              # once per host: Docker, udev rules, groups
docker compose up --build                 # web UI + API on :8000 (then just: docker compose up)
docker compose run --rm terminal          # debug shell inside the container
docker compose run --rm test              # full test suite
docker compose run --rm cli <verb> ...    # one pipeline stage (viki <verb> ...)
```

One `docker-compose.yml` and one `docker/Dockerfile` define every image as a
stage: `runtime` (web, cli, terminal), `test` (pytest), `gpu-runtime`
(scene-worker, scene-gpu, sam2), `gpu-test`, and the isolated `experimental` /
`experimental-test` stages for `sim` and `test-experiments`. No image is built
`FROM` another ViKi tag. `web`, `cpu-worker` and `scene-worker` start on `up`;
every other service uses the `tools` or `experimental` profile. `docker compose
run test <path>` and `docker compose run cli <verb>` replace the service's default
command, so the args go straight to `pytest` / `viki`.

The server serves UI + API at `http://localhost:8000` (`network_mode: host`).
`viki/` is bind-mounted, so code edits apply on container restart — no rebuild
unless `pyproject.toml` changes.

Kinect has host-level prerequisites (GRUB `usbcore.usbfs_memory_mb=1000`,
`xhost +local:`, one independent PCI xHCI controller per Kinect, sync cable).
The current Intel motherboard + Renesas PCIe two-controller wiring resolves the
old shared-controller host freeze; do not revive the one-Kinect-only workaround.
Read `SETUP_GUIDE.md` before changing camera wiring.

## The CLI

The CLI has ~45 verbs; **`viki --help` / `viki <verb> --help` is authoritative**.
Grouped by what they touch:

```bash
# capture + hand chain
viki record   ...                 # capture a synced RGB-D scene into a new episode
viki extract  <episode>           # raw/ -> rec.npz
viki perceive <episode>           # extract + prepare in one reproducible profile -> rec.npz, joints3d.npz, cln.npz
viki prepare  <episode>           # rec.npz -> cln.npz
viki checkpoints <episode>        # observed/filled/smoothed A/B prepare variants
viki hand-fit <episode>           # batch capsule-hand fit, appends hand_fit_* to cln.npz
viki geometry-fit <episode>       # non-destructive landmark-only articulated hand variants
viki retarget <episode>           # cln.npz -> plan.h5 (legacy robot options or an articulated --method)
viki import-control <episode>     # register an externally verified control as a named plan (no solve)
viki replay   <episode>           # optional offline dry-run -> replay.h5
viki object-relative <episode>    # models + cln.npz + plan.h5 -> relative tracks
viki retarget-shadow <episode>    # UR10 + full 24-DoF Shadow hand/wrist (diagnostic)
viki run      <episode>           # extract -> prepare -> [scene] -> retarget -> [object-relative]
viki viz      <episode>           # headless 3-D figure (rec|cln)

# plans, runs, provenance
viki plans <episode>              # list plan history or select a plan
viki runs <episode>               # list stage runs and freshness

# scene perception
viki cloud    <episode>           # raw/ -> cloud/ (viewer artifact only)
viki auto-prompts <episode>       # calibrated foreground -> SAM prompt proposals
viki segment  <episode> --prompts # experimental prompted SAM 2.1 masks (+ optional RGB-D lift)
viki segment-lift <episode>       # existing SAM masks -> calibrated semantic 3-D cloud
viki object-model <episode>       # experimental semantic cloud -> compact rigid object models
viki scene    <episode>           # auto-prompts -> SAM -> semantic 3-D -> object models

# reconstruction / synthesis (experimental; see package READMEs)
viki scene-inspect | scene-prepare | scene-clean | scene-train | scene-objects | scene-evaluate <episode>
viki camera-plate <episode>       # pinned mask revisions -> photographic plate + measured depth
viki scene-background <episode>   # restore one photographic background for a fixed camera
viki scene-runs | scene-recipe <episode>   # list reconstruction inputs / save a camera+appearance draft
viki scene-render-robot | scene-render-objects | scene-compose <episode>

# labels, export, benchmark fixtures
viki label <episode> ...          # get/set episode labels
viki export <episode>... --out <dir> [--format trajectory|lerobot]
viki hocap-import <...> | hocap-evaluate <episode>
viki verify-fixture <manifest>    # verify pinned repository-relative hashes (read-only)

# shared offline request/queue layer
viki offline <operation>          # normalize and run (or --enqueue) one shared offline operation
viki offline-jobs list|get|cancel|retry
viki offline-worker --lane cpu|gpu  (alias: scene-worker = --lane gpu)
```

`export` defaults to `--format trajectory`: a self-contained `.npz` bundle plus a
JSON manifest, **numpy only**. `--format lerobot` needs `viki[export]` (lerobot,
torch) and stricter eligibility. See [`viki/export/README.md`](viki/export/README.md).

## The web UI

Tabs: Calibration, Record, Extract, Retarget, Scene Studio, Offline, Export,
Viewer. Two queues exist and they are not the same thing:

- `viki/server/jobs.py` — in-process FIFO lanes (`main`, `cloud`) behind the
  Extract/Retarget buttons; lost on server restart.
- `viki/jobs.py` — the durable disk queue (`OfflineJobStore`) consumed by the
  separate `cpu-worker` / `scene-worker` containers; this is what the Offline tab
  and every `--enqueue` path use, and jobs survive web restarts.

## Configuration

Runtime tunables live in `data/user_configuration.json`, copied from the tracked
`data/default_configuration.json` on first run. The user file is local and
ignored by Git; never commit a rig-specific active calibration or paths.
`viki/config.py` reads that file **once at import** and injects every key into its module globals, so code does
`from viki.config import RETARGET_IK_SOLVER`.

Changing config at runtime means editing the JSON and restarting — the
`/api/config` routes plus `/api/restart` do exactly that.

## What you must supply yourself

Robot and gripper URDFs (fetched by `robot_descriptions` into `models/` on the
first retarget), hand-pose weights (MediaPipe/RTMPose auto-download; the
mmpose-heatmap ONNX files are user-converted), camera calibration, recordings,
and the config file. The README's
[What you must supply yourself](README.md#what-you-must-supply-yourself) table is
the authoritative list.

---

# Part 2 — Developing the project

## Package map

Twelve packages under `viki/`, **each with its own README — read those**, they carry
hardware quirks and API tables not repeated here.

| package | role |
|---|---|
| `cameras/` | the only package that touches camera SDKs |
| `calibration/` | intrinsics + extrinsics (chessboard / ChArUco), a side input to perception |
| `perception/` | raw/ → rec.npz: detection, multi-view triangulation, backends, hand fit |
| `prepare/` | rec.npz → cln.npz: interpolate, fuse, Savitzky–Golay, EE pose, gripper |
| `retarget/` | cln.npz → plan.h5: PINK / Pinocchio whole-trajectory IK |
| `replay/` | optional offline dry-run; legacy replay.h5 stores planned copies |
| `benchmark/` | HO-Cap import and external-reference evaluation |
| `export/` | episodes → dataset: trajectory bundle (works) and LeRobot (partial) |
| `reconstruction/` | recorded RGB-D → metric observations → cleaned RGB-D → depth-supervised Gaussians; measured object surfaces; fixed-camera masks and photographic plates |
| `synthesis/` | recipe/edit model, render layers, VFR batch, and the compatible `SceneJobStore` (alias of `viki.jobs.OfflineJobStore`) |
| `render/` | pure pixel work — depth colourise, MJPEG, matplotlib. No FastAPI, no hardware |
| `server/` | transport only: FastAPI over the offline stages + camera preview |

Cross-cutting modules: `contracts.py` (every cross-stage DTO, the `LM` enum,
Protocols, `Episode`, `*_KEYS` schema tuples), `config.py`, `episode.py`
(episode-directory helpers, `mark_stage`), `dsp.py`, `gripper.py`, `labeling.py`,
`datasets.py`, `object_centric.py`, `cli.py`.

Process-level plumbing is also cross-cutting and should be reused rather than
re-implemented: `jobs.py` (durable job records and state), `job_resources.py`
(CPU/GPU lane resource declarations), `workflows.py` (canonical request
normalization and operation dispatch shared by CLI, Python and web), `runs.py`
(run ledger and provenance), `resources.py`, and `episode_selector.py`
(episode/dataset selection shared by CLI and routes).

`cameras/` owns one daemon worker thread per active camera, each writing into a
bounded ring buffer under a lock. All consumers **pull** via `latest_frame()` /
`nearest_frame()` — there is no push pub/sub. The Kinect backend is raw ctypes
over `libk4a.so`; its README lists constraints that must not change without
hardware in hand (`align_depth_to_color` is bugged and disabled,
`WFOV_UNBINNED` capped at 15 fps, `stop()` sleeps 2 s).

## Rules that must not be broken

- A stage imports `viki.contracts` and the **public `__init__`** of a neighbour —
  never a neighbour's internal module.
- `render/` depends only on `contracts` + numpy/cv2/matplotlib, so it stays
  testable without hardware.
- `server/` depends on everything; **nothing depends on `server/`**.
- **Server layering, do not skip levels:** `routes/` (thin handlers) → `deps.py`
  (DI) → `streams.py` (poll + timing) → `render/` (pure pixel work) →
  `config.py` (constants). Handlers delegate; they don't compute pixels or camera
  frames.
- `app.py` builds every long-lived object in `lifespan` and stores it on
  `app.state`; handlers get them via `Depends(...)` from `deps.py`.
- Modules tagged `[stub]` are contract-complete but unimplemented, and each cites
  the thesis section it must satisfy (`paper/thesis/ch3_methodology.tex`). Don't
  make a stub silently pretend to work.

## API routers

All mounted under `/api`. Router ↔ stage mapping, since it is easy to guess wrong:

| prefix | what |
|---|---|
| `/api/cameras`, `/api/calibration`, `/api/record` | live hardware: preview, calibration, capture |
| `/api/skeleton` | live hand estimation (preview only — not a pipeline stage) |
| `/api/pipeline` | the offline stages: extract → prepare, job queue, episode artifacts, cloud |
| `/api/offline` | shared `viki.workflows` transport: capabilities, normalized request, enqueue, job cancel/retry/artifacts |
| `/api/scene-studio` | reconstruction lists/artifacts, object assets, recipes and scene plans |
| `/api/episodes`, `/api/datasets` | episode + dataset listing, retarget jobs and viz |
| `/api/export`, `/api/label`, `/api/models` | export, labels, model registry |
| `/api/health`, `/api/config`, `/api/config/reset`, `/api/restart`, `/api/system/stats` | unprefixed `system.py`: health, config read/write/reset, restart |

## Adding a tunable

Add the key to the tracked `data/default_configuration.json`, declare its type
annotation in `viki/config.py`, and update your local
`data/user_configuration.json` when testing on this rig. Do not commit the
user file. Runtime imports still read the user file once, so restart after edits.

## Frontend

`viki/server/static/` — plain HTML/CSS/JS, **no build step**. `index.html` plus one
JS module per panel (`calibration.js`, `record.js`, `perception.js`,
`retarget.js`, `episodes.js`, `export.js`, `jobs.js`, `offline.js`,
`scene_studio.js`, `config.js`, `viewer.js`, …), served directly by FastAPI.

The one exception: the **Viewer** and **Extract** tabs share `scene3d.js`, a
three.js (WebGL) scene controller; Scene Studio adds `studio3d.js`,
`studio_object.js` and `studio_robot.js` on the same vendored build. `scene3d.js`
renders the ChArUco world, the per-frame
coloured point cloud, per-camera and fused hand skeletons, wrist trajectory, palm
triad, gripper marker, the robot reach envelope and camera frusta, with layer
toggles and a transport. three.js is the **only** vendored dependency
(`static/js/vendor/`, resolved by an importmap in `index.html`); a dense cloud
(~10^5 points/frame) is not viable on a hand-rolled 2-D canvas. Everything else
stays plain, no-build JS.

## Tests

`tests/unit_tests/**` — pytest, hardware-independent, one directory per package
plus `e2e/`, `pipeline/`, `workflows/`, `experiments/` and a few root-level
module tests. Current inventory: 163 files, 928 `def test_*` functions, 1026
unique collected cases across CPU/GPU/experimental environments — the three
suites re-run the same cases, so their totals must not be added up.

```bash
docker compose run --rm test                                            # all
docker compose run --rm test tests/unit_tests/perception/test_x.py::t   # one
```

`tests/unit_tests/e2e/test_pipeline_smoke.py` walks a synthetic episode
rec.npz → prepare → plan.h5 → replay(dryrun) → label → export. The smoke uses a synthetic plan; actual IK is covered by retarget tests when
its dependencies and model assets are available.

Run the **full suite** after every change; it is fast and it is the only thing
standing between a refactor and a silently broken stage. Check any touched JS with
`node --check`. Green ≠ covered: the [test-suite audit](docs/2026-12-13-test-suite-audit.md)
records six mutation changes — including `track_camera_masks`,
`save_photographic_recipe`, `render_photographic_recipe` and the hand-fit
application step — that leave the full CPU suite green. A new positive path
needs its own assertion, not a passing neighbour.

## Working conventions

- **Commits carry no `Co-Authored-By` / agent trailers** in this repository.
- Measure before claiming. There is no ground truth in this setup, so a
  millimetre figure is a self-consistency or tracking-error measure — say which.
  Protocols and results go in `docs/`, and a retracted result gets retracted in
  writing, not deleted.
- Protected baselines under `intermediates/baselines/<profile>/` are SHA-256
  guarded on purpose; don't route around the guard to make a comparison pass.
- Perception profiles in `viki/perception/profiles.py` are **code-owned and
  immutable**. Add a new named profile rather than editing a frozen one.
- A stopped container still holds its RAM: `docker rm -f viki-terminal-run-*`
  after killing a long job, or the next batch gets OOM-killed.

## Documentation

| | |
|---|---|
| [`docs/architecture_contracts.md`](docs/architecture_contracts.md) | layers, dependency law, per-stage inputs/outputs, exact `.npz`/`.h5` schemas, in-memory DTOs, provenance |
| [`docs/workflows.md`](docs/workflows.md) | offline operation registry, request pinning, execution and ledger |
| [`docs/2026-12-13-test-suite-audit.md`](docs/2026-12-13-test-suite-audit.md) | what the suite actually catches; six untested positive paths (currently untracked in Git) |
| [`docs/bugs.md`](docs/bugs.md) | historical traps; verify their current status before debugging the rig |
| [`docs/math.md`](docs/math.md) | the full mathematical description of the pipeline |
| [`docs/2026-11-20-architecture-and-3dgs-audit.md`](docs/2026-11-20-architecture-and-3dgs-audit.md) | current architecture and proposed reconstruction/synthesis stages |
| [`docs/2026-11-20-compute-and-parallelism-audit.md`](docs/2026-11-20-compute-and-parallelism-audit.md) | CPU/GPU paths, worker budgets and profiling protocol |
| [`docs/robust_retarget_experiments.md`](docs/robust_retarget_experiments.md) | measurement protocols and results (E6–E14) |
| [`docs/object_centric_decision.md`](docs/object_centric_decision.md) | why production object-driven retarget remains gated |
| [`docs/paper_code_divergences.md`](docs/paper_code_divergences.md) | where the thesis text and the code disagree |
| [`docs/licensing_todo.md`](docs/licensing_todo.md) | open licence audit items |
