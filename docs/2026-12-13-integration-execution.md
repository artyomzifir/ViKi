# Integration execution ledger — M0.1

Date: 2026-12-13. Branch: `codex/integrate-experimental-pipeline`.
Plan: [experimental pipeline integration](2026-12-13-experimental-pipeline-integration-plan.md).
The overall plan is **not complete**; this ledger records one task only.

> **Status notice.** Intermediate "unverified" entries below are dated commit
> notes and are kept as written. Final root acceptance, with the actual results
> and limitations, is in
> [`2026-12-13-integration-acceptance.md`](2026-12-13-integration-acceptance.md).

## Completed (review pending)

- **M0.1 — read-only fixture integrity check.**
  `viki/benchmark/fixture.py` implements schema `viki_fixture_v1` verification:
  repository-relative entries with explicit SHA-256, streaming hashing, and
  explicit rejection of unknown schemas, non-object `metadata`, absolute paths,
  `..` traversal, symlinks resolving outside the root or unresolvable (symlink
  loop), duplicates after path canonicalisation, malformed hashes, missing
  files, empty files, unreadable files (per-entry `OSError`, reported, never
  raised) and mismatched hashes. Report DTOs (`FixtureError`,
  `FixtureFileResult`, `FixtureVerifyReport`, `FIXTURE_SCHEMA`) live in
  `viki/contracts.py` per the cross-stage DTO rule. The API is exported from
  `viki/benchmark/__init__.py`; `viki verify-fixture <manifest> [--root <root>]`
  prints a JSON report and exits nonzero when verification fails. It never
  modifies the manifest, artifacts, or any baseline.
- **Pinned descriptor** `viki/benchmark/fixtures/shadow-control-20261203.json`
  (55 entries), created only after every expected hash in
  `data/full_shadow_20261203/control/protocol.json` inputs and
  `data/rig_stack_full_20261203/render_status.json` outputs (and the rig
  manifest outputs) was re-computed and agreed. Existing acceptance
  thresholds and prefix lineage are preserved in `metadata`. Paths are
  repository-relative; the descriptor is **integrity-only** and makes no
  optimizer-repeatability claim.
- **Tests** `tests/unit_tests/benchmark/test_fixture.py`: match, tamper,
  missing, empty, traversal, absolute path, symlink escape, symlink loop,
  duplicate + canonical alias, non-string path, invalid metadata type,
  unreadable file, invalid hash, unknown schema, read-only behaviour, and CLI
  exit code.
- **Snapshot preservation.** The four `scripts/*` / `experiments/*` sources are
  pinned as exact local copies under
  `data/integration_baselines/shadow-control-20261203/sources/<origin path>`
  (gitignored, not committed) after re-checking their declared digests; only
  then were the descriptor entries redirected to the snapshot paths with
  `origin_path`, `origin_commit: da4f06f`, digest and reason retained. This is
  snapshot preservation, not reblessing: no original baseline file or hash was
  altered and nothing was overwritten with different bytes.
- **README** section documenting the command and its limits.

## Unverified / remaining limitations

- Protected-baseline reproduction, comparison tolerances, import/replay of the
  control through named plans, and every M0.2+ item remain **unverified**.
- The descriptor verifies only the current local archive; it does not establish
  that these files are re-generatable from source data.
- Docker-based test and CLI runs are recorded in the task report; no claim is
  made beyond their actual output.

## Verification (supervising review)

Supervising review accepted the manifest fixes in
`viki/benchmark/fixture.py` and
`tests/unit_tests/benchmark/test_fixture.py`; every M0.2+ item remains
**pending**.

- Full Docker suite: **700 passed, 13 skipped, 100 warnings in 41.48s**.
- Real baseline fixture: **exit 0**.
- Empty descriptor: **exit 1**.

---

# Integration execution ledger — M1.1

Date: 2026-12-13. Branch: current integration branch.
Plan: [experimental pipeline integration](2026-12-13-experimental-pipeline-integration-plan.md).
The overall plan is **not complete**; this ledger records one task only.

## Completed (definition only, review pending)

- **M1.1 — one Dockerfile, one Compose file.** `docker/Dockerfile` now owns
  every image as a named stage: `base` (unchanged system/perception build),
  `runtime` (former `backend`), `test` (`FROM runtime` + `.[dev]`),
  `gpu-runtime` (`FROM runtime`, CUDA 12.8 toolkit, Torch 2.8.0 /
  torchvision 0.23.0, gsplat 1.5.3, LaMa/diffusers stack, Warp 1.10.1, and the
  audited SAM 2 commit installed **once**), `gpu-test`, `experimental`
  (`experiments/requirements.txt`) and `experimental-test`. No stage is built
  `FROM` a local ViKi tag. `docker/Dockerfile.scene`, `experiments/Dockerfile`
  and `docker-compose.experiments.yml` were removed after their contents were
  ported.
- **Compose mapping.** `web`/`cli`/`terminal` → `runtime` (`viki-runtime` tag);
  `test` → `test` (keeps the pre-existing `viki` tag for cache reuse; no tag is
  shared with `runtime`); `scene-worker`/`scene-gpu`/`sam2` → `gpu-runtime`
  (`viki-gpu`); `test-gpu` → `gpu-test`; `sim` → `experimental` and
  `test-experiments` → `experimental-test`, both `profiles: [experimental]`
  with label `org.viki.status=experimental`. `additional_contexts: service:web`
  is gone. `web` + `scene-worker` still start on plain `up`; tools and
  experimental services are explicit.
- **Preserved host grants.** Camera device cgroup rules, `/dev/bus/usb`,
  `/dev:/dev` (V4L2), `/run/udev`, X11 socket, `/dev/dri`, `SYS_NICE`, UID/GID
  and group additions, GL environment and the CPU/RAM/pid ceilings are
  unchanged for the app services. `sim` keeps its historical isolated mounts,
  output paths, `HOME=/tmp`, `MUJOCO_GL=egl`, entrypoint and limits. No
  `cpu-worker` was added (its command is M6 work).
- **Build context.** `.dockerignore` excludes `data/` recordings except
  `data/default_configuration.json`, plus `models/`, `intermediates/`,
  `datasets/`, `paper/`, `docs/` and Python/media caches; no source needed by a
  `COPY` is excluded.
- **Smoke helpers.** `scripts/docker_smoke_gpu.sh` (imports + device/provider
  report) and `scripts/docker_smoke_experimental.sh` (isolated image load
  check).
- **Docs.** `AGENTS.md`, `README.md`, `viki/reconstruction/README.md` and
  `experiments/README.md` describe the single-file layout and the experimental
  profile. Historical reports and the audit snapshot are untouched.

## Unverified / remaining limitations

- **Nothing was built in this task.** The fresh `gpu-runtime`, `gpu-test`,
  `experimental` and `experimental-test` images, dependency locks and the
  `PYTHONNOUSERSITE=1` follow-up remain pending; the supervising reviewer
  builds them separately.
- The GPU smoke script only proves imports and device *availability*; it does
  not run SAM/LaMa/Warp/gsplat computation and is **not** the M1 GPU gate.
- No CUDA execution, camera capture, X11/GUI or two-Kinect topology was
  re-validated. Version pins were carried over unchanged; no Torch/CUDA/SAM
  upgrade was attempted.

## Verification (executed)

All commands were run on 2026-12-13 against the current integration branch.
They exercise the **compose file, the Dockerfile stage/target wiring and the
unchanged Python sources only** — they do **not** build or run the new
`gpu-runtime`, `gpu-test`, `experimental` or `experimental-test` images, and
they exercise no GPU, lock or hardware path.

- `docker compose --profile tools --profile experimental config --quiet`:
  **exit 0** (only the pre-existing unset-`DISPLAY` warnings). Every service's
  `target` resolves to a `docker/Dockerfile` stage.
- `docker compose run --rm test` (existing `viki` image tag, no build):
  **700 passed, 13 skipped, 100 warnings in 41.62s**, exit 0.
- `bash -n scripts/docker_smoke_gpu.sh` and
  `bash -n scripts/docker_smoke_experimental.sh`: **exit 0**.
- `git diff --check` (unstaged and staged): clean, no whitespace errors.
- `scripts/docker_smoke_gpu.sh` was corrected to probe by entrypoint override
  (`docker compose run --rm -T --entrypoint python3 test-gpu -c ...`), because
  `test-gpu`'s entrypoint is `pytest` and a bare `python3 -c` argument was
  consumed by pytest. It remains an **availability-only** import/device report,
  not the M1 GPU execution gate.

**Still unverified (unchanged):** no `gpu-runtime`/`gpu-test`/`experimental`/
`experimental-test` image was built; no dependency locks were regenerated; the
`PYTHONNOUSERSITE=1` follow-up, CUDA/SAM/LaMa/Warp/gsplat execution, camera
capture, X11/GUI, two-Kinect topology and real hardware remain pending. Every
M0.2+ plan item is still outstanding.

---

# Integration execution ledger — M1.2

Date: 2026-12-13. Branch: current integration branch, after M1.1 (`aeb0b47`).
Plan: [experimental pipeline integration](2026-12-13-experimental-pipeline-integration-plan.md).
The overall plan is **not complete**; this ledger records one task only.

## Completed (definition only, builds pending)

- **M1.2 — pinned migrated dependency sets, no user site.** `docker/Dockerfile`
  now consumes two checked-in constraint files instead of resolving latest:
  `docker/constraints-runtime.txt` (103 pins) for `base`/`runtime`/`test` and
  `docker/constraints-gpu.txt` (192 pins) for `gpu-runtime`, `gpu-test`,
  `experimental` and `experimental-test`. Every project dependency install
  carries the matching `-c`, `pip-compile` runs with
  `--constraint docker/constraints-runtime.txt`, and both files are `COPY`ed
  into the image before the first pip command.
- **Provenance, not re-resolution.** The pins are exact observed versions from
  the supervising agent's snapshots of the pre-M1.2 images:
  `/tmp/viki-baseline-runtime-image.json` (runtime image, no user site) and
  `/tmp/viki-baseline-gpu-effective.json` (GPU image with the user-site
  experiment environment). Names are PEP 503 normalised. Details, omissions
  (pip/setuptools/wheel, build tooling, viki, sam-2) and the deliberate
  difference between the runtime CUDA 12.9 and GPU/Torch CUDA 12.8 `nvidia-*`
  wheel sets are in [`docker/README.md`](../docker/README.md).
- **Anchors preserved.** Torch 2.8.0 / torchvision 0.23.0 (`+cu128`), the
  audited SAM 2 commit, gsplat/ninja/LaMa/Warp pins and the exact
  `experiments/requirements.txt` pins are unchanged. `trimesh==4.7.4` and
  `pycollada==0.9.2` remain explicit in both constraint files. `rtmlib` stays
  `--no-deps` with its real needs installed explicitly.
- **User site disabled.** `PYTHONNOUSERSITE=1` is added to the `base` ENV, so
  every stage inherits it once rebuilt; packages must come from the image or the
  bind-mounted tree.
- **Cameras unchanged.** No file under `viki/cameras/` and no camera device,
  udev or xHCI wiring in the Dockerfile/Compose was touched.

## Unverified / remaining limitations

- **No image was built in this task and no clean-build success is claimed.** The
  supervising agent builds `runtime`, `test`, `gpu-runtime`, `gpu-test`,
  `experimental` and `experimental-test` after this commit.
- The cached `test` image used for the suite run below predates this change: it
  contains neither the `PYTHONNOUSERSITE=1` ENV nor the constraints, so the run
  proves only that sources and stage wiring are unchanged, not that the new
  resolver configuration works.
- `pip-compile` against the runtime constraints, the GPU/Torch CUDA 12.8
  downgrade of the runtime 12.9 wheels, and the experimental install against
  the GPU constraints have not been executed.
- No CUDA/SAM/LaMa/Warp/gsplat execution, camera capture, X11/GUI or two-Kinect
  topology was re-validated.
- `viki-server`/`scene-worker` runtime behaviour is unchanged by design; no
  feature work was added.

## Verification (executed)

All commands were run on 2026-12-13 against the current branch. They exercise
the compose file, the Dockerfile text and the unchanged Python sources only;
they do **not** build any image.

- `python3` comparison of the two snapshots: GPU set is a strict superset of the
  runtime set; the only cross-set version differences are the seven
  `nvidia-*-cu12` wheels (12.9 runtime vs 12.8 GPU), as expected from the Torch
  anchor.
- Generated files checked by inspection: no duplicate names, no `pip`/`viki`/
  build-tooling entries, `trimesh==4.7.4` and `pycollada==0.9.2` present.
- `docker compose --profile tools --profile experimental config --quiet`:
  **exit 0** (only the pre-existing unset-`DISPLAY` warnings).
- `git diff --check`: clean.
- `docker compose run --rm test` (pre-existing cached `viki` image, no build):
  **700 passed, 13 skipped, 100 warnings in 41.91s**, exit 0. This image has
  the old ENV and no constraints, so it validates sources and stage wiring
  only.

**Still unverified:** every build, every constraint resolution, the user-site
isolation effect in a rebuilt image, GPU and experimental installs, and all
hardware paths.

## Task registry

| Task | Status | Verification |
|---|---|---|
| M2a/M3 — shared `CommandTimeline` and `retarget/timing.py` | code, DTO, compatibility re-export, regression cases and the misalignment/overflow review fix are in place | awaiting root rerun: public API import, variable-rate/overflow/immutability and rejected-misalignment behaviours, then one full suite at final integration |

The full suite is not run in this task. Functional acceptance and the single
final full-suite run are performed by root/Codex; this registry records that the
implementation task is finished but does not replace the M2a/M3 acceptance.

### Root acceptance result (`/tmp/viki-accept-timing.py`)

Root ran the real 30-channel acceptance archive against the new implementation
and the saved control:

- all 831 action timestamps were bitwise equal to the original function and to
  the saved control;
- retimed duration was `29_305_032 µs`;
- the reported 30-channel velocity margin was
  `0.03921694505412665` (non-negative, limits respected).

### Review finding and fix (2026-12-13)

The same acceptance script also exposed a validation hole: both
`retime_commands` and `command_velocity_margin` accepted 3 timestamps with 2
command rows (and 2 timestamps with 3 rows), because NumPy broadcasting turned
an unequal row count into a plausible-looking rate matrix.

Fix in `viki/retarget/timing.py`:

- a shared `_validated_aligned` helper now checks, after both input
  validations, that `len(timestamps) == commands.shape[0]`; otherwise it raises
  `ValueError` naming the aligned lengths required (`N timestamps require N
  command rows, got M`);
- strict monotonicity uses an adjacent element comparison instead of
  `np.diff`, whose subtraction can overflow `int64` for a strictly increasing
  pair such as `(int64.min, int64.max)`;
- a timestamp span that is not representable as a positive `int64` duration now
  raises an explicit overflow error in both functions;
- the `command_velocity_margin` docstring states that a negative margin
  indicates a violation, while the scalar only reports the minimum reserve and
  does not identify the specific channel.

Regression cases cover 3 timestamps/2 rows and 2 timestamps/3 rows in both
functions, the `int64` span-overflow path, and preserve the existing valid
variable-rate and immutability behaviour. No algorithm, profile, baseline or
data change was made. This task awaits root's rerun of
`/tmp/viki-accept-timing.py`.

### Build metadata restore (2026-12-13)

`docker/Dockerfile` again copies `pyproject.toml` into the dependency stage, so
`pip-compile` resolves against the checked-in project metadata instead of an
implicit context. `docker/README.md` now states that `trimesh==4.7.4` and
`pycollada==0.9.2` are intended pins: the exact versions come from
`pyproject.toml` and the effective GPU environment, and missing packages in an
older runtime snapshot do not redefine the intended dependencies. No snapshot
was edited.

### Fixture lineage correction (2026-12-13)

The pinned descriptor's `metadata.lineage.frozen_prefix_candidate` and
`frozen_prefix_report` now point at the actual frozen prefix under
`data/fixed_camera_removal_20261202/view108/regression_control_20261203_collision_aware/`
(`candidate.npz`, `report.json`). The candidate SHA-256 is
`4a979ab92ffc2e51164369171f1722eae5e569ab6e65dde994537821b0e11085` and
`report.json`'s `source_sha256` is
`84a870d67441c9257fc995ed23b801e2bb5d84aec3160cb43e540ccdb4ec7fc7`; the report
file entry was added to `files` only because it was missing. All other hashes
are unchanged; no baseline or data was modified.

### Camera SDK and CUDA toolkit version pins (2026-12-13)

A real Docker build exposed environment drift: the old image reports
`librealsense2=2.58.4-0~realsense.19926` and `librealsense2-dev` at the same
version, `libk4a1.4` / `k4a-tools` at `1.4.1`, `libsoundio1` at `1.1.0-1`,
`cuda-cudart-dev-12-8=12.8.90-1` and `cuda-nvcc-12-8=12.8.93-1`, while a fresh
unpinned `apt-get install` selected `librealsense2=2.59.2` from the moving
RealSense repository. The probe build was cancelled rather than accepting a
different capture stack than the one the accepted results were produced with.

`docker/Dockerfile` now pins the source SDK/toolkit versions with ARG defaults
consumed as `=${ARG}`: `LIBREALSENSE2_VERSION=2.58.4-0~realsense.19926` and
`CUDA_NVCC_VERSION=12.8.93-1` / `CUDA_CUDART_DEV_VERSION=12.8.90-1`. The K4A
packages and `libsoundio1` were already pinned by exact `.deb` URLs and are
unchanged. No OS upgrade, no other package pin, no dependency re-resolution.
`docker/README.md` records the pin table and its provenance.

**Status: source versions pinned, actual build not yet accepted.** No image was
built, installed or tested as part of this change; a full build and the
resulting `dpkg-query` diff against the versions above still have to be run and
recorded by root.

### M3a — anatomical Shadow hand fitting extraction (2026-12-13)

`experiments/shadow_hand_fit.py` is now a compatibility adapter with the same
`fit_shadow(clean, model, collision)` signature and `HUMAN_FROM_SHADOW` import.
It builds the public `HandGeometryTrack` via
`viki.perception.hand_geometry_from_clean` and calls the new public
`viki.retarget.fit_hand_geometry(track, model, *, profile, report=None)`;
`collision` is discarded exactly as before (it never entered the objective).

The frozen objective moved unchanged into the immutable named profile
`shadow-segment-directions-v1` (`viki/retarget/hand_profiles.py`): original
human landmark correspondence `LM 1..20` with `HUMAN_FROM_SHADOW`, finger/frame
order `th,ff,mf,rf,lf` × `proximal,middle,distal,tip`, robot segment lengths
from the rest configuration, palm-frame positions weighted `100`, temporal
prior `0.08`, sampled cross-finger distance minus `0.018 m` penalised below
`0.002 m` with weight `2000`, `max_nfev=40`, bounds inset `1e-7`, initialization
inset `1e-6`. No axes or objective changes were made. The passed model is
explicit; the archived baseline still uses the old hand-only fitting model,
separate from the full vendor rendering/validation assembly. The clearance term
remains a sampled proxy and is **not** a collision-success claim.

Invalid or non-finite hand rows raise `unsupported hand geometry` instead of
being padded or interpolated; there is no fixed frame count or G10 object ID.
`HandGeometryTrack` now also enforces strictly increasing timestamps (adjacent
comparison, span overflow rejected), boolean or integer `0/1`-only `valid`, and
proper SO(3) `palm_rotations_world` on valid rows within `1e-5`.

Focused tests were added but **not run** by Goose: profile constants/registry,
validation rejection, and adapter delegation. The protected snapshot and
baselines are untouched. Root still has to compare the first four real frames
against the frozen old function and the full 831-frame geometry; no acceptance
or numerical-equality claim is made here.

---

# Integration execution ledger — M2b

Date: 2026-12-13. Branch: current integration branch.
Plan: [experimental pipeline integration](2026-12-13-experimental-pipeline-integration-plan.md).
The overall plan is **not complete**; this ledger records one task only.

## Completed (focused tests written, not run)

- **M2b — imported Shadow control serializer only.**
  New `viki/retarget/control_archive.py` exposes
  `control_plan_archive(control, *, urdf_path, coordinate_frame,
  source_metadata)`, which returns a standard plan dict for an **already saved,
  externally checked** control. It performs no IK, no optimisation, no new
  solve, no CLI or job-queue wiring, and adds no default Robotiq seed/template.
- **Explicit validation.** Aligned finite arrays, unique declared names, the
  exact six `normalize_robot("ur10")` arm joints plus the 24 declared Shadow
  hand/wrist coordinates (constant, no THJ3/LFJ5 neutrality), proper SO(3)
  target rotations within `1e-5`, both clocks through
  `viki.contracts.CommandTimeline` with `source_frame_indices = arange(frames)`,
  an existing vendor `.urdf`, and `source_metadata` that may not override any
  `PLAN_V10_KEYS` field. Validation runs before any robotics import.
- **Archived geometry.** `PinocchioKinematics` inside `viki.retarget` (lazy
  `pinocchio`/`pink` imports) archives FK `rh_palm` poses, joint placements,
  link points, visuals, link edges/groups and point groups from the passed full
  vendor URDF. Arm and hand columns are split **by name**; `q` follows the UR10
  joint order and `gripper_command` the control's declared hand order, both
  recorded as JSON name lists with values preserved.
- **Frames applied once.** Targets are declared in the robot base and converted
  into the declared `coordinate_frame` exactly once through the saved
  `base_position`/`base_rpy_deg`; `T_calibration_rig` is identity,
  `target_position_robot` keeps the input unchanged.
- **Honest provenance.** `schema_version = 10`, `timestamps` remains the action
  clock in microseconds, `source_timestamps_us`/`source_frame_indices` carry the
  recording clock. Derivatives use `np.gradient` against actual relative action
  times. `position_error_m`/`orientation_error_rad` are recomputed from the
  archived FK (kinematics only) while the imported residuals are preserved per
  frame under `metrics_json.imported_control` labelled `imported_control`,
  never as a newly solved success. `solver_status = "imported_control"`,
  `hardware_ready`/`physical_success`/`grasp_success` stay false/unverified.
- **Unsupported fields stay unsupported.** `gripper_opening`,
  `gripper_opening_m`, `gripper_joint_position` and `omega` are NaN,
  `gripper_closed` is all false, and `metrics_json.scalar_opening` states that
  the named 24-coordinate command matrix is authoritative. The sequential
  baseline is empty with `metrics_json.sequential_baseline.available = false`
  and a reason; no baseline is faked or copied from another plan.
- **Schema constant.** `viki/contracts.py` gains
  `PLAN_V10_KEYS = (*PLAN_KEYS, "source_timestamps_us", "source_frame_indices")`.
  Existing v9 writers are untouched and keep writing `viki_plan_hdf5_v9`.
- **Export and docs.** `control_plan_archive` and
  `SHADOW_HAND_WRIST_JOINTS` are exported from `viki/retarget/__init__.py`;
  `viki/retarget/README.md` documents the path and
  `docs/architecture_contracts.md` records the v10 keys.

## Unverified / remaining limitations

- Focused tests in `tests/unit_tests/retarget/test_control_archive.py` were
  **written but not run** (task constraint). No pytest, Docker build or image
  run was performed.
- No real control was serialized into HDF5 here, so no claim is made about the
  real archive; root serializes the saved control into an isolated temporary
  HDF5 and independently re-verifies every command, timestamp and pose.
- The FK-based tests require Pinocchio/Pink and the vendor assembly and skip
  otherwise. The validation tests need neither.
- No plan registration, CLI verb, server route, job queue, replay, export or
  viewer consumption of v10 plans was added or exercised.

## Verification (executed)

- `python3 -c "import ast; ast.parse(...)"` on `viki/retarget/control_archive.py`
  and `viki/contracts.py`: exit 0.
- `git diff --check`: clean.
- No source under `experiments/`, `viki/server/` or `scripts/` was modified; no
  file under `data/` or `intermediates/` was written.

---

# Integration execution ledger — M2c

Date: 2026-12-13. One operation only; no solver, no default-model change.

## Completed (focused tests written, not run)

- **Public import operation.** `viki/retarget/import_control.py` exposes
  `import_control_episode(ep, *, control_path, report_path, urdf_path, plan_id,
  expected_control_sha256, human_pose_source='unknown')`. It validates the plan
  ID, every file, the control SHA-256, the report's
  `accepted_kinematic_control`, named `coordinate_frame`, `source_sha256`
  against the episode `cln.npz`, report frames == control rows == CLN rows,
  the control `source_timestamps` against the CLN clock, available
  `source_inputs` hashes, and the vendor URDF visual/collision meshes **before**
  any run directory is created. All inputs (control, report, URDF, meshes,
  CLN) are pinned in the run; the original control and protected baselines are
  never written.
- **Serialization and registration.** It calls the existing accepted
  `control_plan_archive`, records source metadata with control/report/URDF/mesh/
  CLN hashes and the inherited report evidence, writes an immutable
  `viki_plan_hdf5_v10` archive, completes the run, and registers the named plan
  only after success. The report is inherited external validation, not a fresh
  certification or physical success.
- **Review fixes in the serializer.** Joint derivatives now use integer
  *relative* action timestamps before the float conversion; a span beyond int64
  microseconds and non-increasing action clocks are rejected explicitly. The
  serializer gains validated `source_pose`, and the importer maps an explicit
  `hand_fit`/`landmarks` declaration to `source_pose`; `unknown` stays
  `imported_control` and is never relabelled `hand_fit`. `source_metadata` still
  cannot override any `PLAN_V10_KEYS` field.
- **CLI and exports.** `viki import-control <episode> --control <npz> --report
  <json> --urdf <urdf> --plan <name> --sha256 <expected>
  [--human-pose-source ...]` is a thin call into the public API.

## Unverified / remaining limitations

- Focused cases in `tests/unit_tests/retarget/test_import_control.py` and the
  added `test_control_archive.py` cases were written but **not run** in this
  task; no pytest, build or Docker run was performed.
- Root must import the real 831-frame control into a new isolated acceptance
  episode and inspect the registered named plan, its freshness and read-only
  source files.

---

# Integration execution ledger — hand-fit correctness fix

Date: 2026-12-13. Follow-up to `706cbc6`; two defects only, default profile
unchanged.

## Completed (review pending)

- **`_require_model` frame lookup.** It called `getFrameId` without a
  `FrameType`, which raises for the real model because `rh_thtip` names both a
  joint and a body frame; and with an explicit type Pinocchio returns
  `len(model.frames)` as a sentinel instead of raising, so a missing frame was
  accepted. Now Pinocchio is imported lazily inside the check, `FrameType.BODY`
  is explicit for the palm and every robot frame, and any id at or past the
  sentinel raises "missing required body frame(s)".
- **`_clearances` argument.** It reshapes its argument to `(5, 4, 3)`, i.e. 20
  frame positions, but the residual and the diagnostics passed the joint
  vector. The residual now passes the already-computed `positions(x)` and the
  gap diagnostics pass `positions(prev)`, restoring the original repeated-FK
  arithmetic of `experiments/shadow_hand_fit.py`. Objective, weights, bounds,
  `max_nfev` and every profile constant are untouched.

## Verification (executed)

- Real 4-frame acceptance (`/tmp/viki-accept-hand-fit.py`, original OLD URDF
  `data/_hocap_demo_source/ur10_shadow.urdf`, frozen original
  `fit_shadow` from the archived source): **PASS, all 22 `rh_` channels
  bitwise equal, `max_delta_rad = 0.0`**. Old fitter reference run printed
  mean/median 2.442 / 0.133 mm as before.
- Focused regression cases added to `tests/unit_tests/retarget/test_hand_fit.py`
  (frame-name clash accepted with `BODY`, sentinel missing id rejected,
  clearance calls receive `(20, 3)` FK positions), **written but not run** by
  this task per instruction; they use a fake Pinocchio module and no URDF.
- `ast.parse` on both changed Python files: exit 0.

## Limitations

- No full suite, Docker build or broad audit was run. The 4-frame comparison is
  a self-consistency check against the archived fitter, not a hardware
  accuracy claim.

### M3b — object-relative palm-target extraction (2026-12-13)

`viki/retarget/object_targets.py` now holds the archived full control's
target construction as public
`object_relative_palm_targets(hand, *, object_poses_world, object_ids,
object_timestamps_us, object_valid, coordinate_frame, profile=...)`, returning
`(positions_world, rotations_world, carry_mask, phases)` and exported from
`viki/retarget/__init__.py`. `hand` is the public `HandGeometryTrack`; its
`palm_positions_world` / `palm_rotations_world` initialize the targets.

Exact old arithmetic, frozen in the immutable registered profile
`object-lift-relative-v1`:

- lift threshold `median(z[:15]) + 0.01 m`;
- contiguous lifted group of at least `20` frames, exactly one per selected
  object — static, jittery or double-lift tracks raise
  (`ambiguous lift phase`) rather than receiving a guessed window;
- `19` approach frames before `lift_start`, `25` release frames after
  `lift_end`, clipped to the recording;
- palm anchor at `lift_start` in the object frame, `relative_p = t + R @
  local_p`, `relative_r = R @ local_r`;
- weight `linspace(0,1)` / `1` / `linspace(1,0)` and per-row
  `Slerp([0,1], Rotation.from_matrix([human_r[i], relative_r[i]]))(w)`, as in the
  source, including the sequential mutation of the running target in caller
  object order.

**Frame counts, not seconds.** Every profile constant is a frame count because
sampling is not guaranteed uniform; timestamps remain integer microseconds and
the object clock must equal `hand.timestamps_us` exactly (`array_equal`, integer
dtype enforced). Frames and object IDs are never permuted or dropped;
`phases` is sorted by `lift_start` and preserves the caller's ID strings.

Inputs are validated before any arithmetic: `HandGeometryTrack` type, non-empty
and fully valid hand rows, `(T, M, 4, 4)` finite poses with last row
`0,0,0,1`, orthonormal rotations within `1e-5` with `det = +1`, non-empty unique
IDs, `(T, M)` boolean validity with every selected object valid in every frame,
and `coordinate_frame == hand.coordinate_frame`.

**Deliberately outside this function** (solver/embodiment territory): no
`HUMAN_FROM_SHADOW` palm-axis matrix, no robot base position/rpy, no
`calibration_to_robot` / `calibration_rotation_to_robot`, no frozen prefix
overwrite (the archive's `target_p[:frozen] = prefix[...]` and its
`831`/`190` prefix logic are not reproduced), no object ID, frame count, file
path or baseline constant. No solver, API, CLI, job-queue or other stage was
touched; `scripts/retarget_full_shadow_control.py` and every other source is
unchanged.

Focused regression cases were written in
`tests/unit_tests/retarget/test_object_targets.py` (profile registry and
immutability, phase indices/window/carry mask, carry-row rigid construction,
linear-weight Slerp, proper rotations with no axis/base applied, world-frame
equivariance, two-object caller order and phase sort, frame clock and dtype,
ID/frame/shape/rigidity/validity rejections, static/short/double lift, arbitrary
frame counts, input immutability, unregistered profile copy) but were **not
run** by Goose; root runs them.

Root still has to compare all target states of the suffix beyond frame 641 with
the frozen full control after applying the original axis and base transforms.
No numerical-equality, acceptance or physical-success claim is made here; the
protected baselines and archived artifacts are untouched.

### M3c — object-pose batch normalization (2026-12-13)

`viki.perception.load_object_pose_batch(ep, *, tracks_path=None, object_ids=None,
pose_provenance=None, min_confidence=.5)` returns the new immutable
`ObjectPoseBatch` (`timestamps_us`, `object_ids`, `poses_world (T,M,4,4)`,
`valid (T,M)`, `coordinate_frame`, `provenance`) on one clock in one world frame.
Two inputs, two provenance kinds; neither estimates, interpolates or adds
confidence.

- **Supplied archive** (`tracks_path`, keys `poses_world`, `object_ids`,
  `valid`, `timestamps_us`, `world_frame`): always `source_kind == "supplied"` and
  `pose_provenance` is a required caller declaration (non-empty string or
  mapping) recording where those poses came from. Poses, integer timestamps and
  the valid mask are kept unchanged; validity is the archive's own and no
  confidence is inferred (`confidence_policy` says so).
- **Native `object_models.npz`** (no `tracks_path`): read only through the public
  `inspect_object_tracks` / `load_recorded_object_track` APIs, so
  `source_kind == "native_object_models"`. The schema does **not** prove the
  poses were estimated — a benchmark may write the same schema — so
  `pose_source` is `"unknown"` unless every selected track documents one
  (`pose_source` / `object_pose_source` / `poses_provenance`), and
  `pose_estimated_by_this_call` is `False`. Validity is the upstream
  `confidence >= min_confidence`; the confidence itself is not recomputed or
  invented. Every input `RecordedObjectTrack.provenance` is preserved verbatim.

Selected IDs keep the caller's order (`object_ids`), unknown/duplicate/unselected
names and a bare string are rejected, and selected tracks must share the clock
(`array_equal`, integer microseconds) and world frame exactly. `ObjectPoseBatch`
itself enforces strictly increasing int64 timestamps (span overflow rejected),
boolean or `0/1` `valid`, and finite proper SO(3) poses (last row `0,0,0,1`,
orthonormality and `det = +1` within `1e-5`) on valid rows; invalid rows may keep
NaN padding. Exports: `viki.perception.ObjectPoseBatch`,
`viki.perception.load_object_pose_batch`.

Focused tests (`tests/unit_tests/perception/test_object_pose_batch.py`) build a
tiny supplied NPZ and monkeypatch the two public native APIs with
`RecordedObjectTrack` DTOs; they were **not run** by Goose (compile check only).
Root still compares the real `831 x 4` supplied archive; no numerical-equality
or acceptance claim is made here.

---

# Integration execution ledger — M7a trajectory export

Date: 2026-12-13. Trajectory bundle schema 5 -> 6 only; no LeRobot, dry-run,
images or retarget change.

## Completed (review pending)

- **Articulated commands preserved.** `gripper_command (T, C)` is copied
  verbatim with its dtype and column order, alongside unicode
  `gripper_command_names` (and `joint_names` for `q`). Both name lists are also
  written to `meta.json`.
- **Both clocks.** v10 plans copy `source_timestamps_us` and
  `source_frame_indices`; `timestamps` remains the unchanged action clock. A
  v10 plan is accepted only when q/command rows, both clock vectors, names and
  columns align. Missing source vectors, missing command, missing/duplicate
  names or a names/columns mismatch rejects that episode explicitly. Legacy
  plans remain exportable without these blocks.
- **Command semantics.** Metadata states that rows are sampled joint-position
  setpoints, held until the next sample, with a terminal final row and
  derivatives on actual relative timestamps. A next row is explicitly not a
  fixed 1/30 s action.
- **Per-block units.** `q`/articulated Shadow `gripper_command` are radians;
  scalar `gripper_opening` is normalised only for a declared scalar gripper and
  NaN/unavailable for Shadow. No Robotiq opening is synthesised.
- **Honest human provenance.** Explicit `hand_fit`/`landmarks` tracks are
  included and sampled at `source_frame_indices` for v10. `imported_control`
  no longer falls back to landmark positions; metadata reports
  `human_track.status = unavailable`, provenance unknown. Legacy plans without
  `source_pose` keep the old landmark copy but declare provenance unknown.
- Focused readback and malformed/legacy cases were added to
  `tests/unit_tests/export/test_trajectory.py`.

## Verification

- `python3 -m py_compile` on the changed exporter and test file: exit 0.
- No pytest, Docker build, full suite or real-plan export was run in this task.

## Limitations

- Root must export the imported real 831x30 named plan and read it back with
  numpy only (`allow_pickle=False`). This task makes no numerical or physical
  acceptance claim.

---

# Integration execution ledger — imported control identity binding

Date: 2026-12-13. Review fix in `viki/retarget/import_control.py` only; no
source/control/model data, default model, plan schema or solver change.

## Completed (review pending)

- **Source world is checked, not just source bytes.** `_check_cln` now reads the
  scalar `coordinate_frame` from the episode `cln.npz` and requires exact
  equality with the report's declared world. Matching timestamps and cln hash no
  longer let an arbitrary report world relabel the same FK poses.
- **URDF identity is the report's assembly, not the joint-name set.** The
  supplied `urdf_path` must hash to the report-declared `new_urdf` bytes
  (absolute or repository-root-relative) and/or the explicit
  `new_urdf_sha256`/`urdf_sha256`. A report without either verifiable identity
  fails before run creation. Path strings are not compared, so a byte-identical
  copy is accepted; an altered or different assembly is rejected. The verified
  identity is stored in run config and plan `source_metadata`.
- Focused negative cases were added to
  `tests/unit_tests/retarget/test_import_control.py`: wrong cln world with hashes
  kept consistent, altered URDF bytes, and a report with no verifiable URDF
  identity (plus a wrong explicit hash). Tests were **not run** by Goose.

## Verification

- `python3 -m py_compile` on the changed module and test file: see report.
- No pytest, Docker build or real import was run.

## Limitations

- Root still verifies an actual good import, an incorrect world rejection and an
  altered-URDF rejection before any accepted run exists.

---

# Integration execution ledger — M3c framewise solver extraction

Date: 2026-12-13. Source: the solve loop in
`scripts/retarget_full_shadow_control.py`, from checkpoint setup through
command assembly. No source script, data, model, default config or solver
method was changed.

## Completed (review pending)

- New public `viki.retarget.framewise.solve_framewise_targets(...)`, exported
  from `viki/retarget/__init__.py`, owns only the numerical solve. The caller
  passes the existing mutable `PinocchioKinematics` and world-frame targets; no
  URDF loading, robot assembly, filesystem, orchestration, timing or server
  code moved into the module.
- The immutable registered profile `shadow-framewise-v1` freezes the archived
  objective exactly: pose position `100`, rotation `10`, floor reserve
  `0.003 m` at `1000`, collision reserve `0.00001 m` at `2000`, temporal
  `0.02`, `max_nfev=100`, bounds inset `1e-7`. No frame count, episode id,
  file path or object id is hardcoded.
- The two-branch flow is preserved: smooth `least_squares` without the
  collision term, then exact `collision_margins` on the candidate, then a
  constrained rerun from the clipped prior only when the exact margin is below
  the reserve. The saved row is `float32` and is the next temporal prior.
  Optimizer options and method are unchanged.
- A frozen prefix is copied as saved `float32` rows and not solved; its last row
  is the next prior, and `set_frame` uses the original full frame index. No
  prefix starts frame 0 at `initial_q`. Aligned target shapes, finite/proper
  rotations (`1e-5`), prefix length, and state dimensions/ranges are validated;
  the state range check allows only the float32 storage tolerance `1e-6`.
- `report` and `checkpoint` are optional callbacks, exceptions propagate, and
  no module-global or shell state is used. Per-frame diagnostics expose
  `max_nfev`, optimizer `success/status/nfev` for both branches, the selected
  branch, exact collision/floor margins and tracking errors. Optimizer
  termination is not labelled as accepted feasibility or tracking.
- Narrow cases were added in `tests/unit_tests/retarget/test_framewise.py`
  (profile constants/registry, exact objective/Jacobian, exact-collision
  fallback restart, float32 prior roundtrip, frozen prefix and full indices,
  honest termination, target/state/prefix rejection, callback cancellation).
  They were **not run** by Goose.

## Verification

- `python3 -m py_compile` on the new module and test file: see report.
- No pytest, Docker, full suite or real IK run was performed.

## Limitations

- Root must reproduce the real first five suffix states after the frozen
  190-frame prefix and compare the commands with the archived original. This
  extraction makes no numerical-equality, whole-path acceptance, collision
  success or hardware claim; retiming and certification remain outside.

---

# Integration execution ledger — M3e saved articulated-command validation

Date: 2026-12-13. New checker only; no solver, retiming, file writer, default
model or config change.

## Completed (review pending)

- New public `viki.retarget.validation.validate_articulated_commands(...)`,
  exported from `viki/retarget/__init__.py`. It accepts the mutable caller
  kinematics and the saved full `(N, D)` `float32` commands, derives active `q`
  from checked unique `active_indices` matching `kin.nq`, and never accepts an
  independent `q` array. It does not mutate `commands`, solve, retime or write.
- The immutable registered profile `shadow-kinematic-validation-v1` freezes
  margin tolerance `1e-7`, all-state position max `0.02 m`, carry `0.0015 m` /
  `1 deg`, and reported self-clearance policy `0.001 m`. The floor check is
  non-negative actual margin; the `0.003 m` solve reserve is marked as not an
  achieved guarantee.
- Speed comes from public `command_velocity_margin` over all `D` channels and
  actual segments. Position limits cover all `D` joints. Every saved state is
  measured with `set_frame(i)`, exact floor/collision margins and palm pose
  residuals. Empty/non-finite geometry cannot pass. Constraint failures return
  a finite failed report plus separate per-frame error/floor/collision traces;
  malformed inputs raise.
- Focused cases in `tests/unit_tests/retarget/test_validation.py` were written
  but **not run** by Goose; no full suite was run.

## Root verification (executed in `viki-runtime`)

- All **831** archived `candidate.npz` states: accepted, no offending frame or
  segment. Velocity `0.03921694505412665`, floor `0.002959462317720138 m`,
  collision `9.822680504278838e-06 m` and all pose RMS/max values are bitwise
  identical to `report.json`. The validator's all-D joint minimum is
  `9.006836276803654e-08`; the original active-8 gate independently recomputed
  from `kin.q_min/q_max` is the source `9.448425350444545e-08`.
- `candidate_before_clearance_refinement.npz`: rejected, collision offending
  frames exactly `[667]`, collision `-2.3781324115749276e-05 m`; frame 667
  before refinement also had floor `0.002997912253400958 m`, position
  `0.000205403 m`, orientation `0.437870 deg`. After refinement frame 667 has
  floor `0.0030000189499614915 m`, collision `1.0000020527855917e-05 m`,
  position `5.22427108581872e-07 m`, orientation `0.000804982 deg`.

## Limitations

- Sampled saved states and command segments only; no swept-volume, contact,
  task-success, hardware or physics claim. No full pytest suite or Docker build.


---

# Integration execution ledger — serializer fidelity review

Date: 2026-12-13. Review fixes in the plan-v10 serializer, a shared URDF mount
resolver, and the synthesis alignment gate; no solver, default model, data,
baseline or v9 writer change.

## Completed (focused tests written, not run)

- **Mount provenance.** `retarget/urdf_frames.fixed_link_transform` is the
  shared same-package resolver used by both `shadow._attach_vendor_shadow` and
  `control_plan_archive`. The v10 serializer archives the actual fixed
  `tool0 -> rh_forearm` chain in `adapter_translation_m`/`adapter_rpy_deg`
  instead of a zero mount, records `adapter_mount` provenance in
  `config_json`/`metrics_json`, and fails clearly when the URDF has no fixed
  chain. Commands, clocks and targets stay bitwise unchanged.
- **Archived precision.** New v10 serialization keeps float64 for
  `robot_joint_placements_calibration`, `link_positions_calibration`,
  `target_*`/`achieved_*_calibration`, `target_position_robot`,
  `position_error_m` and `orientation_error_rad`; `q`, `gripper_command` and
  derivatives remain float32 and clocks int64. No re-FK is needed later and v9
  writers are untouched.
- **Alignment honesty.** `T_calibration_rig = I` is now declared a placeholder:
  `rig_alignment_available = false` in both config and metrics JSON.
  `synthesis.load_plan_motion` rejects a v10 `calibration_base -> rig`
  conversion unless the plan explicitly declares the alignment available;
  same-world v10 loads and legacy v9 rules are unchanged.
- Docs and the focused unit tests (`test_control_archive.py`,
  `reconstruction/test_motion.py`) were updated accordingly.

## Verification (executed)

- Root re-serialized the real 831x30 `data/full_shadow_20261203/control/
  candidate.npz` through the real vendor URDF into an isolated temporary HDF5:
  mount `[0, 0, 0.012] m`, rpy `[0, 0, 180] deg`; placements/pose/error arrays
  float64, `q`/`gripper_command` float32, clocks int64; `q`, hand commands,
  both clocks and robot-base targets bitwise equal to the control.
- Compared with the previous acceptance v10 archive: new float64 placements
  cast to float32 are bitwise identical, max float64-vs-float32 difference
  `2.98e-08` (placements) and `1.13e-10` (position error); the previous archive
  stored `adapter_translation_m = [0, 0, 0]`.
- Tests were written but not run; `python3 -c "ast.parse(...)"` on every changed
  Python file and `git diff --check` passed.

## Actual root results

- Images: the CPU image and every GPU/experimental stage built successfully.
- New GPU paths were computed for real, not mocked: ORT, Warp, gsplat, SAM2 and
  LaMa all produced outputs with the user site-packages disabled
  (`PYTHONNOUSERSITE`), so nothing leaked in from the host environment.
- Root real comparisons: `framewise5` and `refinement667` were bitwise matched
  against their references.
- Still pending: re-running the real serialization from this code revision at
  root (`control/candidate.npz` -> controller archive). The earlier real
  serialization run summarised above predates the final code state.

## Limitations

- Focused pytest cases were not executed in this task. No full suite, Docker
  test image, full pipeline run, synthesis, export or viewer integration was
  performed. Root real serialization rerun under this final code is still
  pending, so the archive result above is a prior-code measurement.

---

# Integration execution ledger — M3 computed-control writer entry

Date: 2026-12-13. Small serializer hook for a future computed control: no solver
orchestration, default model, data or v9 writer change.

## Completed

- `control_plan_archive(..., origin='imported_control'|'computed_control')`.
  The default stays the external-import path: inherited validation,
  `solver_status='imported_control'`, unchanged output. `computed_control`
  requires an accepted `validate_articulated_commands` report for the same
  arrays (velocity, all-joint position limits, floor, self-collision, pose all
  passed) and compares `validation_report['control_fingerprint']` against the
  current control; a missing, failed, foreign or stale report is refused and
  never re-labelled imported. It archives `solver_status='framewise_complete'`,
  `command_source='computed_control'`, the checked constraints and the nested
  report, with optimizer convergence, task and physics explicitly unverified.
  The imported path refuses a passed `validation_report`.
- `retarget.validation.control_fingerprint(commands, timestamps,
  target_positions, target_rotations)` hashes canonical little-endian
  `float64`/`int64` arrays with dtype/shape headers; the validator puts it in
  `report['control_fingerprint']`. Exported from `viki.retarget`.
- The serializer now requires `commands` dtype `float32` for this profile and
  raises a clear error for `float64` instead of downcasting silently. Focused
  tests use float32 fixtures plus one explicit rejected-float64 case;
  `test_validation.py` covers fingerprint determinism, dtype stability and
  rejection. Docs updated in `viki/retarget/README.md`.

## Limitations / root verification

- No pytest suite or Docker build run here. Root re-runs the unchanged real
  external import of `data/full_shadow_20261203/control/candidate.npz`, then a
  computed acceptance through the same report and a refusal after mutating one
  checked command (expected: fingerprint mismatch, no file written).

---

# Integration execution ledger — M3 articulated method config/registry

Date: 2026-12-13. Configuration and registry only; no solver orchestration, CLI,
HTTP or UI wiring, no default-model or artifact change.

## Completed

- `ArticulatedRetargetConfig` in `viki/contracts.py`: frozen DTO with `method`,
  `assembly_urdf`, `fitting_urdf`, required XYZ `base_position`, zero-default
  `base_rpy_deg`, optional `object_tracks_path`/`object_pose_provenance`
  (provenance required for supplied tracks), `object_ids`,
  `min_object_confidence=0.5`, optional `prefix_control`/`prefix_report`/
  `prefix_sha256`, and optional 8-entry `initial_q`.
- Constructor validation: only `shadow-verified-continuation-v1` and
  `shadow-anatomical-object-v1`; continuation requires all prefix fields and
  rejects `initial_q`; the prefix-free method forbids prefix fields. Bools are
  rejected as numeric, shapes/hex/finite/confidence/unique-ID checks are strict,
  and no solver weights or clearance thresholds are configurable.
- Relative paths normalise lexically against the module-derived workspace root
  (`/app` in Docker), independent of CWD; construction makes no filesystem write
  and imports no SDK/GPU code.
- `viki/retarget/articulated_config.py`: `config_from_articulated_options`
  rejects unknown JSON keys and missing required values;
  `list_retarget_methods`/`retarget_method_info` register legacy `default` and
  both articulated methods (status `experimental`, lane `cpu`, prefix
  prerequisite, `production_ready=False`). Exported from `viki.retarget`.
- Focused tests added in `tests/unit_tests/retarget/test_articulated_config.py`;
  contract documentation updated.

## Not run / limitations

- These focused pytest cases were **not run** in this task. No full suite, root
  functional run, Docker build, solver invocation, CLI/HTTP/UI path, or
  production-readiness claim. R2 remains unaccepted.

---

# Integration execution ledger — M3 tracking metadata consistency fix

Date: 2026-12-13. Metadata-only fix in the plan-v10 serializer and the motion
reader; no solver, FK, numerical value, archive rewrite or default-model change.

## Completed

- `control_archive.py`: `metrics_json` now sets
  `solved_in_this_repository = bool(computed)` (previously always `False`, also
  for `origin="computed_control"`), adds
  `solver_executed_by_serializer = False` by construction, and exposes the
  standard top-level tracking aliases `position_rmse_mm`, `position_max_mm`,
  `position_p95_mm`, `orientation_rmse_rad`, `orientation_max_rad` as exact
  copies of the existing `archived_fk` values. `archived_fk`, `imported=False`
  semantics, physical/task unverified flags and explicit prefix lineage are
  unchanged.
- `synthesis/motion.py`: old v10 plans whose `metrics_json` carries the values
  only inside `archived_fk` are normalised on read to the same top-level
  aliases; values are copied verbatim, nothing is estimated and the nested
  provenance is preserved. Current `render`/`ScenePlanMotion` consumers keep
  reading `tracking_metrics.position_rmse_mm`.
- Narrow metadata assertions updated in
  `tests/unit_tests/retarget/test_control_archive.py` (imported origin) and
  `tests/unit_tests/reconstruction/test_motion.py` (legacy `archived_fk`
  normalisation).

## Not run / limitations

- Assertions were added but pytest was **not run** in this task (compile and diff
  checks only). No full suite, root functional run, Docker build, solver
  invocation or new numeric measurement.

---

# Integration execution ledger — M0.2

Date: 2026-12-13. Branch: `codex/integrate-experimental-pipeline`.
Plan: [experimental pipeline integration](2026-12-13-experimental-pipeline-integration-plan.md).
The overall plan is **not complete**; this ledger records one task only.
No algorithm work was done; the default model is unchanged.

## Completed (review pending)

- **M0.2 — pin rendering inputs and working-source snapshots before the
  pixel-path refactor.**
  `viki/benchmark/fixtures/shadow-control-20261203.json` grew from 55 to 134
  entries. The 55 pre-existing entries were verified first (real Docker CLI,
  exit 0, 55/55 ok) and are byte-identical afterwards; the archived acceptance
  thresholds and lineage block are unchanged. Only the closing `]` line of the
  `files` array moved, because entries were appended.
- **Renderer mesh inputs (54).** Every `metadata.mesh_inputs` entry of
  `data/rig_stack_full_20261203/renderer.json` was mapped from
  `/app/<path>` to the repository-relative `<path>` by stripping only the
  literal `/app/` prefix (absolute or `..`-containing results rejected), then
  verified with the public `viki verify-fixture` command (exit 0, 54/54 ok).
  Each descriptor entry keeps the renderer's declaration and the original
  `/app/...` string as `renderer_path`.
- **Full-camera layers (8 + 8).** The eight
  `data/rig_stack_full_20261203/<camera>/inputs/layers.json` were pinned only
  after the `source_rgb_sha256` each of them declares matched the source RGB
  file; those eight RGB videos are pinned in the same batch (8/8 ok). Camera
  ids in `layers.json` were cross-checked against the directory name.
- **Working-source snapshots (9).** Exact git blobs from commit `da4f06f`
  were written under
  `data/integration_baselines/shadow-control-20261203/sources/<origin path>`
  (local, gitignored, not committed): `scripts/prepare_fixed_camera_layers.py`,
  `prepare_rig_stack.py`, `refine_rig_backgrounds.py`,
  `prepare_full_rig_stack.py`, `rig_stack_common.py`,
  `render_verified_rig_stack.py` and `viki/synthesis/warp_mesh.py`,
  `warp_kernels.py`, `robot_layers.py`. Each snapshot is refused when a
  differing file already exists (none did); the four earlier snapshots were
  left untouched. The descriptor records `origin_path`, `origin_commit:
  da4f06f`, the snapshot digest and the reason.
- **Ledger/protocol metadata.** `metadata.m0_2_extension` records the entry
  counts (55 → 134, +54 mesh, +8 layers, +8 source RGB, +9 snapshots), the
  verification protocol actually executed, and an explicit `unverified` list.
- **Model weight hashes (current local only).**
  `metadata.local_model_weights` records
  `models/reconstruction/sam2.1_hiera_small.pt` →
  `6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38` and
  `models/reconstruction/big-lama-v0.1.0.pt` →
  `7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c`,
  flagged `integrity_pin_only: true` and `historical_weight_usage: unverified`.
  This pin is **not** evidence that the archived SAM/LaMa inference used the
  same bytes; that would need an archived run declaring the same digest.

## Unverified / remaining limitations

- **Historical weight usage is unverified.** No archived run was found that
  independently declares either current digest, so no such claim is made.
- **No repeatability tolerance is declared** for the renderer or any optimizer,
  and no mismatching hash was blessed — mismatches would have aborted the
  append.
- **Per-frame mask trees are not expanded** in this descriptor; dense mask
  pinning is left to durable import manifests.
- The descriptor verifies the current local archive only; it does not show the
  files are re-generatable from the source data.
- No full test suite, no pytest and no build were run for this task; only the
  real Docker CLI `verify-fixture` runs, a descriptor diff check and
  `git diff --check`.

## Verification (executed)

- Pre-edit baseline: `docker compose --profile tools run --rm cli
  verify-fixture viki/benchmark/fixtures/shadow-control-20261203.json --root
  /app` → **exit 0, ok true, 55 files, 0 errors**.
- Renderer mesh inputs (temporary manifest built from `renderer.json`, deleted
  afterwards) → **exit 0, ok true, 54 files, 0 errors**.
- Source RGB (temporary manifest from the eight `layers.json`
  declarations) → **exit 0, ok true, 8 files, 0 errors**.
- Extended descriptor → **exit 0, ok true, 134 files, 0 errors**.
- `git diff` of the descriptor: the first 55 entries compare equal to `HEAD`
  in Python, `explicit_thresholds` and `lineage` compare equal, and the only
  removed line is the `files` array closing bracket.

## Shared exact action-clock video encoding

`viki/synthesis/video.py` now owns the verified VFR encode recipe that
`scripts/render_verified_rig_stack.py` used inline; the script's `encode()` is
a thin compatibility wrapper. `encode_action_video` refuses an existing
output, encodes into an intermediate temporary sibling, remuxes that stream
with `-c:v copy` plus
`setts=duration=if(eq(N,<last index>),<hold>,DURATION)` so only the terminal
packet carries the requested hold, validates the remuxed file with
`expected_last_duration_us=<hold>`, and publishes by atomic hard link.
`validate_action_video` decodes every frame and matches exact integer PTS. The
check uses an explicit `settb=1/1000000` filter timebase with `-copyts`, so a
container offset cannot disappear, and reads packet timebase/PTS/duration from
a stream-copy `framecrc` rather than ffprobe. Packet count is reported
separately from decoded frame count. Action stamps are validated by the shared
`strict_int64_vector` (no flattening, no unsigned wrap) and then by exact
Python-integer span and adjacency comparisons, so an int64-span overflow is
rejected before any `np.diff`. The final packet duration is reported in
microseconds (ticks x timebase x 1e6, not seconds) and a requested hold is
converted as `Fraction(us, 1_000_000) / timebase` into exact ticks.

Measured on this archive: the manifest asks for a 33333 µs final hold, but
ffmpeg 6.1.1 and imageio-ffmpeg's 7.0.2 both leave the last packet duration at
1 µs through the concat demuxer. That is why a fresh encode is remuxed with the
`setts` filter and validated against the requested hold; the legacy archived
outputs still measure 1 µs and stay inspectable through the opt-in
`expected_last_duration_us`. The eleven 831-frame videos
in `data/rig_stack_full_20261203/` decode with exact action PTS and time origin
0; a dropped frame, a bumped stamp and a `-output_ts_offset 0.5` copy are
rejected. No pytest suite and no build were run for this task.

# Integration execution ledger — Task 30 (articulated names)

The overall plan is **not complete**; this ledger records one task only.

## Completed

`contracts.py`, `synthesis/motion.py`, `synthesis/recipes.py` and the synthesis
README now preserve articulated link names and the source-action mapping through
the named export. The focused test `tests/unit_tests/synthesis/test_motion_names.py`
covers the name and action-map paths.

## Verification (root, actual archive)

- Root verified **R1**: the full **831x30** archive exports with **all 10
  candidate arrays exact** against the golden reference, **425.675 s**.
- Named export: `anatomical-continuation-r1`, run
  `20261213T131855-1c13af680d05`.
- Full video, root actual acceptance: **11 old videos decode at exact 831 PTS**
  and the **new 4-frame VFR holds 44444 µs correct**.

No pytest, Docker build or full suite was run for this task; root performed the
actual motion readback afterwards, no extras.

# Integration execution ledger — M5b (shared CAD/material loading)

The overall plan is **not complete**; this ledger records one task only.

## Completed

CAD, material and primitive parsing moved verbatim out of
`MeshLayerRenderer.__init__` into the public
`viki.synthesis.meshes.load_visual_geometry(visuals, *, models_dir='models',
mesh_root=None, material_overrides=())`, returning `(geometry, mesh_inputs)`.
The geometry tuples are the same 7-tuples in the same order with the same
dtypes, triangle UVs, texture arrays, material-override rule, scale/normal
transform, placement transform and mesh-input ordering. Two explicit checks
were added ahead of parsing: a path that is not a regular file raises
`missing robot mesh` (previously the Open3D read failed further downstream) and
the existing `escapes model root` traversal guard is kept. Open3D is imported
lazily inside the loader only.

`MeshLayerRenderer` now calls the loader and keeps its own Open3D import plus
the CPU ray grids (`rays`, `shadow_rays`) and `RaycastingScene`. The Warp batch
`scripts/render_verified_rig_stack.py` calls the loader directly for robot and
supplied object meshes, so it no longer builds a `MeshLayerRenderer` (and no
longer allocates CPU rays) to reach the same geometry. `load_visual_geometry` is
exported from `viki/synthesis/__init__.py`.

Testing is **not run** for this task (the user requested no full suites and no
focused test run). `tests/unit_tests/synthesis/test_meshes.py` is committed but
unexecuted; it is therefore not evidence.

## Unverified / remaining

- Numerical reproduction (arrays/hashes and CUDA frames) must be checked
  against the preserved original loader
  `data/integration_baselines/shadow-control-20261203/sources/viki/synthesis/robot_layers.py`
  (snapshot untouched) by the actual root rendering run.
- No CUDA render, Docker build, pytest suite or video encode was run here.
- Primitive creation, normal recomputation and material parsing are only
  as correct as the copied code: no new geometry semantics are claimed.

## Photographic recipe ledger — root pending

The photographic batch recipe contracts, `viki/synthesis/photographic.py` and
the public exports are committed without execution here (no tests, no
acceptance script run). Root must still perform the actual save/load of the
**8 recorded backgrounds** end to end and report the result. The untracked
draft acceptance script was moved out of the repository to
`/tmp/viki-goose-accept-photographic-draft.py`; no new experimental script is
added in its place.

## M6a — neutral queue relocation and GPU lease ledger (unverified)

Pure relocation, no new operations or lanes.

- The disk queue implementation moved **unchanged** from
  `viki/synthesis/jobs.py` to the neutral `viki/jobs.py` as
  `OfflineJobStore`. `viki/synthesis/jobs.py` keeps `SceneJobStore` as a
  compatibility alias, and `viki.synthesis.SceneJobStore` is the same class
  object. Queue semantics, job schema, worker lock, heartbeat and
  `SCENE_JOBS_DIR` paths are untouched, so existing direct workers and the
  `scene-worker` Compose service keep coordinating. The neutral module imports
  no server code.
- The GPU lease moved to `viki/resources.py` as `GPULease` / `gpu_lease` /
  `scene_gpu_lease` / `exclusive_scene_gpu`. It is reentrant **on the same
  thread only** via a thread-local depth counter, and process/thread exclusive
  via a non-blocking `flock` on `SCENE_JOBS_DIR/.gpu-task.lock` (same path as
  before). A blocked acquisition raises the existing "another scene GPU task is
  running" `RuntimeError`; every exit path including `BaseException` resets the
  depth and releases the lock. `viki/reconstruction/resources.py` re-exports the
  neutral names and still owns the lazy `recover_compile_lock` torch helper.
- `segment_episode_sam2` now takes the same lease for its GPU body (lazy import
  from `viki.resources`), so a direct SAM 2 run cannot overlap a scene job. Mask
  tracking already went through `exclusive_scene_gpu`; it is now the same
  implementation. Its same-thread nested dispatch is exactly what the
  reentrancy rule covers.

Testing is **not run** for this task. `tests/unit_tests/test_resources.py`
(nested same-thread, different-thread blocked, cross-process blocked, release
after `BaseException`) and `tests/unit_tests/test_jobs_relocation.py` (alias
identity, no `viki.server` import in `viki/jobs.py`) are committed unexecuted
and are therefore not evidence. Root must still verify the legacy scene-job API
and real two-process lease contention/reentrancy.

## M6c — offline CPU/GPU lanes ledger (unverified)

First M6c commit, no new production stages.

- `OfflineJobStore.submit_operation(ep, kind, config, **options)` builds the
  canonical request through `viki.workflows.normalize_operation` (public
  validate/factory, pinned input SHA-256, pinned upstream runs, dependency
  versions, fingerprint) and only then atomically enqueues it. The lane comes
  from the operation registry (`request["lane"]`), not from a caller guess.
- `work(lane=...)`: `lane="cpu"` takes `.cpu-worker.lock` and heartbeats
  `cpu-worker.json` without importing torch or probing CUDA; `lane="gpu"` keeps
  `.worker.lock`/`worker.json` and reports GPU capabilities; `lane=None` keeps
  the previous all-lane worker so the legacy `SceneJobStore.work(once=True)`
  API still runs both kinds. Legacy payloads infer their lane from the registry
  with a fixed fallback. Pending jobs are FIFO within a lane; concurrent cancel
  and enqueue stay serialized by `.state.lock`.
- One dispatcher: canonical jobs call `execute_operation` (which re-normalizes
  and rejects stale/altered requests before admitting a run); legacy payloads
  keep their existing direct stage dispatch through the same function.
- Startup reconciliation only inspects the worker's own lane. A `running` job
  whose stored `progress.run_id`/manifest is `done` and whose manifest outputs
  all exist is marked `done`; anything unproven is marked `interrupted` (a
  still-`running` stage manifest is also rewritten to `interrupted`). No finish
  is guessed from elapsed time.
- `retry(job_id)` only accepts `interrupted`/`error`/`cancelled`; it writes a
  new job with a new ID and `attempt_from`, copying the original config and, for
  canonical jobs, the exact pinned request (including the input run ID), so an
  active-plan switch cannot alter a queued attempt. Nothing is overwritten.

Not implemented in this commit: the run-registration completion/cancel hook,
RAM/thread admission between lanes, and renderer encoding progress. Those are
the planned follow-up commits. `tests/unit_tests/reconstruction/test_jobs_lanes.py`
(lane filter, separate locks, retry rules, pinned request identity, own-lane
reconcile) is committed **unexecuted** and is not evidence. Root must run the
process-level checks.

## M6c — completion/cancel hook follow-up (unverified)

Small follow-up to the lanes commit, still no new operation kinds.

- `viki.runs` gains optional local `execution_hooks(on_run_created,
  before_complete)` (a context-local `ExecutionHooks`, not serialized into any
  request). `Run.__init__` calls `on_run_created` after the manifest is first
  saved and merges its returned metadata (the worker writes `job_id` there, so
  restart reconciliation works even for stages that never call `report`). The
  worker stores the first created run ID on the job for the same reason.
- `Run.complete` calls `before_complete` before touching outputs. The job
  worker uses it as an atomic gate under `.state.lock`: if cancel was requested
  first it raises `KeyboardInterrupt` (job becomes `cancelled`, the stage marks
  its run `interrupted`, and no accepted output exists); otherwise it sets
  `finalizing`.
- `OfflineJobStore.cancel` refuses while `finalizing` with a clear
  `ValueError("cannot cancel: completion in progress")` and leaves the job
  state/cancel flag untouched — no false cancellation of an accepted run. A
  cancel that lands before finalizing still wins. The trailing
  `progress(stage="done")` no longer cancels a job that already entered
  finalization.
- Reconciliation now also reads the worker-stored `run_id`, verifies a manifest
  `job_id` match when present, and only promotes a running job to `done` when
  the manifest is `done` and every recorded output exists.
- `retry` drops the previous attempt's `run_id`.

Still out of scope here: RAM/thread admission between lanes and renderer
encoding progress. The new focused assertions in
`tests/unit_tests/reconstruction/test_jobs_lanes.py` (cancel after finalizing
refused, cancel before completion accepted, retry drops run identity) are
committed **unexecuted** and are not evidence.

## M6c — verified reconcile and scoped completion gate (root-review fix, unverified)

- `_confirmed_run` no longer stats `entry["path"]` relative to the CWD. It
  accepts a finished job only when `freshness(ep, stage, run_id) == "current"`
  (manifest fingerprint, source archive, inputs *and outputs* re-hashed).
  Canonical jobs require the manifest `job_id` to equal the job ID; a legacy
  manifest without `job_id` is accepted only for a `viki_scene_job_v1` job
  whose proven `progress.run_id` names that exact run. Retarget promotion also
  requires the expected named output plan to resolve to that run. Otherwise the
  job stays `interrupted`; checkpoints are never deleted.
- If the crash happened before the run ID reached the job file, recovery scans
  only the job's expected stage directory for a manifest carrying this job's
  ID.
- `Run.__init__` merges hook metadata (`job_id`) into `Run.value` **before** the
  first manifest save, so an abrupt kill cannot leave an unassociated running
  manifest. `on_run_created` records stage→run references and only the job's
  expected primary stage claims the job's `run_id`.
- `before_complete` moved after input/upstream/output verification, immediately
  before `state="done"`. Only the expected primary stage sets `finalizing`
  (cancel is then clearly refused); intermediate runs still reject a pending
  cancel but do not block a later cancellation of remaining work. A successful
  cancel still raises before any `done` state, so no accepted run survives it.
- `retry` also drops the per-stage `runs` references of the failed attempt.

No job/request schema or algorithm change. `tests/unit_tests/...` unchanged, not
run; root process kill/restart/cancel checks remain the evidence.

## M6c3 — two-lane resource admission (unverified)

- `viki/job_resources.py` is the neutral home for conservative per-kind hints
  (RAM_MB / THREADS). They understate rather than claim measurements: e.g.
  `scene_train` 20 GiB, SAM whole-video kinds 16 GiB, `camera_plate` 3 GiB,
  retarget 2 GiB, photographic render 1 GiB.
- `ResourceAdmission` keeps `.resource-reservations.json` under
  `.resource.lock`, keyed `lane → worker_id → {kind, ram_mb, threads}`. A claim
  sums both lanes' promises, subtracts them conservatively from
  `min(/proc MemAvailable, cgroup limit − current)` and from the configured
  lane thread cap, and keeps `OFFLINE_BUDGET_HEADROOM_MB` free. An oversized or
  blocked job is left `queued` with a job `waiting` reason (and the budget
  snapshot); it never starts blind.
- The GPU worker acquires the common `scene_gpu_lease` **before** the claim. A
  direct CLI/render holding that lease leaves the job queued with a "GPU lease
  busy" reason, not an error; nested stage leases stay same-thread reentrant.
- Stale reservations are not timed out: the active lane drops foreign worker
  IDs (it holds that lane's OS worker lock); the other lane is dropped only
  after this process takes its OS worker lock, proving no owner. A crashed
  worker's reservation is therefore reconciled by the next claim in its lane.
  Release runs in `finally`, covering cancel and error.
- `health()` and the heartbeat expose `budgets` and queued `waiting` reasons.
- New tracked defaults: `OFFLINE_BUDGET_HEADROOM_MB=4096`,
  `OFFLINE_BUDGET_CPU_THREADS=12`, `OFFLINE_BUDGET_GPU_THREADS=8` (config
  annotations added). The local user file is untouched; missing keys fall back
  to these defaults in code. No server-side budget math.

Tests in `tests/unit_tests/reconstruction/test_job_resources.py` (hints, lane
separation, oversize reason, thread cap, crashed-worker reconcile) are
committed **unexecuted** and are not evidence. Root must run the real two-lane
contention/release/crash checks under a low budget.

## M6c3 — resource accounting fix (root-review, unverified)

- Host and container checks are now separate. Admission reserves against
  `MemAvailable - OFFLINE_BUDGET_HEADROOM_MB - promised_ram` (host headroom is
  never subtracted from the container budget), while the **total** expected
  working set (`promised_ram + job hint`) is compared with the cgroup **total**
  limit, not its remaining bytes. Both diagnostics (`host_available_mb`,
  `cgroup_limit_mb`, promised RAM, headroom) appear in the snapshot/health and
  in waiting reasons. A 16 GiB SAM/restore job is no longer permanently blocked
  by a 20 GB container's remaining memory after Torch base RSS.
- Request-scaled hints: `background_restore` uses the backend
  (`lama`/`migan` 3 GiB, `flux_klein` 16 GiB); `mask_track` scales from the
  pinned `source:timestamps` frame count (4 frames → 3 GiB, ~831 → 16 GiB,
  16 MiB/frame, pure JSON, no SDK); `scene_train`/`scene_eval` estimate from the
  pinned `scene.json` observation count (2 GiB base + 8 MiB/observation), so
  ordinary sampled stages no longer always reserve 20 GiB. Unknown shapes keep
  the conservative table fallback and a clear waiting reason.
  `job_hint(kind)` remains the compatibility fallback; `job_hint(kind, job)`
  uses the request.
- Optional `OFFLINE_JOB_RAM_OVERRIDES_MB` (default `{}`) takes precedence;
  keys must be kinds and values positive integers.
- Threads are checked per lane against that lane's cap, and the combined
  promise against the explicit `OFFLINE_BUDGET_TOTAL_THREADS` (new default 12).
  A 4-thread CPU job plus an 8-thread GPU job now fits the global budget.

New tracked defaults: `OFFLINE_BUDGET_TOTAL_THREADS=12`,
`OFFLINE_JOB_RAM_OVERRIDES_MB={}`; matching config annotations. The user file
is untouched. Focused tests updated/added (container total limit, backend and
frame scaling) are committed **unexecuted** and are not evidence.
