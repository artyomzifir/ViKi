# `viki.retarget` — calibrated poses to a robot plan

The PoC consumes the hand landmarks and palm orientation in `cln.npz` and writes one self-contained
`plan.h5`. The frame boundary is explicit:

- Local `cln.npz` has `coordinate_frame == "rig"` (reference-camera rig);
- HO-Cap episodes explicitly retain `coordinate_frame == "hocap_tag_1"`; the retarget input is already in the published tag_1 world frame, so its input-to-plan transform is identity and the plan keeps `hocap_tag_1`. This path is selected only when episode metadata has `source: hocap` and `hocap_world_frame: tag_1`. It does not relabel HO-Cap as a local rig or reuse a local Kinect anchor;
- For the offline HO-Cap trajectory benchmark, pass `--approach-sec 0`: the synthetic path from robot home to the first human pose is not part of the recorded demonstration and its safety is not established by the benchmark. The recorded trajectory still undergoes joint, velocity, tabletop and self-collision checks;
- `--velocity-limit-scale 2` is an offline diagnostic override: it doubles the URDF joint-speed bounds inside IK and archives both the scale and the margin against the unscaled URDF. Plans with a scale above 1 are not UR10 hardware-ready and must not be counted as physical-feasibility results;
- `--hand-to-ee-rpy-deg R P Y` overrides the fixed palm-to-TCP rotation for a named experiment; the HO-Cap left-hand clips require checking this mapping rather than applying the right-hand calibration blindly;
- protected V1 artifacts labelled `robot_base` are recognised as the historical
  metadata bug they are; their arrays still take this same rig-frame path;
- the episode's `raw/world_anchor.json:T_world_display` maps rig coordinates to
  the installed calibration base;
- `RETARGET_ROBOT_BASE_POSITION = [x,y,z]` is the robot origin in that frame;
- `RETARGET_ROBOT_BASE_RPY_DEG = [roll,pitch,yaw]` rotates the robot base in
  that frame (extrinsic XYZ degrees); the Retarget tab exposes both vectors;
- cube-aware grasp is the default for the UR10/Robotiq configuration. It
  conditions targets on the tracked manipulated object and two fitted side
  planes. Hand-only IK remains available with `viki retarget --no-object-grasp`
  or by clearing the Retarget-tab checkbox. After retarget,
  `viki object-relative <episode>` writes a diagnostic relative trajectory.

## Articulated method configuration

`ArticulatedRetargetConfig` (`viki.contracts`) is the immutable pre-solve
configuration for the two articulated methods. Required fields are `method`,
`assembly_urdf`, `fitting_urdf` and `base_position` (XYZ world metres);
`base_rpy_deg` defaults to zeros. Optional inputs are `object_tracks_path`
(native episode tracks when `None`, and then `object_pose_provenance` is
required), `object_ids`, `min_object_confidence` (default `0.5`), the three
`prefix_*` fields and `initial_q` (exactly 8 entries).

- `shadow-verified-continuation-v1` requires all of `prefix_control`,
  `prefix_report` and a 64-hex `prefix_sha256`, and rejects `initial_q`.
- `shadow-anatomical-object-v1` is prefix-free: the prefix fields are forbidden;
  `initial_q` is meaningful only here.

`config_from_articulated_options(mapping)` rejects unknown JSON keys, missing
required fields, booleans in numeric fields, wrong shapes and non-finite values.
Relative file paths are lexically normalised against the workspace root derived
from the module location (`/app` inside Docker), never the process CWD, so CLI
and HTTP resolve the same file. Construction performs no filesystem writes and
loads no SDK/GPU code. Solver weights and clearance thresholds are not
configurable here; they remain code-owned by each method.

`list_retarget_methods()` / `retarget_method_info(name)` expose the registry:
legacy `default` (unchanged existing behaviour) and both articulated methods as
`experimental`, CPU lane. R2 was accepted only procedurally: the original
prefix-free path passed all 831 frames (RMS 0.729 mm, max 4.051 mm), while the
second 828-frame participant numerically failed tracking and clearance; both
articulated methods therefore remain experimental. See
[`../../docs/2026-12-13-integration-acceptance.md`](../../docs/2026-12-13-integration-acceptance.md).

## Named plans and calculation history

Every `retarget_episode(..., plan_id="name")` writes a new
`intermediates/runs/retarget/<run_id>/plan.h5`, with a manifest and per-plan
status. The default name is `<robot>-<gripper>`. Reusing a name appends a revision;
it never overwrites an earlier plan. Only a successful calculation becomes the
selected plan. `plans.json` holds name histories and the selected run ID.

```bash
docker compose run --rm cli retarget <episode> --robot ur10 --no-object-grasp --plan ur10-control
docker compose run --rm cli retarget <episode> --robot ur5 --no-object-grasp --plan ur5-control
docker compose run --rm cli plans <episode>
docker compose run --rm cli plans <episode> --select ur10-control
docker compose run --rm cli export <episode> --plan ur5-control --out data/exports/ur5
```

Public `list_plans(ep)`, `select_plan(ep, name_or_run_id)` and
`plan_episode(ep, name_or_run_id, require_current=True)` provide the same selection
to Python callers. The returned `Episode` shares raw/perception inputs and scopes
`plan_h5`, `replay_h5`, and `object_relative_npz` to that calculation.
The root paths are relative compatibility symlinks to the selected plan. On the
first named calculation an existing root plan and its sidecars are preserved
under the `legacy` name, with unknown provenance.

The manifest hashes CLN, the applicable world anchor/object tracks, consumed
URDFs and meshes; it retains effective retarget settings, metrics and upstream
run references. Known stale plans remain inspectable but cannot be used for
export, dry-run or new object-relative tracks. A code/environment change
prevents automatic reuse in `viki run`; it does not invalidate a preserved
historical result solely for being computed by an older implementation.

## Parallel offline constraint checking

`trajectory_constraint_margins(..., workers=N)` keeps the exact joint, velocity, floor and mesh-collision checks. For `N>1` it partitions independent frames across forked CPU processes, each with private mutable Pinocchio data; `workers=1` retains the original serial path. This is for offline Unix/Linux callers, not a threaded web worker. The Tesollo 190-frame experiment defaults to up to 8 processes and accepts `--constraint-workers N`; use `1` for a serial reference. CUDA is not used for these exact hpp-fcl mesh distances.

## Validated multi-joint command timing

`viki.retarget.timing` is the canonical retiming path for saved arm and hand
commands. `experiments/shadow_timing.py` is a compatibility re-export only, so
existing experiment imports and the required retarget path share one
implementation.

```python
from viki.retarget.timing import retime_commands, command_velocity_margin
action_times_us, margin = retime_commands(source_times_us, commands, limits)
```

`retime_commands` validates before converting: timestamps must be strict
integers in increasing order, `commands` a finite `(N, D)` array and `limits`
positive, finite and one per command column. Each segment keeps its original
source duration as the minimum, but is stretched to
`ceil(1.02 * max_d(|Δq_d| / limit_d) * 1e6)` microseconds, retaining the 1.02
velocity reserve. The margin is computed from each actual segment `Δt` over
**all** channels, not a nominal frame rate. Int64 duration and span overflow are
rejected rather than wrapped. `command_velocity_margin(action_times_us, commands,
limits)` performs the same validation independently and returns the minimum
speed reserve.

`viki.contracts.CommandTimeline` carries the explicit source→action mapping:
`source_timestamps_us`, `action_timestamps_us` and `source_frame_indices`.
All are aligned, non-empty, strictly increasing int64 arrays (frame indices also
non-negative), validated in `__post_init__` and stored as immutable copies.
Retiming changes action times only; source timestamps and frame indices remain
the recording clock.

## Experimental object-aware cube grasp

### HO-Cap single-object side-grasp pilot

An explicit `--object-grasp --object-track-path <object_models.npz> --object-id N`
selects an experimental, non-default rigid-track planner instead of the local
40-mm-cube planner. It accepts only an aligned `hocap_tag_1` prepared trajectory
and a selected object with a complete, confident track. It infers approach,
lift, placement and withdrawal from the hand/object tracks, estimates the
object's cross-section at the human grasp height, chooses the side or top jaw
orientation closest to the observed tool pose, holds a constant
URDF-calibrated pad separation during carry, and follows an object-fixed
grasp point. Ambiguous transfers and objects wider than the gripper fail
closed. No local `world_anchor.json` is used or relabelled for this mode.

`--object-contact-overlap-mm N` (0–12, default 6) is an opt-in tuning
parameter for this explicit-track mode only. It subtracts `N` millimetres
from the observed object cross-section when inverting the URDF pad-centre
opening; it does not specify a contact force or guarantee a physical overlap.
The one-scene MuJoCo sensitivity check found that 4 mm raised peak lift
slightly but all tested gaps still lost the object. See the dated pilot report.

The mode is a one-scene geometric pilot, not a generic object-grasp policy.
The HO-Cap object models currently use supplied oracle instance masks and a
first-frame reference-pose alignment; they do not provide independent absolute
object pose. For explicit tracked-object mode, IK treats every tracked object
as an oriented box enclosing its canonical point cloud. The robot collision
bodies avoid all boxes except that Robotiq geometry may contact the selected
object during close/carry/release. From the start of closing through the start
of release, a box rigidly attached to the TCP also avoids all *other* tracked
boxes. These are hard, per-frame signed-distance QP barriers with a 5 mm
model clearance. Missing or low-confidence tracks fail
closed, and an infeasible path produces no plan. The boxes are cloud-derived
proxies, not official meshes: incomplete clouds, registration error, between-frame
motion, unmodelled humans and real contact remain outside the guarantee. The
solver does not invent a new path around an obstacle; if the recorded object
path itself collides, it must deviate from the target or reject it. Independent
IK clips stitched later are **not** jointly collision-checked at the seams.
The local cube mode still uses its older object-grasp heuristic, not these
tracked-scene barriers. Grasp force and simulator contact are not modelled;
a converged IK plan alone does not demonstrate a physical grasp. See
`docs/2026-10-14-hocap-object-grasp-pilot.md` for the controlled A/B protocol.

`viki retarget <episode>` (cube-aware by default) requires prepared
`cln.npz`, `raw/world_anchor.json`, and a current `object_models.npz` with
exactly one `manipulated_object` aligned to the hand frames. The Retarget tab
disables incomplete episodes and the API rejects the entire selection before
queueing if any episode is unready. Scene extraction is a separate CUDA stage;
clicking Retarget does not run it. The planner also requires a substantial
transfer, contact spanning the pickup and placement, and two well-supported
perpendicular side planes in the static canonical cloud. Missing or ambiguous
evidence raises an error; it never silently falls back to hand-only IK.

The planner infers approach, close, carry, release and retreat intervals from
the object translation and proximity-contact track. In the v3 grasp mode it
pre-aligns the jaws to the selected cube faces, keeps them fully open during
approach, and starts closing only after the task point is close to the cube.
If it cannot reach the cube early enough to close before lift, it rejects the
episode instead of executing an edge-first pickup. It commands a pad-centre
separation of the cube edge minus 2 mm during carry, then opens fully after
placement. The target TCP position during carry follows
the observed object translation with a fixed pickup offset; the local Robotiq
jaw axis is aligned horizontally to one supported side-plane normal and its
tool axis points downward. The closest of the two face pairs to the observed
human approach is used. Orientation is held from first contact through carry
rather than following the known-unreliable per-frame object rotation. Ordinary
joint, floor and self-collision constraints still apply. Phase bounds, the
pre-alignment/closing frames, and the selected plane normals are saved in the
plan metrics and displayed in the Retarget tab.
On release the target holds its horizontal position and rises 60 mm while the
jaws open, then stays above the target cube until it has moved laterally clear.
This avoids sweeping the right distal phalanx through the green support in the
five-scene MuJoCo pilot; it is a cube-specific heuristic, not an object
collision constraint. The batch driver rejects plans exceeding 20 mm overall
position RMSE, 15 mm pickup-to-release RMSE or 20 mm pickup-to-release p95,
even if numerical optimisation says "converged". A large error confined to
the later retreat is reported but is not mistaken for a failed grasp.

The opening command is inverted through the attached gripper's URDF
contact-panel geometry. For Robotiq 2F-85, a naive normalised "38 mm" command
places the pad centres about 48 mm apart; the object mode instead commands the
joint value that actually makes their modelled separation 38 mm. Plan v9
records that URDF-derived separation in `gripper_opening_m` (v8 recorded the
linear nominal command width). Export schema v4 carries it unchanged.

This is an **offline geometric experiment**, not a force/contact controller.
The width is a position command, not measured clamp force; the model may be
larger than the nominal cube, the phase/contact detection is heuristic, and
neither object collision nor simulation success is checked. The tabletop
half-space does not avoid collisions with objects or people. The mode is
enabled by default for the current cube-transfer setup and supports only
Robotiq 2F-85 for now. Other tasks must explicitly opt out until their object
models and grasp policy are supported. See
`docs/2026-10-06-cube-object-grasp.md` for the earlier geometric pilot and
`experiments/2026-10-09-status.md` for the separate MuJoCo contact pilot. The
simulator's phase-limited pressure offset is not encoded in `plan.h5` and does
not establish a calibrated physical grasp force.

For the default two-finger semantics, target position is
`(thumb_tip + index_tip) / 2`, target orientation is the stable palm frame, and
gripper opening is the filtered thumb/index gap. Thus position, orientation and
opening remain separate signals instead of deriving an unstable orientation
from a fingertip line near closure. `wrist` remains an explicit legacy position
anchor in the UI.

`T_calibration,TCP = T_calibration,rig · T_rig,target · T_target,TCP`, after which
positions and orientations are transformed by the full robot-base SE(3) pose
for IK. The anchor is applied exactly once. No scale, recenter, reflection, or
implicit MediaPipe-to-robot transform exists in this stage.

Orientation is part of the default objective. A provisional fixed UR10
embodiment rotation `T_target,TCP` is stored explicitly in configuration rather
than treating the palm and URDF `wrist_3_link` axes as identical.  The v0.0.2
default is the provisional top-side correspondence
`[4.325, 15.45, -47.922]` degrees, derived by applying a local-X half-turn to
the previous provisional mapping and then checking it on recorded UR10 scenes.
This is a local palm-to-tool mapping, not a fixed world orientation, and remains
editable until it is replaced by a physical hand-to-tool calibration.

The batch trajectory is initialised and regularised around the selected robot's
registered `home_q` by default (`reference_policy=robot_home`).  This biases the
solve toward the upper-workspace IK branch and selected that branch throughout
some, but not all, measured UR10 scenes.  `zero` remains available for
explicit experiments. Every plan records the policy and reference vector, plus
wrist-above-target and tool-axis-hemisphere diagnostics; the later approach
still starts from the robot's registered hardware home in either policy.

For the HO-Cap hand-only batch, `--reference-policy zero` is explicit and the
synthetic home approach is disabled. On two complete episodes this avoided a
bad joint branch that produced hundreds of millimetres of error with the
`robot_home` reference; it does not change the local-capture default or
establish safe motion from hardware home. The HO-Cap batch also selects an
explicit palm-to-TCP rotation from single-hand episode metadata (left/right).
See `docs/2026-10-14-hocap-retarget-full-smoke.md` for measured A/B results.

## Imported control archive (plan v10)

`control_archive.control_plan_archive(control, *, urdf_path, coordinate_frame,
source_metadata)` serializes an **already saved and externally checked**
control into a standard plan dictionary. It is a serializer only: no IK, no
optimisation, no sequential baseline, no default Robotiq seed/template, and no
new success claim. `solver_status` is `imported_control`,
`hardware_ready`/`physical_success` stay false, and the inherited check
residuals are labelled `imported_control` rather than a solve result.

The input mapping follows the saved control layout (`commands (T,D)`,
`joint_names (D,)`, action `timestamps`, recording `source_timestamps`,
`base_position`/`base_rpy_deg`, `target_positions`/`target_rotations` **in the
robot base frame**, and the imported `position_error_m`/
`orientation_error_rad`). Validation is explicit: aligned finite arrays, a
unique declared name set that is exactly the six `normalize_robot("ur10")`
joints plus all 24 declared Shadow hand/wrist coordinates, proper SO(3) target
rotations, both clocks through `viki.contracts.CommandTimeline`, and an
existing vendor `.urdf`. `source_metadata` carries caller provenance (URDF and
mesh hashes) and may not override structural plan fields.

`origin` selects the archived provenance and defaults to `imported_control`,
which keeps the inherited external validation and `solver_status`
`imported_control`. `origin='computed_control'` is the framewise-solver path:
it requires the accepted `validation_report` from
`validate_articulated_commands` for **these exact arrays**, compared through
`validation.control_fingerprint`. The report must show velocity, all-joint
position limits, floor, self-collision and pose checks passed. A missing,
failed, foreign or stale-by-one-value report is refused; the serializer never
falls back to the imported label. The computed plan records
`solver_status='framewise_complete'`, the checked constraints and the nested
report, while optimizer convergence, task success and physics stay unverified.
The imported path refuses a `validation_report` rather than mislabel itself.

**Command dtype.** This saved-control profile requires `commands` to already
be `float32` (the format of the real candidate fixture and of the future
solver writer). A `float64` matrix is rejected with a clear error instead of
being silently downcast, so archived FK, targets and fingerprint describe
exactly the checked values. Geometry stays `float64`, clocks `int64`, v9
writers are untouched.

`PinocchioKinematics` is used inside `viki.retarget` (with lazy robotics
imports) to archive FK placements, link points, visual descriptors and the
achieved `rh_palm` pose for the passed complete vendor URDF. Arm and hand
columns are split **by name**; `q` uses the UR10 joint order, `gripper_command`
keeps the control's declared hand order, and both orders are recorded as JSON
name lists. Targets are converted from the robot base into the declared world
frame exactly once through the saved base transform; `target_position_robot`
keeps the input unchanged. The archived `position_error_m`/
`orientation_error_rad` are recomputed from the archived FK (kinematics only),
while the imported residuals are preserved per frame under
`metrics_json.imported_control`. Joint derivatives use `np.gradient` against
the actual relative action timestamps, not a median `dt`.

**Mount provenance and archived precision.** `adapter_translation_m`/
`adapter_rpy_deg` are the vendor fixed chain `tool0 -> rh_forearm`, resolved
from the passed URDF by the shared `retarget.urdf_frames.fixed_link_transform`
(the same resolver the Shadow assembly uses); a URDF without that fixed chain
is refused instead of archiving a zero adapter. In v10, archived world/robot
poses and errors (`robot_joint_placements_calibration`,
`link_positions_calibration`, `target_*`/`achieved_*_calibration`,
`target_position_robot`, `position_error_m`, `orientation_error_rad`) keep
their float64 FK values; `q`/`gripper_command`/derivatives stay float32 and
clocks int64. The v10 `T_calibration_rig` is an identity **placeholder**, not a
measured alignment: `config_json`/`metrics_json` declare
`rig_alignment_available = false`, and `synthesis.load_plan_motion` refuses a
v10 `calibration_base -> rig` conversion unless a plan explicitly declares the
alignment available (same-world loads and legacy v9 rules are unchanged).

Scalar jaw opening (`gripper_opening`, `gripper_opening_m`,
`gripper_joint_position`) and `omega` are NaN, `gripper_closed` is all false,
and the `scalar_opening` metrics entry says the articulated command matrix is
authoritative. The sequential baseline is archived as unavailable (empty
arrays plus a `metrics_json.sequential_baseline` reason); no baseline is
invented. `PLAN_V10_KEYS = (*PLAN_KEYS, "source_timestamps_us",
"source_frame_indices")` is additive: existing v9 writers keep writing v9, and
a v10 plan keeps `timestamps` as the action clock with the recording clock and
frame indices alongside.

### Importing a verified control as a named plan

`import_control.import_control_episode(ep, *, control_path, report_path,
urdf_path, plan_id, expected_control_sha256, human_pose_source='unknown')`
validates every input **before** creating a run: plan ID, file existence and
suffixes, the caller's control SHA-256, `report.accepted_kinematic_control`,
the report's named world frame, `report.source_sha256` against `ep.cln_npz`,
report/control frame counts and the control's `source_timestamps` against the
`cln.npz` clock, and every available `report.source_inputs` hash. The vendor
URDF's visual/collision meshes must resolve, and their hashes are pinned with
the control, report and URDF. Any mismatch or missing file refuses the import
before a run directory exists.

On success it serializes through `control_plan_archive` (no IK, no new solve,
default model unchanged), writes an immutable schema-v10 `plan.h5`
(`viki_plan_hdf5_v10`), completes the run, and only then registers the named
plan. `source_metadata` keeps the report, control, URDF/mesh and CLN hashes and
marks the report as inherited external evidence: `freshly_certified_in_this_
repository: false`, `physical_success: false`. `human_pose_source` is
`unknown` (default), `hand_fit` or `landmarks`; explicitly declared hand/landmark
sources become `source_pose`, while `unknown` stays `imported_control` and is
never silently relabelled `hand_fit`. No seed plan, Robotiq template or
unrelated named plan is required, so an isolated episode holding the identical
`cln.npz` can be the import target. CLI:
`viki import-control <episode> --control <npz> --report <json> --urdf <urdf>
--plan <name> --sha256 <expected> [--human-pose-source ...]`.

## Interchangeable grippers

The physical gripper is a second URDF appended after a user-defined adapter at
the arm's mount frame (`tool0` for UR robots). Retarget tracks a declared task
point on the gripper, not the flange or wrist frame. The two transform chains are
deliberately independent:

- human target frame → desired gripper TCP is the task correspondence;
- robot flange → adapter → gripper TCP is the installed hardware geometry.

For the PoC, `GripperAdapter` is implemented by `CylinderGripperAdapter`.
The user supplies flange→gripper-base XYZ in millimetres, RPY in degrees, and
cylinder radius. Cylinder length is the norm of XYZ, so its visual and collision
geometry exactly spans the offset; zero XYZ means direct mounting. This is not
claimed to be manufacturing CAD and contributes no mass/inertia yet. A future
adapter-mesh implementation can satisfy the same abstraction.
The shipped Robotiq PoC default is `[0, 0, 11] mm`, now represented by the
cylinder instead of the old invisible transform.

For Robotiq 2F-85, the vendor `robotiq_arg2f_tcp` is fixed at 174 mm on the
tool axis, beyond the physical fingers. ViKi uses it only for orientation. The
tracked position is the dynamic midpoint of the two rubber-panel centres from
the distal-phalanx frames (130.3 mm at full opening before the adapter). This
point follows the four-bar linkage as the jaw command changes, so the target
trajectory is rendered and optimised where the object is actually clamped.

There are deliberately two gripper abstractions:

- `viki.gripper.LinearGripper` converts the observed human pinch distance into
  a filtered normalised opening (`0=closed`, `1=open`); the old binary model is
  retained only for reproducible V1 artifacts;
- `viki.retarget.grippers.ToolGripperConfig` maps that command to a particular
  URDF master joint, jaw opening, mount transform, TCP and collision geometry.

The physical gripper model rate-limits opening using the selected tool's jaw
speed before mapping it to the URDF master joint. This also turns old binary
artifacts into a finite-duration motion instead of a one-frame jump. It keeps
the dataset/controller contract independent of the installed tool.
The current physical registry is:

| Key | Model | State |
| --- | --- | --- |
| `robotiq_2f85` | Robotiq 2F-85 | working default; BSD-2 URDF, mimic linkage, 85 mm opening, 150 mm/s rate limit |
| `robotiq_2f140` | Robotiq 2F-140 | supported; pinned official BSD-3 source/Xacro, mimic linkage and vendor contact frames |
| `schunk_wsg50` | SCHUNK WSG-50 | registered; third-party URDF licence/source audit pending |
| `smc_mhz2_16d` | SMC MHZ2-16D | registered; manufacturer CAD found, redistributable URDF pending |
| `smc_mhz2_20d` | SMC MHZ2-20D | registered; manufacturer CAD found, redistributable URDF pending |

Unavailable entries are visible but disabled in the Retarget selector. They fail
before IK with an explicit reason instead of silently substituting approximate
geometry. Adding an audited model only requires filling its registry contract;
the append, passive-joint, solver, archive, API and viewer paths are shared.

## Solver

`solver.solve_trajectory` optimises the full `q[0:T]` trajectory. Every
Gauss–Newton iteration builds one sparse QP with:

- confidence-weighted Huber SE(3) tracking. `RETARGET_HUBER_DELTA` is measured
  in the weighted six-dimensional residual norm, so position and orientation
  outliers are intentionally robustified as one bad pose observation;
- velocity, acceleration and neutral-posture regularisation;
- fixed Tikhonov damping of each Gauss–Newton QP (the retained configuration
  key is `RETARGET_LM_DAMPING`; this is not adaptive Levenberg–Marquardt);
- hard joint and velocity limits;
- a hard tabletop half-space (`z >= RETARGET_TABLE_PLANE_Z_M`, default `0 m` in the calibration frame) for the lowest support point
  of every movable URDF collision body (arm, adapter and gripper), plus both
  gripper contact centres. Mesh support vertices and primitive dimensions are
  evaluated at the current rotation, with a feasibility-preserving backtracking
  check after every non-linear step. The fixed pedestal is excluded because it
  defines the mounting plane and cannot be changed by IK. The plane is
  transformed into robot coordinates, so the configured plane stays fixed even
  when the base rotates. This is an infinite horizontal plane, not a finite
  tabletop mesh; set its height from the episode geometry before retargeting;
- linearised Pink self-collision barriers from URDF collision geometry.

UR continuous joints are optimised as physical joint angles (`nv`), not as
Pinocchio's internal `[cos(q), sin(q)]` configuration embedding. OSQP solves
the sparse trajectory problem.

## Output and scene

`plan.h5` schema v9 contains arm-only `q`, the base position/RPY, target position anchor and
adapter parameters, the generic `(T,D)` continuous
`gripper_command`, normalised/metre opening, physical master-joint position,
desired and achieved TCP poses, errors, joint derivatives, solver/config
metadata, and URDF-derived body origins plus parent edges for every frame. The
metrics include a per-term objective breakdown and exact joint, velocity,
floor and collision margins over the approach plus demonstration.

For paper comparisons, `RETARGET_SEQUENTIAL_BASELINE` (or the matching UI/CLI
option) additionally runs causal frame-wise IK with warm starts, followed by a
7/2 Savitzky–Golay filter over `q`. It uses the same targets, model, gripper and
weights. Its trajectory, per-frame errors, objective breakdown and post-filter
constraint margins are archived, but it is never sent to replay; post-hoc
smoothing is allowed to expose exactly the feasibility failures being measured.
The Retarget scene shows this optional path in violet. The
Retarget tab uses that geometry in the shared Three.js scene and colours the
tool separately. Rig-space cloud/input layers receive the display anchor;
calibration-space desired TCP, achieved TCP, arm and gripper do not receive it a
second time.

`Gripper` owns the command-vector contract. `LinearGripper` produces one
`opening` dimension; an anthropomorphic implementation can add actuator
dimensions without changing retarget orchestration or the plan container.

## Articulated Shadow Hand experiment

`viki retarget-shadow EP --seed-plan UR10_SEED --plan ur10-shadow` consumes a
full fitted right-hand trajectory and an independently archived UR10 arm seed.
It assembles supplied Shadow vendor assets and UR10 under a content-addressed
safe mesh root, records hashes/notices and jointly solves 6 arm + 20 finger +
2 wrist coordinates. It archives all 24 Shadow hand/wrist commands (THJ3 and LFJ5 remain neutral) and
every visual placement. Human joint angles are a per-frame soft prior; hard
joint/velocity/floor/configured-self-collision constraints can adjust them.
The seed must have exactly matching timestamps and current provenance.

The current assembly retains the vendor forearm, both wrist joints and their
limits. The local vendor UR10 reference supplies the attachment, transferred
through the shared wrist-link frame so different `flange` axes are respected.
In neutral this places the palm at tool-relative `[0, .010, .25901]` m with
180-degree roll around tool Z. This is a nominal reference, not measured rig
calibration or a complete CAD certificate for its adapter. The earlier
palm-only 55 mm assembly is rejected by the new photographic renderer.

The experimental production mapping still uses 20 fitted human angles with
URDF limit clipping and holds THJ3/LFJ5 neutral; wrist angles have a soft neutral
prior. A forward/backward velocity projection supplies only a feasible initial
guess. This mapping does not reproduce the earlier anatomical/object-relative
G10_2 experiment, whose frozen commands are tested separately in
[the regression audit](../../docs/2026-12-02-fixed-camera-removal-composition.md#retarget-regression-audit-2026-12-03).
The full-episode path is not an
object-conditioned force/contact grasp. Its metrics retain clipping, arm
self-collision/floor/joint/velocity margins and `hardware_ready=false`.
Two-jaw width and single-joint diagnostic fields are NaN because they do not
describe an articulated hand; the named joint command matrix is authoritative.

The Shadow path uses opt-in parallel exact collision sweeps (8 CPU processes with
private Pinocchio data). It keeps the same meshes and pair-selection policy.
A 96-frame diagnostic on this machine measured 6.28 s serial versus 1.04 s
parallel; maximum distance-result difference was 0.71 µm and Jacobian difference
6.7e-16, reflecting FCL query cache precision. Final feasibility is rechecked
serially with the repository's existing per-unit tolerances. Other retarget
paths retain their default serial execution; `retarget --collision-workers N`
opts an offline run into the same process-based sweeps.

Each accepted Shadow iterate is saved in `solver_state.npz`. `--resume-run`
uses a completed, failed or interrupted calculation as a warm start after
checking input hashes, joint names and timestamps. It starts a new calculation;
this is not a continuation of OSQP internal state. The current Shadow experiment
requests 1 mm internal floor/collision optimization buffers, with the original
physical tolerances retained in the final serial check. Default solver buffers
remain zero for other retarget paths.

`--coarse-stride N` optionally proposes a keyframe initialization. Its interpolated
trajectory is checked at all original frames and accepted only if feasible and
better under the full energy. The final solve still includes every frame.

Convergence uses the proposed QP step before nonlinear backtracking. A rejected
large step is `stalled`, not `converged`. A completed, feasible plan can still
track poorly: consult palm/TCP RMS and the
[full-episode validation](../../docs/2026-11-23-full-rig-shadow-validation.md).

## Object-relative palm targets

`viki.retarget.object_relative_palm_targets(hand, *, object_poses_world,
object_ids, object_timestamps_us, object_valid, coordinate_frame,
profile=OBJECT_LIFT_RELATIVE_V1)` returns `(positions_world, rotations_world,
carry_mask, phases)` for the objects the caller explicitly selects. The
`hand` argument is a public `HandGeometryTrack`; its palm pose initializes the
targets and stays untouched.

The arithmetic is the archived full control's, unchanged, and lives in the
immutable registered profile `object-lift-relative-v1`:

- lift threshold: object world `z` above the median of the **first 15 frames**
  plus `0.01 m`;
- exactly one contiguous lifted group of at least **20 frames**; static,
  jittery or double-lift tracks raise instead of receiving a guessed window;
- blend window: **19 approach frames** before `lift_start` and **25 release
  frames** after `lift_end`, clipped to the recording;
- palm anchor frozen at `lift_start` in the object frame, then blended with a
  linear position weight and an exact `Rotation`/`Slerp` between the human and
  the object-relative rotation.

All profile constants are **frame counts, not seconds**, because sampling is
not guaranteed uniform; timestamps are integer microseconds and the object
clock must equal the hand clock exactly. Object and hand frames must share the
named `coordinate_frame`. Selected objects must be valid in every frame, their
transforms must be proper rigid `4x4` matrices, and IDs must be non-empty and
unique.

The function applies **no** `HUMAN_FROM_SHADOW` axis matrix and **no** robot
base: conversion into an embodiment belongs to the solver. It also overrides no
frozen prefix; the archived control's own `HUMAN_FROM_SHADOW` and
`calibration_to_robot`/`calibration_rotation_to_robot` steps (and its frozen
prefix overwrite) stay outside this extraction, so reproducing the archive
requires the caller to apply them in the same order.

## Framewise constrained palm solve

`viki.retarget.framewise` is the numerical loop extracted from the archived
full-Shadow control, exported as
`solve_framewise_targets(kinematics, target_positions, target_rotations, *,
initial_q, frozen_prefix_q=None, profile=..., report=None, checkpoint=None)`.
The caller supplies the existing mutable `PinocchioKinematics` and already
constructed world-frame targets; the module loads no URDF, reads no data and
does not retime or certify the whole path.

The immutable registered profile `shadow-framewise-v1` keeps the old objective
exactly: pose position weight `100`, rotation `10`, floor reserve `0.003 m`
weight `1000`, collision reserve `0.00001 m` weight `2000`, temporal prior
`0.02`, `max_nfev=100` and bounds inset `1e-7`. Each frame first solves the
smooth branch without the collision term, measures the exact mesh clearance,
and reruns the constrained branch from the prior only if that clearance is
below the reserve. The saved row is `float32`, and that rounded value is the
next frame's temporal prior.

A non-empty `frozen_prefix_q` is stored as saved `float32` rows and never
solved; its last row becomes the next prior and `set_frame` always receives the
original full frame index. Without a prefix, frame 0 starts from `initial_q`.
Returned `diagnostics` has one entry per solved frame, separating optimizer
`success/status/nfev` from exact floor/collision margins and palm tracking
errors. `report(diagnostic)` and `checkpoint(frame, q_rows)` are optional and
their exceptions propagate; whole-path acceptance and retiming remain outside
this helper.

## Bounded clearance refinement

`viki.retarget.refinement` is the flagged-frame loop of
`scripts/refine_full_shadow_clearance.py`, exported as
`refine_clearance_frames(kinematics, q, target_positions, target_rotations, *,
frames, frozen_prefix_frames=0, report=None, profile=...)`. The caller supplies
the mutable `PinocchioKinematics` and the current best path; `set_frame` always
receives the original full frame index, and only the requested frames are
re-solved, in ascending order.

The immutable registered profile `shadow-clearance-refinement-v1` keeps the
archived solve: pose position `100`, rotation `10`, temporal prior `0.02` to the
previous saved row, hard inequalities `floor - 0.003` and
`collision - 0.00001` on the exact linearisations, SLSQP bounds inset `1e-7`,
`maxiter=100`, `ftol=1e-12`. The candidate is stored as `float32` **before**
the postcheck, and its exact margins and palm error must satisfy
`floor/collision >= 0` and `<= 0.0015 m / 1 deg`, exactly the archived local
refinement; otherwise the call raises instead of keeping the row.

Rows before `frozen_prefix_frames` are never solved and are returned bitwise;
duplicate, non-integer, out-of-range, frame-0 and frozen-prefix frames are
refused. The ledger reports optimizer `success`/message separately from the
measured margins and errors. A refined row is not an accepted whole path: the
caller must revalidate every state and retime the adjacent segments.

`tests/unit_tests/retarget/test_refinement.py` fixes the objective, bounds,
guards, float32 cast and prior chain. It was authored with the extraction and
is executed by root.

## Saved articulated-command validation

`viki.retarget.validation` exports
`validate_articulated_commands(kinematics, commands, *, active_indices,
timestamps, speed_limits, position_limits, target_positions, target_rotations,
carry_mask, profile=...)`, returning `(report, traces)`. It checks an already
saved full `(N, D)` command matrix without solving, retiming or writing files.

The active `q` row is derived from the checked, unique `active_indices` (their
length must equal `kinematics.nq`); the caller cannot pass a second, potentially
divergent `q`. The public `command_velocity_margin` is used over **all** `D`
channels and actual segment durations, and `position_limits` cover **all** `D`
joints. Every saved state is measured with `set_frame(i)`: exact floor and
self-collision margins from the caller's kinematics plus palm position and
rotation residuals against the supplied rigid targets.

The immutable registered profile `shadow-kinematic-validation-v1` freezes the
acceptance policy: margin tolerance `1e-7`, all-state position max `0.02 m`,
carry position `0.0015 m`, carry orientation `1 deg`, and a reported self
clearance policy of `0.001 m`. The enforceable self clearance is the one
configured on the caller's kinematics. Floor acceptance is a non-negative
signed margin; the solver's `0.003 m` reserve is not reported as an achieved
guarantee. Empty or non-finite floor/collision results fail rather than pass.

A numerical failure returns `accepted_kinematic_control=False` with finite
per-frame error/floor/collision traces and offending frame or segment indices;
malformed shapes, clocks, limits, rotations or profiles raise. The check covers
sampled saved states and command segments only and explicitly reports task,
contact, swept-volume and physics as unverified.

`report['control_fingerprint']` is `control_fingerprint(commands, timestamps,
target_positions, target_rotations)`: a deterministic SHA-256 over canonical
little-endian `float64`/`int64` arrays including dtype, shape and row-major
bytes. `float32` commands and their `float64` upcast agree; any changed value,
shape or clock changes the digest. A serializer that writes a computed
control compares it and refuses a mismatch.

`tests/unit_tests/retarget/test_validation.py` was authored with this
extraction; it was not run by Goose.
