# viki.export — datasets

**Stage 6** · retargeted episodes → a dataset · paper §3.9

Two writers, for two different needs.

| | `export_trajectories` (default) | `export_dataset` |
|---|---|---|
| output | self-contained `.npz` bundle + manifest | LeRobot dataset |
| dependencies | numpy only | optional `viki[export]` → `lerobot`, torch |
| camera video | no | yes |
| requires explicit offline dry-run + labels | no | yes |
| intended for | replaying, inspecting, converting, shipping | policy training |

```bash
viki export <episode>... --out data/datasets/pick            # trajectory bundle
viki export <episode>... --out data/pick --format lerobot    # LeRobot
```

## Trajectory bundle

```
<out>/dataset.json                    manifest: schema, units, frames, provenance, index
<out>/episodes/<id>/trajectory.npz    the arrays
<out>/episodes/<id>/meta.json         that episode's provenance
<out>/episodes/<id>/object_models.npz optional completed scene-perception sidecar
<out>/episodes/<id>/object_relative.npz optional post-IK object-relative tracks
```

The whole stage is written into one unique sibling temporary directory and
published by a single atomic rename. An existing output directory is
refused, never overwritten, and a cancelled or failed export publishes no
partial bundle. Requests pin the scoped meta view (`labels`, `task`,
`demonstrator`, `calibration_preset`), `cln.npz`, the status snapshot
(excluding the export stage itself) and any optional `object_models` /
`object_relative` / `replay` sidecar that will be consumed, so an edit
between enqueue and execution rejects the request instead of exporting
stale labels.

Units are metres, radians, seconds and microseconds. Poses are in the
**calibration** frame (ChArUco board origin) unless the key ends `_rig`, and the
manifest says so rather than leaving it to be assumed.

Bundle schema v6 copies the complete articulated command rather than dropping
it. `gripper_command (T, C)`, `source_timestamps_us (T,)` and
`source_frame_indices (T,)` are copied verbatim when the plan declares them;
`joint_names` and `gripper_command_names` are written as unicode arrays
(`allow_pickle=False`) and repeated in metadata. `timestamps` remains the
original action clock. v10 is validated as a whole: missing source clock,
missing command, missing names, duplicate names, or a names/columns mismatch
rejects that episode instead of silently exporting a partial articulation.
Legacy plans without these fields stay exportable; their metadata declares the
optional blocks unavailable and does not invent commands or timestamps.

Commands are **sampled joint-position setpoints at the action timestamps**:
row `t` is held from `timestamps[t]` until `timestamps[t+1]`, and the final row
is terminal. A later row is not a fixed `1/30 s` action; derivatives use the
actual relative timestamps. Units are recorded per block: `q` and articulated
Shadow `gripper_command` are radians, scalar `gripper_opening` is normalised
only when the plan declares a scalar gripper, and is NaN/unavailable for an
articulated hand. No Robotiq opening is fabricated for Shadow.

The human track is copied only when the plan explicitly names `hand_fit` or
`landmarks`; for v10 it is sampled at `source_frame_indices`. An
`imported_control` plan never falls back to the recording landmarks, because
they are not the source of the imported command; its metadata records
`human_track.status = unavailable`. Legacy plans without `source_pose` keep the
old landmark copy but declare provenance `unknown`.

Bundle schema v5 retains v4's `segment`, `object_model`, and `object_relative`
provenance in episode metadata and copies their optional sidecars only when
their stages are complete.

V5 adds the selected `plan_run_id`, `export_run_id`, per-stage provenance states,
and `provenance/` with upstream run manifests and Python source snapshots.
`--plan <name-or-run-id>` / `plan_id=` chooses a particular calculation;
otherwise each episode's selected plan is used. Only that plan's dry-run and
object-relative sidecars can be included. Known stale plans are skipped with
their reasons; an all-rejected export fails with those reasons. Old plans
without a manifest remain exportable with provenance `unknown`.

Export records its own per-episode run manifest. Original recordings, external
model weights, URDFs and meshes are referenced by hashes, not bundled. Those
inputs must be retained separately to repeat the computation.

`object_relative.npz` has one per-frame transform for each tracked object:
`T_object_hand`, `T_object_target_tcp`, and `T_object_achieved_tcp`. It also
contains object IDs/labels, `relative_valid`, tracking confidence, rotation
information, contact flags, and gripper opening. The transforms are estimates
from the saved object poses, regardless of whether cube-aware IK was
run; a symmetric cube's yaw is not independently verified. Invalid hand rows are NaN in the hand and
target transforms and must not become policy examples.

| array | what |
|---|---|
| `q`, `joint_velocity`, `joint_acceleration` | robot joint trajectory, rad |
| `joint_names` | `(nq,)` unicode array, `q` column order |
| `gripper_command` | `(T, C)` articulated hand/wrist command, copied verbatim |
| `gripper_command_names` | `(C,)` unicode array, `gripper_command` column order |
| `source_timestamps_us`, `source_frame_indices` | v10 only: recording clock and frame per action row |
| `q_approach` | home → first frame, not per-frame |
| `gripper_opening`, `gripper_opening_m`, `gripper_joint_position` | normalised command, URDF pad-centre gap in plan v9 (linear nominal width in older plans), drive joint |
| `target_position_calibration`, `target_rotation_calibration` | commanded tool pose |
| `achieved_position_calibration`, `achieved_rotation_calibration` | forward kinematics |
| `position_error_m`, `orientation_error_rad` | tracking error |
| `omega` | per-frame evidence weight used by the IK |
| `hand_position_rig`, `hand_rotation_rig`, `hand_valid` | the human pose the plan came from |
| `hand_observed_mask`, `hand_pose_supported` | which frames were measured rather than filled |
| `timestamps` | host monotonic µs |

### What this version does not guarantee

**No simulation success is required.** The bundle contains geometric plans,
and an episode need not have a dry-run, label or rating. The manifest says
this in `screening`, and every episode's `meta.json` records what actually ran —
`replay_run`, `replay_verdict`, `labelled`, `outcome_rated`. A consumer should
not mistake a dry-run for a manipulation success verdict.

An episode qualifies when retarget has produced a readable `plan.h5`. One
unreadable episode is skipped and listed in the manifest's `skipped`, never
fatal to the rest.

## RGB assets (optional)

```bash
viki export <episode> --out data/datasets/pick --synthesis-run <scene_render run ID>
```

`export_trajectories(..., synthesis_run_id=...)` (and `export_episode`) admit RGB
only from one **completed, current** `scene_render` run that was produced from
exactly the pinned plan run and the same `plan.h5` bytes; every command, name,
action/source clock and source-frame index must equal the plan archive, else the
export rejects the request. Render inputs are pinned through the same workflow
normalizer, so a stale or foreign render cannot be attached silently.

Assets are copied byte-for-byte into `episodes/<id>/rgb/` (`<camera>.mp4`,
`cameras.json`, optional `object_motion.npz` copied as the whole archive with
its `timestamps_us` kept as the exact **source recording** clock (not the
retimed action clock), `source_timestamps_us` verified against the render's
source clock and `source_frame_indices` against the render's frame map; rows
reach the action clock only through that exact index map — no resampling) and each video is re-decoded by the
public action-video validator: origin 0, exact integer action PTS, terminal hold
from the render manifest, and the actual frame count. Videos are never re-encoded
or re-timed. The numpy `.npz` stays loadable with `allow_pickle=False` and needs
no torch; RGB reading is the caller's independent decoder choice.

Episode metadata records the render run, plan SHA-256, renderer profile/hashes,
camera calibration pointers (`cameras.json` K/T_world_camera/dimensions), background
provenance (`reserved_camera_demo`, `source_rgb_used`,
per-camera `reserved_camera_demo` / `independent_heldout_evaluation` / source-RGB
SHA / depth policy and valid fraction, an aggregate summary that names only
cameras that really declare reserved demo use), provided object-pose policy, and the
unverified physical/grasp state (`synthesis_ready: false`). The photographic
background uses the rig's reserved demonstration RGB, so these assets are **not**
an independent held-out evaluation, and the label outcome remains a human label,
not a robot success verdict.

## LeRobot dataset

Eligibility is the stricter one: `retarget` and the explicit offline dry-run
(`viki replay <episode>`) have run, the dry-run
verdict is not `reject`, `outcome` is not `bad`, and the task string is
non-empty. Frame schema and stub status are unchanged from before:
`annotation.object_relative` is a shape-correct placeholder until
`prepare.represent` produces a real object track — see
`docs/object_centric_decision.md` for why it does not yet.
