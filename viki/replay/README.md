# viki.replay — optional offline dry-run

`viki replay <episode>` copies `plan.h5` into `replay.h5` and checks numeric
validity and available joint limits. It is an explicit compatibility tool;
`viki run` ends after retarget and optional object-relative tracks. The web
interface has no Replay tab or `/api/replay` route.

Only the `dryrun` driver remains. A valid result is `dry-run`, never a task
success verdict. MuJoCo execution lives separately in `experiments/`.

| File | Role |
|---|---|
| `driver.py` | Echo planned joint values and gripper commands (scalar opening or articulated matrix) |
| `screen.py` | Reject non-finite/empty inputs; check position/speed limits against the archived assembly |
| `run.py` | Check approach + demonstration, archive demonstrated frames |

## Archive schema ledger

| plan schema | `replay.h5` | keys | gripper |
|---|---|---|---|
| v9 and older | schema 1 | `contracts.REPLAY_KEYS` unchanged | scalar normalised opening in `[0, 1]` |
| v10 (articulated) | schema 2 (`viki_replay_hdf5_v2`) | `contracts.REPLAY_V10_KEYS` | full `(T, 6 + 24)` command matrix |

Schema 2 preserves `command_matrix` (arm columns first, then the named hand
columns) with the plan's exact dtype, values and order, plus `command_names_json`
and both split views `arm_command` / `hand_command`, the exact `timestamps`
(int64 microseconds, **authoritative**), `source_timestamps_us` and
`source_frame_indices`. `dt` is kept only as a legacy advisory nominal rate: no
uniform frame interval is invented (`dt_semantics` says so in the file).

Everything stays an offline copy: `copies_of_plan=True`, `controller_residual`
is NaN, `resolve_attempts=0`, `physical_unverified=True`. The accepted kinematic
report is copied from the plan's provenance (`kinematic_report_json`,
`kinematic_report_source`); replay runs no FK, no IK and no physics and repeats
none of those claims.

## Limit checks

Position checks cover every column (approach rows included) against the named
limits of the URDF assembly archived in the plan (`gripper_description`). No
`robot_descriptions` download and no default Robotiq/Hand gripper is consulted.
Speed is measured from the plan's real action intervals, demonstrated frames
only — the approach has no action clock and is reported as unchecked rather than
timed with `dt`. Limits that cannot be read are `unknown`/`partial` in
`joint_limit_check` / `speed_limit_check`, never a silent pass.

The approach usually has no arm rows; when `q_approach` is present it is held
with the first articulated row for all 24 hand channels, as the scalar path
holds the first opening. The archive still contains demonstrated frames only,
matching the human observation/annotation frames used by export.

The optional partial LeRobot writer refuses articulated (multi-channel) plans
and non-uniform action clocks with an explanation; the default trajectory
export needs only a completed plan and copies the full command matrix.

`viki replay <episode> --plan <name-or-run-id>` selects a calculation explicitly;
the default is the selected plan. New `replay.h5` files and their completion
status belong to that plan, and the dry-run writes its own provenance manifest.
Known stale plans are rejected. Switching plans cannot reuse another plan's
dry-run verdict.
