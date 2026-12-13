"""
viki.export.trajectory
----------------------
Pipeline stage 6a: retargeted episodes -> a self-contained trajectory bundle.

This is the export that does not need a policy-training framework. It writes
the robot joint trajectory, the commanded and achieved tool pose, the gripper
command, the human hand pose it came from, and the per-frame evidence weight,
in plain ``.npz`` with a JSON manifest. numpy only — no torch, no ``lerobot``,
no parquet.

It exists because the LeRobot exporter cannot run at all without those optional
dependencies, while the trajectories themselves are finished artifacts that a
consumer may legitimately want on their own: to inspect in a simulator,
to convert to some other dataset format, or simply to have a versioned
deliverable.

**Eligibility is deliberately weaker than the LeRobot path's.** An episode
qualifies here when retarget has produced a readable ``plan.h5``; whether an
offline dry-run or labelling was performed
is *recorded* per episode rather than used to reject it. The manifest states
plainly what was and was not checked, so a consumer is never misled about the
provenance of what they are holding.

Units are metres, radians, seconds and microseconds throughout, and the
coordinate frame of every pose is named in the manifest rather than assumed.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from viki.contracts import Episode, validate_command_timeline
from viki.episode import read_status, stage_done
from viki.labeling import load_labels
from viki.retarget import load_archive, plan_episode
from viki.runs import recording, stage_provenance, load_run, manifest_path, atomic_json, code_identity

logger = logging.getLogger(__name__)

SCHEMA = "viki_trajectory_bundle"
SCHEMA_VERSION = 6

#: Scoped meta view and status snapshot the bundle actually consumes.
_META_FIELDS = ("labels", "task", "demonstrator", "calibration_preset")
_STATUS_SELECTOR = {"json_fields": ["stages"],
                    "json_exclude": {"stages": ["export"]}}

#: Arrays copied verbatim from ``plan.h5``. Each is per-frame unless noted.
_PLAN_ARRAYS = (
    "timestamps",                       # (T,) host monotonic microseconds
    "q",                                # (T, nq) joint positions, rad
    "joint_velocity",                   # (T, nq) rad/s
    "joint_acceleration",               # (T, nq) rad/s^2
    "gripper_opening",                  # (T,) normalised 0 closed .. 1 open
    "gripper_opening_m",                # (T,) URDF pad-centre separation in plan v9, m
    "gripper_joint_position",           # (T,) drive joint, rad
    "gripper_command",                  # (T, C) named articulated hand/wrist columns
    "omega",                            # (T,) per-frame evidence weight
    "target_position_calibration",      # (T, 3) commanded tool point, m
    "target_rotation_calibration",      # (T, 3, 3)
    "achieved_position_calibration",    # (T, 3) forward kinematics, m
    "achieved_rotation_calibration",    # (T, 3, 3)
    "position_error_m",                 # (T,)
    "orientation_error_rad",            # (T,)
    "q_approach",                       # (A, nq) home -> first frame, not per-frame
)


def _plan_scalar(arc, key, default=None):
    return arc[key] if key in arc else default


def _declared_names(arc, key: str, label: str) -> list[str]:
    """Read an ordered JSON name list without guessing or truncating it."""
    raw = str(_plan_scalar(arc, key, "")).strip()
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"{label} must be a list of non-empty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{label} contains duplicate names")
    return value


def _command_semantics(source_clock: bool | None) -> dict:
    """Describe exactly how a command row may be interpreted."""
    return {
        "kind": "sampled_joint_position_setpoints",
        "arm": "q columns follow joint_names; values are joint positions",
        "hand": "gripper_command columns follow gripper_command_names; the scalar "
                "opening is not a substitute for articulated commands",
        "sample_clock": "row t is sampled at action timestamp timestamps[t] "
                        "(microseconds); original values are copied unchanged",
        "interval_semantics": "row t is held from timestamps[t] until "
                              "timestamps[t+1]",
        "terminal_semantics": "the final row is a terminal setpoint with no "
                              "following sample",
        "derivative_clock": "joint derivatives use the actual relative action "
                            "timestamps, not a nominal frame rate",
        "not_fixed_rate": "row t+1 is a later sample, not a fixed 1/30 s action",
        "source_clock": (
            "declared per episode; each episode's source_clock records whether "
            "source_timestamps_us/source_frame_indices are available"
            if source_clock is None else
            "source_timestamps_us is the recording clock and "
            "source_frame_indices maps each action row to its recording frame"
            if source_clock else
            "unavailable: this plan declares no recording clock or frame map"
        ),
    }


def _unit_block(record: dict, arrays: dict) -> dict:
    articulated = record["gripper_model"] == "shadow_hand_right"
    scalar_known = (
        not articulated and bool(record["gripper_model"])
        and "gripper_opening" in arrays
    )
    return {
        "q": "rad",
        "joint_velocity": "rad/s",
        "joint_acceleration": "rad/s^2",
        "gripper_command": (
            "rad, articulated Shadow hand/wrist joint positions"
            if articulated else
            "declared hand/wrist joint coordinates; units are unknown for this plan"
        ),
        "gripper_opening": (
            "unavailable (NaN): an articulated hand has no single scalar opening"
            if articulated else (
                "normalised, 0 closed .. 1 open" if scalar_known else
                "unknown: this plan declares no scalar gripper model"
            )
        ),
        "gripper_opening_m": (
            "unavailable (NaN)" if articulated else
            "m, pad-centre separation, when present"
        ),
        "gripper_joint_position": "rad" if not articulated else "unavailable (NaN)",
        "timestamps": "us (host monotonic action clock)",
        "source_timestamps_us": "us (recording clock)" if record["source_clock"]["available"]
                               else "unavailable",
        "source_frame_indices": "recording frame index"
                                if record["source_clock"]["available"] else "unavailable",
    }


def _episode_bundle(ep: Episode) -> tuple[dict, dict]:
    """One episode's arrays and its provenance record."""
    with load_archive(ep.plan_h5) as arc:
        arrays = {}
        for key in _PLAN_ARRAYS:
            if key in arc:
                arrays[key] = np.asarray(arc[key])
        joint_names = _declared_names(arc, "joint_names_json", "joint_names_json")
        hand_names = _declared_names(
            arc, "gripper_command_names_json", "gripper_command_names_json"
        )
        schema_version = int(_plan_scalar(arc, "schema_version", 0))
        has_source = "source_timestamps_us" in arc
        has_frames = "source_frame_indices" in arc
        record = {
            "robot": str(_plan_scalar(arc, "robot", "")),
            "robot_key": str(_plan_scalar(arc, "robot_key", "")),
            "ee_frame": str(_plan_scalar(arc, "ee_frame", "")),
            "gripper_model": str(_plan_scalar(arc, "gripper_model", "")),
            "coordinate_frame": str(_plan_scalar(arc, "coordinate_frame", "")),
            "target_position_anchor": str(_plan_scalar(arc, "target_position_anchor", "")),
            "fps": float(_plan_scalar(arc, "fps", 0.0)),
            "dt": float(_plan_scalar(arc, "dt", 0.0)),
            "solver_status": str(_plan_scalar(arc, "solver_status", "")),
            "plan_schema_version": schema_version,
            "joint_names": joint_names,
            "gripper_command_names": hand_names,
            "source_pose": str(_plan_scalar(arc, "source_pose", "")),
            "retarget_config": json.loads(str(_plan_scalar(arc, "config_json", "{}"))),
            "retarget_metrics": json.loads(str(_plan_scalar(arc, "metrics_json", "{}"))),
        }

        # v10 declares both clocks.  A half-declared timeline is malformed, not
        # an invitation to drop the articulation or invent a clock.
        if has_source != has_frames:
            missing = "source_frame_indices" if has_source else "source_timestamps_us"
            raise ValueError(f"plan declares one source clock vector but is missing {missing}")
        if schema_version >= 10 and not (has_source and has_frames):
            raise ValueError(
                "schema v10 plan is missing source_timestamps_us/source_frame_indices"
            )
        if has_source:
            source_raw = np.asarray(arc["source_timestamps_us"])
            frames_raw = np.asarray(arc["source_frame_indices"])
            # Validate the exact source->action correspondence before copying.
            validate_command_timeline(source_raw, arrays.get("timestamps", ()), frames_raw)
            arrays["source_timestamps_us"] = source_raw
            arrays["source_frame_indices"] = frames_raw
            record["source_clock"] = {
                "available": True,
                "source_timestamps_us": "recording clock, microseconds",
                "action_timestamps": "timestamps, microseconds, original values unchanged",
                "source_frame_indices": "recording frame for each action row",
            }
        else:
            record["source_clock"] = {
                "available": False,
                "source_timestamps_us": "unavailable",
                "source_frame_indices": "unavailable",
                "reason": "this plan predates schema v10 and declares no recording clock",
            }

        frames = int(len(arrays.get("timestamps", [])))
        q = arrays.get("q")
        command = arrays.get("gripper_command")
        if q is not None:
            if q.ndim != 2:
                raise ValueError("q must be a 2-D (T, nq) array")
            if frames and q.shape[0] != frames:
                raise ValueError("q row count does not match timestamps")
        if command is not None:
            if command.ndim != 2:
                raise ValueError("gripper_command must be a 2-D (T, C) array")
            if frames and command.shape[0] != frames:
                raise ValueError("gripper_command row count does not match timestamps")
        if joint_names and q is not None and len(joint_names) != q.shape[1]:
            raise ValueError(
                f"joint_names declares {len(joint_names)} columns but q has {q.shape[1]}"
            )
        if hand_names and command is not None and len(hand_names) != command.shape[1]:
            raise ValueError(
                "gripper_command_names declares "
                f"{len(hand_names)} columns but gripper_command has {command.shape[1]}"
            )
        if schema_version >= 10:
            if command is None:
                raise ValueError("schema v10 plan is missing gripper_command")
            if not hand_names:
                raise ValueError("schema v10 plan declares no gripper_command_names")
            if not joint_names:
                raise ValueError("schema v10 plan declares no joint_names")
        if joint_names:
            arrays["joint_names"] = np.asarray(joint_names, dtype=str)
        if hand_names:
            arrays["gripper_command_names"] = np.asarray(hand_names, dtype=str)
        record["units"] = _unit_block(record, arrays)
        record["command_semantics"] = _command_semantics(has_source)

    # The human trajectory the plan was derived from. Carried so the bundle can
    # be audited against its source without the episode directory.  It is only
    # copied when the plan names it; imported_control never falls back to the
    # recording landmarks, which are not the source of the imported command.
    record["human_track"] = {
        "status": "unavailable",
        "source_pose": record["source_pose"] or "unknown",
        "reason": "cln.npz is absent",
    }
    explicit = record["source_pose"] in {"hand_fit", "landmarks"}
    legacy = not record["source_pose"]
    if record["source_pose"] == "imported_control":
        record["human_track"] = {
            "status": "unavailable",
            "source_pose": "imported_control",
            "reason": "the imported command has no declared human pose source; "
                      "recording landmarks are not the source of this command and "
                      "are not copied as if they were",
            "provenance": "unknown",
        }
    elif record["source_pose"] not in {"hand_fit", "landmarks", ""}:
        record["human_track"] = {
            "status": "unavailable",
            "source_pose": record["source_pose"],
            "reason": "the plan names an unrecognized human pose source",
            "provenance": "unknown",
        }
    if explicit or legacy:
        if ep.cln_npz.exists():
            with np.load(ep.cln_npz, allow_pickle=False) as cln:
                if explicit:
                    p_key, r_key = (
                        ("hand_fit_positions", "hand_fit_rotations")
                        if record["source_pose"] == "hand_fit"
                        else ("positions", "rotations")
                    )
                    if record["source_pose"] == "hand_fit" and not {
                        p_key, r_key
                    }.issubset(cln.files):
                        raise ValueError("plan uses hand_fit but cln.npz has no hand_fit pose")
                    if record["source_pose"] == "landmarks" and not {
                        p_key, r_key
                    }.issubset(cln.files):
                        raise ValueError("plan uses landmarks but cln.npz has no landmark pose")
                else:
                    # Legacy plans without source_pose kept this behaviour.
                    p_key, r_key = "positions", "rotations"

                positions = np.asarray(cln[p_key], np.float32)
                rotations = np.asarray(cln[r_key], np.float32)
                valid = np.asarray(cln["valid"], bool)
                observed = (
                    np.asarray(cln["observed_mask"], bool)
                    if "observed_mask" in cln.files else None
                )
                supported = (
                    np.asarray(cln["geometry_support_mask"], bool)
                    if "geometry_support_mask" in cln.files else None
                )
                index = None
                if "source_frame_indices" in arrays:
                    index = np.asarray(arrays["source_frame_indices"], np.int64)
                    if np.any(index < 0) or np.any(index >= len(positions)):
                        raise ValueError(
                            "source_frame_indices fall outside cln.npz's recording frames"
                        )
                    positions = positions[index]
                    rotations = rotations[index]
                    valid = valid[index]
                    observed = observed[index] if observed is not None else None
                    supported = supported[index] if supported is not None else None
                arrays["hand_position_rig"] = positions
                arrays["hand_rotation_rig"] = rotations
                arrays["hand_valid"] = valid
                if observed is not None:
                    arrays["hand_observed_mask"] = observed
                if supported is not None:
                    arrays["hand_pose_supported"] = supported
                record["perception_profile"] = (
                    str(cln["perception_profile"]) if "perception_profile" in cln.files else ""
                )
                record["hand_pose_source"] = (
                    "hand_fit" if p_key.startswith("hand_fit") else "landmarks"
                )
                record["human_track"] = {
                    "status": "included",
                    "source_pose": record["hand_pose_source"],
                    "alignment": (
                        "sampled at source_frame_indices"
                        if index is not None else "legacy full-track copy"
                    ),
                    "provenance": (
                        record["hand_pose_source"] if explicit
                        else "unknown: legacy plan declares no source_pose; the "
                             "landmark track is copied as before and is not certified "
                             "as the command source"
                    ),
                }

    meta = json.loads(ep.meta_path.read_text()) if ep.meta_path.exists() else {}
    labels = load_labels(ep)
    status = read_status(ep)
    record.update({
        "plan_run_id": ep.plan_run_dir.name if ep.plan_run_dir else None,
        "provenance": {stage: stage_provenance(ep, stage)
                       for stage in ("extract", "prepare", "segment", "segment_lift",
                                     "object_model", "retarget", "object_relative", "replay")},
        "episode_id": ep.id,
        "task": labels.task.strip() or str(meta.get("task", "")),
        "hand": labels.hand,
        "outcome": labels.outcome,
        "demonstrator": meta.get("demonstrator", ""),
        "calibration_preset": meta.get("calibration_preset", ""),
        "frames": int(len(arrays.get("q", []))),
        # Stated, not enforced: this version exports unscreened trajectories.
        "screening": {
            "replay_run": bool(stage_done(ep, "replay")),
            "replay_verdict": status.get("stages", {}).get("replay", {}).get("verdict"),
            "labelled": bool(labels.task.strip()),
            "outcome_rated": labels.outcome != "unrated",
        },
        "scene_perception": {
            "segment_run": bool(stage_done(ep, "segment")),
            "object_model_run": bool(stage_done(ep, "object_model")),
            "object_model_included": bool(
                stage_done(ep, "object_model") and ep.object_models_npz.is_file()
            ),
            "object_model_stage": status.get("stages", {}).get("object_model"),
            "object_relative_run": bool(stage_done(ep, "object_relative")),
            "object_relative_included": bool(
                stage_done(ep, "object_relative") and ep.object_relative_npz.is_file()
            ),
            "object_relative_stage": status.get("stages", {}).get("object_relative"),
        },
    })
    # The bundle is a plain numpy artifact: no pickled object arrays, so every
    # consumer can load it with allow_pickle=False and no torch/lerobot.
    for key, value in arrays.items():
        if np.asarray(value).dtype.hasobject:
            raise ValueError(f"array {key!r} would require pickle; refusing to publish it")
    return arrays, record


def export_trajectories(
    episode_ids: list[str | Path],
    out_dir: str | Path,
    *,
    name: str | None = None,
    plan_id: str | None = None,
    synthesis_run_id: str | None = None,
) -> str:
    """Write a trajectory bundle. Returns the output directory path.

    Layout::

        <out>/dataset.json                     manifest, provenance, per-episode index
        <out>/episodes/<id>/trajectory.npz     the arrays
        <out>/episodes/<id>/meta.json          that episode's provenance record
    """
    out = Path(out_dir)
    # Never overwrite a published bundle: a consumer may still be reading it.
    if out.exists():
        raise FileExistsError(f"export output already exists: {out}")
    if synthesis_run_id is not None:
        if not isinstance(synthesis_run_id, str) or not synthesis_run_id.strip():
            raise ValueError("synthesis_run_id must be a non-empty string")
        if len(episode_ids) != 1:
            raise ValueError("an RGB-bearing export names exactly one episode")
    out.parent.mkdir(parents=True, exist_ok=True)
    # The entire stage is written into one unique sibling directory. Nothing
    # becomes visible at ``out`` until every episode and the manifest are
    # staged; the first run's completion callback then renames that tree.
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.partial-", dir=out.parent))
    (staging / "episodes").mkdir()
    staging_root = staging

    def _publish(run, paths):
        """Publish the whole staged tree, then return each final location."""
        nonlocal staging
        if staging is not None:
            if out.exists():
                raise FileExistsError(f"export output appeared during export: {out}")
            os.rename(staging, out)
            staging = None
        return [out / Path(path).relative_to(staging_root) for path in paths]

    index, skipped, runs = [], [], []
    try:
        with ExitStack() as stack:
            for raw_id in episode_ids:
                ep = Episode(root=Path(raw_id))
                run = None
                try:
                    ep = plan_episode(ep, plan_id, require_current=True)
                    if not stage_done(ep, "retarget") or not ep.plan_h5.exists():
                        raise ValueError("retarget has not produced a plan")
                    selected_run_id = (ep.plan_run_dir.name
                                       if ep.plan_run_dir is not None else None)
                    dest = staging / "episodes" / ep.id
                    inputs = [ep.plan_h5,
                              {"path": str(ep.meta_path),
                               "json_fields": list(_META_FIELDS)}]
                    if ep.status_path.is_file():
                        inputs.append({"path": str(ep.status_path),
                                       **_STATUS_SELECTOR})
                    if selected_run_id is not None:
                        plan_status = (manifest_path(ep, "retarget", selected_run_id)
                                       .parent / "status.json")
                        if plan_status.is_file():
                            inputs.append({"path": str(plan_status),
                                           **_STATUS_SELECTOR})
                    if ep.cln_npz.is_file():
                        inputs.append(ep.cln_npz)
                    for stage, path in (("object_model", ep.object_models_npz),
                                        ("object_relative", ep.object_relative_npz),
                                        ("replay", ep.replay_h5)):
                        if stage_done(ep, stage) and path.is_file():
                            inputs.append(path)
                    dependencies = ["prepare"] if selected_run_id else [
                        "retarget", "prepare"]
                    if synthesis_run_id is not None:
                        from viki.export import render_export_inputs
                        rgb_inputs = render_export_inputs(
                            ep, synthesis_run_id, selected_run_id)
                        inputs.extend(rgb_inputs["inputs"])
                    run = stack.enter_context(recording(
                        ep, "export",
                        config={"format": "trajectory", "name": name,
                                "schema_version": SCHEMA_VERSION,
                                "out": str(out.absolute())},
                        inputs=inputs, dependencies=dependencies))
                    if selected_run_id is not None:
                        # Pin the exact plan run chosen now, never the active alias.
                        run.add_dependency("retarget", selected_run_id)
                    if synthesis_run_id is not None:
                        run.add_dependency("scene_render", synthesis_run_id)
                    arrays, record = _episode_bundle(ep)
                    record["export_run_id"] = run.run_id
                    dest.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(dest / "trajectory.npz", **arrays)
                    for key, path in (("object_model_included", ep.object_models_npz),
                                      ("object_relative_included", ep.object_relative_npz)):
                        target = dest / path.name
                        if record["scene_perception"][key]:
                            shutil.copy2(path, target)
                        else:
                            target.unlink(missing_ok=True)
                    _copy_provenance(ep, dest / "provenance", record["provenance"])
                    if synthesis_run_id is not None:
                        from viki.export.rgb import publish_rgb_assets
                        publish_rgb_assets(ep, synthesis_run_id,
                                           dest / "rgb", record, selected_run_id)
                    atomic_json(dest / "meta.json", record)
                    staged = [p for p in dest.rglob("*") if p.is_file()]
                except Exception as exc:  # noqa: BLE001 - one bad episode must not lose the rest
                    if run is not None and run.value.get("state") == "running":
                        run.fail(exc)
                    skipped.append({"episode_id": ep.id,
                                    "why": f"{type(exc).__name__}: {exc}"})
                    logger.warning("skip %s: %s", ep.id, exc, exc_info=True)
                    continue
                runs.append((run, staged))
                index.append(record)
                logger.info("exported %s (%d frames, task=%r)",
                            ep.id, record["frames"], record["task"])

            if not index:
                raise RuntimeError(
                    "no episodes could be exported: " + "; ".join(
                        f"{item['episode_id']}: {item['why']}" for item in skipped)
                )

            robots = sorted({r["robot_key"] for r in index if r["robot_key"]})
            manifest = {
                "schema": SCHEMA,
                "schema_version": SCHEMA_VERSION,
                "name": name or out.name,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "code_sha256": code_identity()["sha256"],
                "units": {
                    "position": "m", "rotation": "rotation matrix, row-major",
                    "angle": "rad", "time": "s", "timestamps": "us (host monotonic)",
                    "joint_velocity": "rad/s", "joint_acceleration": "rad/s^2",
                    "gripper_command": "declared hand/wrist joint coordinates; radians "
                                       "for an articulated Shadow hand, unknown otherwise",
                    "gripper_opening": "normalised, 0 closed .. 1 open when available; "
                                       "NaN for an articulated hand with no scalar opening",
                    "source_timestamps_us": "us (recording clock) when declared by the plan",
                    "source_frame_indices": "recording frame index when declared by the plan",
                },
                "command_semantics": _command_semantics(None),
                "frames": {
                    "poses": "calibration frame (ChArUco board origin) unless a key says _rig",
                    "hand_*": "rig frame (reference camera); T_calibration_rig is in plan.h5",
                },
                "robots": robots,
                "episode_count": len(index),
                "total_frames": int(sum(r["frames"] for r in index)),
                "screening": (
                    "PROVENANCE ONLY. Trajectory bundles contain geometric plans without a "
                    "simulation success verdict or mandatory labels. An optional "
                    "dry-run checks plan values only. Each "
                    "episode's meta.json records what was actually run."
                ),
                "episodes": index,
                "skipped": skipped,
            }
            (staging / "dataset.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True))

            # The first run owns the whole staged tree, so its completion
            # callback performs the one atomic publication and every published
            # byte is re-hashed against the staged copy before ``done``.
            first_run, _ = runs[0]
            first_run.complete(
                [p for p in staging.rglob("*") if p.is_file()], publish=_publish)
            # Every later run already exists at its final location; completing
            # it verifies the published files and records those paths.
            for run, staged in runs[1:]:
                run.complete([out / Path(p).relative_to(staging_root)
                              for p in staged])
            logger.info("trajectory bundle: %d episode(s), %d frames -> %s",
                        len(index), manifest["total_frames"], out)
        # Copy each completed run manifest only after completion, so the copy
        # is the final ``done`` manifest rather than a running snapshot.
        for run, _ in runs:
            shutil.copy2(run.path,
                         out / "episodes" / run.ep.id / "provenance" / "export.json")
    except BaseException as exc:
        # Publication is atomic: a failure never leaves a partial bundle. Runs
        # that are still running are failed; a run already completed is never
        # rewritten after publication.
        for run, _ in runs:
            if run.value.get("state") == "running":
                run.fail(exc)
        raise
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
    return str(out)


def _copy_provenance(ep: Episode, destination: Path, provenance: dict) -> None:
    """Retain the complete upstream manifest closure in the exported bundle."""
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    seen = set()

    def copy(stage, run_id):
        if (stage, run_id) in seen:
            return
        seen.add((stage, run_id))
        value = load_run(ep, stage, run_id)
        shutil.copy2(manifest_path(ep, stage, run_id), destination / f"{stage}-{run_id}.json")
        source = value.get("source_archive")
        if source:
            from viki.runs import artifact_path
            shutil.copy2(artifact_path(ep, source), destination / Path(source["path"]).name)
        for parent in value["dependencies"]:
            copy(parent["stage"], parent["run_id"])

    for ref in provenance.values():
        if ref["run_id"] and ref["state"] == "current":
            copy(ref["stage"], ref["run_id"])


def export_episode(
    episode_id: str | Path,
    out_dir: str | Path,
    *,
    name: str | None = None,
    plan_id: str | None = None,
    synthesis_run_id: str | None = None,
) -> str:
    """Export exactly one episode; ``synthesis_run_id`` adds its RGB assets."""
    return export_trajectories([episode_id], out_dir, name=name, plan_id=plan_id,
                               synthesis_run_id=synthesis_run_id)
