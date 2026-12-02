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
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from viki.contracts import Episode, cln_pose_keys
from viki.episode import read_status, stage_done
from viki.labeling import load_labels
from viki.retarget import load_archive, plan_episode
from viki.runs import recording, stage_provenance, load_run, manifest_path, atomic_json, code_identity

logger = logging.getLogger(__name__)

SCHEMA = "viki_trajectory_bundle"
SCHEMA_VERSION = 5

#: Arrays copied verbatim from ``plan.h5``. Each is per-frame unless noted.
_PLAN_ARRAYS = (
    "timestamps",                       # (T,) host monotonic microseconds
    "q",                                # (T, nq) joint positions, rad
    "joint_velocity",                   # (T, nq) rad/s
    "joint_acceleration",               # (T, nq) rad/s^2
    "gripper_opening",                  # (T,) normalised 0 closed .. 1 open
    "gripper_opening_m",                # (T,) URDF pad-centre separation in plan v9, m
    "gripper_joint_position",           # (T,) drive joint, rad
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


def _episode_bundle(ep: Episode) -> tuple[dict, dict]:
    """One episode's arrays and its provenance record."""
    with load_archive(ep.plan_h5) as arc:
        arrays = {}
        for key in _PLAN_ARRAYS:
            if key in arc:
                arrays[key] = np.asarray(arc[key])
        joint_names = json.loads(str(_plan_scalar(arc, "joint_names_json", "[]")))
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
            "joint_names": joint_names,
            "source_pose": str(_plan_scalar(arc, "source_pose", "")),
            "retarget_config": json.loads(str(_plan_scalar(arc, "config_json", "{}"))),
            "retarget_metrics": json.loads(str(_plan_scalar(arc, "metrics_json", "{}"))),
        }

    # The human trajectory the plan was derived from. Carried so the bundle can
    # be audited against its source without the episode directory.
    if ep.cln_npz.exists():
        with np.load(ep.cln_npz, allow_pickle=False) as cln:
            p_key, r_key = cln_pose_keys(cln.files, record["source_pose"])
            if record["source_pose"] == "hand_fit" and p_key != "hand_fit_positions":
                raise ValueError("plan uses hand_fit but cln.npz has no hand_fit pose")
            arrays["hand_position_rig"] = np.asarray(cln[p_key], np.float32)
            arrays["hand_rotation_rig"] = np.asarray(cln[r_key], np.float32)
            arrays["hand_valid"] = np.asarray(cln["valid"], bool)
            if "observed_mask" in cln.files:
                arrays["hand_observed_mask"] = np.asarray(cln["observed_mask"], bool)
            if "geometry_support_mask" in cln.files:
                arrays["hand_pose_supported"] = np.asarray(cln["geometry_support_mask"], bool)
            record["perception_profile"] = (
                str(cln["perception_profile"]) if "perception_profile" in cln.files else ""
            )
            record["hand_pose_source"] = (
                "hand_fit" if p_key.startswith("hand_fit") else "landmarks"
            )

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
    return arrays, record


def export_trajectories(
    episode_ids: list[str | Path],
    out_dir: str | Path,
    *,
    name: str | None = None,
    plan_id: str | None = None,
) -> str:
    """Write a trajectory bundle. Returns the output directory path.

    Layout::

        <out>/dataset.json                     manifest, provenance, per-episode index
        <out>/episodes/<id>/trajectory.npz     the arrays
        <out>/episodes/<id>/meta.json          that episode's provenance record
    """
    out = Path(out_dir)
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    index, skipped = [], []
    for raw_id in episode_ids:
        ep = Episode(root=Path(raw_id))
        try:
            ep = plan_episode(ep, plan_id, require_current=True)
            if not stage_done(ep, "retarget") or not ep.plan_h5.exists():
                raise ValueError("retarget has not produced a plan")
            dest = out / "episodes" / ep.id
            inputs = [ep.plan_h5, ep.cln_npz, ep.meta_path]
            for stage, path in (("object_model", ep.object_models_npz),
                                ("object_relative", ep.object_relative_npz), ("replay", ep.replay_h5)):
                if stage_done(ep, stage) and path.is_file():
                    inputs.append(path)
            with recording(ep, "export", config={"format": "trajectory", "name": name,
                            "schema_version": SCHEMA_VERSION, "out": str(out.absolute())},
                           inputs=inputs, dependencies=["retarget", "prepare"]) as run:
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
                atomic_json(dest / "meta.json", record)
                run.complete([p for p in dest.rglob("*") if p.is_file()])
                shutil.copy2(run.path, dest / "provenance" / "export.json")
        except Exception as exc:  # noqa: BLE001 - one bad episode must not lose the rest
            skipped.append({"episode_id": ep.id, "why": f"{type(exc).__name__}: {exc}"})
            logger.warning("skip %s: %s", ep.id, exc, exc_info=True)
            continue
        index.append(record)
        logger.info("exported %s (%d frames, task=%r)", ep.id, record["frames"], record["task"])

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
            "gripper_opening": "normalised, 0 closed .. 1 open",
        },
        "frames": {
            "poses": "calibration frame (ChArUco board origin) unless a key says _rig",
            "hand_*": "rig frame (reference camera); T_calibration_rig is in plan.h5",
        },
        "robots": robots,
        "episode_count": len(index),
        "total_frames": int(sum(r["frames"] for r in index)),
        # Say plainly what this version does and does not guarantee.
        "screening": (
            "PROVENANCE ONLY. Trajectory bundles contain geometric plans without a "
            "simulation success verdict or mandatory labels. An optional "
            "dry-run checks plan values only. Each "
            "episode's meta.json records what was actually run."
        ),
        "episodes": index,
        "skipped": skipped,
    }
    (out / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    logger.info("trajectory bundle: %d episode(s), %d frames -> %s",
                len(index), manifest["total_frames"], out)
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
