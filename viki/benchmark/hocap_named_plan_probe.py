"""One isolated HO-Cap target, two arms × two physical grippers, durable report.

Probe orchestration only. The caller (a script or the top-level test runner)
owns the pytest step; this module never launches tests.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from viki.contracts import Episode
from viki.episode import mark_stage
from viki.export import export_trajectories
from viki.object_centric import build_object_relative_episode
from viki.replay import replay_episode
from viki.retarget import (
    list_plans,
    load_archive,
    retarget_episode,
    select_plan,
)
from viki.runs import atomic_json, file_hash

SOURCE = Path("data/datasets/hocap_demo_object_v4/g10_object2_190")
ROOT = Path("data/datasets/hocap_named_plans_20261122/g10_2_190")
REPORT = Path("data/hocap_named_plans_probe_20261122")


def prepare_named_probe(source: Path = SOURCE, root: Path = ROOT) -> Episode:
    if root.exists():
        raise FileExistsError(f"refusing to replace probe episode {root}")
    root.mkdir(parents=True)
    metadata = json.loads((source / "meta.json").read_text())
    metadata.update(id=root.name, probe_source={
        "episode": str(source), "cln_sha256": file_hash(source / "cln.npz"),
        "object_id": 2, "frames": [0, 190],
        "note": "one selected manipulated object; source images contain neighbouring objects; "
                "published oracle masks and reference-assisted initial pose; full-sequence model geometry"})
    atomic_json(root / "meta.json", metadata)
    shutil.copy2(source / "cln.npz", root / "cln.npz")
    (root / "raw").symlink_to(os.path.relpath(source / "raw", root), target_is_directory=True)
    if (source / "cloud").exists():
        (root / "cloud").symlink_to(os.path.relpath(source / "cloud", root), target_is_directory=True)
    ep = Episode(root)
    source_model = source / "intermediates/segmentation/hocap-oracle-v1/object_models.npz"
    with np.load(source_model, allow_pickle=False) as archive:
        index = int(np.flatnonzero(archive["object_ids"] == 2)[0])
        start, end = archive["model_offsets"][index:index + 2]
        values = {}
        for key in archive.files:
            value = archive[key]
            if key.startswith("candidate_"):
                continue
            if key == "model_offsets":
                value = np.array([0, end - start], dtype=value.dtype)
            elif key in {"model_xyz_object", "model_support", "model_kind"}:
                value = value[start:end]
            elif key in {"object_ids", "object_labels"}:
                value = value[index:index + 1]
            elif value.ndim >= 2 and value.shape[:2] == (190, 4):
                value = value[:, index:index + 1]
            values[key] = value
        values["metrics_json"] = np.asarray(json.dumps({"source": str(source_model),
            "source_sha256": file_hash(source_model), "selected_object": 2}))
        ep.object_models_npz.parent.mkdir(parents=True)
        np.savez_compressed(ep.object_models_npz, **values)
    mark_stage(ep, "prepare", frames=190, profile="hocap-stable-fused-hand-v4", provenance="legacy source copy")
    mark_stage(ep, "object_model", objects=1, provenance="oracle source subset")
    return ep


def preflight_named_probe_destinations(source: Path, root: Path, report: Path) -> None:
    """Refuse to touch existing destinations or a source that cannot be probed.

    Runs before ``report.mkdir`` and every ``atomic_json`` so a re-failed setup
    never destroys a historical report or episode. An existing ``report`` is
    accepted only if it is an empty directory.
    """
    if root.exists():
        raise FileExistsError(f"refusing to replace probe episode {root}")
    if report.exists() and not (report.is_dir() and not any(report.iterdir())):
        raise FileExistsError(f"refusing to overwrite probe report {report}")
    required = {
        "source cln.npz": source / "cln.npz",
        "source meta.json": source / "meta.json",
        "source oracle object models": source / "intermediates/segmentation/hocap-oracle-v1/object_models.npz",
    }
    missing = [f"{label} {path}" for label, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"probe source is incomplete: {', '.join(missing)}")


def run_named_plan_probe(
    *, source: Path = SOURCE, root: Path = ROOT, report: Path = REPORT,
    runner_path: Path | None = None,
) -> None:
    source, root, report = Path(source).expanduser(), Path(root).expanduser(), Path(report).expanduser()
    preflight_named_probe_destinations(source, root, report)
    report.mkdir(parents=True, exist_ok=True)
    result = {"source": str(source), "episode": str(root), "state": "preparing",
              "runner_sha256": file_hash(runner_path if runner_path is not None else Path(__file__)),
              "cases": []}
    atomic_json(report / "report.json", result)
    try:
        ep = prepare_named_probe(source, root)
        clean_hash = file_hash(ep.cln_npz)
        original_hash = file_hash(source / "cln.npz")
        preserved = {}
        for robot in ("ur10", "iiwa14"):
            for gripper in ("robotiq_2f85", "robotiq_2f140"):
                name = f"{robot}-{gripper}"
                case = {"plan_id": name, "robot": robot, "gripper": gripper, "state": "running"}
                result["cases"].append(case)
                result.update(state="running", current=name)
                atomic_json(report / "report.json", result)
                started = time.monotonic()
                print(f"START {name}", flush=True)
                try:
                    options = {"gripper": gripper, "pose_source": "hand_fit", "target_position_anchor": "wrist",
                        "object_grasp": True, "object_track_path": str(ep.object_models_npz), "object_id": 2,
                        "base_position": [0, -0.65, 0], "base_rpy_deg": [0, 0, 0],
                        "reference_policy": "robot_home", "table_plane_z_m": 0, "approach_sec": 0,
                        "velocity_limit_scale": 1, "hand_to_ee_rpy_deg": [4.325, 15.45, -47.922],
                        "collision_enabled": True, "max_iterations": 40}
                    case["options"] = options
                    with (report / f"{name}.log").open("w") as log:
                        plan = Path(retarget_episode(ep, robot, options=options, plan_id=name,
                                      log=lambda message: (log.write(message + "\n"), log.flush())))
                    preserved[str(plan)] = file_hash(plan)
                    case["plan"] = str(plan)
                    with load_archive(plan) as archive:
                        case.update(metrics=json.loads(str(archive["metrics_json"])),
                                    solver_status=str(archive["solver_status"]),
                                    q_shape=list(np.asarray(archive["q"]).shape))
                    case["dryrun"] = replay_episode(ep, plan_id=name)
                    case["relative"] = str(build_object_relative_episode(ep, plan_id=name))
                    case["export"] = export_trajectories([ep.root], report / "exports" / name, plan_id=name)
                    select_plan(ep, name)
                    assert ep.plan_h5.resolve() == plan.resolve()
                    assert all(file_hash(Path(path)) == checksum for path, checksum in preserved.items())
                    assert file_hash(ep.cln_npz) == clean_hash
                    assert file_hash(source / "cln.npz") == original_hash
                    case["state"] = "done"
                except Exception as exc:
                    case.update(state="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
                case["seconds"] = time.monotonic() - started
                atomic_json(report / "report.json", result)
                print(f"FINISH {name}: {case['state']} ({case['seconds']:.1f}s)", flush=True)
        result.update(state="finished", plans=list_plans(ep), source_unchanged=file_hash(source / "cln.npz") == original_hash)
        atomic_json(report / "report.json", result)
    except BaseException as exc:
        result.update(state="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        atomic_json(report / "report.json", result)
        raise


__all__ = ["prepare_named_probe", "run_named_plan_probe"]
