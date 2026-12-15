"""
viki.episode
------------
Filesystem helpers for an episode directory — the unit of work that each
pipeline stage reads and extends by one artifact (see :class:`viki.contracts.Episode`).

    episodes/<id>/
      meta.json    task / demonstrator / hand / cameras / capture window / labels
      status.json  which stages have run, with per-stage notes
      raw/  rec.npz  cln.npz  plan.h5  replay.h5
"""

from __future__ import annotations

import json
from contextlib import contextmanager
import fcntl
from datetime import datetime
from pathlib import Path
from typing import Any

from viki.contracts import Episode
from viki.runs import atomic_json, freshness

_PLAN_STAGES = {"retarget", "object_relative", "replay"}


@contextmanager
def episode_lock(ep: Episode, name: str = "status"):
    """Coordinate read/modify/write across CLI processes and web threads."""
    ep.intermediates_dir.mkdir(parents=True, exist_ok=True)
    with (ep.intermediates_dir / f".{name}.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _plan_directory(ep: Episode) -> Path | None:
    if ep.plan_run_dir is not None:
        return ep.plan_run_dir
    registry = ep.root / "plans.json"
    if registry.is_file():
        value = json.loads(registry.read_text())
        run_id = value["active"]
        from viki.runs import manifest_path
        return manifest_path(ep, "retarget", run_id).parent
    return None

_STAGES = (
    "record",
    "extract",
    "cloud",
    "segment",
    "segment_lift",
    "camera_masks",
    "camera_prompts",
    "camera_plate",
    "object_model",
    "prepare",
    "retarget",
    "object_relative",
    "replay",
    "label",
    "export",
    "reconstruction",
    "scene_clean",
    "scene_surface",
    "scene_background",
    "scene_train",
    "scene_eval",
    "scene_objects",
    "scene_prepare",
    "scene_render",
    "synthesis",
)


def new_episode(episodes_dir: str | Path, meta: dict | None = None) -> Episode:
    """Create ``episodes/<timestamp>/`` with a fresh meta.json + status.json."""
    root = Path(episodes_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    (root / "raw").mkdir(parents=True, exist_ok=True)
    ep = Episode(root=root)
    save_meta(ep, {"id": ep.id, "created": datetime.now().isoformat(), **(meta or {})})
    ep.status_path.write_text(json.dumps({"stages": {}}, indent=2))
    return ep


def load_meta(ep: Episode) -> dict:
    if not ep.meta_path.exists():
        return {}
    return json.loads(ep.meta_path.read_text())


def save_meta(ep: Episode, meta: dict) -> None:
    ep.root.mkdir(parents=True, exist_ok=True)
    ep.meta_path.write_text(json.dumps(meta, indent=2, default=str))


def read_status(ep: Episode) -> dict:
    status = json.loads(ep.status_path.read_text()) if ep.status_path.exists() else {"stages": {}}
    directory = _plan_directory(ep)
    if directory is not None:
        for stage in _PLAN_STAGES:
            status.setdefault("stages", {}).pop(stage, None)
        path = directory / "status.json"
        if path.is_file():
            status["stages"].update(json.loads(path.read_text()).get("stages", {}))
    return status


def mark_stage(ep: Episode, stage: str, **fields: Any) -> None:
    """Record that ``stage`` ran, merging ``fields`` into its status entry."""
    if stage not in _STAGES:
        raise ValueError(f"unknown stage {stage!r}; known: {', '.join(_STAGES)}")
    with episode_lock(ep):
        directory = _plan_directory(ep) if stage in _PLAN_STAGES else None
        path = directory / "status.json" if directory is not None else ep.status_path
        status = json.loads(path.read_text()) if path.exists() else {"stages": {}}
        entry = status.setdefault("stages", {}).get(stage, {})
        entry.update({"done": True, "at": datetime.now().isoformat(), **fields})
        status["stages"][stage] = entry
        atomic_json(path, status)


def clear_stage(ep: Episode, stage: str) -> None:
    """Remove a completed-stage claim after an upstream artifact changes."""
    if stage not in _STAGES:
        raise ValueError(f"unknown stage {stage!r}; known: {', '.join(_STAGES)}")
    with episode_lock(ep):
        directory = _plan_directory(ep) if stage in _PLAN_STAGES else None
        path = directory / "status.json" if directory is not None else ep.status_path
        status = json.loads(path.read_text()) if path.exists() else {"stages": {}}
        status.setdefault("stages", {}).pop(stage, None)
        atomic_json(path, status)


def stage_done(ep: Episode, stage: str) -> bool:
    entry = read_status(ep).get("stages", {}).get(stage, {})
    return bool(entry.get("done") and (not entry.get("run_id")
                or freshness(ep, stage, entry["run_id"])["state"] == "current"))
