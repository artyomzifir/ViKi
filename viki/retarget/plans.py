"""Named plans and immutable retarget runs; legacy paths are active aliases."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from viki.contracts import Episode
from viki.episode import episode_lock, read_status
from viki.runs import atomic_json, load_run, manifest_path, stage_provenance

SCHEMA = "viki_plans_v1"


def validate_plan_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError("plan ID must be 1–96 letters, digits, dots, underscores or hyphens")
    return value


def _registry(ep: Episode) -> dict:
    path = ep.root / "plans.json"
    if not path.exists():
        return {"schema": SCHEMA, "active": None, "plans": {}}
    value = json.loads(path.read_text())
    if value.get("schema") != SCHEMA:
        raise ValueError("unsupported plans registry")
    return value


def plan_episode(ep: Episode, plan_id: str | None = None, *, require_current=False) -> Episode:
    if plan_id is None and ep.plan_run_dir is not None:
        selected = ep
    else:
        registry = _registry(ep)
        if plan_id is None:
            run_id = registry["active"]
        else:
            validate_plan_id(plan_id)
            runs = registry["plans"].get(plan_id)
            run_id = runs[-1] if runs else plan_id
            if run_id not in {r for history in registry["plans"].values() for r in history}:
                if plan_id == "legacy" and not registry["active"] and ep.plan_h5.is_file():
                    run_id = None
                else:
                    raise ValueError(f"unknown plan {plan_id!r}")
        selected = replace(ep, plan_run_dir=manifest_path(ep, "retarget", run_id).parent) if run_id else ep
    if require_current:
        provenance = stage_provenance(selected, "retarget")
        if provenance["state"] not in {"current", "unknown"}:
            raise ValueError("selected plan is stale: " + "; ".join(provenance["reasons"]))
    return selected


def _alias(path: Path, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}-{uuid4().hex}.tmp"
    try:
        temporary.symlink_to(os.path.relpath(target, path.parent))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _activate(ep: Episode, registry: dict, run_id: str) -> None:
    selected = replace(ep, plan_run_dir=manifest_path(ep, "retarget", run_id).parent)
    # Publish compatibility aliases first. New readers resolve plans.json.
    for path, target in ((ep.root / "plan.h5", selected.plan_h5),
                         (ep.root / "replay.h5", selected.replay_h5),
                         (ep.intermediates_dir / "object_relative.npz", selected.object_relative_npz)):
        _alias(path, target)
    registry["active"] = run_id
    atomic_json(ep.root / "plans.json", registry)


def register_plan(ep: Episode, plan_id: str, run_id: str) -> None:
    validate_plan_id(plan_id)
    run = load_run(ep, "retarget", run_id)
    if run["state"] != "done":
        raise ValueError("only a completed run can be registered as a plan")
    with episode_lock(ep, "plans"):
        registry = _registry(ep)
        # Preserve the original single-plan episode before replacing its paths.
        if not registry["active"] and ep.root.joinpath("plan.h5").is_file():
            legacy_id = "legacy-" + uuid4().hex[:12]
            directory = manifest_path(ep, "retarget", legacy_id).parent
            directory.mkdir(parents=True)
            atomic_json(directory / "status.json", {"stages": {
                k: v for k, v in read_status(Episode(ep.root)).get("stages", {}).items()
                if k in {"retarget", "object_relative", "replay"}}})
            for source, name in ((ep.root / "plan.h5", "plan.h5"),
                                 (ep.root / "replay.h5", "replay.h5"),
                                 (ep.intermediates_dir / "object_relative.npz", "object_relative.npz")):
                if source.is_file():
                    if source.is_symlink():
                        import shutil
                        shutil.copy2(source, directory / name)
                        source.unlink()
                    else:
                        source.replace(directory / name)
            registry["plans"]["legacy"] = [legacy_id]
        registry["plans"].setdefault(plan_id, []).append(run_id)
        _activate(ep, registry, run_id)


def select_plan(ep: Episode, plan_id: str) -> Episode:
    with episode_lock(ep, "plans"):
        selected = plan_episode(ep, plan_id)
        if selected.plan_run_dir is not None:
            _activate(ep, _registry(ep), selected.plan_run_dir.name)
        return selected


def list_plans(ep: Episode) -> list[dict]:
    registry = _registry(ep)
    result = []
    for name, history in registry["plans"].items():
        for run_id in history:
            selected = plan_episode(ep, run_id)
            provenance = stage_provenance(selected, "retarget")
            result.append({**provenance, "plan_id": name, "run_id": run_id,
                           "active": run_id == registry["active"],
                           "path": str(selected.plan_h5)})
    if not result and ep.plan_h5.is_file():
        result.append({"plan_id": "legacy", "run_id": None, "active": True,
                       "path": str(ep.plan_h5), **stage_provenance(ep, "retarget")})
    return result
