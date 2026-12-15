"""
viki.datasets
-------------
On-disk grouping of recordings. A *dataset* here is just a folder under
``DATASETS_DIR`` that holds episode directories:

    data/datasets/<dataset>/<episode-id>/   meta.json status.json raw/ rec.npz ...

This is the capture-time layout, chosen for convenience — it is **not** the
LeRobot on-disk format. Turning eligible episodes into a LeRobot dataset is a
separate, later step (:mod:`viki.export`).

Everything here is plain filesystem CRUD with a guard that keeps operations
inside ``DATASETS_DIR`` / ``EPISODES_DIR``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from viki import config
from viki.contracts import Episode
from viki.episode import read_status


def datasets_root() -> Path:
    return Path(getattr(config, "DATASETS_DIR", "data/datasets"))


def episodes_root() -> Path:
    """Legacy flat directory kept as a fallback for pre-dataset episodes."""
    return Path(getattr(config, "EPISODES_DIR", "data/episodes"))


def resolve_episode(path: str) -> Episode:
    """Resolve an API episode selector within configured recording roots."""
    root = _assert_inside(Path(path))
    if not (root / "raw").is_dir():
        raise FileNotFoundError(f"no recorded episode at {path}")
    return Episode(root)


def safe_name(name: str) -> str:
    cleaned = "".join(c for c in name if c.isalnum() or c in "-_. ").strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"invalid name: {name!r}")
    return cleaned


def dataset_dir(name: str) -> Path:
    return datasets_root() / safe_name(name)


def _assert_inside(path: Path) -> Path:
    """Resolve ``path`` and require it to live under datasets/ or episodes/."""
    p = path.resolve()
    roots = [datasets_root().resolve(), episodes_root().resolve()]
    if not any(p == r or r in p.parents for r in roots):
        raise ValueError(f"path escapes the data roots: {path}")
    return p


# ── datasets ──────────────────────────────────────────────────────────────


def _episode_directories(root: Path) -> list[Path]:
    """Capture layout and imported ``dataset/episodes/<id>``; no recursive scan.

    Diagnostics and an episode's isolated evaluation recordings must not be
    mistaken for additional demonstrations.
    """
    if not root.is_dir():
        return []
    candidates=list(root.iterdir())
    nested=root / "episodes"
    if nested.is_dir():
        candidates.extend(nested.iterdir())
    return sorted((p for p in candidates if p.is_dir() and
                   ((p / "raw").is_dir() or (p / "meta.json").is_file())),reverse=True)


def list_datasets() -> list[dict]:
    root = datasets_root()
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        eps = _episode_directories(d)
        out.append({"name": d.name, "path": str(d), "episodes": len(eps)})
    return out


def create_dataset(name: str) -> Path:
    d = dataset_dir(name)
    if d.exists():
        raise FileExistsError(f"dataset {name!r} already exists")
    d.mkdir(parents=True)
    return d


def rename_dataset(old: str, new: str) -> Path:
    src, dst = dataset_dir(old), dataset_dir(new)
    if not src.is_dir():
        raise FileNotFoundError(f"no dataset {old!r}")
    if dst.exists():
        raise FileExistsError(f"dataset {new!r} already exists")
    src.rename(dst)
    return dst


def delete_dataset(name: str) -> None:
    d = _assert_inside(dataset_dir(name))
    if d.is_dir():
        shutil.rmtree(d)


# ── episodes ──────────────────────────────────────────────────────────────


def _episode_summary(d: Path, dataset: str | None) -> dict:
    ep = Episode(root=d)
    from viki.retarget import plan_episode
    from viki.runs import stage_provenance
    ep = plan_episode(ep)
    meta = json.loads(ep.meta_path.read_text()) if ep.meta_path.exists() else {}
    labels = meta.get("labels") or {}
    stages = read_status(ep).get("stages", {})
    rec = stages.get("record", {})
    fps, frames = rec.get("fps"), rec.get("frames")
    duration_s = round(frames / fps, 1) if fps and frames else None
    return {
        "id": ep.id,
        "path": str(d),
        "dataset": dataset,
        "task": labels.get("task", meta.get("task", "")),
        "demonstrator": labels.get("demonstrator", meta.get("demonstrator", "")),
        "hand": labels.get("hand", meta.get("hand", "")),
        "created": meta.get("created", ""),
        "fps": fps,
        "frames": frames,
        "duration_s": duration_s,
        "stages": stages,
        "plan_provenance": stage_provenance(ep, "retarget"),
        "has": {
            "raw": ep.raw_dir.is_dir(),
            "rec": ep.rec_npz.exists(),
            "cln": ep.cln_npz.exists(),
            "segment": (ep.segmentation_dir / "semantic_cloud" / "meta.json").exists(),
            "object_model": ep.object_models_npz.exists(),
            "plan": ep.plan_h5.exists(),
            "replay": ep.replay_h5.exists(),
        },
    }


def list_episodes(dataset: str | None = None) -> list[dict]:
    """Episodes in one dataset, or across all datasets + the legacy flat dir."""
    out: list[dict] = []
    if dataset is not None:
        d = dataset_dir(dataset)
        if d.is_dir():
            for e in _episode_directories(d):
                out.append(_episode_summary(e, dataset))
        return out

    root = datasets_root()
    root.mkdir(parents=True, exist_ok=True)
    for ds in sorted(p for p in root.iterdir() if p.is_dir()):
        for e in _episode_directories(ds):
            out.append(_episode_summary(e, ds.name))

    legacy = episodes_root()
    if legacy.is_dir():
        for e in sorted((p for p in legacy.iterdir() if p.is_dir()), reverse=True):
            out.append(_episode_summary(e, None))
    return out


def delete_episode(path: str) -> None:
    p = _assert_inside(Path(path))
    if p.is_dir():
        shutil.rmtree(p)


def rename_episode(path: str, new_id: str) -> Path:
    """Rename the episode *directory* (its capture-timestamp id). Rarely needed —
    the human-readable name lives in meta.json, see :func:`update_episode_meta`."""
    p = _assert_inside(Path(path))
    if not p.is_dir():
        raise FileNotFoundError(f"no episode at {path}")
    dst = p.parent / safe_name(new_id)
    if dst.exists():
        raise FileExistsError(f"{new_id!r} already exists in this dataset")
    p.rename(dst)
    return dst


_VALID_HANDS = {"left", "right"}


def update_episode_meta(
    path: str,
    task: str | None = None,
    demonstrator: str | None = None,
    hand: str | None = None,
) -> Path:
    """Edit an episode's human-readable metadata (name / author / hand) in
    ``meta.json``. ``None`` leaves a field untouched. The directory id (the
    capture timestamp) stays as the stable identifier."""
    p = _assert_inside(Path(path))
    if not p.is_dir():
        raise FileNotFoundError(f"no episode at {path}")
    if hand is not None:
        hand = hand.strip().lower()
        if hand not in _VALID_HANDS:
            raise ValueError(f"hand must be 'left' or 'right', got {hand!r}")

    ep = Episode(root=p)
    meta = json.loads(ep.meta_path.read_text()) if ep.meta_path.exists() else {}
    for key, value in (("task", task), ("demonstrator", demonstrator), ("hand", hand)):
        if value is None:
            continue
        meta[key] = value
        if isinstance(meta.get("labels"), dict):
            meta["labels"][key] = value
    ep.meta_path.write_text(json.dumps(meta, indent=2))
    return p


def move_episode(path: str, dataset: str) -> Path:
    p = _assert_inside(Path(path))
    if not p.is_dir():
        raise FileNotFoundError(f"no episode at {path}")
    target = dataset_dir(dataset)
    target.mkdir(parents=True, exist_ok=True)
    dst = target / p.name
    if dst.exists():
        raise FileExistsError(f"{p.name!r} already exists in {dataset!r}")
    shutil.move(str(p), str(dst))
    return dst
