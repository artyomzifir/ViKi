"""Unambiguous, URL-safe episode selectors for the offline API.

The capture layout is ``<datasets>/<dataset>/<episode>`` and the imported layout
is ``<datasets>/<dataset>/episodes/<episode>``; pre-dataset recordings still
live flat under ``<episodes>/<episode>``.  Episode directory names repeat across
datasets (HO-Cap ids do this), so a bare id is only accepted when it is unique.

The canonical selector is ``dataset::episode``.  Both parts are restricted to a
single path component and the resolved directory must stay inside a configured
root.  Resolution uses fixed path checks, never :func:`viki.datasets.list_episodes`,
whose freshness/provenance summary is too expensive for per-request use.
"""

from __future__ import annotations

import re
from pathlib import Path

from viki import datasets
from viki.contracts import Episode

SEPARATOR = "::"
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class AmbiguousEpisode(ValueError):
    """A bare id exists in more than one dataset."""


class EpisodeNotFound(ValueError):
    """No episode matches the selector inside the configured roots."""


def _valid_part(value: str, label: str) -> str:
    if not value or not _PART.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"invalid {label} {value!r}")
    return value


def _is_episode(path: Path) -> bool:
    return path.is_dir() and any(
        (path / name).exists() for name in ("raw", "meta.json", "rec.npz", "cln.npz")
    )


def _inside(path: Path, root: Path) -> bool:
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


def _candidates(dataset: str, episode: str) -> list[Path]:
    root = datasets.datasets_root()
    return [root / dataset / "episodes" / episode, root / dataset / episode]


def resolve_selector(selector: str) -> Episode:
    """Resolve ``dataset::episode``, a legacy flat id, or a path inside the roots.

    A bare id is resolved in the legacy flat directory first; otherwise it must
    match exactly one dataset episode.  An ambiguous bare id raises
    :class:`AmbiguousEpisode` instead of silently choosing a dataset.
    """
    if not isinstance(selector, str) or not selector.strip():
        raise ValueError("episode selector must be non-empty")
    token = selector.strip()

    if SEPARATOR in token:
        parts = token.split(SEPARATOR)
        if len(parts) != 2:
            raise ValueError("episode selector must be 'dataset::episode'")
        dataset = _valid_part(parts[0], "dataset")
        episode = _valid_part(parts[1], "episode")
        for candidate in _candidates(dataset, episode):
            if _is_episode(candidate):
                return Episode(root=candidate.resolve())
        raise EpisodeNotFound(f"no episode {token!r} in the configured roots")

    # An explicit path is allowed only inside the two recording roots.
    looks_like_path = "/" in token or "\\" in token or Path(token).is_absolute()
    if looks_like_path:
        path = Path(token).resolve()
        if not any(_inside(path, root) for root in
                   (datasets.datasets_root(), datasets.episodes_root())):
            raise ValueError(f"episode path escapes the configured roots: {token}")
        if not _is_episode(path):
            raise EpisodeNotFound(f"no episode at {token}")
        return Episode(root=path)

    episode = _valid_part(token, "episode")
    flat = datasets.episodes_root() / episode
    if _is_episode(flat):
        return Episode(root=flat.resolve())

    matches: list[Path] = []
    data_root = datasets.datasets_root()
    if data_root.is_dir():
        for dataset_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
            for candidate in _candidates(dataset_dir.name, episode):
                if _is_episode(candidate):
                    matches.append(candidate.resolve())
    if not matches:
        raise EpisodeNotFound(f"no episode {token!r} in the configured roots")
    if len(matches) > 1:
        names = ", ".join(sorted(p.parent.parent.name if p.parent.name == "episodes"
                                 else p.parent.name for p in matches))
        raise AmbiguousEpisode(
            f"episode id {token!r} exists in several datasets ({names}); "
            "use 'dataset::episode'"
        )
    return Episode(root=matches[0])


def selector_for_path(path: str | Path) -> str:
    """Return the canonical selector for an episode directory.

    Dataset episodes get ``dataset::episode``; legacy flat episodes keep their
    bare id.  Paths outside the configured roots are returned unchanged.
    """
    p = Path(path).resolve()
    episodes = datasets.episodes_root().resolve()
    if _inside(p, episodes) and p.parent == episodes:
        return p.name
    data_root = datasets.datasets_root().resolve()
    if _inside(p, data_root):
        relative = p.relative_to(data_root)
        if len(relative.parts) == 3 and relative.parts[1] == "episodes":
            return f"{relative.parts[0]}{SEPARATOR}{relative.parts[2]}"
        if len(relative.parts) == 2:
            return f"{relative.parts[0]}{SEPARATOR}{relative.parts[1]}"
    return str(path)
