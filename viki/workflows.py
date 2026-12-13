"""Data-only normalization and execution of offline operations.

A *request* is the durable, JSON-only description of one offline operation:
which episode, which kind, the normalised configuration, the plan name, the
lane, the pinned input files and dependency versions, and a canonical
fingerprint over all of it.  It carries no request ID, no wall-clock timestamp
and no callable, so two identical descriptions serialize byte-for-byte and can
be compared across CLI, worker and HTTP later.

Normalization deliberately does no heavy work: no robot model, no FK, no hand
fitting, no solver.  It only validates options, resolves workspace-root-relative
paths, hashes every declared input and reads clock/object metadata through the
public retarget preflight helper.  Execution rebuilds the effective config with
the same public factory, re-runs the same preflight and rejects the request if
any pinned file, dependency, configuration or fingerprint changed before a run
is admitted.

Only operations that are actually implemented are registered.  A kind that is
known to the pipeline but not implemented here raises
:class:`OperationNotImplemented` instead of pretending to work; an unknown kind
is rejected.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib.metadata
import json
import platform
from pathlib import Path

from viki.contracts import Episode
from viki.retarget import (
    articulated_input_preflight,
    config_from_articulated_options,
    retarget_articulated_episode,
    retarget_method_info,
    validate_plan_id,
)
from viki.runs import digest, json_value

SCHEMA = "viki_offline_request_v1"

# Kinds that exist in the repository but are intentionally not implemented by
# this module yet.  They are recognised so that "unknown kind" and "known but
# not implemented" fail differently.
RESERVED_KINDS = frozenset(
    {
        "extract",
        "prepare",
        "segment",
        "object_model",
        "object_relative",
        "replay",
        "hand_fit",
        "export",
        "label",
        "retarget",
        "cloud",
        "scene",
    }
)


class OperationNotImplemented(NotImplementedError):
    """A known operation kind that has no implementation in this module yet."""


@dataclass(frozen=True)
class OperationCapability:
    """One implemented operation, as advertised by the registry."""

    kind: str
    status: str
    lane: str
    description: str
    requires_plan_id: bool = True


_OPERATIONS: dict[str, OperationCapability] = {
    "articulated_retarget": OperationCapability(
        kind="articulated_retarget",
        status="experimental",
        lane="cpu",
        description=(
            "Pinned articulated retarget: normalized config and input hashes, "
            "executed by retarget_articulated_episode."
        ),
    ),
}

_REQUEST_KEYS = frozenset(
    {
        "schema",
        "kind",
        "episode",
        "lane",
        "plan_id",
        "method",
        "config",
        "profiles",
        "inputs",
        "object_input",
        "clock",
        "dependencies",
        "fingerprint",
    }
)
# Clock metadata (recording microsecond stamps) is deliberately excluded from
# the fingerprint: it is input provenance, not request identity.
_FINGERPRINT_KEYS = (
    "schema",
    "kind",
    "episode",
    "lane",
    "plan_id",
    "method",
    "config",
    "profiles",
    "inputs",
    "dependencies",
)
_OPTION_KEYS = frozenset({"plan_id", "lane"})
_DEPENDENCY_PACKAGES = ("numpy", "scipy", "h5py", "pin", "pin-pink")


def _capability(kind: object) -> OperationCapability:
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("operation kind must be a non-empty string")
    name = kind.strip()
    if name in _OPERATIONS:
        return _OPERATIONS[name]
    if name in RESERVED_KINDS:
        raise OperationNotImplemented(
            f"operation {name!r} is not implemented yet (NEXT_SMALL_TASK); "
            f"implemented: {', '.join(sorted(_OPERATIONS))}"
        )
    raise ValueError(
        f"unknown operation kind {name!r}; expected one of {', '.join(sorted(_OPERATIONS))}"
    )


def list_capabilities() -> tuple[OperationCapability, ...]:
    """Return only the operations this module actually implements."""
    return tuple(_OPERATIONS[name] for name in sorted(_OPERATIONS))


def _absolute(path: Path) -> str:
    return str(Path(path).expanduser().resolve())


def _dependency_versions() -> dict:
    packages: dict[str, str | None] = {}
    for name in _DEPENDENCY_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "executor": "viki.retarget.retarget_articulated_episode",
        "python": platform.python_version(),
        "packages": packages,
    }


def _fingerprint_view(request: Mapping) -> dict:
    return {key: request[key] for key in _FINGERPRINT_KEYS}


def _fingerprint(request: Mapping) -> str:
    return digest(_fingerprint_view(request))


def _check_options(options: Mapping) -> None:
    unknown = sorted(set(options).difference(_OPTION_KEYS))
    if unknown:
        raise ValueError(f"unknown operation option(s): {', '.join(unknown)}")


def _normalize_articulated(
    ep: Episode, config: Mapping, options: Mapping
) -> dict:
    cfg = config_from_articulated_options(config)
    information = retarget_method_info(cfg.method)
    plan_id = options.get("plan_id")
    if plan_id is None:
        raise ValueError("plan_id is required for articulated_retarget")
    plan_id = validate_plan_id(plan_id)
    lane = options.get("lane", "cpu")
    if not isinstance(lane, str) or not lane.strip():
        raise ValueError("lane must be a non-empty string")
    lane = lane.strip()
    if lane != information.lane:
        raise ValueError(
            f"method {cfg.method!r} runs on lane {information.lane!r}, not {lane!r}"
        )
    preflight = articulated_input_preflight(ep, cfg, plan_id=plan_id)
    request = {
        "schema": SCHEMA,
        "kind": "articulated_retarget",
        "episode": _absolute(ep.root),
        "lane": lane,
        "plan_id": plan_id,
        "method": preflight["method"],
        "config": json_value(cfg),
        "profiles": preflight["profiles"],
        "inputs": preflight["inputs"],
        "object_input": preflight["object_input"],
        "clock": preflight["clock"],
        "dependencies": _dependency_versions(),
    }
    request["fingerprint"] = _fingerprint(request)
    return request


def normalize_operation(
    ep: Episode, kind: str, config: Mapping, **options
) -> dict:
    """Build the canonical JSON request for one offline operation.

    ``config`` is the stage's JSON-like option mapping; ``options`` accepts only
    ``plan_id`` and ``lane``.  Unknown kinds, unknown config keys and unknown
    options are rejected.  Relative paths inside ``config`` resolve against
    :data:`viki.contracts.WORKSPACE_ROOT`, never the process working directory.
    """
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    capability = _capability(kind)
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    if not isinstance(options, Mapping):
        raise TypeError("options must be keyword arguments")
    _check_options(options)
    if capability.kind == "articulated_retarget":
        return _normalize_articulated(ep, config, options)
    raise OperationNotImplemented(
        f"operation {capability.kind!r} has a capability entry but no normalizer "
        "(NEXT_SMALL_TASK)"
    )


def _validate_request(request: Mapping) -> dict:
    if not isinstance(request, Mapping):
        raise ValueError("request must be a mapping")
    unknown = sorted(set(request).difference(_REQUEST_KEYS))
    if unknown:
        raise ValueError(f"unknown request key(s): {', '.join(unknown)}")
    missing = sorted(_REQUEST_KEYS.difference(request))
    if missing:
        raise ValueError(f"missing request key(s): {', '.join(missing)}")
    # Reject anything that would not survive a JSON round trip.
    request = json_value(request)
    if request.get("schema") != SCHEMA:
        raise ValueError(f"unsupported request schema {request.get('schema')!r}")
    _capability(request["kind"])
    episode = request["episode"]
    if not isinstance(episode, str) or not Path(episode).is_absolute():
        raise ValueError("request episode path must be absolute")
    validate_plan_id(request["plan_id"])
    if not isinstance(request["dependencies"], Mapping):
        raise ValueError("request dependencies must be a mapping")
    if request["fingerprint"] != _fingerprint(request):
        raise ValueError("request fingerprint does not match its contents")
    return request


def _changed_inputs(old: Mapping, new: Mapping) -> list[str]:
    old_map = {entry["name"]: entry["sha256"] for entry in old["inputs"]}
    new_map = {entry["name"]: entry["sha256"] for entry in new["inputs"]}
    changed = [name for name in sorted(set(old_map) | set(new_map))
               if old_map.get(name) != new_map.get(name)]
    return changed


def execute_operation(request: Mapping, report=None):
    """Recheck a normalized request and run it, or fail before admitting a Run.

    ``report`` is an optional local progress callback used by programmatic
    callers; it is never serialized into the request.  Every pinned input and
    dependency is recomputed through the same normalizer immediately before
    dispatch, so a modified config, a rewritten request or a stale file fails
    before the retarget stage can record an accepted run.
    """
    if report is not None and not callable(report):
        raise TypeError("report must be callable or None")
    req = _validate_request(request)
    ep = Episode(root=Path(req["episode"]))
    if not ep.root.is_dir():
        raise ValueError(f"episode directory does not exist: {ep.root}")

    fresh = normalize_operation(
        ep, req["kind"], req["config"], plan_id=req["plan_id"], lane=req["lane"]
    )
    if fresh["fingerprint"] != req["fingerprint"]:
        changed = _changed_inputs(req, fresh)
        detail = (f"changed pinned inputs: {changed}" if changed
                  else "configuration, dependencies or plan changed")
        raise ValueError(
            "request is stale or was altered after normalization; "
            f"re-normalize before execution ({detail})"
        )

    cfg = config_from_articulated_options(req["config"])
    return retarget_articulated_episode(
        ep, cfg, plan_id=fresh["plan_id"], report=report
    )


def request_to_json(request: Mapping) -> str:
    """Stable JSON text for a request: sorted keys, tuples and paths as JSON."""
    return json.dumps(
        json_value(_validate_request(request)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def request_from_json(text: str) -> dict:
    """Parse and validate a request written by :func:`request_to_json`."""
    if not isinstance(text, str):
        raise TypeError("request JSON must be a string")
    return _validate_request(json.loads(text))


__all__ = [
    "SCHEMA",
    "RESERVED_KINDS",
    "OperationCapability",
    "OperationNotImplemented",
    "list_capabilities",
    "normalize_operation",
    "execute_operation",
    "request_to_json",
    "request_from_json",
]
