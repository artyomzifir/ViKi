"""Data-only normalization and execution of offline operations.

A *request* is the durable, JSON-only description of one offline operation:
episode, kind, lane, exact plan run, normalized configuration, every pinned
input file with its SHA-256, upstream run IDs and dependency versions, and a
canonical fingerprint.  It carries no request ID and no wall-clock timestamp,
so two identical descriptions serialize byte-for-byte.

Normalization validates strict option fields through each stage's public
factory/parser, resolves the active or named plan to the exact run ID it
currently points at, and pins files and upstream runs.  It never imports Torch,
Warp, SAM 2, Open3D or a camera SDK: GPU weight files are checked by presence
only, so a CPU web worker can normalize a GPU request it cannot execute.
Execution rebuilds the effective configuration through the same factory,
re-runs the same normalizer and rejects the request if any pinned file, run,
configuration, dependency or fingerprint changed before a run is admitted.

Only implemented operations are registered.  Known-but-unimplemented kinds
raise :class:`OperationNotImplemented` (``NEXT_SMALL_TASK``); unknown kinds,
unknown config fields and unknown request keys are rejected.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields as dataclass_fields, is_dataclass
import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path
import re

from viki.contracts import Episode, normalize_workspace_path
from viki.episode import stage_done
from viki.retarget import (
    articulated_input_preflight,
    config_from_articulated_options,
    plan_episode,
    retarget_articulated_episode,
    retarget_method_info,
    validate_plan_id,
)
from viki.runs import configuration, digest, file_hash, freshness, json_value, manifest_path
from viki.runs import artifact

SCHEMA = "viki_offline_request_v1"

RESERVED_KINDS = frozenset(
    {
        "extract", "prepare", "segment", "object_model", "object_relative",
        "hand_fit", "label", "cloud", "scene", "retarget", "scene_job",
        "scene_train", "scene_eval", "scene_clean", "reconstruction",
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
    gpu: bool = False
    requires_plan: bool = False


@dataclass(frozen=True)
class _Adapter:
    kind: str
    normalize: object
    execute: object
    capability: OperationCapability
    gpu_modules: tuple[str, ...] = ()


_REQUEST_KEYS = frozenset(
    {"schema", "kind", "episode", "lane", "plan", "config", "inputs",
     "upstream", "details", "dependencies", "fingerprint"}
)
_PLAN_KEYS = frozenset({"requested", "run_id"})
_OPTION_KEYS = frozenset({"plan_id", "lane"})
_DEPENDENCY_PACKAGES = ("numpy", "scipy", "h5py", "pin", "pin-pink")
_META_FIELDS = ("cameras", "source", "coordinate_frame", "calibration_preset",
                "hocap_world_frame")
_RAW_FILES = ("timestamps.json", "intrinsics.json", "extrinsics.json")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MASK_FILE = re.compile(r"^(?P<prefix>.*?)(?P<index>\d{6})\.npz$")


# ───────────────────────────── common helpers ─────────────────────────────


def _absolute(value: object, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty path")
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = Path(normalize_workspace_path(str(path), name=name))
    return path.resolve()


def _workspace_file(value: object, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty path")
    path = Path(normalize_workspace_path(str(value).strip(), name=name))
    if not path.is_file():
        raise ValueError(f"{name} does not exist: {path}")
    return path.resolve()


def _pin(path: Path, name: str | None = None, **extra) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"pinned input does not exist: {path}")
    entry = {"path": str(path.resolve()), "sha256": file_hash(path), **extra}
    if name is not None:
        entry["name"] = name
    return entry


def _camera_prompts_seed(path: Path) -> dict | None:
    """Return the versioned prompt seed mapping, or None for legacy prompts."""
    from viki.perception import CAMERA_PROMPTS_SCHEMA
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"prompts_json is not valid JSON: {exc}") from exc
    if isinstance(value, Mapping) and value.get("schema") == CAMERA_PROMPTS_SCHEMA:
        return dict(value)
    return None


def _scoped_meta(ep: Episode) -> dict:
    if not ep.meta_path.is_file():
        raise ValueError(f"episode {ep.id} has no meta.json")
    value = json.loads(ep.meta_path.read_text())
    subset = {key: value[key] for key in _META_FIELDS if key in value}
    return {"name": "meta_scoped", "path": str(ep.meta_path),
            "sha256": digest(subset), "fields": sorted(subset)}


def _scoped_json_pin(ep: Episode, path: Path, fields, name: str,
                     exclude=None) -> dict | None:
    """Pin selected JSON fields with their actual scoped hash.

    Uses the public run-artifact selector, so the entry carries the same
    ``sha256`` a Run records and ``_changed_inputs`` can compare it.
    """
    path = Path(path)
    if not path.is_file():
        return None
    selector = {"path": str(path.resolve()), "json_fields": list(fields)}
    if exclude:
        selector["json_exclude"] = exclude
    return {"name": name, **artifact(ep, selector)}


def _source_episode_pins(ep: Episode, camera: str) -> list[dict]:
    pins = [_pin(ep.raw_dir / "timestamps.json", "source:timestamps"),
            _pin(ep.raw_dir / "intrinsics.json", "source:intrinsics"),
            _pin(ep.raw_dir / "extrinsics.json", "source:extrinsics")]
    for suffix in (".mp4", ".avi", ".mkv"):
        candidate = ep.raw_dir / f"{camera}{suffix}"
        if candidate.is_file():
            pins.insert(0, _pin(candidate, "source:rgb"))
            break
    else:
        raise ValueError(f"source camera {camera!r} has no recording in {ep.raw_dir}")
    pins.append(_scoped_meta(ep))
    return pins


def _run_directory(ep: Episode, stage: str, run_id: object) -> Path:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"{stage} run ID must be a non-empty string")
    path = manifest_path(ep, stage, run_id.strip())
    if not path.is_file():
        raise ValueError(f"unknown {stage} run {run_id!r}")
    check = freshness(ep, stage, run_id.strip())
    if check["state"] != "current":
        raise ValueError(f"{stage} run {run_id!r} is not current: {check['reasons']}")
    return path.parent


def _mask_run_pins(directory: Path) -> list[dict]:
    pins = [_pin(directory / "camera_masks.json", "camera_masks:metadata")]
    masks = sorted((directory / "masks").glob("*.npz"))
    if not masks:
        raise ValueError(f"mask revision {directory.name} holds no mask frames")
    pins += [_pin(path, f"mask:{path.name}") for path in masks]
    return pins


def _object_mesh_pins(meshes, tracks) -> list[dict]:
    pins = []
    for object_id, path in meshes:
        path = Path(path)
        pins.append(_pin(path, f"object_mesh:{object_id}"))
        pins.extend(_pin(item, f"object_asset:{item.name}")
                    for item in sorted(path.parent.glob("*.mtl")))
        pins.extend(_pin(item, f"object_asset:{item.name}")
                    for item in sorted(path.parent.iterdir())
                    if item.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if tracks is not None:
        pins.append(_pin(Path(tracks), "object_tracks"))
    return pins


def _resolve_plan(ep: Episode, requested: object) -> dict:
    name = None if requested in (None, "") else validate_plan_id(str(requested))
    selected = plan_episode(ep, name, require_current=True)
    if selected.plan_run_dir is None:
        raise ValueError("operation requires a versioned plan run")
    run_id = selected.plan_run_dir.name
    if not (selected.plan_run_dir / "plan.h5").is_file():
        raise ValueError(f"plan run {run_id} has no plan.h5")
    return {"requested": name, "run_id": run_id}


def _plan_pins(ep: Episode, run_id: str) -> list[dict]:
    directory = _run_directory(ep, "retarget", run_id)
    return [_pin(directory / "manifest.json", "plan:manifest"),
            _pin(directory / "plan.h5", "plan:plan_h5")]


def _dependency_versions(executor: str) -> dict:
    packages: dict[str, str | None] = {}
    for name in _DEPENDENCY_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"executor": executor, "python": platform.python_version(),
            "packages": packages}


def _fingerprint_view(request: Mapping) -> dict:
    plan = request.get("plan") or {}
    if plan.get("run_id") is not None:
        # Input plan: the exact pinned run is identity; the requested alias is
        # informational only and may be renamed without changing the request.
        plan_identity = {"input_run": plan["run_id"]}
    else:
        # Output plan: the name selects the run that will be created, so it is
        # semantic identity even though no run ID exists yet.
        plan_identity = {"output_name": plan.get("requested")}
    return {
        "schema": request["schema"], "kind": request["kind"],
        "episode": request["episode"], "lane": request["lane"],
        "plan": plan_identity, "config": request["config"],
        "inputs": request["inputs"], "upstream": request["upstream"],
        "dependencies": request["dependencies"],
    }


def _fingerprint(request: Mapping) -> str:
    return digest(_fingerprint_view(request))


def _strict_keys(config: Mapping, allowed: frozenset, kind: str) -> dict:
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    unknown = sorted(str(key) for key in config if key not in allowed)
    if unknown:
        raise ValueError(f"unknown {kind} config field(s): {', '.join(unknown)}")
    return dict(config)


def _block(config: Mapping, plan, inputs, upstream, details=None) -> dict:
    return {"config": dict(config), "plan": plan,
            "inputs": list(inputs), "upstream": list(upstream),
            "details": dict(details or {})}


# ───────────────────────── articulated retarget ───────────────────────────


def _normalize_articulated(ep: Episode, config: Mapping, options: Mapping) -> dict:
    cfg = config_from_articulated_options(_strict_keys(
        config, frozenset({
            "method", "assembly_urdf", "fitting_urdf", "base_position",
            "base_rpy_deg", "object_tracks_path", "object_ids",
            "object_pose_provenance", "min_object_confidence", "prefix_control",
            "prefix_report", "prefix_sha256", "prefix_source_sha256", "initial_q",
        }), "articulated_retarget"))
    information = retarget_method_info(cfg.method)
    plan_id = options.get("plan_id")
    if plan_id is None:
        raise ValueError("plan_id is required for articulated_retarget")
    plan_id = validate_plan_id(plan_id)
    if options.get("lane", "cpu") != information.lane:
        raise ValueError(f"method {cfg.method!r} runs on {information.lane!r}")
    preflight = articulated_input_preflight(ep, cfg, plan_id=plan_id)
    inputs = [
        {"name": entry["name"], "path": entry["path"], "sha256": entry["sha256"]}
        for entry in preflight["inputs"]
    ]
    return _block(
        json_value(cfg), {"requested": plan_id, "run_id": None}, inputs, [],
        {"method": preflight["method"], "clock": preflight["clock"],
         "object_input": preflight["object_input"], "profiles": preflight["profiles"]},
    )


def _execute_articulated(ep: Episode, config: Mapping, plan, report):
    cfg = config_from_articulated_options(config)
    return retarget_articulated_episode(ep, cfg, plan_id=validate_plan_id(
        plan["requested"] or plan["run_id"]), report=report)


# ───────────────────────────── mask import ────────────────────────────────

_MASK_IMPORT_KEYS = frozenset({
    "camera", "mask_directory", "person_ids", "object_ids", "expected_hashes",
    "provenance", "prompts_json", "source_episode", "max_width", "mask_format",
    "single_id", "filename_prefix",
})


def _normalize_mask_import(ep: Episode, config: Mapping, options: Mapping) -> dict:
    raw = _strict_keys(config, _MASK_IMPORT_KEYS, "mask_import")
    for key in ("camera", "mask_directory", "person_ids", "object_ids",
                "expected_hashes", "provenance"):
        if key not in raw:
            raise ValueError(f"mask_import requires {key}")
    camera = raw["camera"]
    if not isinstance(camera, str) or not camera.strip() or Path(camera).name != camera:
        raise ValueError("camera must be a plain camera ID")
    directory = _absolute(raw["mask_directory"], "mask_directory")
    if not directory.is_dir():
        raise ValueError(f"mask_directory does not exist: {directory}")
    prefix = raw.get("filename_prefix", "")
    if not isinstance(prefix, str) or any(c in prefix for c in "/\\"):
        raise ValueError("filename_prefix must be a plain file-name prefix")
    files = sorted(directory / item.name for item in directory.iterdir()
                   if item.is_file() and _MASK_FILE.fullmatch(item.name)
                   and _MASK_FILE.fullmatch(item.name).group("prefix") == prefix
                   and item.suffix == ".npz")
    if not files:
        raise ValueError(f"mask_directory {directory} holds no {prefix}NNNNNN.npz files")
    expected = _hash_map(raw["expected_hashes"], "expected_hashes")
    missing = [str(path) for path in files if str(path) not in expected]
    if missing:
        raise ValueError(f"expected_hashes does not cover mask files {missing}")
    pins = []
    for path in files:
        actual = file_hash(path)
        if expected[str(path)] != actual:
            raise ValueError(f"mask file hash differs from expected: {path}")
        pins.append({"name": f"mask:{path.name}", "path": str(path), "sha256": actual})
    if raw.get("prompts_json") is not None:
        pins.append(_pin(_workspace_file(raw["prompts_json"], "prompts_json"), "prompts"))
    source_ep = ep if raw.get("source_episode") is None else Episode(
        _absolute(raw["source_episode"], "source_episode"))
    pins += _source_episode_pins(source_ep, camera)
    normalized = dict(raw, mask_directory=str(directory), camera=camera,
                      source_episode=(None if raw.get("source_episode") is None
                                      else str(source_ep.root)),
                      expected_hashes=mask_hashes)
    normalized.setdefault("max_width", 640)
    normalized.setdefault("mask_format", "ids_masks")
    normalized.setdefault("filename_prefix", prefix)
    return _block(normalized, {"requested": None, "run_id": None}, pins, [])


def _hash_map(value: object, name: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty mapping of path to SHA-256")
    result = {}
    for key, digest_value in value.items():
        path = _absolute(key, f"{name} path").resolve()
        if not isinstance(digest_value, str) or not _HEX64.fullmatch(digest_value):
            raise ValueError(f"{name} values must be lowercase SHA-256 hex")
        result[str(path)] = digest_value
    return result


def _execute_mask_import(ep: Episode, config: Mapping, plan, report):
    from viki.perception import import_camera_masks
    kwargs = dict(config)
    kwargs["mask_directory"] = str(Path(config["mask_directory"]))
    if kwargs.get("source_episode") is not None:
        kwargs["source_episode"] = Episode(Path(kwargs["source_episode"]))
    return import_camera_masks(ep, **kwargs)


# ──────────────────────────── mask tracking ───────────────────────────────


def _normalize_mask_track(ep: Episode, config: Mapping, options: Mapping) -> dict:
    from viki.perception import parse_camera_mask_tracking_config
    cfg = parse_camera_mask_tracking_config(dict(config), ep=ep)
    source = cfg.source_episode or ep
    pins = _source_episode_pins(source, cfg.camera)
    checkpoint = Path(cfg.checkpoint)
    if not checkpoint.is_file():
        raise ValueError(f"SAM checkpoint is not present: {checkpoint}")
    actual = file_hash(checkpoint)
    if actual != cfg.checkpoint_sha256:
        raise ValueError("SAM checkpoint SHA-256 differs from the declared pin")
    pins.append({"name": "sam_checkpoint", "path": str(checkpoint.resolve()),
                 "sha256": actual})
    upstream = []
    if cfg.prompts_json is not None:
        prompts_path = Path(cfg.prompts_json)
        pins.append(_pin(prompts_path, "prompts"))
        # A versioned camera_prompts seed carries its own source binding. Pin
        # that binding JSON and its run, so editing the seed or the capture it
        # was annotated on cannot silently reuse a mask-track request.
        seed = _camera_prompts_seed(prompts_path)
        if seed is not None:
            seed_camera = seed.get("camera")
            seed_roles = {int(key): str(value)
                          for key, value in (seed.get("roles") or {}).items()}
            expected_roles = {int(v): "person" for v in cfg.person_ids}
            expected_roles.update({int(v): "object" for v in cfg.object_ids})
            if seed_camera != cfg.camera or seed_roles != expected_roles:
                raise ValueError("prompt seed camera/roles differ from the mask_track config")
            run_id = prompts_path.parent.name
            if (prompts_path.name == "camera_prompts.json"
                    and prompts_path.parent.parent.name == "camera_prompts"):
                directory = _run_directory(ep, "camera_prompts", run_id)
                pins.append(_pin(directory / "camera_prompts.json",
                                 "camera_prompts:seed"))
                upstream.append({"stage": "camera_prompts", "run_id": run_id})
    if cfg.seed_revision is not None:
        directory = _run_directory(ep, "camera_masks", cfg.seed_revision)
        if not directory.is_dir():
            raise ValueError(f"seed revision {cfg.seed_revision} is missing")
        pins += _mask_run_pins(directory)
        upstream.append({"stage": "camera_masks", "run_id": cfg.seed_revision})
    normalized = {
        "camera": cfg.camera, "person_ids": list(cfg.person_ids),
        "object_ids": list(cfg.object_ids),
        "source_episode": None if cfg.source_episode is None else str(source.root),
        "prompts_json": None if cfg.prompts_json is None else str(cfg.prompts_json),
        "seed_revision": cfg.seed_revision, "provenance": json_value(cfg.provenance),
        "max_width": int(cfg.max_width), "checkpoint": str(cfg.checkpoint),
        "checkpoint_sha256": cfg.checkpoint_sha256, "model": cfg.model,
        "propagation_profile": cfg.propagation_profile,
    }
    return _block(normalized, {"requested": None, "run_id": None}, pins, upstream)


def _execute_mask_track(ep: Episode, config: Mapping, plan, report):
    from viki.perception import parse_camera_mask_tracking_config, track_camera_masks
    cfg = parse_camera_mask_tracking_config(dict(config), ep=ep)
    return track_camera_masks(ep, cfg, report=report)


# ───────────────────────────── camera plate ───────────────────────────────


def _camera_plate_config(value: Mapping):
    from viki.contracts import PhotographicPlateConfig
    from viki.reconstruction import CameraPlateConfig, PersonMaskRevision
    allowed = frozenset(field.name for field in dataclass_fields(CameraPlateConfig))
    raw = _strict_keys(value, allowed, "camera_plate")
    for key in ("camera_id", "camera_masks_run"):
        if key not in raw:
            raise ValueError(f"camera_plate requires {key}")
    plate_value = raw.pop("plate", None)
    if plate_value is None:
        plate = PhotographicPlateConfig()
    else:
        allowed_plate = frozenset(field.name
                                  for field in dataclass_fields(PhotographicPlateConfig))
        plate = PhotographicPlateConfig(**_strict_keys(
            plate_value, allowed_plate, "camera_plate.plate"))
    revisions = raw.pop("additional_person_masks", ())
    raw["additional_person_masks"] = tuple(
        PersonMaskRevision(run_id=str(item["run_id"]),
                           person_ids=(None if item.get("person_ids") is None
                                       else tuple(int(v) for v in item["person_ids"])))
        for item in revisions
    )
    raw["camera_episode"] = (None if raw.get("camera_episode") is None else Episode(
        _absolute(raw["camera_episode"], "camera_episode")))
    raw["object_meshes"] = tuple(
        (str(name), Path(_workspace_file(path, "object_meshes")))
        for name, path in raw.pop("object_meshes", ())
    )
    tracks = raw.get("object_tracks")
    raw["object_tracks"] = (None if tracks is None else Path(
        _workspace_file(tracks, "object_tracks")))
    return CameraPlateConfig(plate=plate, **raw)


def _normalize_camera_plate(ep: Episode, config: Mapping, options: Mapping) -> dict:
    from viki.perception import camera_mask_revision
    cfg = _camera_plate_config(config)
    pins, upstream = [], []
    for revision in (cfg.camera_masks_run,
                     *[item.run_id for item in cfg.additional_person_masks]):
        revision_info = camera_mask_revision(ep, revision)
        metadata = revision_info.get("metadata", revision_info)
        if metadata.get("camera_id") != cfg.camera_id:
            raise ValueError(f"mask revision {revision} is not for {cfg.camera_id}")
        directory = _run_directory(ep, "camera_masks", revision)
        pins += _mask_run_pins(directory)
        upstream.append({"stage": "camera_masks", "run_id": revision})
    source = cfg.camera_episode or ep
    pins += _source_episode_pins(source, cfg.camera_id)
    pins += _object_mesh_pins(cfg.object_meshes, cfg.object_tracks)
    return _block(cfg.describe(), {"requested": None, "run_id": None},
                  pins, upstream)


def _execute_camera_plate(ep: Episode, config: Mapping, plan, report):
    from viki.reconstruction import prepare_camera_plate
    cfg = _camera_plate_config(config)
    return prepare_camera_plate(ep, cfg, report=report)


# ─────────────────────────── background import ────────────────────────────

_BACKGROUND_IMPORT_KEYS = frozenset(
    {"layers_dir", "background", "depth", "provenance", "expected_hashes"})


def _normalize_background_import(ep, config, options) -> dict:
    raw = _strict_keys(config, _BACKGROUND_IMPORT_KEYS, "background_import")
    for key in ("layers_dir", "background", "expected_hashes", "provenance"):
        if key not in raw:
            raise ValueError(f"background_import requires {key}")
    layers = _absolute(raw["layers_dir"], "layers_dir")
    if not layers.is_dir():
        raise ValueError(f"layers_dir does not exist: {layers}")
    background = _absolute(raw["background"], "background")
    depth = (None if raw.get("depth") is None
             else _absolute(raw["depth"], "depth"))
    pins = [_pin(layers / "layers.json", "layers"), _pin(background, "background")]
    if depth is not None:
        pins.append(_pin(depth, "depth"))
    plate, holes = layers / "plate.png", layers / "holes.png"
    if plate.is_file() != holes.is_file():
        raise ValueError("plate.png and holes.png must both exist or neither")
    if plate.is_file():
        pins += [_pin(plate, "plate"), _pin(holes, "holes")]
    expected = _hash_map(raw["expected_hashes"], "expected_hashes")
    for entry in pins:
        if entry["path"] not in expected:
            raise ValueError(
                f"expected_hashes does not cover {entry['path']}")
        if expected[entry["path"]] != entry["sha256"]:
            raise ValueError(f"imported file hash differs from expected: {entry['path']}")
    normalized = dict(raw, layers_dir=str(layers), background=str(background),
                      depth=None if depth is None else str(depth),
                      expected_hashes={entry["path"]: entry["sha256"] for entry in pins})
    return _block(normalized, {"requested": None, "run_id": None}, pins, [])


def _execute_background_import(ep, config, plan, report):
    from viki.reconstruction import import_camera_background
    kwargs = dict(config)
    kwargs["layers_dir"] = str(Path(config["layers_dir"]))
    if kwargs.get("depth") is not None:
        kwargs["depth"] = str(Path(kwargs["depth"]))
    kwargs["background"] = str(Path(kwargs["background"]))
    return import_camera_background(ep, **kwargs)


# ────────────────────────── background restore ────────────────────────────

_BACKGROUND_RESTORE_KEYS = frozenset(
    {"layers_dir", "backend", "model_dir", "initial_background_run", "edit_mask"})


def _normalize_background_restore(ep, config, options) -> dict:
    raw = _strict_keys(config, _BACKGROUND_RESTORE_KEYS, "background_restore")
    if "layers_dir" not in raw or "backend" not in raw:
        raise ValueError("background_restore requires layers_dir and backend")
    backend = raw["backend"]
    if backend not in {"lama", "migan", "flux_klein"}:
        raise ValueError("unsupported local restoration backend")
    layers = _absolute(raw["layers_dir"], "layers_dir")
    if not layers.is_dir():
        raise ValueError(f"layers_dir does not exist: {layers}")
    model_dir = _workspace_dir(raw.get("model_dir", "models/reconstruction"),
                               "model_dir")
    weights = sorted(path for path in model_dir.rglob("*") if path.is_file())
    if not weights:
        raise ValueError(
            f"{backend} weights are not present in model_dir {model_dir}; "
            "a CPU worker may normalize this request but nothing can execute it")
    pins = [_pin(layers / "layers.json", "layers"),
            _pin(layers / "plate.png", "plate"), _pin(layers / "holes.png", "holes")]
    for name in ("depth.npz", "background_depth.npz"):
        if (layers / name).is_file():
            pins.append(_pin(layers / name, name))
            break
    pins += [_pin(path, f"weights:{path.name}") for path in weights]
    upstream = []
    initial = raw.get("initial_background_run")
    if initial is not None:
        directory = _run_directory(ep, "scene_background", initial)
        for name in ("background.json", "background.png", "background_depth.npz",
                     "layers.json"):
            pins.append(_pin(directory / name, f"initial:{name}"))
        upstream.append({"stage": "scene_background", "run_id": initial})
    edit = raw.get("edit_mask")
    if edit is not None:
        pins.append(_pin(_workspace_file(edit, "edit_mask"), "edit_mask"))
    normalized = dict(raw, layers_dir=str(layers), backend=backend,
                      model_dir=str(model_dir),
                      edit_mask=None if edit is None else str(
                          _workspace_file(edit, "edit_mask")))
    return _block(normalized, {"requested": None, "run_id": None}, pins, upstream)


def _workspace_dir(value: object, name: str) -> Path:
    resolved = normalize_workspace_path(str(value).strip(), name=name)
    path = Path(resolved)
    if not path.is_dir():
        raise ValueError(f"{name} is not a directory: {path}")
    return path


def _execute_background_restore(ep, config, plan, report):
    from viki.reconstruction import restore_camera_background
    return restore_camera_background(
        ep, config["layers_dir"], config["backend"],
        model_dir=config["model_dir"],
        initial_background_run=config.get("initial_background_run"),
        edit_mask=config.get("edit_mask"), report=report)


# ──────────────────────── photographic recipe ─────────────────────────────

_RECIPE_KEYS = frozenset({
    "plan_id", "backgrounds", "object_assets_path", "renderer_profile",
    "comparison_camera", "diagnostics",
})


def _recipe_config(value: Mapping):
    from viki.contracts import PhotographicRecipeConfig
    raw = _strict_keys(value, _RECIPE_KEYS, "photographic_recipe")
    for key in ("plan_id", "backgrounds", "object_assets_path"):
        if key not in raw:
            raise ValueError(f"photographic_recipe requires {key}")
    kwargs = dict(plan_id=raw["plan_id"], backgrounds=dict(raw["backgrounds"]),
                  object_assets_path=raw["object_assets_path"],
                  comparison_camera=raw.get("comparison_camera"),
                  diagnostics=raw.get("diagnostics", False))
    if "renderer_profile" in raw:
        kwargs["renderer_profile"] = raw["renderer_profile"]
    return PhotographicRecipeConfig(**kwargs)


def _recipe_config_value(cfg) -> dict:
    # MappingProxyType in ``backgrounds`` is serialized as an explicit dict,
    # never through ``asdict``.
    return {
        "plan_id": cfg.plan_id,
        "backgrounds": dict(cfg.backgrounds),
        "object_assets_path": cfg.object_assets_path,
        "renderer_profile": cfg.renderer_profile,
        "comparison_camera": cfg.comparison_camera,
        "diagnostics": cfg.diagnostics,
    }


def _normalize_photographic_recipe(ep, config, options) -> dict:
    from viki.synthesis import photographic_recipe_inputs
    cfg = _recipe_config(config)
    preflight = photographic_recipe_inputs(ep, cfg)
    value = _recipe_config_value(cfg)
    value["plan_id"] = preflight["plan"]["run_id"]
    # A background mapping is unordered identity: JSON persistence sorts its
    # keys, so pin/upstream list order must not inherit the caller's insertion
    # order. Everything explicitly ordered (object IDs, frames, commands,
    # camera lists) is passed through untouched.
    inputs = sorted(preflight["inputs"],
                    key=lambda entry: (str(entry.get("path", "")),
                                       str(entry.get("name", ""))))
    upstream = sorted(preflight["upstream"],
                      key=lambda entry: (str(entry.get("stage", "")),
                                         str(entry.get("run_id", ""))))
    return _block(value, preflight["plan"], inputs, upstream,
                  preflight["details"])


def _execute_photographic_recipe(ep, config, plan, report):
    from viki.synthesis import save_photographic_recipe
    return save_photographic_recipe(ep, _recipe_config(config))


# ──────────────────────── photographic render ─────────────────────────────

_RENDER_KEYS = frozenset({"recipe_run_id", "keep_frames"})


def _normalize_photographic_render(ep, config, options) -> dict:
    from viki.synthesis import photographic_render_inputs
    raw = _strict_keys(config, _RENDER_KEYS, "photographic_render")
    if "recipe_run_id" not in raw:
        raise ValueError("photographic_render requires recipe_run_id")
    run_id = raw["recipe_run_id"]
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("recipe_run_id must be a non-empty string")
    keep = raw.get("keep_frames", False)
    if type(keep) is not bool:
        raise ValueError("keep_frames must be a boolean")
    preflight = photographic_render_inputs(ep, run_id)
    return _block({"recipe_run_id": run_id, "keep_frames": keep},
                  {"requested": None, "run_id": None},
                  preflight["inputs"], preflight["upstream"], preflight["details"])


def _execute_photographic_render(ep, config, plan, report):
    from viki.synthesis import render_photographic_recipe
    return render_photographic_recipe(
        ep, config["recipe_run_id"], report=report,
        keep_frames=config.get("keep_frames", False))


# ─────────────────────────────── replay ──────────────────────────────────


def _normalize_replay(ep, config, options) -> dict:
    raw = _strict_keys(config, frozenset({"driver", "plan_id"}), "replay")
    driver = raw.get("driver", "dryrun")
    if not isinstance(driver, str) or not driver.strip():
        raise ValueError("driver must be a non-empty string")
    plan = _resolve_plan(ep, options.get("plan_id", raw.get("plan_id")))
    pins = _plan_pins(ep, plan["run_id"])
    normalized = {"driver": driver, "plan_id": plan["run_id"]}
    return _block(normalized, plan, pins, [{"stage": "retarget",
                                            "run_id": plan["run_id"]}])


def _execute_replay(ep, config, plan, report):
    from viki.replay import replay_episode
    return replay_episode(ep, driver=config["driver"], plan_id=plan["run_id"])


# ───────────────────────── trajectory export ─────────────────────────────


def _normalize_trajectory_export(ep, config, options) -> dict:
    raw = _strict_keys(config, frozenset({"out_dir", "name", "plan_id",
                                          "synthesis_run_id"}),
                       "trajectory_export")
    if "out_dir" not in raw:
        raise ValueError("trajectory_export requires out_dir")
    out_dir = _absolute(raw["out_dir"], "out_dir")
    name = raw.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()
                             or Path(name).name != name):
        raise ValueError("name must be a plain non-empty dataset name")
    if out_dir.exists():
        raise ValueError(f"trajectory_export refuses an existing output: {out_dir}")
    # HTTP always forwards its plan selector, so a null transport value must
    # not shadow the configured plan and silently fall back to the active run.
    selector = options.get("plan_id")
    if selector is None:
        selector = raw.get("plan_id")
    plan = _resolve_plan(ep, selector)
    # The export consumes the pinned plan run, never whatever is active later.
    selected = plan_episode(ep, plan["run_id"], require_current=True)
    pins = _plan_pins(ep, plan["run_id"])
    # Everything the bundle reads is pinned, including the scoped label/meta
    # view and the optional sidecars, so an edit between enqueue and execution
    # is rejected instead of silently exported. The export stage's own status
    # entry is excluded: writing it must not make this request stale.
    if selected.cln_npz.is_file():
        pins.append(_pin(selected.cln_npz, "cln"))
    meta_pin = _scoped_json_pin(
        ep, ep.meta_path,
        ("labels", "task", "demonstrator", "calibration_preset"), "meta_labels")
    if meta_pin:
        pins.append(meta_pin)
    status_pin = _scoped_json_pin(
        ep, ep.status_path, ("stages",), "status_scoped",
        {"stages": ["export"]})
    if status_pin:
        pins.append(status_pin)
    plan_status = _scoped_json_pin(
        ep, manifest_path(ep, "retarget", plan["run_id"]).parent / "status.json",
        ("stages",), "plan_status_scoped", {"stages": ["export"]})
    if plan_status:
        pins.append(plan_status)
    for stage, path in (("object_model", selected.object_models_npz),
                        ("object_relative", selected.object_relative_npz),
                        ("replay", selected.replay_h5)):
        if path.is_file() and stage_done(selected, stage):
            pins.append(_pin(path, f"optional:{stage}"))
    synthesis_run_id = raw.get("synthesis_run_id")
    if synthesis_run_id is not None:
        if not isinstance(synthesis_run_id, str) or not synthesis_run_id.strip():
            raise ValueError("synthesis_run_id must be a non-empty string")
        from viki.export import render_export_inputs
        rgb = render_export_inputs(selected, synthesis_run_id, plan["run_id"])
        pins.extend(rgb["inputs"])
    normalized = {"out_dir": str(out_dir), "name": name,
                  "plan_id": plan["run_id"],
                  "synthesis_run_id": synthesis_run_id}
    upstream = [{"stage": "retarget", "run_id": plan["run_id"]}]
    if synthesis_run_id is not None:
        for entry in rgb["upstream"]:
            if entry not in upstream:
                upstream.append(entry)
    return _block(normalized, plan, pins, upstream)


def _execute_trajectory_export(ep, config, plan, report):
    from viki.export import export_trajectories
    return export_trajectories([str(ep.root)], config["out_dir"],
                               name=config.get("name"), plan_id=plan["run_id"],
                               synthesis_run_id=config.get("synthesis_run_id"))


# ─────────────────────────────── registry ─────────────────────────────────

_ADAPTERS: dict[str, _Adapter] = {
    "articulated_retarget": _Adapter(
        "articulated_retarget", _normalize_articulated, _execute_articulated,
        OperationCapability(
            "articulated_retarget", "experimental", "cpu",
            "Pinned articulated retarget with a normalized config and inputs.")),
    "mask_import": _Adapter(
        "mask_import", _normalize_mask_import, _execute_mask_import,
        OperationCapability(
            "mask_import", "reviewed", "cpu",
            "Import reviewed camera masks from an explicit directory.")),
    "mask_track": _Adapter(
        "mask_track", _normalize_mask_track, _execute_mask_track,
        OperationCapability(
            "mask_track", "experimental", "gpu",
            "Track one camera with the pinned SAM 2 checkpoint.", gpu=True),
        gpu_modules=("torch", "sam2")),
    "camera_plate": _Adapter(
        "camera_plate", _normalize_camera_plate, _execute_camera_plate,
        OperationCapability(
            "camera_plate", "reviewed", "cpu",
            "Build a camera plate from pinned mask revisions.")),
    "background_import": _Adapter(
        "background_import", _normalize_background_import,
        _execute_background_import,
        OperationCapability(
            "background_import", "reviewed", "cpu",
            "Import a reviewed photographic background and measured depth.")),
    "background_restore": _Adapter(
        "background_restore", _normalize_background_restore,
        _execute_background_restore,
        OperationCapability(
            "background_restore", "experimental", "gpu",
            "Neural background restoration with pinned local weights.", gpu=True),
        gpu_modules=("torch",)),
    "photographic_recipe": _Adapter(
        "photographic_recipe", _normalize_photographic_recipe,
        _execute_photographic_recipe,
        OperationCapability(
            "photographic_recipe", "reviewed", "cpu",
            "Publish an immutable photographic batch recipe.", requires_plan=True)),
    "photographic_render": _Adapter(
        "photographic_render", _normalize_photographic_render,
        _execute_photographic_render,
        OperationCapability(
            "photographic_render", "experimental", "gpu",
            "Render a pinned recipe with NVIDIA Warp.", gpu=True),
        gpu_modules=("torch", "warp")),
    "replay": _Adapter(
        "replay", _normalize_replay, _execute_replay,
        OperationCapability(
            "replay", "reviewed", "cpu",
            "Offline dry-run of one exact plan run.", requires_plan=True)),
    "trajectory_export": _Adapter(
        "trajectory_export", _normalize_trajectory_export,
        _execute_trajectory_export,
        OperationCapability(
            "trajectory_export", "reviewed", "cpu",
            "Export one episode's exact plan as a trajectory bundle.",
            requires_plan=True)),
}


def _adapter(kind: object) -> _Adapter:
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("operation kind must be a non-empty string")
    name = kind.strip()
    if name in _ADAPTERS:
        return _ADAPTERS[name]
    if name in RESERVED_KINDS:
        raise OperationNotImplemented(
            f"operation {name!r} is not implemented yet (NEXT_SMALL_TASK); "
            f"implemented: {', '.join(sorted(_ADAPTERS))}")
    raise ValueError(
        f"unknown operation kind {name!r}; expected one of "
        f"{', '.join(sorted(_ADAPTERS))}")


def list_capabilities() -> tuple[OperationCapability, ...]:
    """Return only the operations this module actually implements."""
    return tuple(_ADAPTERS[name].capability for name in sorted(_ADAPTERS))


# ───────────────────────────── normalize/execute ─────────────────────────


def normalize_operation(ep: Episode, kind: str, config: Mapping, **options) -> dict:
    """Build the canonical JSON request for one offline operation."""
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    # Canonicalize once, before any adapter builds pins: every operation then
    # pins the same absolute episode view regardless of the caller's CWD
    # (Python, CLI and HTTP). An episode that is already absolute keeps its
    # exact root, so existing request fingerprints are unchanged.
    canonical_root = Path(
        normalize_workspace_path(str(ep.root), name="episode")).resolve()
    canonical_plan = None
    if ep.plan_run_dir is not None:
        canonical_plan = Path(normalize_workspace_path(
            str(ep.plan_run_dir), name="plan_run_dir")).resolve()
    # Always rebuild the view: a root that is already absolute keeps its exact
    # path (and existing fingerprints), while a relative root can never leak
    # into pins and self-stale the request.
    ep = Episode(root=canonical_root, plan_run_dir=canonical_plan)
    adapter = _adapter(kind)
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    unknown = sorted(set(options).difference(_OPTION_KEYS))
    if unknown:
        raise ValueError(f"unknown operation option(s): {', '.join(unknown)}")
    requested_lane = options.get("lane")
    lane = requested_lane or adapter.capability.lane
    # extract chooses its lane from the configured provider; every other
    # operation has one fixed lane.
    if (requested_lane is not None and adapter.kind != "extract"
            and requested_lane != adapter.capability.lane):
        raise ValueError(
            f"operation {adapter.kind!r} runs on lane "
            f"{adapter.capability.lane!r}, not {requested_lane!r}")
    body = adapter.normalize(ep, config, options)
    if body["plan"]["run_id"] is not None:
        _validate_run_id(body["plan"]["run_id"])
    request = {
        "schema": SCHEMA,
        "kind": adapter.kind,
        "episode": str(Path(ep.root).expanduser().resolve()),
        "lane": body.get("lane", lane),
        "plan": body["plan"],
        "config": body["config"],
        "inputs": body["inputs"],
        "upstream": body["upstream"],
        "details": body.get("details", {}),
        "dependencies": _dependency_versions(f"viki.workflows:{adapter.kind}"),
    }
    request["fingerprint"] = _fingerprint(request)
    return request


def _validate_run_id(run_id: object) -> str:
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id \
            or run_id in {".", ".."} or "\\" in run_id:
        raise ValueError("run ID must be a plain non-empty path component")
    return run_id


def _validate_request(request: Mapping) -> dict:
    if not isinstance(request, Mapping):
        raise ValueError("request must be a mapping")
    unknown = sorted(set(request).difference(_REQUEST_KEYS))
    if unknown:
        raise ValueError(f"unknown request key(s): {', '.join(unknown)}")
    missing = sorted(_REQUEST_KEYS.difference(request))
    if missing:
        raise ValueError(f"missing request key(s): {', '.join(missing)}")
    request = json_value(request)
    if request.get("schema") != SCHEMA:
        raise ValueError(f"unsupported request schema {request.get('schema')!r}")
    _adapter(request["kind"])
    episode = request["episode"]
    if not isinstance(episode, str) or not Path(episode).is_absolute():
        raise ValueError("request episode path must be absolute")
    plan = request["plan"]
    if not isinstance(plan, Mapping) or set(plan) != _PLAN_KEYS:
        raise ValueError("request plan must hold requested and run_id")
    if plan["run_id"] is not None:
        _validate_run_id(plan["run_id"])
    if request["fingerprint"] != _fingerprint(request):
        raise ValueError("request fingerprint does not match its contents")
    return request


def _changed_inputs(old: Mapping, new: Mapping) -> list[str]:
    # Missing optional inputs carry ``sha256: None``; compare them by presence
    # and hash rather than requiring a digest that does not exist.
    old_map = {entry.get("path"): entry.get("sha256") for entry in old["inputs"]}
    new_map = {entry.get("path"): entry.get("sha256") for entry in new["inputs"]}
    return [str(path) for path in sorted(set(old_map) | set(new_map), key=str)
            if old_map.get(path) != new_map.get(path)]


def _require_worker(adapter: _Adapter, lane: str) -> None:
    modules = adapter.gpu_modules
    if lane == "gpu" and not modules:
        modules = ("torch",)
    if lane == "cpu":
        modules = ()
    missing = [module for module in modules
               if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(
            f"operation {adapter.kind!r} needs a GPU worker with "
            f"{', '.join(missing)}; this interpreter is not that worker")
    if adapter.kind == "photographic_render":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "photographic_render needs a worker with an available CUDA device")


def execute_operation(request: Mapping, report=None):
    """Recheck a normalized request and run it, or fail before admitting a Run.

    Every pinned input, upstream run, plan resolution, dependency and the
    fingerprint itself are recomputed through the same normalizer immediately
    before dispatch. GPU operations additionally verify that the executing
    interpreter really is their worker; a CPU web process never executes one.
    """
    if report is not None and not callable(report):
        raise TypeError("report must be callable or None")
    req = _validate_request(request)
    adapter = _adapter(req["kind"])
    ep = Episode(root=Path(req["episode"]))
    if not ep.root.is_dir():
        raise ValueError(f"episode directory does not exist: {ep.root}")
    options = {"lane": req["lane"]}
    if req["plan"]["run_id"] is not None:
        # Re-normalizing an input-plan request must use the pinned run, never
        # the informational alias: an active/name flip must not reject a
        # queued request that already names the exact run.
        options["plan_id"] = req["plan"]["run_id"]
    elif req["plan"]["requested"] is not None:
        options["plan_id"] = req["plan"]["requested"]
    fresh = normalize_operation(ep, req["kind"], req["config"], **options)
    if fresh["fingerprint"] != req["fingerprint"]:
        changed = _changed_inputs(req, fresh)
        upstream_diff = [entry for entry in fresh["upstream"]
                         if entry not in req["upstream"]]
        detail = (f"changed pinned inputs: {changed}" if changed
                  else f"upstream runs: {upstream_diff}" if upstream_diff
                  else "configuration, plan resolution or dependencies changed")
        raise ValueError(
            "request is stale or was altered after normalization; "
            f"re-normalize before execution ({detail})")

    _require_worker(adapter, req["lane"])
    return _json_result(adapter.execute(ep, req["config"], req["plan"], report))


def _json_result(value):
    if hasattr(value, "_asdict"):
        return json_value(value._asdict())
    if is_dataclass(value):
        return json_value(value)
    return json_value(value) if not isinstance(value, str) else value


def request_to_json(request: Mapping) -> str:
    """Stable JSON text for a request: sorted keys, tuples and paths as JSON."""
    return json.dumps(json_value(_validate_request(request)), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True)


def request_from_json(text: str) -> dict:
    """Parse and validate a request written by :func:`request_to_json`."""
    if not isinstance(text, str):
        raise TypeError("request JSON must be a string")
    return _validate_request(json.loads(text))


# ─────────────────────────── legacy offline stages ────────────────────────
#
# Adapters for the stages the legacy SceneJobStore/CLI already execute. They
# keep the legacy request field names (``source_run_id``, ``resume_run_id``,
# ``evaluation_episode``, ``evaluation_role``) so the job store can delegate to
# this dispatch without rewriting its JSON, and they call the same public
# validators, config DTOs and stage entry points as the CLI.


def _strict_dataclass(cls, raw: Mapping, kind: str):
    allowed = frozenset(field.name for field in dataclass_fields(cls))
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ValueError(f"unknown {kind} config field(s): {', '.join(unknown)}")
    try:
        return cls(**dict(raw))
    except TypeError as exc:
        raise ValueError(f"invalid {kind} config: {exc}") from exc


def _signature_kwargs(function, raw: Mapping, kind: str,
                      *, ignore: tuple[str, ...] = ()) -> dict:
    import inspect
    allowed = {name for name, parameter in
               inspect.signature(function).parameters.items()
               if parameter.kind is not inspect.Parameter.POSITIONAL_ONLY}
    allowed -= set(ignore)
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise ValueError(f"unknown {kind} config field(s): {', '.join(unknown)}")
    return dict(raw)


def _recording_pins(ep: Episode) -> list[dict]:
    if not ep.raw_dir.is_dir():
        raise ValueError(f"episode {ep.id} has no raw recording")
    pins = [_pin(path, f"raw:{path.name}")
            for path in sorted(ep.raw_dir.iterdir()) if path.is_file()]
    if not pins:
        raise ValueError(f"episode {ep.id} has no recorded files")
    pins.append(_scoped_meta(ep))
    return pins


def _reconstruction_run_pins(ep: Episode, run_id: str) -> tuple[list[dict], str]:
    from viki.reconstruction import reconstruction_artifact
    scene = reconstruction_artifact(ep, run_id, "scene.json")
    stage = scene.parent.parent.name
    check = freshness(ep, stage, run_id)
    if check["state"] != "current":
        raise ValueError(f"{stage} run {run_id!r} is not current: {check['reasons']}")
    return ([_pin(scene, "scene_json"),
             _pin(manifest_path(ep, stage, run_id), "run_manifest")], stage)


def _no_plan() -> dict:
    return {"requested": None, "run_id": None}


def _normalize_scene_prepare(ep, config, options) -> dict:
    from viki.contracts import ScenePreparationConfig
    from viki.reconstruction import validate_preparation_config
    raw = _strict_keys(config, frozenset(
        field.name for field in dataclass_fields(ScenePreparationConfig))
        | {"force"}, "scene_prepare")
    force = bool(raw.pop("force", False))
    raw["cameras"] = tuple(raw.get("cameras", ()))
    cfg = ScenePreparationConfig(**raw)
    validate_preparation_config(cfg)
    return _block(dict(json_value(cfg), force=force), _no_plan(),
                  _recording_pins(ep), [])


def _execute_scene_prepare(ep, config, plan, report):
    from viki.contracts import ScenePreparationConfig
    from viki.reconstruction import prepare_scene_inputs
    value = dict(config)
    value["cameras"] = tuple(value.get("cameras", ()))
    force = bool(value.pop("force", False))
    return prepare_scene_inputs(ep, ScenePreparationConfig(**value),
                                report=report, force=force)


def _normalize_scene_clean(ep, config, options) -> dict:
    from viki.contracts import SceneCleaningConfig
    from viki.reconstruction import validate_cleaning_config
    raw = _strict_keys(config, frozenset(
        field.name for field in dataclass_fields(SceneCleaningConfig))
        | {"source_run_id"}, "scene_clean")
    if "source_run_id" not in raw:
        raise ValueError("scene_clean requires source_run_id")
    source = raw.pop("source_run_id")
    cfg = SceneCleaningConfig(**raw)
    validate_cleaning_config(cfg)
    pins, stage = _reconstruction_run_pins(ep, source)
    upstream = [{"stage": stage, "run_id": source}]
    if cfg.object_run_id is not None:
        object_pins, object_stage = _reconstruction_run_pins(ep, cfg.object_run_id)
        pins += object_pins
        upstream.append({"stage": object_stage, "run_id": cfg.object_run_id})
    return _block(dict(source_run_id=source, **json_value(cfg)),
                  _no_plan(), pins, upstream)


def _execute_scene_clean(ep, config, plan, report):
    from viki.contracts import SceneCleaningConfig
    from viki.reconstruction import clean_scene_inputs
    value = dict(config)
    source = value.pop("source_run_id")
    return clean_scene_inputs(ep, source, SceneCleaningConfig(**value), report=report)


def _normalize_scene_train(ep, config, options) -> dict:
    from viki.contracts import GaussianTrainingConfig
    from viki.reconstruction import validate_training_config
    raw = _strict_keys(config, frozenset(
        field.name for field in dataclass_fields(GaussianTrainingConfig))
        | {"source_run_id", "resume_run_id"}, "scene_train")
    if "source_run_id" not in raw:
        raise ValueError("scene_train requires source_run_id")
    source = raw.pop("source_run_id")
    resume = raw.pop("resume_run_id", None)
    cfg = GaussianTrainingConfig(**raw)
    validate_training_config(cfg)
    pins, stage = _reconstruction_run_pins(ep, source)
    upstream = [{"stage": stage, "run_id": source}]
    if resume is not None:
        resume_manifest = manifest_path(ep, "scene_train", resume)
        if not resume_manifest.is_file():
            raise ValueError(f"resume run {resume!r} has no manifest")
        pins.append(_pin(resume_manifest, "resume_manifest"))
        upstream.append({"stage": "scene_train", "run_id": resume})
    return _block(dict(source_run_id=source,
                       resume_run_id=resume, **json_value(cfg)),
                  _no_plan(), pins, upstream)


def _execute_scene_train(ep, config, plan, report):
    from viki.contracts import GaussianTrainingConfig
    from viki.reconstruction import train_gaussian_scene
    value = dict(config)
    source = value.pop("source_run_id")
    resume = value.pop("resume_run_id", None)
    return train_gaussian_scene(ep, source, GaussianTrainingConfig(**value),
                                report=report, resume_run_id=resume)


def _normalize_scene_eval(ep, config, options) -> dict:
    from viki.perception import inspect_recording
    raw = _strict_keys(config, frozenset(
        {"source_run_id", "evaluation_episode", "evaluation_role"}),
        "scene_eval")
    for key in ("source_run_id", "evaluation_episode"):
        if key not in raw:
            raise ValueError(f"scene_eval requires {key}")
    role = raw.get("evaluation_role", "test")
    if role not in {"test", "development"}:
        raise ValueError("evaluation_role must be test or development")
    evaluation_ep = Episode(_absolute(raw["evaluation_episode"], "evaluation_episode"))
    recording = inspect_recording(evaluation_ep)
    if not recording.get("ready"):
        raise ValueError("held-out recording is incomplete")
    pins, stage = _reconstruction_run_pins(ep, raw["source_run_id"])
    pins += _recording_pins(evaluation_ep)
    normalized = {"source_run_id": raw["source_run_id"],
                  "evaluation_episode": str(evaluation_ep.root),
                  "evaluation_role": role}
    return _block(normalized, _no_plan(), pins,
                  [{"stage": stage, "run_id": raw["source_run_id"]}])


def _execute_scene_eval(ep, config, plan, report):
    from viki.reconstruction import evaluate_gaussian_scene
    return evaluate_gaussian_scene(
        ep, config["source_run_id"],
        Episode(Path(config["evaluation_episode"])), report=report,
        evaluation_role=config.get("evaluation_role", "test"))


def _normalize_scene_objects(ep, config, options) -> dict:
    from viki.contracts import ObjectAssetConfig
    from viki.reconstruction import validate_object_asset_config
    raw = _strict_keys(config, frozenset(
        field.name for field in dataclass_fields(ObjectAssetConfig))
        | {"source_run_id"}, "scene_objects")
    if "source_run_id" not in raw:
        raise ValueError("scene_objects requires source_run_id")
    source = raw.pop("source_run_id")
    cfg = ObjectAssetConfig(**raw)
    validate_object_asset_config(cfg)
    pins, stage = _reconstruction_run_pins(ep, source)
    return _block(dict(source_run_id=source, **json_value(cfg)),
                  _no_plan(), pins, [{"stage": stage, "run_id": source}])


def _execute_scene_objects(ep, config, plan, report):
    from viki.contracts import ObjectAssetConfig
    from viki.reconstruction import build_scene_objects
    value = dict(config)
    source = value.pop("source_run_id")
    return build_scene_objects(ep, source, ObjectAssetConfig(**value),
                               report=report)


# ──────────────────────── legacy perception stages ────────────────────────


def _normalize_extract(ep, config, options) -> dict:
    from viki.perception import extract_episode, extraction_input_preflight
    raw = dict(config)
    # Runtime defaults are never trusted from the wire: re-read this worker's
    # configuration through the owner helper so a changed web/worker snapshot
    # changes the fingerprint and rejects the stale request.
    raw.pop("defaults", None)
    kwargs = _signature_kwargs(extract_episode, raw, "extract",
                               ignore=("ep", "report"))
    preflight = extraction_input_preflight(ep, kwargs)
    values = dict(preflight["config"])
    values["defaults"] = preflight["defaults"]
    body = _block(values, _no_plan(), preflight["inputs"], [])
    body["lane"] = "gpu" if any(
        "cuda" in str(value).lower() for value in kwargs.values()) else "cpu"
    return body


def _execute_extract(ep, config, plan, report):
    from viki.perception import extract_episode
    kwargs = dict(config)
    kwargs.pop("defaults", None)
    return extract_episode(ep, report=report, **kwargs)


def _normalize_prepare(ep, config, options) -> dict:
    from viki.prepare import prepare_episode, prepare_input_preflight
    raw = dict(config)
    raw.pop("defaults", None)
    raw.pop("profile_spec", None)
    kwargs = _signature_kwargs(prepare_episode, raw, "prepare",
                               ignore=("ep", "report"))
    preflight = prepare_input_preflight(ep, kwargs)
    values = dict(preflight["config"])
    values["profile_spec"] = preflight["profile_spec"]
    values["defaults"] = preflight["defaults"]
    return _block(values, _no_plan(), preflight["inputs"], [])


def _execute_prepare(ep, config, plan, report):
    from viki.prepare import prepare_episode
    kwargs = dict(config)
    kwargs.pop("defaults", None)
    kwargs.pop("profile_spec", None)
    return prepare_episode(ep, report=report, **kwargs)


def _normalize_cloud(ep, config, options) -> dict:
    from viki.perception import build_cloud, cloud_input_preflight
    raw = dict(config)
    raw.pop("defaults", None)
    kwargs = _signature_kwargs(build_cloud, raw, "cloud",
                               ignore=("ep", "report"))
    if kwargs.get("output_dir") is not None:
        kwargs["output_dir"] = str(_absolute(kwargs["output_dir"], "output_dir"))
    preflight = cloud_input_preflight(ep, kwargs)
    values = dict(preflight["config"])
    values["defaults"] = preflight["defaults"]
    return _block(values, _no_plan(), preflight["inputs"], [])


def _execute_cloud(ep, config, plan, report):
    from viki.perception import build_cloud
    kwargs = dict(config)
    kwargs.pop("defaults", None)
    if kwargs.get("output_dir") is not None:
        kwargs["output_dir"] = Path(kwargs["output_dir"])
    return build_cloud(ep, report=report, **kwargs)


def _normalize_hand_fit(ep, config, options) -> dict:
    from viki.perception import fit_hand_input_preflight

    raw = _strict_keys(config, frozenset({"fit", "cloud"}), "hand_fit")
    preflight = fit_hand_input_preflight(ep, raw or None)
    return _block(preflight["config"], _no_plan(), preflight["inputs"], [])


def _execute_hand_fit(ep, config, plan, report):
    from viki.perception import fit_hand_episode

    return fit_hand_episode(ep, config, report=report)


# ───────────────────────────── legacy retarget ────────────────────────────


def _normalize_default_retarget(ep, config, options) -> dict:
    from viki.retarget import config_from_options
    incoming = dict(config)
    incoming.pop("defaults", None)
    raw = _strict_keys(incoming, frozenset({"robot", "options", "plan_id"}),
                       "default_retarget")
    robot = raw.get("robot")
    retarget_options = raw.get("options") or {}
    if not isinstance(retarget_options, Mapping):
        raise ValueError("retarget options must be a mapping")
    cfg = config_from_options(robot, dict(retarget_options))
    plan_name = raw.get("plan_id") or f"{cfg.robot}-{cfg.gripper}"
    plan_name = validate_plan_id(plan_name)
    pins = [_pin(ep.cln_npz, "cln_npz")]
    track = getattr(cfg, "object_track_path", None)
    if track:
        pins.append(_pin(_workspace_file(track, "object_track_path"),
                         "object_track"))
    elif cfg.object_grasp and ep.object_models_npz.is_file():
        pins.append(_pin(ep.object_models_npz, "object_models"))
    normalized = {"robot": robot, "options": json_value(dict(retarget_options)),
                  "plan_id": plan_name,
                  "defaults": configuration((
                      "RETARGET_", "MODELS_DIR", "ROBOT_DESCRIPTIONS_CACHE",
                      "PERCEPTION_HAND_POSE_SOURCE"))}
    details = {"effective_config": json_value(cfg)}
    return _block(normalized, {"requested": plan_name, "run_id": None},
                  pins, [], details)


def _execute_default_retarget(ep, config, plan, report):
    from viki.retarget import retarget_episode
    values = dict(config)
    values.pop("defaults", None)
    return retarget_episode(ep, robot=values.get("robot"),
                            options=dict(values.get("options") or {}),
                            plan_id=values.get("plan_id"), report=report)


def _normalize_object_relative(ep, config, options) -> dict:
    raw = _strict_keys(config, frozenset({"plan_id"}), "object_relative")
    plan = _resolve_plan(ep, options.get("plan_id", raw.get("plan_id")))
    pins = [_pin(ep.cln_npz, "cln_npz"),
            _pin(ep.object_models_npz, "object_models")]
    pins += _plan_pins(ep, plan["run_id"])
    return _block({"plan_id": plan["run_id"]}, plan, pins,
                  [{"stage": "retarget", "run_id": plan["run_id"]}])


def _execute_object_relative(ep, config, plan, report):
    from viki.object_centric import build_object_relative_episode
    return build_object_relative_episode(ep, plan_id=plan["run_id"])


_LEGACY_ADAPTERS: dict[str, _Adapter] = {
    "scene_prepare": _Adapter(
        "scene_prepare", _normalize_scene_prepare, _execute_scene_prepare,
        OperationCapability("scene_prepare", "legacy", "cpu",
                            "Legacy scene preparation from a recorded episode.")),
    "scene_clean": _Adapter(
        "scene_clean", _normalize_scene_clean, _execute_scene_clean,
        OperationCapability("scene_clean", "legacy", "cpu",
                            "Legacy scene cleaning from a reconstruction run.")),
    "scene_train": _Adapter(
        "scene_train", _normalize_scene_train, _execute_scene_train,
        OperationCapability("scene_train", "legacy", "gpu",
                            "Legacy Gaussian training with optional resume.",
                            gpu=True),
        gpu_modules=("torch", "gsplat")),
    "scene_eval": _Adapter(
        "scene_eval", _normalize_scene_eval, _execute_scene_eval,
        OperationCapability("scene_eval", "legacy", "gpu",
                            "Legacy held-out evaluation of a trained scene.",
                            gpu=True),
        gpu_modules=("torch",)),
    "scene_objects": _Adapter(
        "scene_objects", _normalize_scene_objects, _execute_scene_objects,
        OperationCapability("scene_objects", "legacy", "cpu",
                            "Legacy object asset build from a scene run.")),
    "extract": _Adapter(
        "extract", _normalize_extract, _execute_extract,
        OperationCapability("extract", "legacy", "cpu",
                            "Perception extraction; GPU lane only for a CUDA provider.")),
    "prepare": _Adapter(
        "prepare", _normalize_prepare, _execute_prepare,
        OperationCapability("prepare", "legacy", "cpu",
                            "rec.npz -> cln.npz with the CLI profile factory.")),
    "default_retarget": _Adapter(
        "default_retarget", _normalize_default_retarget,
        _execute_default_retarget,
        OperationCapability("default_retarget", "legacy", "cpu",
                            "Legacy RetargetConfig IK entry point.")),
    "object_relative": _Adapter(
        "object_relative", _normalize_object_relative,
        _execute_object_relative,
        OperationCapability("object_relative", "legacy", "cpu",
                            "Object-relative tracks from an exact plan run.",
                            requires_plan=True)),
    "cloud": _Adapter(
        "cloud", _normalize_cloud, _execute_cloud,
        OperationCapability("cloud", "legacy", "cpu",
                            "Viewer point-cloud artifact from the raw recording.")),
    "hand_fit": _Adapter(
        "hand_fit", _normalize_hand_fit, _execute_hand_fit,
        OperationCapability("hand_fit", "legacy", "cpu",
                            "Append hand-fit tracks to the clean episode.")),
}

_ADAPTERS.update(_LEGACY_ADAPTERS)


__all__ = [
    "SCHEMA", "RESERVED_KINDS", "OperationCapability", "OperationNotImplemented",
    "list_capabilities", "normalize_operation", "execute_operation",
    "request_to_json", "request_from_json",
]
