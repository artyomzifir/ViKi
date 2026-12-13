"""Content-addressed provenance for offline stages; no scheduler or hardware.

Manifests retain history. Freshness is computed from the saved inputs, outputs
and upstream manifests, rather than rewriting historical results as 'stale'.
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
from dataclasses import dataclass
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from functools import wraps, lru_cache
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
from typing import Any, Callable, Mapping
from uuid import uuid4

from viki.contracts import Episode

SCHEMA = "viki_run_v1"
_CURRENT: ContextVar = ContextVar("viki_run", default=None)
_PACKAGES = ("numpy", "scipy", "h5py", "pin", "pin-pink", "qpsolvers", "osqp",
             "gsplat", "torchvision", "plyfile",
             "mediapipe", "onnxruntime", "onnxruntime-gpu", "torch", "sam2",
             "opencv-python-headless", "robot_descriptions", "rtmlib", "pyrealsense2",
             "threadpoolctl", "xacrodoc", "trimesh", "pycollada", "open3d-cpu",
             "imageio-ffmpeg", "diffusers", "transformers", "accelerate", "peft",
             "huggingface-hub", "safetensors")


def json_value(value: Any) -> Any:
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    raise TypeError(f"cannot record configuration value {type(value).__name__}")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(json_value(value), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(json_value(value), sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    stat = path.stat()
    return _file_hash(str(path), stat.st_dev, stat.st_ino, stat.st_size,
                      stat.st_mtime_ns, stat.st_ctime_ns)


# A full multi-camera episode exceeds 4096 files in a single artifact. A
# smaller LRU evicts each observation before the next provenance walk and
# repeatedly hashes the entire recording. The stat identity remains part of
# the key, so editing/replacing any file still invalidates its digest.
@lru_cache(maxsize=65536)
def _file_hash(name, _dev, _inode, _size, _mtime, _ctime) -> str:
    h = hashlib.sha256()
    with Path(name).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def artifact(ep: Episode, path: str | Path) -> dict:
    # Keep the logical path (including a symlink) so changing a selected input
    # is detectable. Absolute external paths are intentionally explicit.
    selector = path if isinstance(path, Mapping) else None
    fields = selector.get("json_fields") if selector is not None else None
    exclude = selector.get("json_exclude") if selector is not None else None
    path = ep.root / selector["path"] if selector is not None else path
    path = Path(os.path.abspath(path))
    root = Path(os.path.abspath(ep.root))
    try:
        name = str(path.relative_to(root))
    except ValueError:
        name = str(path)
    if path.is_file():
        if fields is not None:
            data = json.loads(path.read_text())
            selected = {key: data.get(key) for key in fields}
            # A status snapshot excludes the exporting stage itself, so writing
            # this run's completion cannot make its own input stale.
            for parent, dropped in (exclude or {}).items():
                value = selected.get(parent)
                if isinstance(value, Mapping):
                    selected[parent] = {key: item for key, item in value.items()
                                        if key not in dropped}
            entry = {"path": name, "kind": "json_fields",
                     "json_fields": list(fields), "sha256": digest(selected)}
            if exclude:
                entry["json_exclude"] = exclude
            return entry
        return {"path": name, "kind": "file", "sha256": file_hash(path),
                "bytes": path.stat().st_size}
    if path.is_dir():
        entries = [{"path": str(p.relative_to(path)), "sha256": file_hash(p)}
                   for p in sorted(path.rglob("*")) if p.is_file()]
        return {"path": name, "kind": "directory", "sha256": digest(entries),
                "files": len(entries)}
    result = {"path": name, "kind": "missing", "sha256": None}
    if fields is not None:
        result["json_fields"] = fields
    return result


def artifact_path(ep: Episode, entry: dict) -> Path:
    return ep.root / entry["path"]


def code_identity() -> dict:
    package = Path(__file__).resolve().parent
    files = [(str(p.relative_to(package)), file_hash(p))
             for p in sorted(package.rglob("*.py"))]
    result = {"sha256": digest(files), "git_commit": None, "git_dirty": None}
    try:
        # /app belongs to root while bind-mounted source belongs to VIKI_UID.
        # Trust this specific source directory for these read-only calls only;
        # never change the user's global Git config or refresh the bound index.
        command = ["git", "--no-optional-locks", "-c", f"safe.directory={package.parent}",
                   "-C", str(package.parent)]
        commit = subprocess.run(command + ["rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5, check=True)
        status = subprocess.run(command + ["status", "--porcelain", "--", "viki"],
                                capture_output=True, text=True, timeout=5, check=True)
        result.update(git_commit=commit.stdout.strip(), git_dirty=bool(status.stdout.strip()))
    except (OSError, subprocess.SubprocessError):
        pass  # Compose may bind only viki/, without .git.
    return result


def preserve_source(ep: Episode, identity: dict) -> dict:
    """Retain the actual Python sources, including dirty/uncommitted code."""
    destination = ep.intermediates_dir / "runs" / "_code" / f"{identity['sha256']}.tar.gz"
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=destination.parent, suffix=".tar.gz")
        os.close(fd)
        try:
            package = Path(__file__).resolve().parent
            with tarfile.open(temporary, "w:gz") as archive:
                for path in sorted(package.rglob("*.py")):
                    archive.add(path, arcname="viki/" + str(path.relative_to(package)))
            if code_identity()["sha256"] != identity["sha256"]:
                raise RuntimeError("source code changed while creating the run")
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return artifact(ep, destination)


def runtime_versions() -> dict:
    import platform
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "thread_limits": {key: os.environ.get(key) for key in
                                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                 "NUMEXPR_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}}
    for package in _PACKAGES:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def configuration(prefixes: tuple[str, ...]) -> dict:
    """Snapshot current module values, including programmatic overrides."""
    from viki import config
    return {key: json_value(value) for key, value in vars(config).items()
            if key.isupper() and key.startswith(prefixes)
            and isinstance(value, (str, bool, int, float, list, tuple, dict, type(None)))}


def raw_inputs(ep: Episode) -> list:
    """Source recording only; derived observations/joints are separate edges."""
    return [{"path": str(ep.meta_path.absolute()),
             "json_fields": ["source", "calibration_preset", "cameras"]}] + [p for p in sorted(ep.raw_dir.rglob("*")) if p.is_file()
            and p.name not in {"observations.npz", "observations_meta.json",
                               "joints3d.npz", "joints3d_summary.json"}
            and "__pycache__" not in p.parts]


def manifest_path(ep: Episode, stage: str, run_id: str) -> Path:
    if any(not part or Path(part).name != part or part in {".", ".."}
           or "\\" in part for part in (stage, run_id)):
        raise ValueError("invalid stage or run ID")
    return ep.intermediates_dir / "runs" / stage / run_id / "manifest.json"


def load_run(ep: Episode, stage: str, run_id: str) -> dict:
    value = json.loads(manifest_path(ep, stage, run_id).read_text())
    if value.get("schema") != SCHEMA or value.get("stage") != stage or value.get("run_id") != run_id:
        raise ValueError("invalid run manifest")
    return value


def freshness(ep: Episode, stage: str, run_id: str, *, _seen=None) -> dict:
    seen = set() if _seen is None else set(_seen)
    key = (stage, run_id)
    if key in seen:
        return {"state": "stale", "reasons": ["cyclic run dependencies"]}
    seen.add(key)
    try:
        run = load_run(ep, stage, run_id)
        if run["state"] != "done":
            return {"state": run["state"], "reasons": [f"run is {run['state']}"]}
        reasons = []
        expected = digest({k: run[k] for k in ("config", "inputs", "code", "runtime")})
        if run.get("fingerprint") != expected:
            reasons.append("run configuration/input fingerprint changed")
        source = run.get("source_archive")
        if source and artifact(ep, source) != source:
            reasons.append("saved source archive changed or is missing")
        for direction in ("inputs", "outputs"):
            for entry in run[direction]:
                if artifact(ep, entry) != entry:
                    reasons.append(f"{direction} changed: {entry['path']}")
        for parent in run["dependencies"]:
            if parent.get("sha256") and file_hash(manifest_path(ep, parent["stage"], parent["run_id"])) != parent["sha256"]:
                reasons.append(f"upstream {parent['stage']} manifest changed")
            check = freshness(ep, parent["stage"], parent["run_id"], _seen=seen)
            if check["state"] != "current":
                reasons.append(f"upstream {parent['stage']}/{parent['run_id']}: " + "; ".join(check["reasons"]))
        return {"state": "stale" if reasons else "current", "reasons": reasons}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"state": "stale", "reasons": [f"cannot verify manifest: {exc}"]}


def stage_provenance(ep: Episode, stage: str) -> dict:
    from viki.episode import read_status
    entry = read_status(ep).get("stages", {}).get(stage, {})
    run_id = entry.get("run_id")
    # Clearing a completion bit must not turn a known named plan into an
    # unverified legacy file and bypass its saved input checks.
    if not run_id and stage == "retarget":
        directory = ep.plan_run_dir
        registry = ep.root / "plans.json"
        if directory is None and registry.is_file():
            selected = json.loads(registry.read_text()).get("active")
            directory = manifest_path(ep, "retarget", selected).parent if selected else None
        if directory is not None and (directory / "manifest.json").is_file():
            run_id = directory.name
    return ({"stage": stage, "run_id": run_id, **freshness(ep, stage, run_id)}
            if run_id else {"stage": stage, "run_id": None, "state": "unknown", "reasons": []})


def list_runs(ep: Episode) -> list[dict]:
    result = []
    for path in sorted((ep.intermediates_dir / "runs").glob("*/*/manifest.json")):
        stage, run_id = path.parent.parent.name, path.parent.name
        try:
            run = load_run(ep, stage, run_id)
            result.append({"stage": stage, "run_id": run_id, "state": run["state"],
                           "created_at": run["created_at"], "plan_id": run.get("plan_id"),
                           "freshness": freshness(ep, stage, run_id), "manifest": str(path)})
        except (OSError, ValueError, KeyError) as exc:
            result.append({"stage": stage, "run_id": run_id, "state": "invalid", "error": str(exc)})
    return result


@dataclass(frozen=True)
class ExecutionHooks:
    """Optional owner hooks for a durable execution context.

    ``on_run_created`` returns manifest metadata (for example the job ID) and
    is called before the first work; ``before_complete`` may veto completion by
    raising ``KeyboardInterrupt`` (a successful cancel) before any output is
    accepted. Neither carries callbacks across a job boundary: they exist only
    inside the local worker that owns the queue.
    """

    on_run_created: object = None
    before_complete: object = None


_HOOKS: contextvars.ContextVar = contextvars.ContextVar("viki_execution_hooks", default=None)


@contextmanager
def execution_hooks(on_run_created=None, before_complete=None):
    """Install local worker hooks for runs created inside this block."""
    token = _HOOKS.set(ExecutionHooks(on_run_created, before_complete))
    try:
        yield
    finally:
        _HOOKS.reset(token)


def _hooks():
    return _HOOKS.get()


class Run:
    def __init__(self, ep: Episode, stage: str, *, config: Any,
                 inputs=(), dependencies=()):
        self.ep, self.stage = ep, stage
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
        self.path = manifest_path(ep, stage, self.run_id)
        self.directory = self.path.parent
        self.value = {"schema": SCHEMA, "stage": stage, "run_id": self.run_id,
                      "source_episode": ep.id, "created_at": self.now(), "state": "running",
                      "config": json_value(config), "inputs": [], "outputs": [],
                      "dependencies": [], "code": code_identity(), "runtime": runtime_versions()}
        self.value["source_archive"] = preserve_source(ep, self.value["code"])
        self.add_inputs(inputs)
        for parent in dependencies:
            ref = stage_provenance(ep, parent)
            if ref.get("run_id"):
                path = manifest_path(ep, parent, ref["run_id"])
                self.value["dependencies"].append({"stage": parent, "run_id": ref["run_id"],
                                                   "sha256": file_hash(path) if path.is_file() else None})
        # Owner metadata is merged before the manifest is first written, so a
        # crash can never leave an unassociated running manifest behind.
        hooks = _hooks()
        if hooks is not None and hooks.on_run_created is not None:
            metadata = hooks.on_run_created(self)
            if metadata:
                self.value.update(json_value(metadata))
        self.save()

    @staticmethod
    def now():
        return datetime.now(timezone.utc).isoformat()

    def add_inputs(self, paths):
        recorded = {entry["path"]: entry for entry in self.value["inputs"]}
        for path in paths:
            entry = artifact(self.ep, path)
            recorded.setdefault(entry["path"], entry)
        self.value["inputs"] = sorted(recorded.values(), key=lambda e: e["path"])
        self.value["fingerprint"] = digest({k: self.value[k] for k in ("config", "inputs", "code", "runtime")})

    def save(self):
        atomic_json(self.path, self.value)

    def add_dependency(self, stage: str, run_id: str):
        """Pin an explicitly selected upstream run, rather than its active alias."""
        check = freshness(self.ep, stage, run_id)
        if check["state"] != "current":
            raise ValueError(f"upstream {stage}/{run_id} is not current: {check['reasons']}")
        path = manifest_path(self.ep, stage, run_id)
        entry = {"stage": stage, "run_id": run_id, "sha256": file_hash(path)}
        if entry not in self.value["dependencies"]:
            self.value["dependencies"].append(entry)
            self.save()

    def complete(self, outputs, *, metrics=None, publish=None):
        changed = [entry["path"] for entry in self.value["inputs"]
                   if artifact(self.ep, entry) != entry]
        if changed:
            raise RuntimeError(f"inputs changed during {self.stage}: {changed}")
        for parent in self.value["dependencies"]:
            if freshness(self.ep, parent["stage"], parent["run_id"])["state"] != "current":
                raise RuntimeError(f"upstream {parent['stage']} changed during {self.stage}")
        staged = [artifact(self.ep, path) for path in outputs]
        if not staged or any(e["kind"] == "missing" for e in staged):
            raise RuntimeError(f"{self.stage} did not produce its declared outputs")
        hooks = _hooks()
        if hooks is not None and hooks.before_complete is not None:
            # Gate completion only after inputs, upstream runs and outputs have
            # been verified; a cancel that arrives before this point wins.
            hooks.before_complete(self)
        if publish is None:
            self.value["outputs"] = staged
        else:
            # The owner's local publication step. It is a runtime-only callback
            # carried by this exact worker, never serialized into a job/request.
            # The staged bytes remain authoritative: a destination that already
            # exists must hold exactly those bytes, otherwise publication has
            # silently replaced or altered the artifact.
            final = publish(self, [Path(path) for path in outputs])
            final = [Path(path) for path in final]
            if len(final) != len(staged):
                raise RuntimeError(
                    f"{self.stage} published {len(final)} paths for "
                    f"{len(staged)} staged outputs")
            published = []
            for entry, path in zip(staged, final):
                if path.exists():
                    actual = artifact(self.ep, path)
                    if (actual.get("sha256") != entry.get("sha256")
                            or actual.get("bytes") != entry.get("bytes")):
                        raise RuntimeError(
                            f"{self.stage} published bytes differ from the "
                            f"staged output at {path}")
                    published.append(actual)
                else:
                    # Directory publication (a single atomic rename) happens
                    # after staging completes; record the staged identity at the
                    # final location the owner has committed to.
                    published.append({**entry, "path": str(path)})
            self.value["outputs"] = published
        self.value.update(state="done", finished_at=self.now())
        if metrics is not None:
            self.value["metrics"] = json_value(metrics)
        self.save()
        from viki.contracts import Episode
        from viki.episode import mark_stage
        # A retarget run is created from the source episode root, but its status
        # belongs to this run directory — not to the episode's active plan.
        target = (Episode(self.ep.root, plan_run_dir=self.directory)
                  if self.stage == "retarget" else self.ep)
        mark_stage(target, self.stage, run_id=self.run_id, fingerprint=self.value["fingerprint"])

    def fail(self, exc):
        self.value.update(state="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error",
                          finished_at=self.now(), error=f"{type(exc).__name__}: {exc}")
        self.save()


@contextmanager
def recording(ep: Episode, stage: str, **kwargs):
    run = Run(ep, stage, **kwargs)
    token = _CURRENT.set(run)
    try:
        for parent in run.value["dependencies"]:
            check = freshness(ep, parent["stage"], parent["run_id"])
            if check["state"] != "current":
                raise ValueError(f"upstream {parent['stage']} is stale: {check['reasons']}")
        yield run
        if run.value["state"] == "running":
            raise RuntimeError(f"{stage} run was not completed")
    except BaseException as exc:
        run.fail(exc)
        raise
    finally:
        _CURRENT.reset(token)


def current_run():
    return _CURRENT.get()


def tracked(stage: str, specification: Callable):
    """Wrap a stage once, for direct Python, CLI and HTTP callers alike.

    The specification receives bound arguments and returns config/inputs/outputs
    and optional upstream stages. Output discovery happens after execution.
    """
    def decorate(fn):
        signature = inspect.signature(fn)

        def spec(args, kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return bound.arguments, specification(bound.arguments)

        @wraps(fn)
        def wrapper(*args, **kwargs):
            arguments, settings = spec(args, kwargs)
            ep = arguments["ep"]
            outputs = settings.pop("outputs")
            with recording(ep, stage, **settings) as run:
                result = fn(*args, **kwargs)
                run.complete(outputs(result) if callable(outputs) else outputs)
                return result

        def is_current(*args, **kwargs):
            arguments, settings = spec(args, kwargs)
            ep = arguments["ep"]
            from viki.episode import read_status
            ref = read_status(ep).get("stages", {}).get(stage, {})
            if not ref.get("run_id") or freshness(ep, stage, ref["run_id"])["state"] != "current":
                return False
            saved = load_run(ep, stage, ref["run_id"])
            return (saved["config"] == json_value(settings["config"])
                    and saved["code"]["sha256"] == code_identity()["sha256"]
                    and saved["runtime"] == runtime_versions()
                    and all(artifact(ep, p) in saved["inputs"] for p in settings["inputs"]))

        wrapper.is_current = is_current
        return wrapper
    return decorate
