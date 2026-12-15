"""Thin HTTP transport over the shared offline workflows.

Every state-changing call here either normalizes a canonical request or
enqueues that request in the durable ``OfflineJobStore``. No stage algorithm,
CPU solve or GPU allocation runs in the FastAPI process or its threads: the
separate CPU/GPU workers consume the JSON queue. ``enqueue=false`` is a
preflight and returns exactly the request an enqueued submission would store.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, StrictInt

from viki import datasets
from viki.contracts import WORKSPACE_ROOT
from viki.jobs import OfflineJobStore, job_lane
from viki.workflows import (
    OperationNotImplemented,
    list_capabilities,
    normalize_operation,
)
from viki.server.deps import get_offline_jobs

router = APIRouter(prefix="/offline", tags=["offline"])
Jobs = Annotated[OfflineJobStore, Depends(get_offline_jobs)]


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(404, str(exc))
    if isinstance(exc, (ValueError, KeyError, TypeError, OperationNotImplemented)):
        text = str(exc).lower()
        if "stale" in text or "not current" in text or "already exists" in text:
            return HTTPException(409, str(exc))
        return HTTPException(422, str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(409, str(exc))
    return HTTPException(500, str(exc))


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - translated once, at the boundary
        raise _error(exc) from exc


def _episode(selector: str):
    if not isinstance(selector, str) or not selector.strip():
        raise HTTPException(422, "episode must be a non-empty selector")
    return _call(datasets.resolve_episode, selector.strip())


def _allowed_roots() -> list[Path]:
    """Existing workspace/data/models roots a config path may name."""
    from viki import config

    roots = [WORKSPACE_ROOT]
    for value in (
        getattr(config, "DATASETS_DIR", None),
        getattr(config, "EPISODES_DIR", None),
        getattr(config, "MODELS_DIR", None),
        getattr(config, "SCENE_JOBS_DIR", None),
    ):
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = WORKSPACE_ROOT / path
        roots.append(path)
    return [root.resolve() for root in roots]


def _inside_allowed(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    return any(resolved == root or root in resolved.parents
               for root in _allowed_roots())


def _validate_pins(request: dict) -> None:
    """Validate computed pins and declared outputs, not raw request strings.

    Scoped JSON pins (``meta.json``, ``status.json``) are episode-relative by
    contract, so they resolve against ``request["episode"]``. Absolute pins and
    declared export output directories must stay inside the configured roots.
    """
    episode = Path(request.get("episode", ""))
    if not episode.is_absolute():
        raise HTTPException(422, "normalized request episode must be absolute")

    def resolve(value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = episode / path
        return path.resolve()

    for entry in request.get("inputs", []):
        path = resolve(entry.get("path", ""))
        if not _inside_allowed(path):
            raise HTTPException(
                422, f"input path is outside the configured workspace/data/models roots: {path}")
    config = request.get("config") or {}
    for key in ("out_dir", "output_dir"):
        value = config.get(key)
        if value is not None:
            path = resolve(str(value))
            if not _inside_allowed(path):
                raise HTTPException(
                    422, f"{key} is outside the configured workspace/data/models roots: {path}")


class OperationBody(BaseModel):
    operation: str = Field(min_length=1)
    episode: str = Field(min_length=1)
    config: dict = Field(default_factory=dict)
    plan: str | None = None
    enqueue: bool = True


class PromptBody(BaseModel):
    """Typed annotation coordinates; no upload and no arbitrary path."""

    episode: str = Field(min_length=1)
    camera: str = Field(min_length=1)
    person_ids: list[StrictInt] = Field(default_factory=list)
    object_ids: list[StrictInt] = Field(default_factory=list)
    prompts: dict = Field(default_factory=dict)
    source_episode: str | None = None
    max_width: StrictInt = Field(default=640, ge=1, le=640)
    provenance: dict | str = "manual_annotation"
    # UI obtains this from GET /api/offline/prompt-frame/meta. Required so
    # coordinates can never bind to a frame the client did not display.
    first_rgb_sha256: str = Field(min_length=64, max_length=64,
                                  pattern=r"^[0-9a-f]{64}$")


def _normalize(body: OperationBody):
    ep = _episode(body.episode)
    # Every transport uses the same contract: relative config paths resolve
    # against WORKSPACE_ROOT, so CLI/Python/HTTP share one fingerprint.
    request = _call(normalize_operation, ep, body.operation, body.config,
                    plan_id=body.plan)
    _validate_pins(request)
    return ep, request


def _envelope(request: dict, job=None) -> dict:
    value = {"fingerprint": request["fingerprint"], "kind": request["kind"],
             "lane": request["lane"], "request": request}
    if job is not None:
        value["job"] = job
    return value


def _methods() -> dict:
    from viki.retarget import list_retarget_methods
    return {"schema": "viki_offline_methods_v1",
            "methods": [asdict(capability) for capability in list_capabilities()],
            "retarget_methods": [asdict(method)
                                 for method in list_retarget_methods()]}


@router.get("/methods")
def methods():
    """Implemented operation kinds and their lane/capability fields."""
    return _methods()


@router.get("/capabilities")
def capabilities():
    """Alias of /methods for capability-oriented clients."""
    return _methods()


def _recent_runs(ep, stages: tuple[str, ...], limit: int = 50) -> list[dict]:
    from viki.runs import freshness

    rows = []
    for stage in stages:
        for path in (ep.intermediates_dir / "runs" / stage).glob("*/manifest.json"):
            try:
                value = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            config = value.get("config") if isinstance(value.get("config"), dict) else {}
            camera_id = config.get("camera_id") or config.get("camera")
            try:
                check = freshness(ep, stage, value.get("run_id"))
            except Exception as exc:  # noqa: BLE001 - inventory never breaks options
                check = {"state": "unknown", "reasons": [str(exc)]}
            rows.append({"stage": stage, "run_id": value.get("run_id"),
                         "state": value.get("state"), "created_at": value.get("created_at"),
                         "camera_id": camera_id, "freshness": check})
    rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
    return rows[:limit]


def _normalization_presets(ep) -> list[dict]:
    """Recognized JSON configs in the episode root, for request prefill only.

    Non-recursive by design: unrelated files elsewhere in the episode (raw
    metadata, camera secrets) are never scanned or returned.
    """
    from viki.retarget import list_retarget_methods

    methods = {method.method for method in list_retarget_methods()}
    rows = []
    for path in sorted(ep.root.glob("*config*.json")):
        if not path.is_file() or path.stat().st_size > 512 * 1024:
            continue
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(value, dict):
            continue
        operation = None
        if value.get("method") in methods or {"assembly_urdf", "fitting_urdf"} <= set(value):
            operation = "articulated_retarget"
        elif {"backgrounds", "object_assets_path"} <= set(value):
            operation = "photographic_recipe"
        elif any(key in value for key in ("checkpoint", "seed_revision", "prompts_json")):
            operation = "mask_track"
        elif {"layers_dir", "initial_background"} & set(value):
            operation = "background_restore"
        if operation is not None:
            rows.append({"name": path.stem, "path": str(path),
                         "operation": operation, "config": value})
    return rows


def _urdf_assets() -> list[str]:
    """URDF files present under the configured models root; presence only."""
    from viki import config
    root = Path(getattr(config, "MODELS_DIR", "models")).expanduser()
    if not root.is_absolute():
        root = WORKSPACE_ROOT / root
    root = root.resolve()
    if not root.is_dir():
        return []
    return [str(path.relative_to(root)) for path in sorted(root.rglob("*.urdf"))
            if path.is_file()][:200]


@router.get("/options")
def options(episode: str):
    """Cheap, episode-scoped choices for a request builder.

    Reads manifests, registries and file presence only; no model is loaded and
    no GPU work is started.
    """
    ep = _episode(episode)

    def optional(fn):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - one missing option never breaks all
            return {"error": str(exc)}

    from viki.perception import inspect_recording
    from viki.perception.backends import registry
    from viki.retarget import list_plans
    from viki.synthesis import list_photographic_recipes, list_scene_recipes
    from viki.reconstruction import list_object_assets, list_reconstructions
    from viki.calibration.presets import list_presets

    recording = optional(lambda: inspect_recording(ep))
    cameras = recording.get("cameras", []) if isinstance(recording, dict) else []
    plans = optional(lambda: list_plans(ep))
    return {
        "schema": "viki_offline_options_v1",
        "episode": str(ep.root),
        "ready": recording.get("ready") if isinstance(recording, dict) else None,
        "captured_cameras": cameras,
        "camera_ids": [row.get("id") for row in cameras
                       if isinstance(row, dict) and row.get("id")],
        "camera_metadata": {row["id"]: {key: row.get(key) for key in
                                        ("frames", "K", "T_world_camera",
                                         "depth_frames", "issues")}
                            for row in cameras
                            if isinstance(row, dict) and row.get("id")},
        "plans": plans,
        "active_plan": next((row["run_id"] for row in plans if row.get("active")), None)
        if isinstance(plans, list) else None,
        "scene_recipes": optional(lambda: list_scene_recipes(ep)),
        "photographic_recipes": optional(lambda: list_photographic_recipes(ep)),
        "reconstructions": optional(lambda: list_reconstructions(ep)),
        "object_assets": optional(lambda: list_object_assets(ep)),
        "mask_runs": _recent_runs(ep, ("camera_masks",)),
        "prompt_runs": _recent_runs(ep, ("camera_prompts",)),
        "camera_plate_runs": _recent_runs(ep, ("camera_plate",)),
        "background_runs": _recent_runs(ep, ("scene_background",)),
        "render_runs": [row for row in _recent_runs(ep, ("scene_render",))
                        if row.get("state") == "done"],
        "normalization_presets": _normalization_presets(ep),
        "provided_assets": {
            "models": optional(registry.list_models),
            "calibration_presets": optional(list_presets),
            "urdf": optional(_urdf_assets),
        },
    }


@router.get("/prompt-frame")
def prompt_frame(episode: str, camera: str,
                 max_width: int = Query(default=640, ge=1, le=640)):
    """JPEG preview of frame 0 for annotation; pixels come from perception."""
    ep = _episode(episode)
    from viki.perception import prompt_frame_preview
    data, metadata = _call(prompt_frame_preview, ep, camera, max_width=max_width)
    return Response(data, media_type="image/jpeg", headers={
        "Cache-Control": "no-store",
        "X-Prompt-Frame": str(metadata["frame"]),
        "X-Camera": str(metadata["camera"]),
        "X-Width": str(metadata["width"]),
        "X-Height": str(metadata["height"]),
        "X-Frames": str(metadata["frames"]),
    })


@router.get("/prompt-frame/meta")
def prompt_frame_info(episode: str, camera: str,
                      max_width: int = Query(default=640, ge=1, le=640)):
    """Frame-0 geometry an annotation client needs; no pixel bytes."""
    ep = _episode(episode)
    from viki.perception import prompt_frame_metadata
    return _call(prompt_frame_metadata, ep, camera, max_width=max_width)


@router.post("/prompts", status_code=201)
def create_prompts(body: PromptBody):
    """Persist typed annotation coordinates as an immutable prompt seed."""
    ep = _episode(body.episode)
    source = _episode(body.source_episode) if body.source_episode else None
    from viki.perception import CAMERA_PROMPTS_SCHEMA, save_camera_mask_prompts
    result = _call(
        save_camera_mask_prompts, ep, camera=body.camera,
        person_ids=body.person_ids, object_ids=body.object_ids,
        prompts=body.prompts, source_episode=source,
        max_width=body.max_width, provenance=body.provenance,
        expected_first_rgb_sha256=body.first_rgb_sha256)
    return {"schema": CAMERA_PROMPTS_SCHEMA,
            "run_id": result["run_id"], "path": result["path"],
            "prompts_json": result["prompts_json"], "roles": result["roles"]}


@router.post("/normalize")
def normalize(body: OperationBody):
    """Preflight only: return the canonical request, never execute or enqueue."""
    _, request = _normalize(body)
    return _envelope(request)


@router.post("/submit", status_code=202)
def submit(body: OperationBody, jobs: Jobs):
    """Normalize once; enqueue the same request unless ``enqueue`` is false."""
    _, request = _normalize(body)
    if not body.enqueue:
        return _envelope(request)
    job = _call(jobs.submit_request, request)
    if job.get("request", {}).get("fingerprint") != request["fingerprint"]:
        # The queue must store the exact request this endpoint reported.
        raise HTTPException(500, "enqueued request fingerprint changed during submission")
    return _envelope(request, job)


@router.get("/health")
def health(jobs: Jobs):
    """CPU and GPU worker health, reported separately."""
    return _call(jobs.health_by_lane)


@router.get("/jobs")
def list_jobs(jobs: Jobs, episode: str | None = None,
              lane: Literal["cpu", "gpu"] | None = None,
              state: str | None = None):
    selector = str(_episode(episode).root) if episode else None
    rows = _call(jobs.list, selector)
    if lane is not None:
        rows = [row for row in rows if job_lane(row) == lane]
    if state is not None:
        rows = [row for row in rows if row.get("state") == state]
    return {"jobs": rows, "health": _call(jobs.health_by_lane)}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, jobs: Jobs):
    return _call(jobs.get, job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, jobs: Jobs):
    return _call(jobs.cancel, job_id)


@router.post("/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: str, jobs: Jobs):
    return _call(jobs.retry, job_id)


@router.get("/jobs/{job_id}/results")
def job_results(job_id: str, jobs: Jobs):
    """Completed-run manifests and their downloadable output files."""
    return _call(jobs.results, job_id)


@router.get("/jobs/{job_id}/artifacts/{index}")
def job_artifact(job_id: str, index: int, jobs: Jobs):
    path = _call(jobs.artifact_file, job_id, index)
    return FileResponse(path, filename=path.name)


# Referenced for documentation of the accepted query types.
__all__ = ["router"]
