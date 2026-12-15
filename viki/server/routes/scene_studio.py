"""Thin Scene Studio transport over recorded inputs and durable scene jobs."""
from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from viki import datasets
from viki.contracts import ScenePreparationConfig, SceneCleaningConfig, GaussianTrainingConfig, ObjectAssetConfig
from viki.perception import inspect_recording, inspect_object_tracks
from viki.reconstruction import (recorded_preview,list_reconstructions,reconstruction_artifact,
                                 list_object_assets,object_asset_artifact,load_object_asset_motion)
from viki.server.deps import get_scene_jobs
from viki.synthesis import SceneJobStore, save_scene_recipe, list_scene_recipes, scene_plan_motion
from viki.retarget import list_plans

router = APIRouter(prefix="/scene-studio", tags=["scene-studio"])
Jobs = Annotated[SceneJobStore, Depends(get_scene_jobs)]


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _episode(path):
    return _call(datasets.resolve_episode, path)


class PrepareRequest(BaseModel):
    episode: str
    force: bool = False
    max_frames: int = Field(default=24, ge=0, le=10000000)
    seed_every: int = Field(default=1,ge=1,le=10000000)
    max_width: int = Field(default=640, ge=32, le=4096)
    point_stride: int = Field(default=4, ge=1, le=64)
    voxel_m: float = Field(default=0.01, ge=0.0001, le=1)
    max_points: int = Field(default=150000, ge=100, le=1000000)
    cameras: list[str] = Field(default_factory=list)


class RecipeRequest(BaseModel):
    episode: str
    reconstruction_run_id: str
    cameras: list[dict] | None = None
    exposure_ev: float = Field(default=0, ge=-8, le=8)
    plan_id: str | None = None
    object_run_id: str | None = None


class CleanRequest(BaseModel):
    episode: str
    source_run_id: str
    person_threshold: float = Field(.35, ge=.01, le=.99)
    motion_depth_m: float = Field(.03, ge=.001, le=.5)
    dilate_px: int = Field(3, ge=0, le=30)
    generated_rgb_weight: float = Field(.05, ge=0, le=.2)
    semantic_objects: bool = True
    person_backend: Literal["deeplab","sam2"] = "deeplab"
    seed_max_points: int = Field(150000,ge=100)
    seed_every: int = Field(1,ge=1)
    inpaint_backend: Literal["lama","telea","migan","flux_klein"] = "lama"
    object_run_id: str | None = None


class ObjectRequest(BaseModel):
    episode: str
    source_run_id: str
    object_id: int | None = Field(None,ge=1)
    support_distance_m: float = Field(.008,ge=.001,le=.03)
    voxel_m: float = Field(.0015,ge=.0005,le=.01)
    min_confidence: float = Field(.5,ge=.01,le=1)
    min_frame_support: int = Field(2,ge=1,le=100)
    max_points: int = Field(100000,ge=100,le=300000)
    max_edge_m: float = Field(.012,ge=.002,le=.05)


class TrainRequest(BaseModel):
    backend: Literal["3dgs","2dgs"] = "3dgs"
    distortion_weight: float = Field(.01,ge=0)
    surface_normal_weight: float = Field(.05,ge=0)
    episode: str
    source_run_id: str
    iterations: int = Field(1500,ge=1)
    max_gaussians: int = Field(150000,ge=100,le=10000000)
    geometry_anchor_weight: float = Field(0,ge=0,le=10)
    anchor_sigma_m: float = Field(.01,ge=.0001,le=1)
    adaptive: bool = False
    gpu_memory_fraction: float = Field(.85,ge=.25,le=.95)
    depth_weight: float = Field(.3,ge=.001,le=10)
    normal_weight: float = Field(.02,ge=0,le=10)
    sh_degree: int = Field(1,ge=0,le=3)
    seed: int = Field(17,ge=0,le=2**31-1)
    checkpoint_every: int = Field(100,ge=1,le=10000)
    resume_run_id: str | None = None


@router.post("/clean",status_code=202)
def clean(req: CleanRequest,jobs: Jobs):
    cfg = SceneCleaningConfig(**req.model_dump(exclude={"episode","source_run_id"}))
    return _call(jobs.submit_clean,_episode(req.episode),req.source_run_id,cfg)


@router.post("/train",status_code=202)
def train(req: TrainRequest,jobs: Jobs):
    cfg = GaussianTrainingConfig(**req.model_dump(exclude={"episode","source_run_id","resume_run_id"}))
    return _call(jobs.submit_train,_episode(req.episode),req.source_run_id,cfg,resume_run_id=req.resume_run_id)


@router.post("/objects",status_code=202)
def build_objects(req: ObjectRequest,jobs: Jobs):
    cfg=ObjectAssetConfig(**req.model_dump(exclude={"episode","source_run_id"}))
    return _call(jobs.submit_objects,_episode(req.episode),req.source_run_id,cfg)


@router.get("/objects")
def objects(episode: str):
    ep=_episode(episode)
    return {"tracks":_call(inspect_object_tracks,ep),"assets":_call(list_object_assets,ep)}


@router.get("/object-assets/{run_id}/motion")
def object_motion(run_id: str,episode: str):
    return asdict(_call(load_object_asset_motion,_episode(episode),run_id))


@router.get("/object-assets/{run_id}/{name:path}")
def object_artifact(run_id: str,name: str,episode: str):
    if name not in {"objects.json","object.ply","evaluation.json"} and not (name.startswith("previews/") and name.endswith(".jpg")):
        raise HTTPException(404,"unknown object artifact")
    return FileResponse(_call(object_asset_artifact,_episode(episode),run_id,name))


@router.get("/recipes")
def recipes(episode: str):
    return {"recipes": _call(list_scene_recipes, _episode(episode))}


@router.get("/plans")
def plans(episode: str):
    return {"plans":_call(list_plans,_episode(episode))}


@router.get("/motion")
def motion(episode: str, reconstruction_run_id: str, plan_id: str):
    return asdict(_call(scene_plan_motion,_episode(episode),reconstruction_run_id,plan_id))


@router.post("/recipes", status_code=201)
def save_recipe(req: RecipeRequest):
    return _call(save_scene_recipe, _episode(req.episode), req.reconstruction_run_id,
                 cameras=req.cameras, exposure_ev=req.exposure_ev,plan_id=req.plan_id,object_run_id=req.object_run_id)


@router.get("/inspect")
def inspect(episode: str):
    return _call(inspect_recording, _episode(episode))


@router.get("/preview")
def preview(episode: str, camera: str, frame: int = Query(0, ge=0), channel: str = "rgb"):
    return Response(_call(recorded_preview, _episode(episode), camera, frame, channel=channel), media_type="image/jpeg")


@router.post("/prepare", status_code=202)
def prepare(req: PrepareRequest, jobs: Jobs):
    cfg = req.model_dump(exclude={"episode", "force"})
    cfg["cameras"] = tuple(cfg["cameras"])
    return _call(jobs.submit_prepare, _episode(req.episode), ScenePreparationConfig(**cfg), force=req.force)


@router.get("/runs")
def runs(episode: str):
    return {"runs": _call(list_reconstructions, _episode(episode))}


@router.get("/artifacts/{run_id}/{name:path}")
def artifact(run_id: str, name: str, episode: str):
    if name not in {"scene.json", "inputs.json", "seed.ply", "gaussians_init.ply", "gaussians.ply", "evaluation.json", "cross_view_support.json"} and not (name.startswith("previews/") and name.endswith(".jpg")):
        raise HTTPException(404, "unknown scene artifact")
    return FileResponse(_call(reconstruction_artifact, _episode(episode), run_id, name))


@router.get("/jobs")
def jobs_list(jobs: Jobs, episode: str | None = None):
    selector = str(_episode(episode).root) if episode else None
    return {"jobs": jobs.list(selector), "worker": jobs.health()}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, jobs: Jobs):
    return _call(jobs.get, job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, jobs: Jobs):
    return _call(jobs.cancel, job_id)


class EvaluationRequest(BaseModel):
    episode: str
    source_run_id: str
    evaluation_episode: str
    evaluation_role: Literal["test","development"] = "test"


@router.post("/evaluate",status_code=202)
def evaluate(req: EvaluationRequest,jobs: Jobs):
    return _call(jobs.submit_evaluate,_episode(req.episode),req.source_run_id,_episode(req.evaluation_episode),evaluation_role=req.evaluation_role)


@router.get("/evaluations")
def evaluations(episode: str):
    from viki.reconstruction import list_scene_evaluations
    return {"evaluations":_call(list_scene_evaluations,_episode(episode))}
