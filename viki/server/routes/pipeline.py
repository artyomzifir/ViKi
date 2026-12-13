"""
viki.server.routes.pipeline
---------------------------
Offline stage endpoints: the episode-oriented API the web UI uses — list
episodes, run a stage as a job, and fetch an episode's 3-D geometry for the
viewer.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from viki import config, datasets
from viki.contracts import Episode, cln_pose_keys
from viki.episode import read_status
from viki.episode_selector import (
    AmbiguousEpisode, EpisodeNotFound, resolve_selector, selector_for_path,
)
from viki.perception import OBJECT_MODEL_SCHEMA
from viki.runs import json_value
from viki.server import jobs

logger = logging.getLogger(__name__)
router = APIRouter()


@lru_cache(maxsize=16)
def _assembly_reach_m(
    robot_key: str,
    gripper_key: str,
    adapter_kind: str,  # part of the cache key only; the PoC adapter is a cylinder
    adapter_translation_m: tuple,
    adapter_rpy_deg: tuple,
    adapter_radius_m: float,
) -> float:
    """Reachable radius of arm + adapter + gripper, in metres, cached per assembly.

    Computed from the model rather than stored in plan.h5, so plans written
    before this existed still get an envelope. Returns 0.0 if the assembly
    cannot be built - the viewer then simply has nothing to draw.
    """
    import numpy as _np

    from viki.retarget.adapters import CylinderGripperAdapter
    from viki.retarget.grippers import attach_gripper, normalize_gripper
    from viki.retarget.robots import normalize_robot
    from viki.retarget.run import _load_robot_description
    from viki.retarget.solver import PinocchioKinematics, max_reach_m

    try:
        cfg = normalize_robot(robot_key)
        gripper_cfg = normalize_gripper(gripper_key)
        adapter = CylinderGripperAdapter(
            translation_m=tuple(float(v) for v in adapter_translation_m),
            rpy_deg=tuple(float(v) for v in adapter_rpy_deg),
            radius_m=float(adapter_radius_m),
        )
        assembly = attach_gripper(
            _load_robot_description(cfg.description), cfg, gripper_cfg, adapter
        )
        kinematics = PinocchioKinematics(
            assembly.robot,
            assembly.orientation_frame,
            collision_pairs=0,
            collision_min_distance_m=0.0,
            actuated_joint_names=cfg.joint_names,
            passive_joint_positions={
                assembly.drive_joint: gripper_cfg.joint_positions(_np.asarray([1.0])),
            },
            gripper_prefix=assembly.gripper_prefix,
            position_points=assembly.position_points,
        )
        kinematics.set_frame(0)
        return float(max_reach_m(kinematics))
    except Exception:  # noqa: BLE001 - an envelope is an aid, never a hard failure
        logger.warning("reach envelope unavailable for %s/%s", robot_key, gripper_key,
                       exc_info=True)
        return 0.0



_ep = APIRouter(prefix="/pipeline", tags=["pipeline"])


@lru_cache(maxsize=8)
def _load_npz_for_viewer(
    path: str, mtime_ns: int, size: int,
) -> dict[str, np.ndarray]:
    """Load one viewer artifact once, invalidated by its filesystem signature.

    Geometry playback used to reopen and decompress ``cln.npz`` and ``rec.npz``
    for every displayed frame.  Keeping a small bounded cache makes a frame
    request an array lookup while the mtime/size key still notices an artifact
    replaced by a newly completed pipeline job.
    """
    del mtime_ns, size  # only participate in the cache key
    with np.load(path) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    for value in arrays.values():
        value.setflags(write=False)
    return arrays


def _viewer_npz(path: Path) -> dict[str, np.ndarray]:
    stat = path.stat()
    return _load_npz_for_viewer(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=32)
def _load_semantic_xyz_for_viewer(
    path: str, mtime_ns: int, size: int,
) -> np.ndarray:
    """Load only XYZ from one semantic-cloud frame for object diagnostics."""
    del mtime_ns, size  # only participate in the cache key
    with np.load(path, allow_pickle=False) as archive:
        xyz = np.asarray(archive["xyz"], dtype=np.float32)
    xyz.setflags(write=False)
    return xyz


def _semantic_xyz_for_viewer(path: Path) -> np.ndarray:
    stat = path.stat()
    return _load_semantic_xyz_for_viewer(
        str(path.resolve()), stat.st_mtime_ns, stat.st_size,
    )


_VIEWER_CLN_KEYS = {
    "positions", "rotations", "valid", "timestamps", "gripper",
    "smoothed_points", "landmark_ids",
}


@lru_cache(maxsize=128)
def _inspect_viewer_variant_file(
    path: str, mtime_ns: int, size: int,
) -> dict[str, str] | None:
    """Read only a variant's keys and tiny scalar metadata.

    Variant discovery runs when the picker is opened.  Loading every array here
    evicted the actively playing CLN/REC pair from the eight-entry data cache;
    the next geometry frame then decompressed the whole archive again.  NPZ key
    listing and scalar reads are enough to build the picker.
    """
    del mtime_ns, size  # only participate in the cache key
    with np.load(path) as archive:
        keys = set(archive.files)
        if not _VIEWER_CLN_KEYS.issubset(keys):
            return None
        mode = (
            str(np.asarray(archive["perception_fuse_mode"]).item())
            if "perception_fuse_mode" in keys else ""
        )
        stage = (
            str(np.asarray(archive["checkpoint_stage"]).item())
            if "checkpoint_stage" in keys else "cln"
        )
        has_hand_fit = {
            "hand_fit_positions", "hand_fit_rotations", "hand_fit_capsules",
        }.issubset(keys)
        declared_source = (
            str(np.asarray(archive["pose_source"]).item())
            if "pose_source" in keys else "landmarks"
        )
        source = (
            "landmarks+hand_fit_overlay"
            if has_hand_fit and declared_source == "landmarks"
            else declared_source
        )
    return {"fusion_mode": mode, "stage": stage, "pose_source": source}


def _variant_metadata(
    variant_id: str, path: Path, fallback_label: str, *, active: bool = False,
) -> dict | None:
    if not path.is_file():
        return None
    stat = path.stat()
    try:
        metadata = _inspect_viewer_variant_file(
            str(path.resolve()), stat.st_mtime_ns, stat.st_size,
        )
    except Exception:  # noqa: BLE001 — one broken diagnostic must not hide active
        logger.warning("viewer: cannot inspect variant %s", path, exc_info=True)
        return None
    if metadata is None:
        return None
    mode = metadata["fusion_mode"]
    if not mode:
        mode = "triangulate" if "triangulate" in path.stem else (
            "xyz_mean" if "xyzmean" in path.stem else "unknown"
        )
    label = "active" if active else fallback_label
    return {
        "id": variant_id,
        "label": (
            f"{label} · {mode} · {metadata['stage']} · "
            f"{metadata['pose_source']}"
        ),
        "path": path,
        "fusion_mode": mode,
        "stage": metadata["stage"],
        "pose_source": metadata["pose_source"],
        "active": active,
    }


def _viewer_variants(ep: Episode) -> list[dict]:
    """Discover only known episode-local, CLN-compatible A/B artifacts."""
    candidates: list[tuple[str, Path, str]] = [("active", ep.cln_npz, "active")]
    for path in sorted(ep.root.glob("cln_*.npz")):
        candidates.append((f"root:{path.stem}", path, path.stem))
    baseline_root = ep.intermediates_dir / "baselines"
    if baseline_root.is_dir():
        for path in sorted(baseline_root.glob("*/cln.npz")):
            profile = path.parent.name
            candidates.append((f"baseline:{profile}", path, f"baseline/{profile}"))
    prepare_root = ep.intermediates_dir / "prepare"
    if prepare_root.is_dir():
        for path in sorted(prepare_root.glob("*/*_*.npz")):
            if path.name[:2] not in {"10", "20", "30", "40"}:
                continue
            rel = path.relative_to(prepare_root).with_suffix("")
            candidates.append((f"prepare:{rel.as_posix()}", path, rel.as_posix()))
    geometry_root = ep.intermediates_dir / "geometry"
    if geometry_root.is_dir():
        for path in sorted(geometry_root.glob("*/*.npz")):
            rel = path.relative_to(geometry_root).with_suffix("")
            candidates.append((f"geometry:{rel.as_posix()}", path, rel.as_posix()))

    variants = []
    seen: set[Path] = set()
    for variant_id, path, fallback_label in candidates:
        if not path.is_file() or path.resolve() in seen:
            continue
        seen.add(path.resolve())
        metadata = _variant_metadata(
            variant_id, path, fallback_label, active=variant_id == "active",
        )
        if metadata is not None:
            variants.append(metadata)
    return variants


def _resolve_viewer_variant(ep: Episode, variant: str) -> dict:
    if variant == "active":
        return _variant_metadata(
            "active", ep.cln_npz, "active", active=True,
        ) or {
            "id": "active", "label": "active", "path": ep.cln_npz,
            "fusion_mode": "unknown", "stage": "cln",
            "pose_source": "landmarks", "active": True,
        }

    path: Path | None = None
    fallback_label = ""
    if variant.startswith("root:"):
        stem = variant.removeprefix("root:")
        if Path(stem).name == stem and stem.startswith("cln_"):
            path = ep.root / f"{stem}.npz"
            fallback_label = stem
    elif variant.startswith("baseline:"):
        profile = variant.removeprefix("baseline:")
        if Path(profile).name == profile and profile not in {"", ".", ".."}:
            path = ep.intermediates_dir / "baselines" / profile / "cln.npz"
            fallback_label = f"baseline/{profile}"
    elif variant.startswith("prepare:"):
        rel = Path(variant.removeprefix("prepare:"))
        if (
            not rel.is_absolute()
            and len(rel.parts) == 2
            and all(part not in {"", ".", ".."} for part in rel.parts)
            and rel.name[:2] in {"10", "20", "30", "40"}
        ):
            path = ep.intermediates_dir / "prepare" / rel.with_suffix(".npz")
            fallback_label = rel.as_posix()
    elif variant.startswith("geometry:"):
        rel = Path(variant.removeprefix("geometry:"))
        if (
            not rel.is_absolute()
            and len(rel.parts) == 2
            and all(part not in {"", ".", ".."} for part in rel.parts)
        ):
            path = ep.intermediates_dir / "geometry" / rel.with_suffix(".npz")
            fallback_label = rel.as_posix()

    if path is not None:
        metadata = _variant_metadata(variant, path, fallback_label)
        if metadata is not None:
            return metadata
    raise HTTPException(404, f"no viewer variant {variant!r} for episode {ep.id}")


def _episode(selector: str) -> Episode:
    """Resolve one viewer/API selector to an episode directory.

    ``dataset::episode`` is canonical; legacy flat ids stay readable.  Resolution
    checks fixed layouts under the configured roots and never builds the
    provenance-rich listing used by the sidebar.
    """
    try:
        return resolve_selector(selector)
    except AmbiguousEpisode as exc:
        raise HTTPException(409, str(exc)) from exc
    except EpisodeNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


# ── listing ───────────────────────────────────────────────────────────


@_ep.get("/episodes")
async def list_episodes(dataset: str | None = None):
    """All episodes (grouped datasets + legacy flat dir), or one dataset's."""
    episodes = datasets.list_episodes(dataset)
    for episode in episodes:
        episode["selector"] = selector_for_path(episode["path"])
    return {"episodes": episodes}


# ── stage jobs ────────────────────────────────────────────────────────


class _EpReq(BaseModel):
    episode: str
    model: str | None = None
    robot: str | None = None
    profile: str | None = None
    window: int = 7
    polyorder: int = 2


class _PerceiveReq(BaseModel):
    episodes: list[str]
    opts: dict = {}


class _RetargetReq(BaseModel):
    episodes: list[str]
    opts: dict = {}
    plan_id: str | None = None


class _PlanSelection(BaseModel):
    plan_id: str


class _ModelReq(BaseModel):
    model: str


@_ep.post("/perceive")
async def perceive(req: _PerceiveReq):
    """Queue the full perception stage (extract → fuse → smooth → EE → gripper
    → cln.npz) for one or more episodes. When ``opts.build_cloud`` is set the
    point cloud is queued as a **separate** job on the ``cloud`` lane so it
    computes in parallel with the model run."""
    logger.info("perceive: %d episode(s) %s opts=%s",
                len(req.episodes), [str(e).split('/')[-1] for e in req.episodes], req.opts)
    ids: list[str] = []
    for ep_ref in req.episodes:
        ep = _episode(ep_ref)
        opts = dict(req.opts)
        # The cloud is built right after recording; Extract only rebuilds it when
        # the "regenerate cloud" box is ticked (e.g. to widen the workspace AABB).
        want_cloud = bool(opts.pop("build_cloud", False))
        cloud_stride = opts.pop("cloud_stride", None)
        cloud_bbox = opts.pop("cloud_bbox", None)
        cloud_voxel = opts.pop("cloud_voxel", None)

        def _job(report, log, ep=ep, opts=opts):
            from viki.perception.run import perceive_episode

            log(f"perceive {ep.id}")
            return perceive_episode(ep, opts, report)

        ids.append(jobs.submit("perceive", _job, episode=ep.id))

        if want_cloud:
            def _cloud_job(report, log, ep=ep, stride=cloud_stride,
                           bbox=cloud_bbox, voxel=cloud_voxel):
                from viki.perception.cloud import build_cloud

                log(f"cloud {ep.id} (regenerate, bbox={bbox})")
                return build_cloud(ep, stride=stride, bbox=bbox, voxel=voxel, report=report)

            ids.append(jobs.submit("cloud", _cloud_job, episode=ep.id, lane="cloud"))
    return {"job_ids": ids}


@_ep.get("/models")
async def list_models():
    from viki.perception.backends.registry import list_models as _lm

    return _lm()


@_ep.get("/profiles")
async def perception_profiles():
    from viki.perception.profiles import list_profiles

    return {"profiles": list_profiles()}


@_ep.post("/models/download")
async def download_model(req: _ModelReq):
    logger.info("model download requested: %s", req.model)

    def _job(report, log):
        from viki.perception.backends.registry import download

        return download(req.model, report, log)

    return {"job_id": jobs.submit("download", _job, episode=req.model)}


@_ep.delete("/jobs/{job_id}")
async def cancel_job(job_id: str):
    if not jobs.cancel(job_id):
        raise HTTPException(409, "job already running or finished")
    return {"status": "cancelled"}


@_ep.post("/extract")
async def extract(req: _EpReq):
    ep = _episode(req.episode)
    logger.info("extract: episode=%s model=%s", ep.id, req.model)

    def _job():
        from viki.perception.extract import extract_episode

        return extract_episode(ep, model=req.model)

    return {"job_id": jobs.submit("extract", _job, episode=ep.id)}


@_ep.post("/cloud")
async def cloud(req: _EpReq):
    ep = _episode(req.episode)
    logger.info("cloud: episode=%s", ep.id)

    def _job(report, log):
        from viki.perception.cloud import build_cloud

        return build_cloud(ep, report=report)

    return {"job_id": jobs.submit("cloud", _job, episode=ep.id, lane="cloud")}


@_ep.post("/prepare")
async def prepare(req: _EpReq):
    ep = _episode(req.episode)
    logger.info(
        "prepare: episode=%s profile=%s sg=%s/%s",
        ep.id, req.profile or "config", req.window, req.polyorder,
    )

    def _job():
        from viki.prepare.run import prepare_episode

        return prepare_episode(
            ep, req.window, req.polyorder, profile=req.profile,
        )

    return {"job_id": jobs.submit("prepare", _job, episode=ep.id)}


@_ep.post("/retarget")
async def retarget(req: _RetargetReq):
    """Queue whole-trajectory IK only when every selected episode is ready."""
    if not req.episodes:
        raise HTTPException(400, "select at least one episode")
    from viki.retarget import config_from_options, retarget_episode, retarget_prerequisite_errors, validate_plan_id

    try:
        cfg = config_from_options(options=req.opts)
        if req.plan_id is not None:
            validate_plan_id(req.plan_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    episodes = [_episode(ref) for ref in req.episodes]
    problems = [
        f"{ep.id}: {message}"
        for ep in episodes
        for message in retarget_prerequisite_errors(ep, cfg)
    ]
    if problems:
        raise HTTPException(409, "; ".join(problems))
    logger.info("retarget: %d episode(s), opts=%s", len(episodes), req.opts)
    ids: list[str] = []
    for ep in episodes:
        opts = dict(req.opts)

        def _job(report, log, ep=ep, opts=opts):
            return retarget_episode(ep, options=opts, report=report, log=log, plan_id=req.plan_id)

        ids.append(jobs.submit("retarget", _job, episode=ep.id))
    return {"job_ids": ids}


@_ep.get("/retarget/robots")
async def retarget_robots():
    from viki.retarget.robots import ROBOT_CONFIGS

    return {
        "robots": [
            {
                "key": key,
                "description": value.description,
                "ee_frame": value.ee_frame,
                "mount_frame": value.mount_frame,
                "joints": list(value.joint_names),
            }
            for key, value in ROBOT_CONFIGS.items()
        ]
    }


@_ep.get("/retarget/grippers")
async def retarget_grippers():
    from viki.retarget.grippers import gripper_catalog

    return {"grippers": gripper_catalog()}


@_ep.get("/retarget/reach")
async def retarget_reach():
    """Reach envelope of the configured assembly, independent of any plan.

    The envelope is a property of the robot and where it stands, not of a
    retargeted episode, so the viewer must be able to draw it on a tab that has
    never loaded a plan - which is exactly where it is most useful, when
    judging whether the hand being recorded is inside the workspace at all.
    Resolution goes through the same `config_from_options` the retarget stage
    uses, so what is drawn is what would be solved.
    """
    from viki.retarget.run import config_from_options

    cfg = config_from_options(None, {})
    return {
        "robot": cfg.robot,
        "gripper": cfg.gripper,
        "base_position": list(cfg.base_position),
        "base_rpy_deg": list(cfg.base_rpy_deg),
        "reach_m": _assembly_reach_m(
            cfg.robot,
            cfg.gripper,
            cfg.adapter.kind,
            tuple(float(v) for v in cfg.adapter.translation_m),
            tuple(float(v) for v in cfg.adapter.rpy_deg),
            float(cfg.adapter.radius_m),
        ),
    }


@_ep.get("/retarget/preview")
async def retarget_preview(
    robot: str = "ur10",
    gripper: str = "robotiq_2f85",
    reference_policy: str = "robot_home",
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    base_roll_deg: float = 0.0,
    base_pitch_deg: float = 0.0,
    base_yaw_deg: float = 0.0,
    adapter_x_mm: float = 0.0,
    adapter_y_mm: float = 0.0,
    adapter_z_mm: float = 11.0,
    adapter_roll_deg: float = 0.0,
    adapter_pitch_deg: float = 0.0,
    adapter_yaw_deg: float = 0.0,
    adapter_radius_mm: float = 35.0,
    target_position_anchor: str = "pinch_center",
):
    """Neutral arm plus open-gripper URDF at a proposed base position."""
    from viki.retarget.adapters import CylinderGripperAdapter
    from viki.retarget.frames import base_rotation, base_transform, robot_to_calibration
    from viki.retarget.grippers import attach_gripper, normalize_gripper
    from viki.retarget.run import _load_robot_description
    from viki.retarget.robots import normalize_robot
    from viki.retarget.solver import PinocchioKinematics, max_reach_m

    cfg = normalize_robot(robot)
    gripper_cfg = normalize_gripper(gripper)
    reference_policy = reference_policy.strip().lower()
    if reference_policy not in {"robot_home", "zero"}:
        raise HTTPException(422, "reference policy must be robot_home or zero")
    reference_q = (
        np.asarray(cfg.home_q, dtype=np.float64)
        if reference_policy == "robot_home"
        else np.zeros(len(cfg.joint_names), dtype=np.float64)
    )
    target_position_anchor = target_position_anchor.strip().lower()
    if target_position_anchor not in {"pinch_center", "wrist"}:
        raise HTTPException(422, "target position anchor must be pinch_center or wrist")
    try:
        adapter = CylinderGripperAdapter(
            translation_m=(
                adapter_x_mm / 1000.0,
                adapter_y_mm / 1000.0,
                adapter_z_mm / 1000.0,
            ),
            rpy_deg=(adapter_roll_deg, adapter_pitch_deg, adapter_yaw_deg),
            radius_m=adapter_radius_mm / 1000.0,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    arm = _load_robot_description(cfg.description)
    assembly = attach_gripper(arm, cfg, gripper_cfg, adapter)
    kinematics = PinocchioKinematics(
        assembly.robot,
        assembly.orientation_frame,
        collision_pairs=0,
        collision_min_distance_m=0.0,
        actuated_joint_names=cfg.joint_names,
        actuated_position_limits=cfg.position_limits,
        reference_q=reference_q,
        passive_joint_positions={
            assembly.drive_joint: gripper_cfg.joint_positions(np.asarray([1.0])),
        },
        gripper_prefix=assembly.gripper_prefix,
        position_points=assembly.position_points,
        floor_normal=(
            base_rotation((base_roll_deg, base_pitch_deg, base_yaw_deg)).T
            @ np.array([0.0, 0.0, 1.0])
        ),
        floor_offset_m=-float(z),
    )
    kinematics.set_frame(0)
    base = np.asarray([x, y, z], dtype=np.float64)
    base_rpy = np.asarray(
        [base_roll_deg, base_pitch_deg, base_yaw_deg], dtype=np.float64
    )
    base_pose = base_transform(base, base_rpy)
    points = robot_to_calibration(
        kinematics.joint_points(kinematics.q_reference), base, base_rpy
    )
    placements = kinematics.joint_placements(kinematics.q_reference)
    placements = np.einsum("ij,njk->nik", base_pose, placements)
    return {
        "ready": True,
        "preview": True,
        "robot": cfg.description,
        "robot_key": robot,
        "reference_policy": reference_policy,
        "ee_frame": assembly.tcp_frame,
        "gripper_model": gripper_cfg.key,
        "gripper_label": gripper_cfg.label,
        "gripper_tcp_frame": assembly.tcp_frame,
        "target_position_anchor": target_position_anchor,
        "adapter": {
            "kind": adapter.kind,
            "translation_m": list(adapter.translation_m),
            "rpy_deg": list(adapter.rpy_deg),
            "radius_m": adapter.radius_m,
            "length_m": adapter.length_m,
        },
        "gripper_opening": [1.0],
        "gripper_opening_m": [gripper_cfg.max_width_m],
        "solver_status": "preview",
        "n_frames": 1,
        "fps": 15.0,
        "base_position": base.tolist(),
        "base_rpy_deg": base_rpy.tolist(),
        "base_transform": base_pose.tolist(),
        "reach_m": float(max_reach_m(kinematics)),
        "link_edges": kinematics.link_edges.tolist(),
        "link_groups": list(kinematics.link_groups),
        "point_groups": list(kinematics.point_groups),
        "link_positions": [points.tolist()],
        "robot_visuals": kinematics.visual_geometries(),
        "robot_joint_placements": [placements.tolist()],
        "target_trajectory": [],
        "target_rotation": [],
        "achieved_trajectory": [],
        "achieved_rotation": [],
        "position_error_m": [],
        "orientation_error_rad": [],
        "gripper_closed": [False],
        "metrics": {},
    }


@_ep.get("/retarget/mesh/{mesh_path:path}")
async def retarget_mesh(mesh_path: str):
    """Serve one URDF mesh file (STL / OBJ / DAE …) from under
    ``<MODELS_DIR>/robot_descriptions/`` for the 3-D robot overlay. Paths are
    the ``mesh_path`` fields of ``robot_visuals``; traversal outside the root
    is rejected."""
    import os

    root = Path(os.path.realpath(
        os.path.join(str(getattr(config, "MODELS_DIR", "models/")), "robot_descriptions")
    ))
    target = Path(os.path.realpath(root / mesh_path))
    if root not in target.parents or not target.is_file():
        raise HTTPException(404, "mesh not found")
    if target.suffix.lower() not in {".stl", ".obj", ".dae", ".ply", ".glb", ".gltf"}:
        raise HTTPException(415, f"unsupported mesh type {target.suffix}")
    return FileResponse(target, headers={"Cache-Control": "public, max-age=86400"})


@_ep.get("/retarget/shadow-mesh/{mesh_path:path}")
async def shadow_mesh(mesh_path: str):
    root = (Path(config.MODELS_DIR) / "shadow_hand").resolve()
    target = (root / mesh_path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(404, "mesh not found")
    if target.suffix.lower() not in {".obj", ".stl", ".dae"}:
        raise HTTPException(415, "unsupported mesh type")
    return FileResponse(target)


@_ep.get("/retarget/tesollo-mesh/{mesh_path:path}")
async def tesollo_mesh(mesh_path: str):
    root = (Path(config.MODELS_DIR) / "tesollo_dg5f_mujoco").resolve()
    target = (root / mesh_path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(404, "mesh not found")
    if target.suffix.lower() not in {".obj", ".stl", ".dae"}:
        raise HTTPException(415, "unsupported mesh type")
    return FileResponse(target)


@_ep.get("/episode/{ep_id}/retarget")
async def retarget_scene(ep_id: str, artifact: str = "default", plan_id: str | None = None):
    """Return browser-ready robot and comparison trajectories from plan.h5."""
    from viki.retarget.archive import load_archive
    from viki.retarget.frames import base_transform

    ep = _episode(ep_id)
    if artifact in {"shadow_object", "tesollo_object"}:
        # Deprecated: archived object-artifact snapshots written before the
        # native v10 plan API.  Kept read-only for old JSON/NPZ reports; the
        # Viewer now selects ordinary named plans and never enters this branch.
        import hashlib
        scene_path = ep.root / f"{artifact}_viewer.json"
        plan_path = ep.root / f"{artifact}_plan.npz"
        if not scene_path.is_file() or not plan_path.is_file():
            return {"ready": False, "id": ep.id}
        scene = json.loads(scene_path.read_text())
        if scene.get("plan_sha256") != hashlib.sha256(plan_path.read_bytes()).hexdigest():
            raise HTTPException(409, f"{artifact} viewer artifact is stale; regenerate it")
        if artifact == "tesollo_object":
            model_path = Path("data/_hocap_demo_source/ur10_tesollo.urdf")
            if not model_path.is_file() or scene.get("model_sha256") != hashlib.sha256(model_path.read_bytes()).hexdigest():
                raise HTTPException(409, "Tesollo viewer model changed; regenerate it")
        return JSONResponse(json_value(scene), headers={"Deprecation": "true"})
    if artifact != "default":
        raise HTTPException(400, "unknown retarget artifact")
    from viki.retarget import plan_episode
    from viki.runs import stage_provenance
    try:
        ep = plan_episode(ep, plan_id)
    except (ValueError, OSError) as exc:
        raise HTTPException(404, str(exc)) from exc
    if not ep.plan_h5.exists():
        return {"ready": False, "id": ep.id}
    try:
        with load_archive(ep.plan_h5) as plan:
            is_v10 = (
                "schema_version" in plan
                and int(np.asarray(plan["schema_version"]).item()) == 10
            )
            required = {
                "q", "link_edges", "link_positions_calibration",
                "target_position_calibration", "achieved_position_calibration",
                "target_rotation_calibration", "achieved_rotation_calibration",
                "position_error_m", "orientation_error_rad",
                "base_position_calibration", "metrics_json", "solver_status",
            }
            if is_v10:
                required |= {
                    "timestamps", "source_timestamps_us", "source_frame_indices",
                    "gripper_command", "joint_names_json",
                    "gripper_command_names_json",
                }
            missing = sorted(required.difference(plan.files))
            if missing:
                raise ValueError(f"plan uses a retired schema; missing {', '.join(missing)}")
            metrics = json.loads(str(plan["metrics_json"]))
            if "config_json" in plan:
                plan_config = json.loads(str(plan["config_json"]))
                metrics.setdefault(
                    "orientation_weight",
                    float((plan_config.get("weights") or {}).get("orientation", 0.0)),
                )
            scalar_opening_available = (
                (metrics.get("scalar_opening") or {}).get("status") == "available"
            )
            if not is_v10:
                scalar_opening_available = True
            commands = []
            command_names: list[str] = []
            if is_v10:
                arm = np.asarray(plan["q"], dtype=np.float32)
                hand = np.asarray(plan["gripper_command"], dtype=np.float32)
                commands = np.concatenate([arm, hand], axis=1)
                command_names = (
                    json.loads(str(plan["joint_names_json"]))
                    + json.loads(str(plan["gripper_command_names_json"]))
                )
                if commands.shape[1] != len(command_names):
                    raise ValueError(
                        "plan command columns do not match the declared names"
                    )
            payload = {
                "ready": True,
                "plan_run_id": ep.plan_run_dir.name if ep.plan_run_dir else None,
                "provenance": stage_provenance(ep, "retarget"),
                "id": ep.id,
                "robot": str(plan["robot"]),
                "robot_key": str(plan["robot_key"]),
                "ee_frame": str(plan["ee_frame"]),
                "solver_status": str(plan["solver_status"]),
                "n_frames": int(len(plan["q"])),
                "fps": float(plan["fps"]),
                "base_position": np.asarray(plan["base_position_calibration"]).tolist(),
                "base_rpy_deg": (
                    np.asarray(plan["base_rpy_deg_calibration"], dtype=np.float32).tolist()
                    if "base_rpy_deg_calibration" in plan else [0.0, 0.0, 0.0]
                ),
                "base_transform": base_transform(
                    np.asarray(plan["base_position_calibration"]),
                    (
                        np.asarray(plan["base_rpy_deg_calibration"])
                        if "base_rpy_deg_calibration" in plan else [0.0, 0.0, 0.0]
                    ),
                ).tolist(),
                "reach_m": (
                    0.0 if is_v10 else _assembly_reach_m(
                        str(plan["robot_key"]),
                        str(plan["gripper_model"]) if "gripper_model" in plan else "binary",
                        str(plan["adapter_kind"]) if "adapter_kind" in plan else "none",
                        tuple(
                            np.asarray(plan["adapter_translation_m"], dtype=float).tolist()
                            if "adapter_translation_m" in plan else (0.0, 0.0, 0.0)
                        ),
                        tuple(
                            np.asarray(plan["adapter_rpy_deg"], dtype=float).tolist()
                            if "adapter_rpy_deg" in plan else (0.0, 0.0, 0.0)
                        ),
                        float(plan["adapter_radius_m"]) if "adapter_radius_m" in plan else 0.0,
                    )
                ),
                "reach_source": "unknown" if is_v10 else "assembly_model",
                "link_edges": np.asarray(plan["link_edges"], dtype=np.int32).tolist(),
                "link_groups": (
                    json.loads(str(plan["link_groups_json"]))
                    if "link_groups_json" in plan else []
                ),
                "point_groups": (
                    json.loads(str(plan["point_groups_json"]))
                    if "point_groups_json" in plan else []
                ),
                "link_positions": np.asarray(
                    plan["link_positions_calibration"], dtype=np.float32
                ).tolist(),
                "target_trajectory": np.asarray(
                    plan["target_position_calibration"], dtype=np.float32
                ).tolist(),
                "target_rotation": np.asarray(
                    plan["target_rotation_calibration"], dtype=np.float32
                ).tolist(),
                "achieved_trajectory": np.asarray(
                    plan["achieved_position_calibration"], dtype=np.float32
                ).tolist(),
                "achieved_rotation": np.asarray(
                    plan["achieved_rotation_calibration"], dtype=np.float32
                ).tolist(),
                "position_error_m": np.asarray(plan["position_error_m"], dtype=np.float32).tolist(),
                "orientation_error_rad": np.asarray(
                    plan["orientation_error_rad"], dtype=np.float32
                ).tolist(),
                "sequential_baseline_trajectory": (
                    np.asarray(
                        plan["sequential_baseline_achieved_position_calibration"],
                        dtype=np.float32,
                    ).tolist()
                    if "sequential_baseline_achieved_position_calibration" in plan
                    else []
                ),
                "sequential_baseline_rotation": (
                    np.asarray(
                        plan["sequential_baseline_achieved_rotation_calibration"],
                        dtype=np.float32,
                    ).tolist()
                    if "sequential_baseline_achieved_rotation_calibration" in plan
                    else []
                ),
                "sequential_baseline_position_error_m": (
                    np.asarray(
                        plan["sequential_baseline_position_error_m"], dtype=np.float32
                    ).tolist()
                    if "sequential_baseline_position_error_m" in plan else []
                ),
                "sequential_baseline_orientation_error_rad": (
                    np.asarray(
                        plan["sequential_baseline_orientation_error_rad"], dtype=np.float32
                    ).tolist()
                    if "sequential_baseline_orientation_error_rad" in plan else []
                ),
                "gripper_closed": np.asarray(plan["gripper_closed"], dtype=bool).tolist(),
                "gripper_opening": (
                    np.asarray(plan["gripper_opening"], dtype=np.float32).tolist()
                    if "gripper_opening" in plan
                    else (
                        [] if is_v10 else (
                            1.0 - np.asarray(plan["gripper_closed"], dtype=np.float32)
                        ).tolist()
                    )
                ),
                "scalar_opening_available": scalar_opening_available,
                "plan_schema_version": 10 if is_v10 else 9,
                "timestamps": (
                    np.asarray(plan["timestamps"], dtype=np.int64).tolist()
                    if is_v10 else []
                ),
                "source_timestamps_us": (
                    np.asarray(plan["source_timestamps_us"], dtype=np.int64).tolist()
                    if is_v10 else []
                ),
                "source_frame_indices": (
                    np.asarray(plan["source_frame_indices"], dtype=np.int64).tolist()
                    if is_v10 else []
                ),
                "commands": commands.tolist() if is_v10 else [],
                "command_names": command_names,
                "gripper_command": (
                    np.asarray(plan["gripper_command"], dtype=np.float32).tolist()
                    if is_v10 else []
                ),
                "gripper_model": (
                    str(plan["gripper_model"]) if "gripper_model" in plan else "binary"
                ),
                "gripper_tcp_frame": (
                    str(plan["gripper_tcp_frame"])
                    if "gripper_tcp_frame" in plan else str(plan["ee_frame"])
                ),
                "target_position_anchor": (
                    str(plan["target_position_anchor"])
                    if "target_position_anchor" in plan else "wrist"
                ),
                "adapter": {
                    "kind": (
                        str(plan["adapter_kind"])
                        if "adapter_kind" in plan else "none"
                    ),
                    "translation_m": (
                        np.asarray(plan["adapter_translation_m"], dtype=np.float32).tolist()
                        if "adapter_translation_m" in plan else [0.0, 0.0, 0.0]
                    ),
                    "rpy_deg": (
                        np.asarray(plan["adapter_rpy_deg"], dtype=np.float32).tolist()
                        if "adapter_rpy_deg" in plan else [0.0, 0.0, 0.0]
                    ),
                    "radius_m": (
                        float(plan["adapter_radius_m"])
                        if "adapter_radius_m" in plan else 0.0
                    ),
                },
                "gripper_joint_position": (
                    np.asarray(plan["gripper_joint_position"], dtype=np.float32).tolist()
                    if "gripper_joint_position" in plan else []
                ),
                "gripper_opening_m": (
                    np.asarray(plan["gripper_opening_m"], dtype=np.float32).tolist()
                    if "gripper_opening_m" in plan else []
                ),
                "robot_visuals": (
                    json.loads(str(plan["robot_visuals_json"]))
                    if "robot_visuals_json" in plan else []
                ),
                "robot_joint_placements": (
                    np.asarray(
                        plan["robot_joint_placements_calibration"], dtype=np.float32
                    ).tolist()
                    if "robot_joint_placements_calibration" in plan else []
                ),
                "metrics": metrics,
            }
        return JSONResponse(json_value(payload))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise HTTPException(409, str(exc)) from exc


@_ep.get("/jobs/{job_id}")
async def job_status(job_id: str):
    j = jobs.get(job_id)
    if j is None:
        raise HTTPException(404, f"no job {job_id}")
    return j


@_ep.get("/jobs")
async def job_list():
    return {"jobs": jobs.all_jobs()}


# ── geometry for the 3-D viewer ──────────────────────────────────────


@_ep.get("/episode/{ep_id}/geometry/variants")
async def geometry_variants(ep_id: str):
    ep = _episode(ep_id)
    return {
        "variants": [
            {key: value for key, value in variant.items() if key != "path"}
            for variant in _viewer_variants(ep)
        ]
    }


@_ep.get("/episode/{ep_id}/geometry")
async def geometry(
    ep_id: str,
    include_raw: int = 0,
    frame: int | None = None,
    variant: str = "active",
):
    ep = _episode(ep_id)
    selected = _resolve_viewer_variant(ep, variant)
    cln_path = selected["path"]
    # The summary endpoint owns episode-wide arrays.  Per-frame playback must
    # stay small: returning wrist_traj/palm_rot/valid on every tick made each
    # response ~224 KiB on a 30 s take and forced the browser to parse them 30×/s.
    summary = frame is None
    out: dict = {"id": ep.id, "variant": variant}
    if summary:
        out.update({"cameras": {}, "n_frames": 0})

        meta = json.loads(ep.meta_path.read_text()) if ep.meta_path.exists() else {}
        preset_name = meta.get("calibration_preset")
        if preset_name:
            try:
                from viki.calibration import presets as _presets

                board = _presets.read_detail(preset_name).get("board")
                if board:
                    out["board"] = board
            except Exception:  # noqa: BLE001
                pass
        out["workspace_bbox"] = list(getattr(config, "CLOUD_WORKSPACE_BBOX", []) or [])
        out["t_world_display"] = _world_display(ep)

        extr_path = ep.raw_dir / "extrinsics.json"
        if extr_path.exists():
            from viki.render.robot_viz_shared import camera_gaze_dir, camera_world_pos

            for dev, e in json.loads(extr_path.read_text()).items():
                rvec, tvec = e.get("rvec"), e.get("tvec")
                if rvec is None or tvec is None:
                    continue
                out["cameras"][dev] = {
                    "pos": camera_world_pos(rvec, tvec).tolist(),
                    "forward": camera_gaze_dir(rvec).tolist(),
                }

    cln = _viewer_npz(cln_path) if cln_path.is_file() else None
    if cln is not None:
        d = cln
        assert d is not None
        if summary:
            p_key, r_key = cln_pose_keys(
                d.keys(), getattr(config, "PERCEPTION_HAND_POSE_SOURCE", "landmarks")
            )
            out["n_frames"] = int(len(d["positions"]))
            out["fps"] = float(
                1e6 / max(np.median(np.diff(d["timestamps"].astype(float))), 1.0)
            )
            # Gap-limited checkpoints intentionally contain NaNs.  Starlette
            # rejects non-finite JSON numbers, and coercing them to zero would
            # draw a fake jump to the world origin.  Preserve them as nulls.
            out["wrist_traj"] = _finite_nested(d[p_key])
            out["palm_rot"] = _finite_nested(
                np.asarray(d[r_key], np.float32).reshape(-1, 9)
            )
            out["valid"] = np.asarray(d["valid"], bool).tolist()
            out["layer_sources"] = {
                # These routes are intentionally fixed rather than inferred
                # from the consumer pose preference.  The yellow fused layer
                # must always remain the observed/smoothed clean skeleton;
                # the articulated result belongs only to the blue hand-fit
                # layer.
                "fused": "smoothed_points",
                "hand_fit": (
                    "hand_fit_capsules" if "hand_fit_capsules" in d else None
                ),
            }
            out["pose_source"] = (
                "hand_fit" if p_key == "hand_fit_positions" else (
                    str(np.asarray(d["pose_source"]).item())
                    if "pose_source" in d else "landmarks"
                )
            )
            if "perception_fuse_mode" in d:
                out["fusion_mode"] = str(np.asarray(d["perception_fuse_mode"]).item())
            else:
                out["fusion_mode"] = selected["fusion_mode"]
            out["checkpoint_stage"] = selected["stage"]
            if "hand_fit_capsule_radii" in d:
                out["hand_capsule_radii"] = np.asarray(d["hand_fit_capsule_radii"], np.float32).tolist()
    rec = _viewer_npz(ep.rec_npz) if ep.rec_npz.exists() and (
        include_raw or not summary
    ) else None
    if summary and include_raw and rec is not None:
        d = rec
        devs = [str(x) for x in d["device_ids"]]
        pts = np.asarray(d["points"], np.float32)
        raw: dict[str, list] = {}
        for dev in sorted(set(devs)):
            mask = np.array([x == dev for x in devs])
            cloud = pts[mask].reshape(-1, 3)
            cloud = cloud[np.isfinite(cloud).all(axis=1)]
            raw[dev] = cloud[::3].tolist()  # decimate
        out["raw_points"] = raw

    if not summary:
        assert frame is not None
        out["frame"] = int(frame)
        grid = None
        if cln is not None:
            d = cln
            grid = np.asarray(d["timestamps"], np.float64)
            n = len(d["smoothed_points"])
            if 0 <= frame < n:
                out["fused_skeleton"] = _nan_rows(d["smoothed_points"][frame])
                out["landmark_ids"] = np.asarray(d["landmark_ids"], int).tolist()
                raw_gripper = np.asarray(d["gripper"])
                value = raw_gripper[frame]
                # Protected V1 artifacts stored bool ``closed``; current CLNs
                # store normalised opening. Keep the viewer meaningful for both.
                out["gripper"] = (
                    float(not bool(value))
                    if np.issubdtype(raw_gripper.dtype, np.bool_)
                    else float(np.clip(value, 0.0, 1.0))
                )
                out["frame_valid"] = bool(d["valid"][frame])
                if "hand_fit_capsules" in d and frame < len(d["hand_fit_capsules"]):
                    hc = np.asarray(d["hand_fit_capsules"][frame], np.float32)  # (C, 2, 3)
                    out["hand_capsules"] = (
                        None if not np.isfinite(hc).any() else hc.tolist()
                    )
        if rec is not None:
            d = rec
            devs = np.array([str(x) for x in d["device_ids"]])
            ts = np.asarray(d["timestamps"], np.float64)
            pts = np.asarray(d["points"], np.float32)
            conf = np.asarray(d["confidence"], np.float32)
            lm_ids = np.asarray(d["landmark_ids"], int).tolist()
            t_us = float(grid[frame]) if grid is not None and frame < len(grid) else None
            per_cam: dict[str, dict] = {}
            for dev in sorted(set(devs.tolist())):
                idx = np.where(devs == dev)[0]
                if idx.size == 0:
                    continue
                row = (idx[int(np.argmin(np.abs(ts[idx] - t_us)))] if t_us is not None
                       else idx[min(frame, idx.size - 1)])
                per_cam[dev] = {
                    "points": _nan_rows(pts[row]),
                    "confidence": [None if not np.isfinite(c) else float(c)
                                   for c in conf[row]],
                    "landmark_ids": lm_ids,
                }
            out["per_camera"] = per_cam

    return out


def _nan_rows(arr) -> list:
    """(K,3) array → nested list with non-finite values as ``None`` (JSON-safe)."""
    a = np.asarray(arr, float)
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in a]


def _finite_nested(arr) -> list:
    """Numeric array → JSON-safe nested lists, retaining gaps as ``None``."""
    a = np.asarray(arr, float)
    return np.where(np.isfinite(a), a, None).tolist()


def _world_display(ep) -> list:
    """The episode's ``T_world_display`` (4x4 nested list) from
    ``raw/world_anchor.json``, or identity. Data in the geometry response and
    the cloud are in the RIG (reference-camera) frame; the viewer applies this
    for presentation only."""
    p = ep.raw_dir / "world_anchor.json"
    if p.exists():
        try:
            m = json.loads(p.read_text()).get("T_world_display")
            if m and len(m) == 4:
                return [[float(v) for v in row] for row in m]
        except (ValueError, OSError, TypeError):
            pass
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


# ── coloured point cloud (Viewer tab) ────────────────────────────────


@_ep.get("/episode/{ep_id}/cloud")
async def cloud_meta(ep_id: str):
    ep = _episode(ep_id)
    p = ep.cloud_dir / "meta.json"
    if not p.exists():
        raise HTTPException(404, "no cloud; run the 'cloud' stage first")
    meta = json.loads(p.read_text())
    meta.setdefault("t_world_display", _world_display(ep))
    return meta


@_ep.get("/episode/{ep_id}/cloud/{frame}")
async def cloud_frame(ep_id: str, frame: int):
    ep = _episode(ep_id)
    p = ep.cloud_dir / f"{frame:06d}.bin"
    if not p.exists():
        raise HTTPException(404, f"no cloud frame {frame}")
    return FileResponse(
        p,
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


# ── rigid object-model diagnostics (Viewer tab) ─────────────────────


def _object_model_paths(
    ep: Episode, profile: str,
) -> tuple[Path, Path]:
    """Resolve one named segmentation profile without accepting path syntax."""
    if Path(profile).name != profile or profile in {"", ".", ".."}:
        raise HTTPException(422, "invalid object-model profile")
    root = ep.intermediates_dir / "segmentation" / profile
    artifact = root / "object_models.npz"
    semantic_cloud = root / "semantic_cloud"
    if not artifact.is_file() and profile == "sam2.1_hiera_small":
        metadata_path = ep.root / "meta.json"
        try:
            source = json.loads(metadata_path.read_text()).get("source")
        except (OSError, ValueError):
            source = None
        if source == "hocap":
            alternative = ep.intermediates_dir / "segmentation" / "hocap-oracle-v1"
            if (alternative / "object_models.npz").is_file():
                artifact = alternative / "object_models.npz"
                semantic_cloud = alternative / "semantic_cloud"
    if not artifact.is_file():
        raise HTTPException(404, f"no object model for profile {profile!r}")
    return artifact, semantic_cloud


def _object_model_archive(ep: Episode, profile: str) -> dict[str, np.ndarray]:
    artifact, _ = _object_model_paths(ep, profile)
    archive = _viewer_npz(artifact)
    schema = str(np.asarray(archive.get("schema", "")).item())
    if schema != OBJECT_MODEL_SCHEMA:
        raise HTTPException(422, f"unsupported object-model schema {schema!r}")
    return archive


@_ep.get("/episode/{ep_id}/object-model")
async def object_model_meta(
    ep_id: str, profile: str = "sam2.1_hiera_small",
):
    """Canonical core/shell surfaces and their complete lightweight tracks."""
    ep = _episode(ep_id)
    artifact, semantic_cloud = _object_model_paths(ep, profile)
    d = _object_model_archive(ep, profile)
    try:
        object_ids = np.asarray(d["object_ids"], np.int32)
        labels = np.asarray(d["object_labels"]).astype(str)
        offsets = np.asarray(d["model_offsets"], np.int64)
        xyz = np.asarray(d["model_xyz_object"], np.float32)
        kind = np.asarray(d["model_kind"], np.uint8)
        rotation = np.asarray(d["rotation_world_object"], np.float32)
        translation = np.asarray(d["translation_world"], np.float32)
        confidence = np.asarray(d["track_confidence"], np.float32)
        residual_median = np.asarray(d["residual_median_m"], np.float32)
        residual_p95 = np.asarray(d["residual_p95_m"], np.float32)
        coverage = np.asarray(d["coverage"], np.float32)
        retained = np.asarray(d["retained_fraction"], np.float32)
        rotation_information = np.asarray(d["rotation_information"], np.float32)
        contact = np.asarray(d["contact"], bool)
        frame_count = int(np.asarray(d["frame_count"]).item())
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise HTTPException(422, f"invalid object-model artifact: {exc}") from exc

    if len(offsets) != len(object_ids) + 1 or len(labels) != len(object_ids):
        raise HTTPException(422, "invalid object-model object offsets")
    objects = []
    for column, (object_id, label) in enumerate(zip(object_ids, labels, strict=True)):
        start, end = int(offsets[column]), int(offsets[column + 1])
        if start < 0 or end < start or end > len(xyz):
            raise HTTPException(422, "invalid object-model point offsets")
        points = xyz[start:end]
        point_kind = kind[start:end]
        objects.append({
            "id": int(object_id),
            "label": str(label),
            "core_xyz_object": _finite_nested(points[point_kind == 1]),
            "shell_xyz_object": _finite_nested(points[point_kind == 2]),
            "rotation_world_object": _finite_nested(rotation[:, column]),
            "translation_world": _finite_nested(translation[:, column]),
            "track_confidence": _finite_nested(confidence[:, column]),
            "residual_median_m": _finite_nested(residual_median[:, column]),
            "residual_p95_m": _finite_nested(residual_p95[:, column]),
            "coverage": _finite_nested(coverage[:, column]),
            "retained_fraction": _finite_nested(retained[:, column]),
            "rotation_information": _finite_nested(rotation_information[:, column]),
            "contact": contact[:, column].tolist(),
            "mesh_url": (
                f"/api/pipeline/episode/{ep.id}/object-mesh/{int(object_id)}"
                f"?profile={artifact.parent.name}"
                if (artifact.parent / "meshes" / f"object_{int(object_id)}.obj").is_file()
                else None
            ),
        })
    return {
        "schema": "viki_object_model_viewer_v1",
        "profile": artifact.parent.name,
        "has_decisions": semantic_cloud.is_dir() and any(semantic_cloud.glob("*.npz")),
        "n_frames": frame_count,
        "objects": objects,
    }


@_ep.get("/episode/{ep_id}/object-mesh/{object_id}")
async def object_model_mesh(ep_id: str, object_id: int, profile: str = "sam2.1_hiera_small"):
    """Serve an episode-local OBJ aligned to the canonical object-track frame."""
    if object_id < 0:
        raise HTTPException(422, "invalid object id")
    ep = _episode(ep_id)
    artifact, _ = _object_model_paths(ep, profile)
    mesh = artifact.parent / "meshes" / f"object_{object_id}.obj"
    if not mesh.is_file():
        raise HTTPException(404, f"no mesh for object {object_id}")
    return FileResponse(mesh, media_type="model/obj")


@_ep.get("/episode/{ep_id}/object-model/{frame}")
async def object_model_frame(
    ep_id: str, frame: int, profile: str = "sam2.1_hiera_small",
):
    """Binary point decisions for one frame.

    Layout: ``int32 N``, ``float32 xyz[N,3]``, ``int32 initial_id[N]``,
    ``int32 assigned_id[N]``, then ``uint8 state[N]``. All numeric fields before
    the final byte array are little-endian and naturally four-byte aligned.
    """
    ep = _episode(ep_id)
    _, semantic_cloud = _object_model_paths(ep, profile)
    if not semantic_cloud.is_dir():
        raise HTTPException(404, "no semantic-cloud decisions for this object model")
    d = _object_model_archive(ep, profile)
    try:
        offsets = np.asarray(d["candidate_frame_offsets"], np.int64)
        frame_count = int(np.asarray(d["frame_count"]).item())
        if frame < 0 or frame >= frame_count or frame + 1 >= len(offsets):
            raise HTTPException(404, f"no object-model frame {frame}")
        start, end = int(offsets[frame]), int(offsets[frame + 1])
        indices = np.asarray(d["candidate_point_indices"][start:end], np.int64)
        initial = np.asarray(d["candidate_initial_id"][start:end], dtype="<i4")
        assigned = np.asarray(d["candidate_assigned_id"][start:end], dtype="<i4")
        state = np.asarray(d["candidate_state"][start:end], np.uint8)
    except HTTPException:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise HTTPException(422, f"invalid object-model decisions: {exc}") from exc

    semantic_frames = sorted(semantic_cloud.glob("*.npz"))
    if frame >= len(semantic_frames):
        raise HTTPException(404, f"no semantic-cloud frame {frame}")
    source_xyz = _semantic_xyz_for_viewer(semantic_frames[frame])
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= len(source_xyz)):
        raise HTTPException(422, "object-model point index is outside semantic cloud")
    xyz = np.asarray(source_xyz[indices], dtype="<f4")
    if not (len(xyz) == len(initial) == len(assigned) == len(state)):
        raise HTTPException(422, "object-model decision arrays have different lengths")
    payload = b"".join((
        np.asarray([len(xyz)], dtype="<i4").tobytes(),
        xyz.tobytes(), initial.tobytes(), assigned.tobytes(), state.tobytes(),
    ))
    return Response(
        payload,
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-store"},
    )


@_ep.get("/episode/{ep_id}/plans")
async def episode_plans(ep_id: str):
    from viki.retarget import list_plans
    return {"plans": list_plans(_episode(ep_id))}


@_ep.post("/episode/{ep_id}/plans/select")
async def episode_select_plan(ep_id: str, req: _PlanSelection):
    from viki.retarget import list_plans, select_plan
    ep = _episode(ep_id)
    try:
        select_plan(ep, req.plan_id)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"plans": list_plans(ep)}


@_ep.get("/episode/{ep_id}/runs")
async def episode_runs(ep_id: str):
    from viki.runs import list_runs
    return {"runs": list_runs(_episode(ep_id))}


router.include_router(_ep)
