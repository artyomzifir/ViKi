"""Immutable photographic batch recipes and their strict preflight reader.

A photographic recipe pins one current named plan, one current reviewed
background per recorded camera, and one supplied ``viki_supplied_mesh_tracks_v1``
object manifest. It copies archived motion and exact source-clock object poses;
it never runs IK/FK, estimates a pose, interpolates or extrapolates.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from viki.contracts import (
    PHOTOGRAPHIC_RECIPE_SCHEMA,
    PHOTOGRAPHIC_RENDERER_PROFILE,
    PHOTOGRAPHIC_RENDERER_VERSION,
    WORKSPACE_ROOT,
    Episode,
    PhotographicRecipeConfig,
    VirtualCamera,
)
from viki.perception import load_object_pose_batch
from viki.retarget import plan_episode
from viki.runs import artifact, atomic_json, file_hash, freshness, manifest_path, recording
from viki.synthesis.meshes import load_visual_geometry
from viki.synthesis.motion import load_plan_motion
from viki.synthesis.recipes import validate_camera

_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,120}")
_OBJECT_SCHEMA = "viki_supplied_mesh_tracks_v1"


def _background_values(ep: Episode, camera_id: str, run_id: str):
    """Preflight one current imported background and return its camera record."""
    check = freshness(ep, "scene_background", run_id)
    if check["state"] != "current":
        raise ValueError(
            f"background {camera_id}/{run_id} is not current: {check['reasons']}"
        )
    directory = manifest_path(ep, "scene_background", run_id).parent
    metadata = json.loads((directory / "background.json").read_text())
    if metadata.get("camera_id") != camera_id:
        raise ValueError(
            f"background run {run_id} records camera {metadata.get('camera_id')!r}, "
            f"not {camera_id!r}"
        )
    camera_value = metadata.get("camera")
    if not isinstance(camera_value, dict):
        raise ValueError(f"background {run_id} has no recorded camera calibration")
    try:
        camera = VirtualCamera(**camera_value)
    except TypeError as exc:
        raise ValueError(f"background {run_id} camera is not a calibration DTO: {exc}") from exc
    validate_camera(camera)
    if camera.id != camera_id:
        raise ValueError(f"background {run_id} camera ID and mapping key differ")
    if not isinstance(metadata.get("coordinate_frame"), str) or not metadata["coordinate_frame"]:
        raise ValueError(f"background {run_id} has no world frame")
    if type(metadata.get("frames")) is not int or metadata["frames"] < 1:
        raise ValueError(f"background {run_id} has no positive frame count")
    for name in ("background.png", "background_depth.npz", "layers.json"):
        if not (directory / name).is_file():
            raise ValueError(f"background {run_id} is missing {name}")
    return camera, metadata, directory


def _object_assets(path: Path):
    """Read the explicit object manifest without inventing its path semantics."""
    if not path.is_file():
        raise FileNotFoundError(f"object assets manifest not found: {path}")
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or value.get("schema") != _OBJECT_SCHEMA:
        raise ValueError(f"object assets must use schema {_OBJECT_SCHEMA!r}")
    mesh_root = value.get("mesh_root")
    if not isinstance(mesh_root, str) or not mesh_root.strip():
        raise ValueError("object assets must declare an explicit non-empty mesh_root")
    resolved_root = Path(
        mesh_root if Path(mesh_root).is_absolute() else WORKSPACE_ROOT / mesh_root
    ).resolve()
    tracks = value.get("tracks")
    if not isinstance(tracks, str) or not tracks.strip():
        raise ValueError("object assets must declare an explicit tracks archive")
    tracks_path = (path.parent / tracks).resolve()
    if not tracks_path.is_file():
        raise FileNotFoundError(f"object track archive not found: {tracks_path}")
    objects = value.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("object assets must list at least one object")
    ids, declarations = [], []
    for index, item in enumerate(objects):
        if not isinstance(item, dict):
            raise ValueError(f"object asset {index} must be a JSON object")
        object_id, mesh = item.get("id"), item.get("mesh")
        if not isinstance(object_id, str) or not object_id.strip():
            raise ValueError(f"object asset {index} has no non-empty id")
        if not isinstance(mesh, str) or not mesh.strip():
            raise ValueError(f"object asset {object_id!r} has no non-empty mesh")
        if object_id in ids:
            raise ValueError(f"duplicate object id {object_id!r}")
        placement = np.asarray(item.get("T_track_mesh", np.eye(4)), float)
        if (placement.shape != (4, 4) or not np.isfinite(placement).all()
                or not np.allclose(placement[3], [0, 0, 0, 1])
                or not np.allclose(placement[:3, :3].T @ placement[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(placement[:3, :3]), 1, atol=1e-5)):
            raise ValueError(f"object {object_id!r} T_track_mesh must be a rigid transform")
        ids.append(object_id)
        declarations.append({"id": object_id, "mesh": mesh,
                             "T_track_mesh": placement.tolist()})
    provenance = value.get("pose_provenance")
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("object assets must declare a non-empty pose_provenance mapping")
    return value, resolved_root, tracks_path, tuple(ids), declarations


def _mesh_hashes(robot_visuals, object_declarations, object_root):
    """Pin every mesh, material and texture input through the pure resolver."""
    from viki.synthesis.meshes import collect_visual_inputs
    robot_inputs = collect_visual_inputs(
        robot_visuals, models_dir=str(WORKSPACE_ROOT / "models"))
    visuals = [
        {"parent_joint": index, "mesh_path": item["mesh"],
         "placement": item["T_track_mesh"], "scale": [1, 1, 1]}
        for index, item in enumerate(object_declarations)
    ]
    object_inputs = collect_visual_inputs(visuals, mesh_root=str(object_root))
    paths = sorted({Path(path).resolve() for path in [*robot_inputs, *object_inputs]})
    return paths, {str(path): file_hash(path) for path in paths}


def photographic_recipe_inputs(ep: Episode, config: PhotographicRecipeConfig) -> dict:
    """Resolve and pin every input of a photographic recipe without rendering.

    Uses the same public helpers and checks as :func:`save_photographic_recipe`
    but neither allocates a run nor parses CAD through Open3D, so it is safe on
    a CPU web worker that has no Torch/Warp/Open3D.
    """
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    if not isinstance(config, PhotographicRecipeConfig):
        raise ValueError("config must be a PhotographicRecipeConfig")
    selected = plan_episode(ep, config.plan_id, require_current=True)
    if selected.plan_run_dir is None:
        raise ValueError("photographic recipes require a versioned named plan")
    plan_run_id = selected.plan_run_dir.name
    if freshness(ep, "retarget", plan_run_id)["state"] != "current":
        raise ValueError("selected plan is not current")

    inputs, world = [], None
    backgrounds = {}
    for camera_id, run_id in config.backgrounds.items():
        camera, metadata, directory = _background_values(ep, camera_id, run_id)
        if world is None:
            world = metadata["coordinate_frame"]
        elif metadata["coordinate_frame"] != world:
            raise ValueError(
                f"background {camera_id} world {metadata['coordinate_frame']!r} "
                f"differs from {world!r}"
            )
        if camera.id in backgrounds:
            raise ValueError(f"duplicate camera ID {camera.id!r}")
        backgrounds[camera_id] = {
            "run_id": run_id,
            "camera": camera,
            "frames": metadata["frames"],
            "pins": [
                {"path": str(directory / name), "sha256": file_hash(directory / name)}
                for name in ("background.json", "background.png",
                             "background_depth.npz", "layers.json")
            ],
        }
        inputs += backgrounds[camera_id]["pins"]

    assets_path = Path(config.object_assets_path)
    assets, object_root, tracks_path, object_ids, declarations = _object_assets(assets_path)
    mesh_paths, mesh_hashes = _mesh_hashes(
        _require_recipe_motion_visuals(ep, plan_run_id, world), declarations, object_root)
    inputs += [{"path": str(assets_path), "sha256": file_hash(assets_path)},
               {"path": str(tracks_path), "sha256": file_hash(tracks_path)}]
    inputs += [{"path": str(path), "sha256": mesh_hashes[str(path)]} for path in mesh_paths]

    return {
        "plan": {"requested": config.plan_id, "run_id": plan_run_id},
        "inputs": inputs,
        "backgrounds": {key: value["run_id"] for key, value in backgrounds.items()},
        "upstream": (
            [{"stage": "retarget", "run_id": plan_run_id}]
            + [{"stage": "scene_background", "run_id": run_id}
               for run_id in config.backgrounds.values()]
        ),
        "object_ids": list(object_ids),
        "world_frame": world,
        "details": {
            "background_frames": {key: value["frames"]
                                 for key, value in backgrounds.items()},
            "mesh_hashes": mesh_hashes,
        },
    }


def _require_recipe_motion_visuals(ep: Episode, plan_run_id: str, world: str):
    motion = load_plan_motion(ep, plan_run_id, world)
    if motion.plan_run_id != plan_run_id:
        raise ValueError("named plan does not resolve to the pinned run")
    return motion.robot_visuals


def save_photographic_recipe(ep: Episode, config: PhotographicRecipeConfig) -> dict:
    """Preflight every input, then publish one immutable ``scene_prepare`` run."""
    if not isinstance(config, PhotographicRecipeConfig):
        raise TypeError("config must be a PhotographicRecipeConfig")

    selected = plan_episode(ep, config.plan_id, require_current=True)
    if selected.plan_run_dir is None:
        raise ValueError("photographic recipes require a versioned named plan")
    plan_run_id = selected.plan_run_dir.name
    if freshness(ep, "retarget", plan_run_id)["state"] != "current":
        raise ValueError("selected plan is not current")

    cameras, background_meta, background_dirs = [], {}, {}
    world = None
    for camera_id, run_id in config.backgrounds.items():
        camera, metadata, directory = _background_values(ep, camera_id, run_id)
        if world is None:
            world = metadata["coordinate_frame"]
        elif metadata["coordinate_frame"] != world:
            raise ValueError(
                f"background {camera_id} world {metadata['coordinate_frame']!r} "
                f"differs from {world!r}"
            )
        if camera.id in background_meta:
            raise ValueError(f"duplicate camera ID {camera.id!r}")
        cameras.append(camera)
        background_meta[camera_id] = metadata
        background_dirs[camera_id] = directory

    motion = load_plan_motion(ep, config.plan_id, world)
    if motion.plan_run_id != plan_run_id:
        raise ValueError(
            f"named plan resolved to {motion.plan_run_id!r} after selecting {plan_run_id!r}"
        )
    action_count = len(motion.q)
    source = np.asarray(motion.source_timestamps_us, dtype=np.int64)
    frames = np.asarray(motion.source_frame_indices, dtype=np.int64)
    if source.size != action_count or frames.size != action_count or not source.size:
        raise ValueError("plan does not archive an available source clock mapping")
    if frames.min() < 0 or np.any(frames[1:] <= frames[:-1]):
        raise ValueError("plan source frame indices must be strictly increasing")

    assets_path = Path(config.object_assets_path)
    assets, object_root, tracks_path, object_ids, declarations = _object_assets(assets_path)
    batch = load_object_pose_batch(
        ep, tracks_path=str(tracks_path), object_ids=object_ids,
        pose_provenance=assets["pose_provenance"],
    )
    if batch.provenance.get("source_kind") != "supplied":
        raise ValueError("object poses must come from the supplied archive")
    if batch.coordinate_frame != world:
        raise ValueError(
            f"object world {batch.coordinate_frame!r} differs from plan world {world!r}"
        )
    if frames.max() >= len(batch.timestamps_us):
        raise ValueError("plan source frame index exceeds the supplied object track")
    if not np.array_equal(batch.timestamps_us[frames], source):
        raise ValueError(
            "plan source timestamps do not equal the supplied object clock at the "
            "archived source indices"
        )
    if not np.asarray(batch.valid)[frames].all():
        raise ValueError("selected object poses are invalid on the plan source clock")

    mesh_paths, mesh_hashes = _mesh_hashes(motion.robot_visuals, declarations, object_root)

    config_value = {
        "kind": "photographic_batch_recipe",
        "plan_id": config.plan_id,
        "plan_run_id": plan_run_id,
        "backgrounds": dict(config.backgrounds),
        "object_assets_path": str(assets_path),
        "renderer_profile": config.renderer_profile,
        "comparison_camera": config.comparison_camera,
        "diagnostics": config.diagnostics,
    }
    inputs = [
        selected.plan_h5, assets_path, tracks_path,
        *mesh_paths,
    ]
    for camera_id, run_id in config.backgrounds.items():
        directory = background_dirs[camera_id]
        inputs += [directory / "background.json", directory / "background.png",
                   directory / "background_depth.npz", directory / "layers.json"]

    with recording(ep, "scene_prepare", config=config_value, inputs=inputs) as run:
        run.add_dependency("retarget", plan_run_id)
        for run_id in config.backgrounds.values():
            run.add_dependency("scene_background", run_id)

        robot_copy = {
            "timestamps_us": np.asarray(motion.timestamps_us, dtype=np.int64),
            "q": np.asarray(motion.q),
            "gripper_command": np.asarray(motion.gripper_command),
            "robot_joint_placements": np.asarray(motion.robot_joint_placements),
            "T_scene_plan": np.asarray(motion.T_scene_plan),
            "source_timestamps_us": source,
            "source_frame_indices": frames,
            "timeline_provenance": np.asarray(motion.timeline_provenance, dtype=str),
        }
        if motion.arm_joint_names:
            robot_copy["arm_joint_names"] = np.asarray(motion.arm_joint_names, dtype=str)
            robot_copy["hand_joint_names"] = np.asarray(motion.hand_joint_names, dtype=str)
        np.savez_compressed(run.directory / "motion.npz", **robot_copy)
        atomic_json(run.directory / "robot_visuals.json", motion.robot_visuals)

        object_copy = {
            "timestamps_us": batch.timestamps_us[frames],
            "source_timestamps_us": source,
            "source_frame_indices": frames,
            "object_ids": np.asarray(object_ids, dtype=str),
            "poses_world": batch.poses_world[frames],
            "valid": batch.valid[frames],
            "world_frame": np.asarray(world),
        }
        np.savez_compressed(run.directory / "object_motion.npz", **object_copy)
        object_visuals = {
            "schema": "viki_photographic_object_visuals_v1",
            "assets_path": str(assets_path),
            "mesh_root": assets["mesh_root"],
            "resolved_mesh_root": str(object_root),
            "world_frame": world,
            "objects": declarations,
        }
        atomic_json(run.directory / "object_visuals.json", object_visuals)

        camera_rows = [camera.__dict__ if hasattr(camera, "__dict__") else vars(camera)
                       for camera in cameras]
        atomic_json(run.directory / "cameras.json", {
            "schema": "viki_photographic_cameras_v1",
            "coordinate_frame": world, "units": "metres", "camera_convention": "opencv",
            "cameras": camera_rows,
        })
        background_refs = {}
        for camera_id, metadata in background_meta.items():
            directory = background_dirs[camera_id]
            reference = {
                "run_id": config.backgrounds[camera_id],
                "background": "background.png",
                "background_sha256": file_hash(directory / "background.png"),
                "depth": "background_depth.npz",
                "depth_sha256": file_hash(directory / "background_depth.npz"),
                "layers_sha256": file_hash(directory / "layers.json"),
                "coordinate_frame": metadata["coordinate_frame"],
                "frames": metadata["frames"],
                "camera_id": metadata["camera_id"],
            }
            background_refs[camera_id] = reference
        atomic_json(run.directory / "backgrounds.json", {
            "schema": "viki_photographic_backgrounds_v1",
            "references": background_refs,
        })

        recipe = {
            "schema": PHOTOGRAPHIC_RECIPE_SCHEMA,
            "run_id": run.run_id,
            "state": "draft",
            "plan_id": config.plan_id,
            "plan_run_id": plan_run_id,
            "coordinate_frame": world,
            "units": "metres",
            "renderer": {"profile": PHOTOGRAPHIC_RENDERER_PROFILE,
                         "version": PHOTOGRAPHIC_RENDERER_VERSION},
            "comparison_camera": config.comparison_camera,
            "diagnostics": config.diagnostics,
            "cameras": {"path": "cameras.json", "camera_ids": [c.id for c in cameras]},
            "backgrounds": {"path": "backgrounds.json", "run_ids": dict(config.backgrounds)},
            "robot_motion": {
                "path": "motion.npz", "visuals": "robot_visuals.json",
                "frames": action_count, "robot_key": motion.robot_key,
                "gripper_model": motion.gripper_model,
                "timing": "archived_demonstration_microseconds",
                "ik_or_fk_rerun": False,
            },
            "object_motion": {
                "path": "object_motion.npz", "visuals": "object_visuals.json",
                "frames": action_count, "object_ids": list(object_ids),
                "policy": "supplied_archive_on_exact_plan_source_clock",
                "pose_estimation_performed": False,
                "pose_provenance": assets["pose_provenance"],
            },
            "mesh_inputs": mesh_hashes,
            "readiness": {
                "synthesis_ready": False,
                "physics_verified": False,
                "grasp_success": "unverified",
            },
            "synthesis_ready": False,
            "physics_verified": False,
            "grasp_success": "unverified",
            "pending": ["occlusion_and_contact_validation", "final_renderer"],
        }
        atomic_json(run.directory / "recipe.json", recipe)
        run.complete([
            run.directory / "recipe.json", run.directory / "motion.npz",
            run.directory / "robot_visuals.json", run.directory / "object_motion.npz",
            run.directory / "object_visuals.json", run.directory / "cameras.json",
            run.directory / "backgrounds.json",
        ], metrics={"frames": action_count, "cameras": len(cameras),
                    "objects": len(object_ids), "synthesis_ready": False,
                    "grasp_success": "unverified"})
        return recipe


def load_photographic_recipe(ep: Episode, run_id: str) -> dict:
    """Read one recipe only while every recorded input is still current.

    The returned value is the saved JSON object; reading never repairs,
    extends or rewrites it. A changed plan, background, asset, mesh or output
    makes the read fail, which is how immutability is enforced.
    """
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("invalid scene_prepare run ID")
    manifest = manifest_path(ep, "scene_prepare", run_id)
    if not manifest.is_file():
        raise FileNotFoundError(f"scene_prepare run not found: {run_id}")
    value = json.loads(manifest.read_text())
    if value.get("state") != "done":
        raise ValueError(f"scene_prepare run {run_id} is incomplete")
    recipe_path = manifest.parent / "recipe.json"
    if not recipe_path.is_file():
        raise FileNotFoundError(f"scene_prepare run {run_id} has no recipe.json")
    expected = next(
        (entry for entry in value["outputs"] if Path(entry["path"]).name == "recipe.json"),
        None,
    )
    if expected is None or artifact(ep, recipe_path) != expected:
        raise ValueError("recipe.json is not the immutable output recorded by the manifest")
    check = freshness(ep, "scene_prepare", run_id)
    if check["state"] != "current":
        raise ValueError(f"recipe is no longer current: {check['reasons']}")
    recipe = json.loads(recipe_path.read_text())
    if recipe.get("schema") != PHOTOGRAPHIC_RECIPE_SCHEMA or recipe.get("run_id") != run_id:
        raise ValueError("recipe schema or run ID differs from its manifest")
    if recipe.get("readiness", {}).get("synthesis_ready") is not False:
        raise ValueError("photographic recipe must retain synthesis_ready=false")
    return recipe


def list_photographic_recipes(ep: Episode):
    """List current photographic recipes; stale runs are reported, not hidden."""
    result = []
    root = ep.intermediates_dir / "runs/scene_prepare"
    for path in sorted(root.glob("*/recipe.json"), reverse=True):
        try:
            value = json.loads(path.read_text())
            if value.get("schema") != PHOTOGRAPHIC_RECIPE_SCHEMA:
                continue
            result.append({**value, "freshness": freshness(ep, "scene_prepare",
                                                            path.parent.name)})
        except (OSError, ValueError):
            continue
    return result
