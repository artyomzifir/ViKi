"""Render one pinned photographic recipe into labelled-free RGB camera videos.

The recipe is the only input.  This module never solves IK/FK, estimates an
object pose, interpolates a clock or selects the active plan; it reads the
archived placements and the supplied object poses that the recipe pinned.
Warp/CUDA is imported lazily and a missing CUDA device is an explicit error.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import (
    PHOTOGRAPHIC_RENDERER_PROFILE,
    PHOTOGRAPHIC_RENDERER_VERSION,
    WORKSPACE_ROOT,
    Episode,
    validate_command_timeline,
)
from viki.retarget import load_archive, plan_episode
from viki.runs import (
    artifact,
    atomic_json,
    file_hash,
    freshness,
    manifest_path,
    recording,
)
from viki.synthesis.meshes import load_visual_geometry
from viki.synthesis.photographic import load_photographic_recipe
from viki.synthesis.video import encode_action_video

_TERMINAL_HOLD_US = 33333


def _json(path: Path):
    return json.loads(path.read_text())


def _workspace_path(name: str) -> Path:
    """Map a recorded absolute path back to the current workspace when needed."""
    path = Path(name)
    if path.is_absolute() and not path.exists():
        try:
            relative = path.relative_to("/app")
        except ValueError:
            return path
        path = WORKSPACE_ROOT / relative
    return path


def _recheck(ep: Episode, recipe: dict, directory: Path) -> dict:
    """Re-read every pinned file immediately before the CUDA renderer starts."""
    check = freshness(ep, "scene_prepare", recipe["run_id"])
    if check["state"] != "current":
        raise ValueError("recipe became stale before rendering: " + "; ".join(check["reasons"]))
    for stage, run_id in (
        ("retarget", recipe["plan_run_id"]),
        *[("scene_background", run_id) for run_id in recipe["backgrounds"]["run_ids"].values()],
    ):
        state = freshness(ep, stage, run_id)
        if state["state"] != "current":
            raise ValueError(f"pinned {stage}/{run_id} became stale: {state['reasons']}")
    for name, expected in recipe.get("mesh_inputs", {}).items():
        path = _workspace_path(name)
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"pinned mesh input changed or is missing: {name}")
    backgrounds = _json(directory / recipe["backgrounds"]["path"])["references"]
    for camera_id, reference in backgrounds.items():
        run_dir = manifest_path(ep, "scene_background", reference["run_id"]).parent
        for key, hash_key in (("background", "background_sha256"),
                              ("depth", "depth_sha256")):
            path = run_dir / reference[key]
            if not path.is_file() or file_hash(path) != reference[hash_key]:
                raise ValueError(f"pinned background for {camera_id} changed: {path}")
        layers = run_dir / "layers.json"
        if file_hash(layers) != reference["layers_sha256"]:
            raise ValueError(f"pinned background layers for {camera_id} changed")
    for name in ("motion.npz", "object_motion.npz", "cameras.json",
                 "robot_visuals.json", "object_visuals.json"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"recipe is missing {name}")
    manifest = _json(directory / "manifest.json")
    kept = {entry["path"] for entry in manifest["outputs"]}
    if artifact(ep, directory / "recipe.json") not in manifest["outputs"]:
        raise ValueError("recipe.json is not one of the pinned run outputs")
    for name in ("motion.npz", "object_motion.npz", "cameras.json"):
        if artifact(ep, directory / name)["path"] not in kept:
            raise ValueError(f"{name} is not recorded as a recipe output")
    return backgrounds


def _commands(ep: Episode, recipe: dict, directory: Path):
    """Copy the archived command matrix without changing its saved dtype."""
    selected = plan_episode(ep, recipe["plan_run_id"], require_current=True)
    if selected.plan_run_dir is None or selected.plan_run_dir.name != recipe["plan_run_id"]:
        raise ValueError("recipe plan no longer resolves to its pinned retarget run")
    with load_archive(selected.plan_h5) as plan:
        q = np.asarray(plan["q"])
        gripper = np.asarray(plan["gripper_command"])
        arm = tuple(json.loads(str(plan["joint_names_json"])))
        hand = tuple(json.loads(str(plan["gripper_command_names_json"])))
        stamps = np.asarray(plan["timestamps"], dtype=np.int64)
        source = np.asarray(plan["source_timestamps_us"], dtype=np.int64)
        frames = np.asarray(plan["source_frame_indices"], dtype=np.int64)
    with np.load(directory / "motion.npz", allow_pickle=False) as motion:
        if not np.array_equal(np.asarray(motion["q"]), q):
            raise ValueError("recipe motion q differs from the pinned plan archive")
        if not np.array_equal(np.asarray(motion["gripper_command"]), gripper):
            raise ValueError("recipe gripper command differs from the pinned plan archive")
        if tuple(str(v) for v in motion["arm_joint_names"]) != arm:
            raise ValueError("recipe arm names differ from the pinned plan archive")
        if tuple(str(v) for v in motion["hand_joint_names"]) != hand:
            raise ValueError("recipe hand names differ from the pinned plan archive")
        if not np.array_equal(np.asarray(motion["timestamps_us"]), stamps):
            raise ValueError("recipe action clock differs from the pinned plan archive")
        if not np.array_equal(np.asarray(motion["source_timestamps_us"]), source):
            raise ValueError("recipe source clock differs from the pinned plan archive")
        if not np.array_equal(np.asarray(motion["source_frame_indices"]), frames):
            raise ValueError("recipe source frame mapping differs from the pinned plan archive")
        placements = np.array(motion["robot_joint_placements"], copy=True)
        visuals = _json(directory / "robot_visuals.json")
    with np.load(directory / "object_motion.npz", allow_pickle=False) as object_motion:
        object_ids = tuple(str(v) for v in object_motion["object_ids"])
        object_poses = np.array(object_motion["poses_world"], copy=True)
        object_valid = np.array(object_motion["valid"], copy=True)
    names = (*arm, *hand)
    if len(names) != q.shape[1] + gripper.shape[1]:
        raise ValueError("archived joint names do not cover every command column")
    validate_command_timeline(source, stamps, frames)
    if not (placements.shape[0] == object_poses.shape[0] == stamps.size):
        raise ValueError("robot, object and action clocks do not align")
    if not object_valid.all():
        raise ValueError("photographic rendering requires valid supplied object poses")
    return {
        "commands": np.concatenate((q, gripper), axis=1),
        "names": np.asarray(names, dtype=str),
        "timestamps": stamps,
        "source_timestamps": source,
        "source_frame_indices": frames,
        "placements": placements,
        "robot_visuals": visuals,
        "object_ids": object_ids,
        "object_poses": object_poses,
    }


def _geometry(recipe: dict, directory: Path, motion: dict):
    robot_geometry, robot_inputs = load_visual_geometry(
        motion["robot_visuals"], models_dir=str(WORKSPACE_ROOT / "models"))
    object_visuals = _json(directory / "object_visuals.json")
    visuals = [
        {"parent_joint": index, "mesh_path": item["mesh"],
         "placement": item["T_track_mesh"], "scale": [1, 1, 1]}
        for index, item in enumerate(object_visuals["objects"])
    ]
    object_geometry, object_inputs = load_visual_geometry(
        visuals, mesh_root=object_visuals["resolved_mesh_root"])
    offset = motion["placements"].shape[1]
    geometry = [(*item, False) for item in robot_geometry]
    geometry += [(item[0] + offset, *item[1:], True) for item in object_geometry]
    inputs = sorted({Path(path).resolve() for path in (*robot_inputs, *object_inputs)})
    return geometry, inputs


def _load_cameras(ep: Episode, directory: Path, backgrounds: dict):
    cameras = _json(directory / "cameras.json")["cameras"]
    ids = [camera["id"] for camera in cameras]
    if set(ids) != set(backgrounds):
        raise ValueError("recipe cameras and pinned backgrounds do not select the same cameras")
    images, depths = [], []
    for camera in cameras:
        reference = backgrounds[camera["id"]]
        run_dir = manifest_path(ep, "scene_background", reference["run_id"]).parent
        bgr = cv2.imread(str(run_dir / reference["background"]))
        if bgr is None:
            raise ValueError(f"cannot read background for {camera['id']}")
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with np.load(run_dir / reference["depth"], allow_pickle=False) as depth:
            depths.append(np.array(depth["depth_m"], copy=True))
    return cameras, ids, images, depths


def _render(ep: Episode, recipe: dict, directory: Path, *, report=None,
            keep_frames=False):
    """Execute the pinned Warp profile; the caller holds the scene GPU lease."""
    renderer_contract = recipe.get("renderer") or {}
    if (renderer_contract.get("profile") != PHOTOGRAPHIC_RENDERER_PROFILE
            or renderer_contract.get("version") != PHOTOGRAPHIC_RENDERER_VERSION):
        raise ValueError("recipe renderer profile/version is not the current renderer")
    try:
        from viki.synthesis.warp_mesh import CudaRigRenderer
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "photographic rendering requires NVIDIA Warp and CUDA; "
            "CPU rendering fallback is disabled") from exc

    backgrounds = _recheck(ep, recipe, directory)
    motion = _commands(ep, recipe, directory)
    geometry, mesh_inputs = _geometry(recipe, directory, motion)
    cameras, camera_ids, images, depths = _load_cameras(ep, directory, backgrounds)

    def execute(run):
        renderer = CudaRigRenderer(
            geometry, cameras, images, depths)
        expected = {
            "backend": "nvidia_warp_cuda_ray_tracing",
            "cpu_render_fallback": False,
            "supersampling": 2,
            "background_depth_occlusion_tolerance_m": .02,
        }
        if any(renderer.metadata.get(key) != value for key, value in expected.items()):
            raise RuntimeError("renderer metadata does not match the pinned profile")
        atomic_json(run.directory / "renderer.json", {
            **renderer.metadata,
            "profile": PHOTOGRAPHIC_RENDERER_PROFILE,
            "version": PHOTOGRAPHIC_RENDERER_VERSION,
        })
        poses = np.concatenate((motion["placements"], motion["object_poses"]), axis=1)
        folders = {camera_id: run.directory / "frames" / camera_id
                   for camera_id in camera_ids}
        for folder in folders.values():
            folder.mkdir(parents=True, exist_ok=True)
        stats = []
        for index in range(motion["timestamps"].size):
            rgb, measurements = renderer.render(poses[index])
            stats.append({"frame": index, **measurements})
            for camera_id, image in zip(camera_ids, rgb):
                if not cv2.imwrite(
                        str(folders[camera_id] / f"{index:06d}.png"),
                        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"camera frame write failed: {camera_id}/{index}")
            if report is not None and index % 20 == 0:
                report(stage="render", frame=index,
                       total=int(motion["timestamps"].size), run_id=run.run_id)
        return renderer, folders, stats

    from viki.benchmark import diagnostic_input_paths, write_diagnostic_frames
    diagnostic_inputs = (diagnostic_input_paths(ep, recipe, directory)
                         if recipe.get("diagnostics") else [])

    with recording(
        ep, "scene_render",
        config={
            "kind": "photographic_batch_render",
            "recipe_run_id": recipe["run_id"],
            "plan_id": recipe["plan_id"],
            "plan_run_id": recipe["plan_run_id"],
            "renderer_profile": PHOTOGRAPHIC_RENDERER_PROFILE,
            "renderer_version": PHOTOGRAPHIC_RENDERER_VERSION,
            "camera_ids": camera_ids,
            "keep_frames": bool(keep_frames),
            "terminal_hold_us": _TERMINAL_HOLD_US,
        },
        inputs=[
            directory / "recipe.json", directory / "motion.npz",
            directory / "object_motion.npz", directory / "cameras.json",
            directory / "robot_visuals.json", directory / "object_visuals.json",
            directory / "backgrounds.json",
            plan_episode(ep, recipe["plan_run_id"], require_current=True).plan_h5,
            *mesh_inputs,
            *diagnostic_inputs,
            *[manifest_path(ep, "scene_background", run_id).parent / name
              for run_id in recipe["backgrounds"]["run_ids"].values()
              for name in ("background.png", "background_depth.npz",
                           "layers.json", "background.json")],
        ],
    ) as run:
        run.add_dependency("scene_prepare", recipe["run_id"])
        run.add_dependency("retarget", recipe["plan_run_id"])
        for run_id in recipe["backgrounds"]["run_ids"].values():
            run.add_dependency("scene_background", run_id)
        renderer, folders, stats = execute(run)
        outputs = [run.directory / "commands.npz",
                   run.directory / "renderer.json",
                   run.directory / "cameras.json",
                   run.directory / "render_stats.json"]
        np.savez_compressed(
            run.directory / "commands.npz",
            commands=motion["commands"],
            joint_names=motion["names"],
            timestamps=motion["timestamps"],
            source_timestamps=motion["source_timestamps"],
            source_frame_indices=motion["source_frame_indices"],
        )
        atomic_json(run.directory / "cameras.json", {
            "schema": "viki_photographic_cameras_v1",
            "coordinate_frame": recipe["coordinate_frame"],
            "units": "metres",
            "camera_convention": "opencv",
            "cameras": cameras,
        })
        atomic_json(run.directory / "render_stats.json", {
            "schema": "viki_photographic_render_stats_v1",
            "frames": int(motion["timestamps"].size),
            "camera_ids": camera_ids,
            "renderer": renderer.metadata,
            "frames_stats": stats,
        })

        diagnostic = {}
        if recipe.get("diagnostics"):
            diagnostic = write_diagnostic_frames(
                ep, recipe, directory, folders, run.directory / "diagnostic_frames",
                camera_ids, report=report)
            outputs.append(
                run.directory / "diagnostic_frames" / "diagnostic_profile.json")
        # One encoder per camera then per diagnostic. The report is the durable
        # job progress (persisted by the queue) and the cooperative cancel
        # point: it raises before the next encoder instead of after the batch.
        total_encoders = len(camera_ids) + len(diagnostic)
        videos = {}
        for position, camera_id in enumerate(camera_ids):
            if report is not None:
                report(stage="encode", camera=camera_id, index=position,
                       total=total_encoders, encoded=position, run_id=run.run_id)
            report_path = encode_action_video(
                folders[camera_id], run.directory / f"{camera_id}.mp4",
                motion["timestamps"], last_duration_us=_TERMINAL_HOLD_US)
            if report_path["decoded_frames"] != motion["timestamps"].size:
                raise RuntimeError(f"decoded frame count differs for {camera_id}")
            videos[camera_id] = report_path
            outputs.append(Path(report_path["path"]))
            if not keep_frames:
                shutil.rmtree(folders[camera_id])
        diagnostics = {}
        for offset, (name, folder) in enumerate(diagnostic.items()):
            if report is not None:
                report(stage="encode", diagnostic=name,
                       index=len(camera_ids) + offset, total=total_encoders,
                       encoded=len(videos) + offset, run_id=run.run_id)
            report_path = encode_action_video(
                folder, run.directory / f"diagnostic_{name}.mp4",
                motion["timestamps"], last_duration_us=_TERMINAL_HOLD_US)
            if report_path["decoded_frames"] != motion["timestamps"].size:
                raise RuntimeError(f"decoded diagnostic frame count differs for {name}")
            diagnostics[name] = {**report_path, "diagnostic": True}
            outputs.append(Path(report_path["path"]))
            if not keep_frames:
                shutil.rmtree(folder)
        if keep_frames:
            outputs += list(folders.values()) + list(diagnostic.values())
        manifest = {
            "schema": "viki_photographic_render_manifest_v1",
            "state": "complete",
            "recipe_run_id": recipe["run_id"],
            "plan_id": recipe["plan_id"],
            "plan_run_id": recipe["plan_run_id"],
            "recipe_dependencies": [
                {"stage": "retarget", "run_id": recipe["plan_run_id"]},
                *[{"stage": "scene_background", "run_id": run_id}
                  for run_id in recipe["backgrounds"]["run_ids"].values()],
            ],
            "renderer_profile": PHOTOGRAPHIC_RENDERER_PROFILE,
            "renderer_version": PHOTOGRAPHIC_RENDERER_VERSION,
            "renderer": renderer.metadata,
            "camera_ids": camera_ids,
            "frames": int(motion["timestamps"].size),
            "action_timestamps_us": [int(v) for v in motion["timestamps"]],
            "action_source_timestamps_us": [int(v) for v in motion["source_timestamps"]],
            "source_frame_indices": [int(v) for v in motion["source_frame_indices"]],
            "terminal_hold_us": _TERMINAL_HOLD_US,
            "videos": videos,
            "diagnostics": diagnostics,
            "diagnostic_outputs_are_labelled": True,
            "rgb_camera_videos_are_label_free": True,
            "commands": {
                "path": "commands.npz",
                "columns": int(motion["commands"].shape[1]),
                "names": [str(v) for v in motion["names"]],
                "dtype": str(motion["commands"].dtype),
            },
            "physical_verified": False,
            "grasp_success": "unverified",
            "synthesis_ready": False,
        }
        atomic_json(run.directory / "render_manifest.json", manifest)
        outputs.append(run.directory / "render_manifest.json")
        run.complete(outputs, metrics={
            "frames": int(motion["timestamps"].size),
            "cameras": len(camera_ids),
            "videos": len(videos),
            "diagnostics": len(diagnostics),
            "columns": int(motion["commands"].shape[1]),
            "physical_verified": False,
            "grasp_success": "unverified",
            "synthesis_ready": False,
        })
        return {"run_id": run.run_id, "path": str(run.directory),
                **manifest}


def photographic_render_inputs(ep: Episode, recipe_run_id: str) -> dict:
    """Pin a recipe run's manifest outputs and backgrounds before rendering.

    Reads the published recipe through :func:`load_photographic_recipe` and
    hashes every archived file it names, so a rewritten recipe, motion archive,
    asset manifest or background fails the request before a render is admitted.
    """
    from viki.runs import file_hash, manifest_path

    recipe = load_photographic_recipe(ep, recipe_run_id)
    directory = manifest_path(ep, "scene_prepare", recipe_run_id).parent
    inputs, names = [], ["manifest.json", "recipe.json", "motion.npz",
                         "robot_visuals.json", "object_motion.npz",
                         "object_visuals.json", "cameras.json", "backgrounds.json"]
    for name in names:
        path = directory / name
        if not path.is_file():
            raise ValueError(f"recipe run {recipe_run_id} is missing {name}")
        inputs.append({"path": str(path), "sha256": file_hash(path)})
    for path in sorted((recipe.get("mesh_inputs") or {})):
        inputs.append({"path": str(path), "sha256": file_hash(Path(path))})
    upstream = [{"stage": "scene_prepare", "run_id": recipe_run_id}]
    for camera_id, reference in sorted((recipe.get("backgrounds") or {}).get("run_ids", {}).items()):
        background_dir = manifest_path(ep, "scene_background", reference).parent
        for name in ("background.json", "background.png",
                     "background_depth.npz", "layers.json"):
            path = background_dir / name
            if not path.is_file():
                raise ValueError(
                    f"background {camera_id}/{reference} is missing {name}")
            inputs.append({"path": str(path), "sha256": file_hash(path)})
        upstream.append({"stage": "scene_background", "run_id": reference})
    if recipe.get("diagnostics"):
        from viki.benchmark import diagnostic_input_paths
        for item in diagnostic_input_paths(ep, recipe, directory):
            if isinstance(item, dict):
                inputs.append(artifact(ep, item))
                continue
            path = Path(item)
            if not path.is_absolute():
                path = path.resolve()
            inputs.append({"path": str(path), "sha256": file_hash(path)})
    return {
        "inputs": inputs,
        "upstream": upstream,
        "details": {
            "camera_ids": list((recipe.get("cameras") or {}).get("camera_ids", ())),
            "plan_run_id": recipe.get("plan_run_id"),
        },
    }


def photographic_render_artifact(ep: Episode, run_id: str) -> dict:
    """Read one completed, current ``scene_render`` run without rewriting it.

    This is the public read used by export: it refuses an incomplete or stale
    run, a missing/foreign render manifest, or any recorded output whose bytes
    changed after completion.
    """
    manifest = manifest_path(ep, "scene_render", run_id)
    if not manifest.is_file():
        raise FileNotFoundError(f"scene_render run not found: {run_id}")
    value = _json(manifest)
    if value.get("state") != "done":
        raise ValueError(f"scene_render run {run_id} is incomplete")
    check = freshness(ep, "scene_render", run_id)
    if check["state"] != "current":
        raise ValueError(
            f"scene_render run {run_id} is not current: {'; '.join(check['reasons'])}")
    directory = manifest.parent
    render = _json(directory / "render_manifest.json")
    if (render.get("schema") != "viki_photographic_render_manifest_v1"
            or render.get("state") != "complete"):
        raise ValueError(f"scene_render run {run_id} has no complete render manifest")
    if render.get("plan_run_id") != value["config"].get("plan_run_id"):
        raise ValueError("render manifest and run config name different plan runs")
    for entry in value["outputs"]:
        if artifact(ep, entry) != entry:
            raise ValueError(
                f"scene_render output changed after completion: {entry['path']}")
    return {"run_id": run_id, "directory": directory, "manifest": render,
            "run": value}


def render_photographic_recipe(ep: Episode, recipe_run_id: str, *, report=None,
                               keep_frames=False) -> dict:
    """Render every saved action state for every selected recipe camera.

    The returned mapping describes the completed ``scene_render`` run.  A
    failed encode, cancellation or stale pinned input leaves an incomplete run
    manifest (``error``/``interrupted``) instead of publishing a completion.
    """
    if not isinstance(ep, Episode):
        raise TypeError("ep must be an Episode")
    if not isinstance(keep_frames, bool):
        raise TypeError("keep_frames must be a bool")
    recipe = load_photographic_recipe(ep, recipe_run_id)
    directory = manifest_path(ep, "scene_prepare", recipe_run_id).parent
    from viki.reconstruction import scene_gpu_lease
    with scene_gpu_lease():
        return _render(ep, recipe, directory, report=report,
                       keep_frames=keep_frames)
