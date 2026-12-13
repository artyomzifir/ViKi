"""Optional RGB assets for a trajectory bundle.

A bundle stays a plain numpy artifact; RGB is an *optional*, self-contained
addition that is admitted only from one completed, current ``scene_render``
run whose pinned plan is the same plan run and the same plan bytes this export
copies. The renderer's videos are copied byte-for-byte and re-validated by the
public action-video decoder; nothing is re-encoded, re-timed or interpolated.

The photographic background is the rig's reserved demonstration footage. These
assets are therefore *not* an independent held-out evaluation: the bundle says
so in every provenance block, and physical/grasp success remains unverified.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from viki.contracts import Episode
from viki.retarget import load_archive, plan_episode
from viki.runs import file_hash, manifest_path
from viki.synthesis import (
    load_photographic_recipe,
    photographic_render_artifact,
    validate_action_video,
)

RGB_DIR = "rgb"


def _pin(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"pinned render input does not exist: {path}")
    return {"path": str(path.resolve()), "sha256": file_hash(path)}


def _plan_binding(ep: Episode, art: dict) -> tuple[Episode, dict]:
    """Require the render run to name this exact plan run and plan bytes."""
    render = art["manifest"]
    selected = plan_episode(ep, str(render["plan_run_id"]), require_current=True)
    if selected.plan_run_dir is None or selected.plan_run_dir.name != render["plan_run_id"]:
        raise ValueError("render run does not resolve to its pinned retarget run")
    plan_sha = file_hash(selected.plan_h5)
    recorded = [
        entry["sha256"] for entry in art["run"]["inputs"]
        if Path(entry["path"]).name == "plan.h5"
    ]
    if recorded != [plan_sha]:
        raise ValueError(
            "render run was produced from different plan bytes than the "
            "pinned plan being exported")
    return selected, {"plan_sha256": plan_sha, "render": render,
                      "directory": art["directory"]}


def _verify_commands(selected: Episode, directory: Path, render: dict) -> dict:
    """Every command, name and clock must match the pinned plan archive."""
    with np.load(directory / "commands.npz", allow_pickle=False) as archive:
        commands = np.asarray(archive["commands"])
        names = tuple(str(v) for v in archive["joint_names"])
        stamps = np.asarray(archive["timestamps"])
        source = np.asarray(archive["source_timestamps"])
        frames = np.asarray(archive["source_frame_indices"])
    with load_archive(selected.plan_h5) as plan:
        q = np.asarray(plan["q"])
        gripper = np.asarray(plan["gripper_command"])
        arm = tuple(json.loads(str(plan["joint_names_json"])))
        hand = tuple(json.loads(str(plan["gripper_command_names_json"])))
        plan_stamps = np.asarray(plan["timestamps"])
        plan_source = np.asarray(plan["source_timestamps_us"])
        plan_frames = np.asarray(plan["source_frame_indices"])
    expected = np.concatenate((q, gripper), axis=1)
    if not np.array_equal(commands, expected):
        raise ValueError("render commands differ from the pinned plan archive")
    if names != (*arm, *hand):
        raise ValueError("render command names differ from the pinned plan archive")
    if not np.array_equal(stamps, plan_stamps):
        raise ValueError("render action clock differs from the pinned plan archive")
    if not np.array_equal(source, plan_source):
        raise ValueError("render source clock differs from the pinned plan archive")
    if not np.array_equal(frames, plan_frames):
        raise ValueError("render source frame map differs from the pinned plan archive")
    declared = render.get("commands") or {}
    if list(declared.get("names") or []) != list(names):
        raise ValueError("render manifest command names differ from commands.npz")
    if declared.get("columns") != commands.shape[1]:
        raise ValueError("render manifest command column count differs from commands.npz")
    if commands.dtype.hasobject:
        raise ValueError("render commands would require pickle")
    return {"commands": int(commands.shape[1]), "names": list(names),
            "sha256": file_hash(directory / "commands.npz")}


def render_export_inputs(ep: Episode, synthesis_run_id: str) -> dict:
    """Pins and upstream runs an RGB-bearing export consumes."""
    art = photographic_render_artifact(ep, synthesis_run_id)
    selected, bound = _plan_binding(ep, art)
    render, directory = bound["render"], bound["directory"]
    _verify_commands(selected, directory, render)
    recipe = load_photographic_recipe(ep, render["recipe_run_id"])
    inputs = [_pin(directory / "render_manifest.json"),
              _pin(directory / "commands.npz"),
              _pin(directory / "cameras.json")]
    for camera_id, video in sorted(render["videos"].items()):
        inputs.append(_pin(Path(video["path"])))
    return {
        "inputs": inputs,
        "upstream": [
            {"stage": "scene_render", "run_id": synthesis_run_id},
            {"stage": "retarget", "run_id": render["plan_run_id"]},
        ],
        "details": {
            "synthesis_run_id": synthesis_run_id,
            "recipe_run_id": render["recipe_run_id"],
            "plan_run_id": render["plan_run_id"],
            "plan_sha256": bound["plan_sha256"],
            "renderer_profile": render.get("renderer_profile"),
            "renderer_version": render.get("renderer_version"),
            "camera_ids": list(render.get("camera_ids") or ()),
            "frames": int(render["frames"]),
            "terminal_hold_us": int(render["terminal_hold_us"]),
            "object_pose_policy": recipe.get("object_motion", {}).get("policy"),
            "object_pose_provenance": recipe.get("object_motion", {}).get(
                "pose_provenance"),
            "reserved_camera_demo": True,
            "independent_heldout_evaluation": False,
            "source_rgb_used": True,
        },
    }


def publish_rgb_assets(ep: Episode, synthesis_run_id: str, destination: Path,
                       record: dict) -> list[Path]:
    """Copy the render's RGB assets into ``destination`` and record provenance.

    Returns the staged files, which the caller publishes as part of the whole
    bundle. Every copied video is decoded and checked against the exact action
    clock and terminal hold, and its bytes are hashed against the source.
    """
    art = photographic_render_artifact(ep, synthesis_run_id)
    selected, bound = _plan_binding(ep, art)
    render, directory = bound["render"], bound["directory"]
    commands = _verify_commands(selected, directory, render)
    recipe = load_photographic_recipe(ep, render["recipe_run_id"])

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    timestamps = np.asarray(render["action_timestamps_us"], dtype=np.int64)
    hold = int(render["terminal_hold_us"])
    if timestamps.size != int(render["frames"]):
        raise ValueError("render manifest frame count and action clock disagree")

    cameras_source = directory / "cameras.json"
    staged_cameras = destination / "cameras.json"
    shutil.copy2(cameras_source, staged_cameras)
    cameras_sha = file_hash(staged_cameras)

    videos = {}
    staged: list[Path] = [staged_cameras]
    if sorted(render["videos"]) != sorted(render["camera_ids"]):
        raise ValueError("render videos and camera IDs differ")
    for camera_id in render["camera_ids"]:
        entry = render["videos"][camera_id]
        source = Path(entry["path"])
        target = destination / f"{camera_id}.mp4"
        shutil.copy2(source, target)
        report = validate_action_video(
            target, timestamps, expected_last_duration_us=hold)
        if report["decoded_frames"] != int(render["frames"]):
            raise ValueError(f"decoded frame count differs for {camera_id}")
        if report["time_origin_us"] != 0 or not report["exact_integer_action_pts"]:
            raise ValueError(f"decoded PTS are not the exact action clock for {camera_id}")
        staged_sha = file_hash(target)
        if staged_sha != file_hash(source) or report["sha256"] != staged_sha:
            raise ValueError(f"copied RGB bytes differ from the source for {camera_id}")
        videos[camera_id] = {
            "path": f"{RGB_DIR}/{target.name}",
            "sha256": staged_sha,
            "source_path": str(source),
            "frames": int(report["decoded_frames"]),
            "pts_origin_us": int(report["time_origin_us"]),
            "first_pts_us": int(report["first_pts_us"]),
            "last_pts_us": int(report["last_pts_us"]),
            "last_packet_duration_us": report["last_packet_duration_us"],
            "exact_integer_action_pts": bool(report["exact_integer_action_pts"]),
            "exact_microsecond_action_pts": bool(report["exact_microsecond_action_pts"]),
        }
        staged.append(target)

    object_motion = None
    recipe_dir = manifest_path(ep, "scene_prepare", render["recipe_run_id"]).parent
    object_source = recipe_dir / "object_motion.npz"
    if object_source.is_file():
        with np.load(object_source, allow_pickle=False) as value:
            poses = np.asarray(value["poses_world"])
            valid = np.asarray(value["valid"])
            if poses.dtype.hasobject or valid.dtype.hasobject:
                raise ValueError("object motion would require pickle")
            if poses.shape[0] != timestamps.size:
                raise ValueError("object motion rows do not match the action clock")
        target = destination / "object_motion.npz"
        shutil.copy2(object_source, target)
        object_motion = {
            "path": f"{RGB_DIR}/{target.name}",
            "sha256": file_hash(target),
            "frames": int(poses.shape[0]),
            "source_to_action": "exact_source_frame_indices",
        }
        staged.append(target)

    record["rgb"] = {
        "status": "included",
        "synthesis_run_id": synthesis_run_id,
        "render_run_id": art["run_id"],
        "recipe_run_id": render["recipe_run_id"],
        "plan_run_id": render["plan_run_id"],
        "plan_sha256": bound["plan_sha256"],
        "renderer_profile": render.get("renderer_profile"),
        "renderer_version": render.get("renderer_version"),
        "renderer": render.get("renderer"),
        "camera_ids": list(render["camera_ids"]),
        "frames": int(render["frames"]),
        "action_clock": "exact_integer_action_pts_from_render_manifest",
        "action_span_us": int(timestamps[-1] - timestamps[0]) if timestamps.size else 0,
        "pts_origin_us": 0,
        "terminal_hold_us": hold,
        "videos": videos,
        "cameras": {
            "path": f"{RGB_DIR}/cameras.json",
            "sha256": cameras_sha,
            "intrinsics": "cameras.json:camera.K",
            "extrinsics": "cameras.json:camera.T_world",
            "dimensions": "cameras.json:camera.width/height",
        },
        "commands": {**commands, "source": "scene_render/commands.npz"},
        "object_motion": object_motion,
        "background": {
            "kind": "photographic_reserved_camera_background",
            "depth_status": "measured_or_unknown_not_independently_verified",
            "reserved_camera_demo": True,
            "source_rgb_used": True,
            "independent_heldout_evaluation": False,
        },
        "object_pose": {
            "provided": True,
            "policy": recipe.get("object_motion", {}).get("policy"),
            "provenance": recipe.get("object_motion", {}).get("pose_provenance"),
            "pose_estimation_performed": False,
        },
        "geometry_provenance": {
            "renderer_profile": render.get("renderer_profile"),
            "renderer_version": render.get("renderer_version"),
            "mesh_inputs": recipe.get("mesh_inputs", {}),
        },
        "provenance_flags": {
            "reserved_camera_demo": True,
            "independent_heldout_evaluation": False,
            "source_rgb_usage": "photographic background uses reserved source RGB",
        },
        "outcome_provenance": "human_label_not_robot_verdict",
        "physical_verified": False,
        "grasp_success": "unverified",
        "synthesis_ready": False,
        "rgb_assets_are_label_free": True,
    }
    return staged
