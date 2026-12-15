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


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _pin(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"pinned render input does not exist: {path}")
    return {"path": str(path.resolve()), "sha256": file_hash(path)}


def _plan_binding(ep: Episode, art: dict,
                  expected_plan_run_id: str) -> tuple[Episode, dict]:
    """Require the render run to be of the exact plan run being exported.

    The export-selected run ID is compared first, before the helper resolves
    anything, so two identical command streams from different runs cannot pass.
    """
    render = art["manifest"]
    if not expected_plan_run_id:
        raise ValueError("an RGB export must name its selected plan run")
    if render.get("plan_run_id") != expected_plan_run_id:
        raise ValueError(
            "render run belongs to plan run "
            f"{render.get('plan_run_id')!r}, not the selected {expected_plan_run_id!r}")
    selected = plan_episode(ep, expected_plan_run_id, require_current=True)
    if selected.plan_run_dir is None or selected.plan_run_dir.name != expected_plan_run_id:
        raise ValueError("selected plan does not resolve to the requested retarget run")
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
    if commands.dtype != expected.dtype:
        raise ValueError("render command dtype differs from the pinned plan archive")
    if not np.array_equal(commands, expected):
        raise ValueError("render commands differ from the pinned plan archive")
    if names != (*arm, *hand):
        raise ValueError("render command names differ from the pinned plan archive")
    for name, actual, expected_clock in (("action", stamps, plan_stamps),
                                         ("source", source, plan_source),
                                         ("frame", frames, plan_frames)):
        if actual.dtype != expected_clock.dtype:
            raise ValueError(f"render {name} clock dtype differs from the pinned plan archive")
        if not np.array_equal(actual, expected_clock):
            raise ValueError(f"render {name} clock differs from the pinned plan archive")
    declared = render.get("commands") or {}
    if list(declared.get("names") or []) != list(names):
        raise ValueError("render manifest command names differ from commands.npz")
    if declared.get("columns") != commands.shape[1]:
        raise ValueError("render manifest command column count differs from commands.npz")
    if commands.dtype.hasobject:
        raise ValueError("render commands would require pickle")
    return {"commands": int(commands.shape[1]), "names": list(names),
            "sha256": file_hash(directory / "commands.npz")}


def render_export_inputs(ep: Episode, synthesis_run_id: str,
                         expected_plan_run_id: str) -> dict:
    """Pins and upstream runs an RGB-bearing export consumes."""
    art = photographic_render_artifact(ep, synthesis_run_id)
    selected, bound = _plan_binding(ep, art, expected_plan_run_id)
    render, directory = bound["render"], bound["directory"]
    _verify_commands(selected, directory, render)
    recipe = load_photographic_recipe(ep, render["recipe_run_id"])
    recipe_dir = manifest_path(ep, "scene_prepare", render["recipe_run_id"]).parent
    inputs = [_pin(manifest_path(ep, "scene_render", synthesis_run_id)),
              _pin(directory / "render_manifest.json"),
              _pin(directory / "commands.npz"),
              _pin(directory / "cameras.json"),
              _pin(recipe_dir / "recipe.json"),
              _pin(recipe_dir / "backgrounds.json")]
    references = _json(recipe_dir / "backgrounds.json").get("references", {})
    for camera_id in render["camera_ids"]:
        run_dir = manifest_path(
            ep, "scene_background", references[camera_id]["run_id"]).parent
        inputs.append(_pin(run_dir / "background.json"))
        inputs.append(_pin(run_dir / "layers.json"))
    object_source = recipe_dir / "object_motion.npz"
    if object_source.is_file():
        inputs.append(_pin(object_source))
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
            "reserved_camera_demo": "per-camera",
            "independent_heldout_evaluation": "per-camera",
            "source_rgb_used": True,
        },
    }


def publish_rgb_assets(ep: Episode, synthesis_run_id: str, destination: Path,
                       record: dict, expected_plan_run_id: str) -> list[Path]:
    """Copy the render's RGB assets into ``destination`` and record provenance.

    Returns the staged files, which the caller publishes as part of the whole
    bundle. Every copied video is decoded and checked against the exact action
    clock and terminal hold, and its bytes are hashed against the source.
    """
    art = photographic_render_artifact(ep, synthesis_run_id)
    selected, bound = _plan_binding(ep, art, expected_plan_run_id)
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
        # Copy the whole archive unchanged: no step resampling and no invented
        # keys. Every stored array must already be numpy-safe.
        with np.load(object_source, allow_pickle=False) as value:
            arrays = {key: np.asarray(value[key]) for key in value.files}
        for key, array in arrays.items():
            if array.dtype.hasobject:
                raise ValueError(f"object motion {key} would require pickle")
        object_clock = arrays.get("timestamps_us")
        object_source_clock = arrays.get("source_timestamps_us")
        object_indices = arrays.get("source_frame_indices")
        if (object_clock is None or object_source_clock is None
                or object_indices is None):
            raise ValueError("object motion is missing its source clock or frame map")
        # The object archive keeps the *source recording* clock, not the retimed
        # action clock: photographic.py copies batch.timestamps_us[frames].
        for name, expected in (
            ("source_timestamps_us",
             np.asarray(render["action_source_timestamps_us"], dtype=np.int64)),
            ("source_frame_indices",
             np.asarray(render["source_frame_indices"], dtype=np.int64)),
        ):
            stored = arrays[name]
            if stored.dtype != expected.dtype or not np.array_equal(stored, expected):
                raise ValueError(
                    f"object motion source/action mapping differs: {name}")
        if (object_clock.dtype != object_source_clock.dtype
                or not np.array_equal(object_clock, object_source_clock)):
            raise ValueError(
                "object motion timestamps_us is not its exact source recording clock")
        frames = int(object_clock.size)
        if frames != int(render["frames"]):
            raise ValueError(
                "object motion source-clock rows do not match the rendered action rows")
        target = destination / "object_motion.npz"
        shutil.copy2(object_source, target)
        object_motion = {
            "path": f"{RGB_DIR}/{target.name}",
            "sha256": file_hash(target),
            "source_sha256": file_hash(object_source),
            "frames": frames,
            "arrays": sorted(arrays),
            "object_ids": [str(v) for v in arrays.get("object_ids", [])],
            "world_frame": (str(arrays["world_frame"]) if "world_frame" in arrays else None),
            "object_clock": "source_recording_clock_unchanged_not_action_clock",
            "source_to_action": "row t maps via exact source_frame_indices; "
                                "no interpolation or clock alias",
            "timestamps_us_semantics": "source recording clock, not the retimed "
                                       "action clock",
            "provenance": recipe.get("object_motion", {}).get("pose_provenance"),
        }
        staged.append(target)

    references = _json(recipe_dir / "backgrounds.json").get("references", {})
    per_camera = {}
    for camera_id in render["camera_ids"]:
        reference = references.get(camera_id)
        if reference is None:
            raise ValueError(f"recipe has no background reference for {camera_id}")
        run_dir = manifest_path(
            ep, "scene_background", reference["run_id"]).parent
        background = _json(run_dir / "background.json")
        declared = background.get("declared") or {}
        depth = background.get("depth") or {}
        per_camera[camera_id] = {
            "background_run_id": reference["run_id"],
            "reserved_camera_demo": declared.get("reserved_camera_demo", "unknown"),
            "independent_heldout_evaluation": declared.get(
                "independent_heldout_evaluation", "unknown"),
            "source_rgb": declared.get("source_rgb", "unknown"),
            "source_rgb_sha256": declared.get("source_rgb_sha256", "unknown"),
            "depth_policy": depth.get("policy", "unknown"),
            "depth_valid_fraction": depth.get("valid_fraction", "unknown"),
            "depth_sha256": depth.get("sha256"),
            "background_sha256": (background.get("background") or {}).get("sha256"),
            "layers_sha256": reference.get("layers_sha256"),
            "coordinate_frame": reference.get("coordinate_frame", "unknown"),
            "frames": reference.get("frames"),
        }
    reserved = [value["reserved_camera_demo"] for value in per_camera.values()]
    reserved_ids = [camera_id for camera_id, value in per_camera.items()
                    if value["reserved_camera_demo"] is True]
    heldout = [value["independent_heldout_evaluation"] for value in per_camera.values()]
    aggregate = {
        # Never a blanket claim: only cameras that really declare it.
        "reserved_camera_demo": (
            True if any(value is True for value in reserved) else
            False if reserved and all(value is False for value in reserved) else
            "unknown"),
        "reserved_camera_demo_cameras": reserved_ids,
        "independent_heldout_evaluation": (
            True if any(value is True for value in heldout) else
            False if heldout and all(value is False for value in heldout) else
            "unknown"),
        "source_rgb_usage": "photographic background uses reserved source RGB",
    }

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
            "extrinsics": "cameras.json:camera.T_world_camera",
            "dimensions": "cameras.json:camera.width/height",
        },
        "commands": {**commands, "source": "scene_render/commands.npz"},
        "object_motion": object_motion,
        "background": {
            "kind": "photographic_reserved_camera_background",
            "cameras": per_camera,
            "summary": aggregate,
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
            "reserved_camera_demo": aggregate["reserved_camera_demo"],
            "reserved_camera_demo_cameras": aggregate["reserved_camera_demo_cameras"],
            "independent_heldout_evaluation": aggregate["independent_heldout_evaluation"],
            "source_rgb_usage": aggregate["source_rgb_usage"],
        },
        "outcome_provenance": "human_label_not_robot_verdict",
        "physical_verified": False,
        "grasp_success": "unverified",
        "synthesis_ready": False,
        "rgb_assets_are_label_free": True,
    }
    return staged
