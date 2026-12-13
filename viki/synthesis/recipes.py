"""Immutable draft scene recipes; renderer readiness is explicit."""
from dataclasses import asdict
import json
import re

import numpy as np

from viki.contracts import Episode, VirtualCamera
from viki.reconstruction import reconstruction_artifact, object_asset_artifact, load_object_asset_motion
from viki.retarget import plan_episode, load_archive
from viki.synthesis.motion import scene_plan_motion
from viki.runs import atomic_json, recording, freshness, manifest_path


def validate_camera(camera: VirtualCamera):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", camera.id):
        raise ValueError("invalid camera ID")
    if not (isinstance(camera.width, int) and isinstance(camera.height, int)
            and 16 <= camera.width <= 8192 and 16 <= camera.height <= 8192):
        raise ValueError("camera resolution must be in [16,8192]")
    K, T = np.asarray(camera.K, float), np.asarray(camera.T_world_camera, float)
    if (K.shape != (3,3) or not np.isfinite(K).all() or K[0,0] <= 0 or K[1,1] <= 0
            or not np.isclose(K[1,0],0) or not np.allclose(K[2], [0,0,1])):
        raise ValueError("invalid camera intrinsic matrix")
    if (T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3], [0,0,0,1])
            or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3,:3]), 1, atol=1e-5)):
        raise ValueError("camera pose must be a rigid world-from-camera transform")


def save_scene_recipe(ep: Episode, reconstruction_run_id: str, *, cameras=None, exposure_ev=0., plan_id=None,object_run_id=None):
    scene_path = reconstruction_artifact(ep, reconstruction_run_id, "scene.json")
    stage = scene_path.parent.parent.name
    check = freshness(ep, stage, reconstruction_run_id)
    if check["state"] != "current":
        raise ValueError(f"reconstruction inputs are stale: {check['reasons']}")
    scene = json.loads(scene_path.read_text())
    try:
        cameras = [VirtualCamera(**c) if isinstance(c, dict) else c for c in (cameras if cameras is not None else scene["cameras"])]
    except TypeError as exc:
        raise ValueError(f"invalid camera description: {exc}") from exc
    if not 1 <= len(cameras) <= 64:
        raise ValueError("a camera rig needs between 1 and 64 cameras")
    for camera in cameras:
        validate_camera(camera)
    if len({c.id for c in cameras}) != len(cameras):
        raise ValueError("camera IDs must be unique")
    if not np.isfinite(exposure_ev) or not -8 <= exposure_ev <= 8:
        raise ValueError("exposure_ev must be in [-8,8]")
    config = {"reconstruction_run_id": reconstruction_run_id, "cameras": [asdict(c) for c in cameras],
              "appearance": {"exposure_ev": float(exposure_ev)}}
    motion = scene_plan_motion(ep,reconstruction_run_id,plan_id) if plan_id else None
    inputs = [scene_path,scene_path.parent / scene.get("gaussian_seed","seed.ply"),scene_path.parent / "manifest.json"]
    if motion is not None:
        config["plan_run_id"] = motion.plan_run_id
        inputs.append(plan_episode(ep,motion.plan_run_id).plan_h5)
    object_run_id=object_run_id or scene.get("object_run_id")
    obj=None;object_index=None;object_path=None
    if object_run_id:
        if not scene["metrics"].get("trained_gaussians") or scene.get("object_run_id")!=object_run_id:
            raise ValueError("reclean and train the background with this object asset before composition")
        obj=load_object_asset_motion(ep,object_run_id)
        if obj.coordinate_frame!=scene["coordinate_frame"]:
            raise ValueError("object asset and background world frames differ")
        object_path=object_asset_artifact(ep,object_run_id,"objects.json")
        stamps=motion.timestamps_us if motion else obj.timestamps_us
        lookup={t:i for i,t in enumerate(obj.timestamps_us)}
        if any(t not in lookup for t in stamps):
            raise ValueError("object track does not cover the exact plan timestamps; extrapolation is unsupported")
        object_index=np.asarray([lookup[t] for t in stamps])
        config["object_run_id"]=object_run_id
        inputs += [object_path,object_path.parent/"object.ply",object_path.parent/"tracks.npz",object_path.parent/"surface.npz"]
    with recording(ep, "scene_prepare", config=config,
                   inputs=inputs) as run:
        run.add_dependency(stage, reconstruction_run_id)
        outputs = [run.directory / "recipe.json"]
        if motion is not None:
            run.add_dependency("retarget",motion.plan_run_id)
            copy = dict(timestamps_us=np.asarray(motion.timestamps_us,dtype=np.int64),
                        q=np.asarray(motion.q),gripper_command=np.asarray(motion.gripper_command),
                        robot_joint_placements=np.asarray(motion.robot_joint_placements),
                        T_scene_plan=np.asarray(motion.T_scene_plan))
            if motion.arm_joint_names: copy["arm_joint_names"] = np.asarray(motion.arm_joint_names,dtype=str)
            if motion.hand_joint_names: copy["hand_joint_names"] = np.asarray(motion.hand_joint_names,dtype=str)
            if motion.source_timestamps_us: copy["source_timestamps_us"] = np.asarray(motion.source_timestamps_us,dtype=np.int64)
            if motion.source_frame_indices: copy["source_frame_indices"] = np.asarray(motion.source_frame_indices,dtype=np.int64)
            copy["timeline_provenance"] = np.asarray(motion.timeline_provenance,dtype=str)
            np.savez_compressed(run.directory/"motion.npz", **copy)
            atomic_json(run.directory/"robot_visuals.json",motion.robot_visuals)
            outputs += [run.directory/"motion.npz",run.directory/"robot_visuals.json"]
        recipe = {"schema": "viki_scene_recipe_v1", "run_id": run.run_id, **config,
                  "coordinate_frame": scene["coordinate_frame"], "units": "metres",
                  "camera_convention": "opencv", "state": "draft", "synthesis_ready": False,
                  "pending": list(dict.fromkeys(scene["pending"] + ["robot_plan_composition"]))}
        if motion is not None:
            recipe["robot_motion"] = {"path":"motion.npz","visuals":"robot_visuals.json",
                "robot_key":motion.robot_key,"gripper_model":motion.gripper_model,"frames":len(motion.q),
                "source_coordinate_frame":motion.source_coordinate_frame,"T_scene_plan":motion.T_scene_plan,
                "timing":"archived_demonstration_microseconds","approach_included":False}
            recipe["robot_motion"].update(tracking_metrics=motion.tracking_metrics,solver_status=motion.solver_status,
                timeline_provenance=motion.timeline_provenance)
            if motion.arm_joint_names:
                recipe["robot_motion"].update(arm_joint_names=list(motion.arm_joint_names),
                                             hand_joint_names=list(motion.hand_joint_names))
            if motion.source_timestamps_us:
                recipe["robot_motion"].update(source_timestamps_us=list(motion.source_timestamps_us),
                                             source_frame_indices=list(motion.source_frame_indices))
            recipe["pending"] = [p for p in recipe["pending"] if p != "robot_plan_composition"]
            recipe["pending"] += ["object_motion_composition","occlusion_and_contact_validation","final_renderer"]
        if obj is not None:
            run.add_dependency("scene_objects",object_run_id)
            poses=np.asarray(obj.T_world_object)[object_index]
            valid=np.asarray(obj.valid)[object_index]
            stamps=np.asarray(obj.timestamps_us,dtype=np.int64)[object_index]
            np.savez_compressed(run.directory/"object_motion.npz",timestamps_us=stamps,
                                T_world_object=poses,valid=valid,confidence=np.asarray(obj.confidence)[object_index])
            validation={"grasp_success":"unverified","invalid_object_frames":int((~valid).sum()),
                        "motion_policy":"recorded_object_track_independent_of_robot_no_attachment_or_snap"}
            if motion is not None:
                with load_archive(plan_episode(ep,motion.plan_run_id).plan_h5) as plan:
                    if "achieved_position_calibration" in plan:
                        tcp=np.asarray(plan["achieved_position_calibration"])
                        T=np.asarray(motion.T_scene_plan)
                        tcp=tcp@T[:3,:3].T+T[:3,3]
                        local=np.einsum('ti,tij->tj',tcp-poses[:,:3,3],poses[:,:3,:3])
                        from scipy.spatial import cKDTree
                        with np.load(object_path.parent/"surface.npz",allow_pickle=False) as a:
                            distance=cKDTree(a["xyz_object"]).query(local,workers=1)[0]
                        validation["tcp_distance_to_observed_surface_m"]={"median":float(np.median(distance[valid])) if valid.any() else None,
                            "max":float(distance[valid].max()) if valid.any() else None,
                            "meaning":"geometric diagnostic; TCP may be inside object; not grasp error or success"}
            atomic_json(run.directory/"validation.json",validation)
            outputs += [run.directory/"object_motion.npz",run.directory/"validation.json"]
            recipe["object_motion"]={"object_id":obj.object_id,"object_run_id":object_run_id,"path":"object_motion.npz",
                "frames":len(stamps),"policy":"recorded_object_track","invalid_frames_hidden":True}
            recipe["pending"]=[p for p in recipe["pending"] if p not in {"object_assets","object_motion_composition"}]
            recipe["pending"]=list(dict.fromkeys(recipe["pending"]+["occlusion_and_contact_validation","final_renderer"]))
            object_meta=json.loads(object_path.read_text())
            recipe["pending"]=list(dict.fromkeys(recipe["pending"]+object_meta.get("pending",[])))
            recipe["validation"]=validation
        atomic_json(run.directory / "recipe.json", recipe)
        run.complete(outputs)
        return recipe


def list_scene_recipes(ep: Episode):
    result = []
    for path in sorted((ep.intermediates_dir / "runs/scene_prepare").glob("*/recipe.json"), reverse=True):
        manifest = manifest_path(ep, "scene_prepare", path.parent.name)
        if manifest.is_file() and json.loads(manifest.read_text())["state"] == "done":
            value = json.loads(path.read_text())
            value["freshness"] = freshness(ep, "scene_prepare", value["run_id"])
            result.append(value)
    return result
