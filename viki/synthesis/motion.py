"""Read the exact archived robot assembly in a reconstruction's world frame."""
import json

import numpy as np

from viki.contracts import Episode, ScenePlanMotion
from viki.reconstruction import reconstruction_artifact
from viki.retarget import load_archive, plan_episode
from viki.runs import freshness


def scene_plan_motion(ep: Episode, reconstruction_run_id: str, plan_id: str) -> ScenePlanMotion:
    source = reconstruction_artifact(ep,reconstruction_run_id,"scene.json")
    if freshness(ep,source.parent.parent.name,reconstruction_run_id)["state"] != "current":
        raise ValueError("scene asset is stale")
    scene = json.loads(source.read_text())
    if not scene["metrics"].get("trained_gaussians"):
        raise ValueError("robot composition requires a trained scene asset")
    return load_plan_motion(ep, plan_id, scene["coordinate_frame"])


def load_plan_motion(ep: Episode, plan_id: str, coordinate_frame: str) -> ScenePlanMotion:
    """Read a calibrated archived plan for both photographic and GS scenes."""
    selected = plan_episode(ep,plan_id,require_current=True)
    if selected.plan_run_dir is None:
        raise ValueError("scene composition requires a versioned named plan")
    run_id = selected.plan_run_dir.name
    if freshness(ep,"retarget",run_id)["state"] != "current":
        raise ValueError("scene composition requires a current, completed plan")
    with load_archive(selected.plan_h5) as plan:
        required = {"coordinate_frame","q","timestamps","fps","robot_key","gripper_model",
                    "gripper_command","robot_joint_placements_calibration","robot_visuals_json"}
        if not required.issubset(plan.files):
            raise ValueError("plan lacks archived robot visuals or timing; rerun retarget")
        world = str(plan["coordinate_frame"])
        T_scene_plan = np.eye(4)
        if world != coordinate_frame:
            if world == "calibration_base" and coordinate_frame == "rig" and "T_calibration_rig" in plan:
                anchor = np.asarray(plan["T_calibration_rig"],float)
                if (anchor.shape != (4,4) or not np.isfinite(anchor).all()
                        or not np.allclose(anchor[3],[0,0,0,1])
                        or not np.allclose(anchor[:3,:3].T@anchor[:3,:3],np.eye(3),atol=1e-5)
                        or not np.isclose(np.linalg.det(anchor[:3,:3]),1,atol=1e-5)):
                    raise ValueError("invalid archived rig-to-calibration alignment")
                T_scene_plan = np.linalg.inv(anchor)
            else:
                raise ValueError(f"plan world {world!r} differs from scene world {coordinate_frame!r}; alignment is required")
        q = np.asarray(plan["q"])
        stamps = np.asarray(plan["timestamps"])
        poses = np.asarray(plan["robot_joint_placements_calibration"])
        commands = np.asarray(plan["gripper_command"])
        fps = float(plan["fps"])
        n = len(q)
        if (q.ndim != 2 or n < 1 or not np.isfinite(q).all()
                or stamps.shape != (n,) or not np.issubdtype(stamps.dtype,np.integer)
                or (np.diff(stamps)<=0).any() or not np.isfinite(fps) or fps<=0):
            raise ValueError("plan must contain finite states and increasing integer microsecond timestamps")
        if (poses.ndim != 4 or poses.shape[0] != n or poses.shape[2:] != (4,4)
                or not np.isfinite(poses).all() or not np.allclose(poses[:,:,3,:],[0,0,0,1],atol=1e-5)):
            raise ValueError("invalid archived joint placements")
        rotation = poses[:,:,:3,:3]
        if not np.allclose(rotation.swapaxes(-1,-2)@rotation,np.eye(3),atol=1e-4) or not np.allclose(np.linalg.det(rotation),1,atol=1e-4):
            raise ValueError("archived joint placements must be rigid transforms")
        poses = np.einsum('ij,tnjk->tnik',T_scene_plan,poses)
        if commands.ndim != 2 or commands.shape[0] != n or not np.isfinite(commands).all():
            raise ValueError("invalid gripper command timeline")
        visuals = json.loads(str(plan["robot_visuals_json"]))
        if not visuals:
            raise ValueError("plan has no drawable robot geometry")
        for visual in visuals:
            parent = visual.get("parent_joint")
            if type(parent) is not int or not 0 <= parent < poses.shape[1]:
                raise ValueError("robot visual refers to an absent joint")
            if not (visual.get("mesh_path") or visual.get("primitive")):
                raise ValueError("robot visual has no supported mesh path or primitive")
            local = np.asarray(visual.get("placement"),float)
            scale = np.asarray(visual.get("scale",[1,1,1]),float)
            if (local.shape != (4,4) or not np.isfinite(local).all()
                    or not np.allclose(local[3],[0,0,0,1]) or scale.shape != (3,)
                    or not np.isfinite(scale).all() or (scale==0).any()):
                raise ValueError("invalid robot visual placement or scale")
        return ScenePlanMotion(run_id,coordinate_frame,str(plan["robot_key"]),str(plan["gripper_model"]),fps,
                               stamps.tolist(),q.tolist(),commands.tolist(),poses.tolist(),visuals,world,T_scene_plan.tolist(),
                               json.loads(str(plan["metrics_json"])) if "metrics_json" in plan else {},
                               str(plan["solver_status"]) if "solver_status" in plan else "unknown")
