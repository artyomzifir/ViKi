"""Read the exact archived robot assembly in a reconstruction's world frame."""
import json

import numpy as np

from viki.contracts import (
    Episode,
    ScenePlanMotion,
    strict_int64_vector,
    validate_command_timeline,
)
from viki.reconstruction import reconstruction_artifact
from viki.retarget import load_archive, plan_episode
from viki.runs import freshness


_TRACKING_ALIASES = (
    "position_rmse_mm",
    "position_max_mm",
    "position_p95_mm",
    "orientation_rmse_rad",
    "orientation_max_rad",
)


def _with_tracking_aliases(metrics: object) -> object:
    """Expose archived FK residuals under the standard top-level names.

    Older v10 plans archived these values only inside ``archived_fk``.  Copy
    them verbatim under the top-level aliases that render/ScenePlanMotion
    consumes; no metric is estimated and the nested provenance is untouched.
    """
    if not isinstance(metrics, dict):
        return metrics
    archived = metrics.get("archived_fk")
    if not isinstance(archived, dict):
        return metrics
    missing = {
        key: archived[key] for key in _TRACKING_ALIASES if key not in metrics and key in archived
    }
    return {**metrics, **missing} if missing else metrics


def scene_plan_motion(ep: Episode, reconstruction_run_id: str, plan_id: str) -> ScenePlanMotion:
    source = reconstruction_artifact(ep,reconstruction_run_id,"scene.json")
    if freshness(ep,source.parent.parent.name,reconstruction_run_id)["state"] != "current":
        raise ValueError("scene asset is stale")
    scene = json.loads(source.read_text())
    if not scene["metrics"].get("trained_gaussians"):
        raise ValueError("robot composition requires a trained scene asset")
    return load_plan_motion(ep, plan_id, scene["coordinate_frame"])


def _schema_version(plan) -> int:
    """Return the archived plan schema; an absent marker is legacy v9."""
    if "schema_version" not in plan.files:
        return 9
    value = np.asarray(plan["schema_version"])
    if value.ndim != 0 or value.dtype.kind not in "iu":
        raise ValueError("plan schema_version must be an integer scalar")
    return int(value)


def _rig_alignment_declared(plan) -> bool:
    """Read an explicit alignment declaration; silence is not availability.

    A v10 plan whose ``T_calibration_rig`` is a placeholder must say so.  The
    conversion is allowed only when ``config_json``/``metrics_json`` declare
    ``rig_alignment_available = true`` and no declaration contradicts it.
    """
    declared = []
    for key in ("config_json", "metrics_json"):
        if key not in plan.files:
            continue
        try:
            payload = json.loads(str(plan[key]))
        except ValueError as exc:
            raise ValueError(f"plan {key} is not readable JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"plan {key} must be a JSON object")
        if "rig_alignment_available" not in payload:
            continue
        value = payload["rig_alignment_available"]
        if not isinstance(value, bool):
            raise ValueError("plan rig_alignment_available must be a boolean")
        declared.append(value)
    return bool(declared) and all(declared)


def _archived_names(raw: object, label: str, width: int) -> tuple[str, ...]:
    """Read one declared channel-name list and require an exact width match.

    Names must already be strings: nothing is invented, padded or reordered,
    and a command column without a declared name is an error.
    """
    try:
        names = json.loads(str(raw))
    except ValueError as exc:
        raise ValueError(f"plan {label} is not readable JSON: {exc}") from exc
    if not isinstance(names, list) or not all(type(name) is str for name in names):
        raise ValueError(f"plan {label} must be a JSON array of strings")
    declared = tuple(names)
    if not declared:
        raise ValueError(f"plan {label} must declare channel names")
    if any(not name or name != name.strip() for name in declared):
        raise ValueError(f"plan {label} must be non-empty, unpadded names")
    if len(set(declared)) != len(declared):
        duplicates = sorted({name for name in declared if declared.count(name) > 1})
        raise ValueError(f"plan {label} contains duplicate names: {duplicates}")
    if len(declared) != width:
        raise ValueError(
            f"plan {label} declares {len(declared)} names for {width} command columns"
        )
    return declared


def _v10_articulated_timeline(plan, rows: int, arm_width: int, hand_width: int):
    """Validate the v10 arm/hand names and the exact source->action mapping.

    Returns the arm and hand names, the immutable source clock, the action
    clock and the source frame indices, in that order. The mapping is the one
    archived in the plan; it is never rebuilt from row positions.
    """
    arm = _archived_names(plan["joint_names_json"], "joint_names_json", arm_width)
    hand = _archived_names(
        plan["gripper_command_names_json"], "gripper_command_names_json", hand_width
    )
    overlap = sorted(set(arm) & set(hand))
    if overlap:
        raise ValueError(f"plan arm and hand joint name groups overlap: {overlap}")
    source, action, frames = validate_command_timeline(
        plan["source_timestamps_us"],
        plan["timestamps"],
        plan["source_frame_indices"],
    )
    if (
        action.shape != (rows,)
        or source.shape != action.shape
        or frames.shape != action.shape
    ):
        raise ValueError(f"plan timeline arrays must align with the {rows} plan rows")
    return arm, hand, source, action, frames


def _action_clock(plan, rows: int) -> np.ndarray:
    """Return the validated action clock for a plan without a source clock.

    The shared validator supplies the exact int64 adjacency check (never
    ``np.diff``); its placeholder source/frame arguments are discarded and are
    never exposed as plan data.
    """
    stamps = strict_int64_vector(np.asarray(plan["timestamps"]), name="timestamps")
    if stamps.shape != (rows,):
        raise ValueError(f"plan timestamps must have shape ({rows},), got {stamps.shape}")
    validate_command_timeline(stamps, stamps, np.arange(stamps.size, dtype=np.int64))
    return stamps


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
        schema = _schema_version(plan)
        if schema >= 10:
            needed = {
                "joint_names_json",
                "gripper_command_names_json",
                "source_timestamps_us",
                "source_frame_indices",
            }
            if not needed.issubset(plan.files):
                raise ValueError(
                    "v10 plan lacks archived joint names or the source recording "
                    "timeline; rerun retarget"
                )
        world = str(plan["coordinate_frame"])
        T_scene_plan = np.eye(4)
        if world != coordinate_frame:
            if world == "calibration_base" and coordinate_frame == "rig" and "T_calibration_rig" in plan:
                # Legacy v9 plans keep their historical acceptance.  A v10 plan
                # may only be re-anchored when it declares a measured alignment:
                # the identity placeholder is not one.
                if schema >= 10 and not _rig_alignment_declared(plan):
                    raise ValueError(
                        "plan declares rig_alignment_available=false; a v10 "
                        "T_calibration_rig identity placeholder cannot convert "
                        "calibration_base to rig; align the plan world with the "
                        "scene world or supply a measured alignment"
                    )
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
        poses = np.asarray(plan["robot_joint_placements_calibration"])
        commands = np.asarray(plan["gripper_command"])
        fps = float(plan["fps"])
        n = len(q)
        if (q.ndim != 2 or n < 1 or not np.isfinite(q).all()
                or not np.isfinite(fps) or fps<=0):
            raise ValueError("plan must contain finite states and a positive fps")
        if commands.ndim != 2 or commands.shape[0] != n or not np.isfinite(commands).all():
            raise ValueError("invalid gripper command timeline")
        if schema >= 10:
            arm_names, hand_names, source, stamps, frames = _v10_articulated_timeline(
                plan, n, q.shape[1], commands.shape[1]
            )
            provenance = "archived_v10_source_and_action_clock"
            source_us, frame_indices = source, frames
        else:
            # Legacy v9 archives have no declared channel names and no source
            # clock. They stay empty; neither is invented from column order or
            # from the action timestamps.
            arm_names, hand_names, source_us, frame_indices = (), (), (), ()
            stamps = _action_clock(plan, n)
            provenance = "unknown"
        if (poses.ndim != 4 or poses.shape[0] != n or poses.shape[2:] != (4,4)
                or not np.isfinite(poses).all() or not np.allclose(poses[:,:,3,:],[0,0,0,1],atol=1e-5)):
            raise ValueError("invalid archived joint placements")
        rotation = poses[:,:,:3,:3]
        if not np.allclose(rotation.swapaxes(-1,-2)@rotation,np.eye(3),atol=1e-4) or not np.allclose(np.linalg.det(rotation),1,atol=1e-4):
            raise ValueError("archived joint placements must be rigid transforms")
        poses = np.einsum('ij,tnjk->tnik',T_scene_plan,poses)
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
                               _with_tracking_aliases(json.loads(str(plan["metrics_json"]))) if "metrics_json" in plan else {},
                               str(plan["solver_status"]) if "solver_status" in plan else "unknown",
                               arm_joint_names=arm_names,
                               hand_joint_names=hand_names,
                               source_timestamps_us=tuple(int(v) for v in np.ravel(source_us)),
                               source_frame_indices=tuple(int(v) for v in np.ravel(frame_indices)),
                               timeline_provenance=provenance)
