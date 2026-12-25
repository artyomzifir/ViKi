"""RQ3-only arm adapter. Existing IK, FK, geometry and costs are reused."""
from dataclasses import asdict,replace
import json
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from viki.retarget import normalize_robot
from viki.retarget.run import _load_robot_description
from viki.retarget.solver import (PinocchioKinematics, BatchWeights, BatchOptions,
    solve_trajectory, trajectory_constraint_margins)
from viki.retarget.frames import base_rotation, calibration_to_robot
from viki.perception.hand_angles import compute_palm_rotation


def poses(points):
    p=np.asarray(points[:,0],float).copy()
    r=np.full((len(points),3,3),np.nan)
    for i,frame in enumerate(points):
        value=compute_palm_rotation(frame[0],frame[5],frame[9],frame[17])
        if value is not None:
            r[i]=value
    valid=np.isfinite(p).all(1)&np.isfinite(r).all((1,2))
    return p,r,valid


def finite_targets(p,r,valid):
    """Finite placeholders get zero confidence; do not score them as observations."""
    if not valid.any():
        raise ValueError('no valid palm targets')
    p,r=p.copy(),r.copy()
    previous=int(np.flatnonzero(valid)[0])
    for i in range(len(p)):
        if valid[i]:previous=i
        else:p[i],r[i]=p[previous],r[previous]
    return p,r


# Flange frame whose z axis is the outward approach normal. Drake's iiwa14
# tool0 (iiwa_link_ee) puts that normal on x; iiwa_link_ee_kuka is the same
# flange point with z outward and matches the hand_to_ee convention.
FLANGE_FRAMES={'iiwa14_description':'iiwa_link_ee_kuka'}


def default_tracking_frame(arm):
    cfg=normalize_robot(arm)
    return FLANGE_FRAMES.get(cfg.description,cfg.mount_frame)


def kinematics(arm, base, *, constrained=True, tracking_frame=None):
    cfg=normalize_robot(arm)
    model=_load_robot_description(cfg.description)
    rot=base_rotation(base.get('rpy_deg',[0,0,0]))
    kin=PinocchioKinematics(model,tracking_frame or default_tracking_frame(arm),collision_pairs=8,
        collision_min_distance_m=.001,actuated_joint_names=cfg.joint_names,
        actuated_position_limits=cfg.position_limits,reference_q=cfg.home_q,
        floor_normal=tuple(rot.T@np.array([0.,0.,1.])) if constrained else None,
        floor_offset_m=float(base['position_m'][2]))
    return cfg,kin


def asset_paths(arms):
    """The actual locally resolved URDF and meshes used by each arm model."""
    import importlib
    from pathlib import Path
    from robot_descriptions._xacro import get_urdf_path
    paths=set()
    for arm in arms:
        cfg=normalize_robot(arm)
        robot=_load_robot_description(cfg.description)
        paths.add(Path(get_urdf_path(importlib.import_module('robot_descriptions.'+cfg.description))).resolve())
        for geometry in (robot.collision_model,robot.visual_model):
            paths.update(Path(g.meshPath).resolve() for g in geometry.geometryObjects
                         if getattr(g,'meshPath','') and Path(g.meshPath).is_file())
    return sorted(paths)


SOLVER_OPTION_FIELDS=('qp_tolerance','velocity_repair_max_excess_rad_s')


def solver_options(options=None):
    """Validate the explicit numerical-solver options that enter RQ3 protocols."""
    values=dict(options or {})
    unknown=set(values)-set(SOLVER_OPTION_FIELDS)
    if unknown:
        raise ValueError(f'unknown solver options: {sorted(unknown)}')
    return values


def settings(ablation, quick=False, options=None, weight_overrides=None):
    weights=BatchWeights()
    changes={'C1':{'velocity':0.},'C2':{'acceleration':0.},
             'C3':{'posture':0.},'C6':{'orientation':0.},
             'C7':{'velocity':0.,'acceleration':0.}}
    if ablation not in [f'C{i}' for i in range(8)]:
        raise ValueError('unknown ablation')
    weights=replace(weights,**changes.get(ablation,{}))
    from .rq3_weights import validate_weights
    weights=replace(weights,**validate_weights(weight_overrides))
    # Positive infinity is accepted by the existing options and is exactly the
    # quadratic branch for every finite residual. No monkeypatch or huge threshold.
    opts=BatchOptions(huber_delta=float('inf') if ablation=='C5' else .05,
                      max_iterations=3 if quick else 40,
                      **solver_options(options))
    return weights,opts


def sequential(kin,p,r,confidence,dt,weights,options,diagnostics=None):
    """Production batch solve on one frame, with explicit causal speed bounds."""
    lo,hi=kin.q_min.copy(),kin.q_max.copy()
    prev=kin.q_reference.copy(); result=[]
    converged=True
    iterations=0; repair=0.0; terminations=[]
    try:
        for t in range(len(p)):
            if t:
                kin.q_min=np.maximum(lo,prev-kin.velocity_limit*dt)
                kin.q_max=np.minimum(hi,prev+kin.velocity_limit*dt)
            if confidence[t]>0:
                solved=solve_trajectory(kin,p[t:t+1],r[t:t+1],confidence[t:t+1],dt,
                    weights,options,initial_q=prev[None])
                if diagnostics is not None:
                    iterations += solved.iterations
                    repair=max(repair,solved.velocity_repair_max_rad)
                    terminations.append(solved.termination_reason)
                prev=solved.q[0].copy()
                converged &= bool(getattr(solved,'converged',False))
            result.append(prev.copy())
    finally:
        kin.q_min,kin.q_max=lo,hi
    if diagnostics is not None:
        diagnostics.update(iterations=iterations,velocity_repair_max_rad=repair,frame_terminations=terminations)
    return np.asarray(result),converged


def run(ep,points,times,arm,method,ablation,base,*,quick=False,confidence=None,
        tracking_frame=None,options=None,weight_overrides=None):
    tracking_frame=tracking_frame or default_tracking_frame(arm)
    delta=np.diff(times).astype(float)/1e6
    if not len(delta) or np.any(delta<=0) or not np.allclose(delta,delta[0],atol=2e-6,rtol=0):
        raise ValueError('existing IK requires a uniform source clock')
    dt=float(np.median(delta))
    p,r,valid=poses(points)
    # Same side-dependent convention already used by the HO-Cap benchmark.
    from viki.benchmark.hocap_retarget_batch import _hand_to_ee_rpy_deg
    align=Rotation.from_euler('xyz',_hand_to_ee_rpy_deg(ep),degrees=True).as_matrix()
    rotation=base_rotation(base.get('rpy_deg',[0,0,0]))
    p=calibration_to_robot(p,base['position_m'],base.get('rpy_deg',[0,0,0]))
    r=np.einsum('ij,tjk,kl->til',rotation.T,r,align)
    target_p,target_r=finite_targets(p,r,valid)
    omega=valid.astype(float) if confidence is None else np.where(valid,np.clip(confidence,0,1),0.)
    if ablation=='C4':omega=(omega>0).astype(float)
    weights,opts=settings(ablation,quick,options,weight_overrides)
    cfg,kin=kinematics(arm,base,constrained=method!='B3',tracking_frame=tracking_frame)
    diagnostics={}
    q_pre_repair=None
    if method in ('B1','B2'):
        q_raw,converged=sequential(kin,target_p,target_r,omega,dt,weights,opts,diagnostics)
        q=q_raw.copy()
        if method=='B2':
            window=min(7,len(q) if len(q)%2 else len(q)-1)
            if window>=3:q=savgol_filter(q,window,2,axis=0,mode='interp')
            q=np.clip(q,kin.q_min,kin.q_max)
        termination='framewise'
    elif method in ('B3','B4'):
        opts=replace(opts,collision_enabled=method=='B4')
        checkpoints={}
        def checkpoint(q, iteration, objective):
            checkpoints['q']=q.copy(); checkpoints['iteration']=int(iteration)
        solved=solve_trajectory(kin,target_p,target_r,omega,dt,weights,
                               opts,checkpoint_callback=checkpoint)
        q=q_raw=solved.q
        q_pre_repair=solved.q_pre_repair
        termination=solved.termination_reason
        converged=solved.converged
        diagnostics.update(iterations=solved.iterations,
            velocity_repair_max_rad=solved.velocity_repair_max_rad,
            velocity_repair_excess_before_rad_s=solved.velocity_repair_excess_before_rad_s,
            velocity_repair_correction_rad=solved.velocity_repair_correction_rad,
            velocity_repair_remaining_rad_s=solved.velocity_repair_remaining_rad_s,
            checkpoint_present='q' in checkpoints,
            checkpoint_iteration=checkpoints.get('iteration'))
    else:raise ValueError('unknown IK method')
    # All variants, including B3, are rechecked with the same full geometry.
    _,check=kinematics(arm,base,constrained=True,tracking_frame=tracking_frame)
    actual=[check.pose(row) for row in q]
    ap,ar=np.asarray([a[0] for a in actual]),np.asarray([a[1] for a in actual])
    pos=np.linalg.norm(ap-p,axis=1)[valid]*1000
    angles=Rotation.from_matrix(np.swapaxes(r[valid],1,2)@ar[valid]).magnitude()*180/np.pi
    margins=trajectory_constraint_margins(check,q,dt)
    info=dict(arm=arm,method=method,ablation=ablation,frames=len(q),valid_frames=int(valid.sum()),
        position_rmse_mm=float(np.sqrt(np.mean(pos**2))),position_p95_mm=float(np.percentile(pos,95)),
        orientation_rmse_deg=float(np.sqrt(np.mean(angles**2))),
        constraint_margins={k:float(v) if np.isfinite(v) else None for k,v in margins.items()},
        termination=termination,tracking_frame=tracking_frame,gripper_attached=False,
        base=base,quadratic_loss=ablation=='C5',quick=quick,solver_converged=bool(converged),
        kinematic_valid=all(np.isfinite(v) and v>=-1e-7 for v in margins.values()),
        constraint_tolerance=1e-7)
    info.update(diagnostics)
    info['weights']=asdict(weights)
    info['options']=asdict(opts)|{'huber_delta':'infinity' if np.isinf(opts.huber_delta) else opts.huber_delta}
    assets=[str(g.meshPath) for g in check.robot.collision_model.geometryObjects if g.meshPath]
    arrays=dict(q=q,q_raw=q_raw,confidence=omega,timestamps=times,achieved_position=ap,
                achieved_rotation=ar,target_position=p,target_rotation=r,valid=valid,
                joint_names=np.asarray(cfg.joint_names))
    if q_pre_repair is not None:
        arrays['q_pre_repair']=q_pre_repair
    return arrays, info, assets
