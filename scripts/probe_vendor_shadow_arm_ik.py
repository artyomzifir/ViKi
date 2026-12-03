"""Unconstrained mount-aware arm seed; never exported as an accepted plan."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
from viki.contracts import Episode
from viki.retarget import plan_episode,load_archive,normalize_robot
from viki.retarget.shadow import _assembly,velocity_feasible_initial
from viki.retarget.solver import PinocchioKinematics,trajectory_constraint_margins
from viki.retarget.frames import calibration_to_robot,calibration_rotation_to_robot

root=Path('data/fixed_camera_removal_20261202/view108')
split=json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
ep=Episode(Path(split['episode']))
with load_archive(plan_episode(ep,'ur10-shadow',require_current=True).plan_h5) as a:
    old=np.asarray(a['q'],float)
    base=np.asarray(a['base_position_calibration'])
    rpy=np.asarray(a['base_rpy_deg_calibration'])
with np.load(ep.cln_npz) as a:
    p=calibration_to_robot(a['hand_fit_positions'],base,rpy)
    rotations=calibration_rotation_to_robot(a['hand_fit_rotations']@np.array([[0,0,1],[-1,0,0],[0,-1,0]]),rpy)
    timestamps=a['timestamps'].copy()
urdf,_=_assembly()
model=pin.buildModelFromUrdf(str(urdf))
robot=SimpleNamespace(model=model,collision_model=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.COLLISION))
cfg=normalize_robot('ur10')
kin=PinocchioKinematics(robot,'rh_palm',actuated_joint_names=cfg.joint_names,
    actuated_position_limits=cfg.position_limits,reference_q=np.asarray(cfg.home_q),
    gripper_prefix='rh_',floor_normal=(0,0,1),floor_offset_m=0,collision_pairs=8,collision_min_distance_m=.005)

def solve(index,seed):
    q=seed.copy()
    for _ in range(100):
        pos,rot,jp,jr=kin.pose_jacobian(q)
        error=np.r_[p[index]-pos,.1*Rotation.from_matrix(rotations[index]@rot.T).as_rotvec()]
        if np.linalg.norm(error)<1e-5:break
        J=np.vstack((jp,.1*jr))
        step=J.T@np.linalg.solve(J@J.T+np.eye(6)*1e-5,error)
        step*=min(1,.25/max(np.abs(step).max(),1e-9))
        q=np.clip(q+step,kin.q_min,kin.q_max)
    pos,rot=kin.pose(q)
    score=np.linalg.norm(pos-p[index])+.1*Rotation.from_matrix(rotations[index]@rot.T).magnitude()
    return score,q

rows=[]
for i in range(len(p)):
    seeds=[rows[-1]] if rows else [old[0]+np.array([0,0,0,0,0,np.pi]),np.asarray(cfg.home_q)]
    best=min((solve(i,s) for s in seeds),key=lambda x:x[0])
    rows.append(best[1])
    if i%100==0:print(json.dumps({'frame':i,'pose_residual':best[0]}),flush=True)
q=np.asarray(rows)
dt=float(np.median(np.diff(timestamps)))/1e6
q=velocity_feasible_initial(q,kin.q_min,kin.q_max,kin.velocity_limit,dt)
margins=trajectory_constraint_margins(kin,q,dt,workers=8)
np.savez_compressed(root/'vendor_arm_seed.npz',q=q,timestamps=timestamps)
(root/'vendor_arm_seed.json').write_text(json.dumps({'margins':margins,'accepted_plan':False},indent=2)+'\n')
print(json.dumps({'margins':margins,'accepted_plan':False}),flush=True)
