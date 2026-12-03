"""Controlled 190-frame migration of frozen Cartesian/finger commands to full Shadow.

This is not a production plan. Physical success from the old experiment is not
inherited. The old 1 mm clearance is an explicit matched-control setting.
"""
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from viki.retarget import normalize_robot
from viki.retarget.shadow import _assembly
from viki.retarget.solver import PinocchioKinematics,trajectory_constraint_margins
from experiments.shadow_timing import retime_commands

parser=argparse.ArgumentParser(__doc__)
parser.add_argument('--collision-aware',action='store_true')
parser.add_argument('--seed',type=Path)
parser.add_argument('--out',type=Path,default=Path('data/fixed_camera_removal_20261202/view108/regression_control_20261203'))
args=parser.parse_args()
root=args.out
root.mkdir(exist_ok=False)
source=Path('data/experiments/hocap-rl/shadow_multifinger_followup_20261025/final_commands.npz')
expected='84a870d67441c9257fc995ed23b801e2bb5d84aec3160cb43e540ccdb4ec7fc7'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if digest(source)!=expected:raise ValueError('frozen control SHA mismatch')
old_urdf=Path('data/_hocap_demo_source/ur10_shadow.urdf')
with np.load(source,allow_pickle=False) as a:
    commands=a['commands'].copy();source_times=a['timestamps'].copy();names=[str(n) for n in a['joint_names']]
    if digest(old_urdf)!=str(a['urdf_sha256']):raise ValueError('frozen assembly changed')
with np.load('data/datasets/hocap_demo_object_v4/g10_object2_190/shadow_object_plan.npz') as a:
    base=a['base_position'].copy();base_rpy=a['base_rpy_deg'].copy();recording_times=a['source_timestamps'].copy()
old_model=pin.buildModelFromUrdf(str(old_urdf))
old=PinocchioKinematics(SimpleNamespace(model=old_model),'rh_palm',actuated_joint_names=tuple(names),
    reference_q=commands[0],collision_pairs=0,collision_min_distance_m=.001)
targets=[old.pose(q) for q in commands]
urdf,inputs=_assembly();model=pin.buildModelFromUrdf(str(urdf))
robot=SimpleNamespace(model=model,collision_model=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.COLLISION),
    visual_model=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.VISUAL))
active=tuple(normalize_robot('ur10').joint_names)+('rh_WRJ2','rh_WRJ1')
passive={name:commands[:,i].astype(float) for i,name in enumerate(names) if name.startswith('rh_')}
initial=np.r_[commands[0,:6],0.,0.];initial[5]+=np.pi
limits=list(normalize_robot('ur10').position_limits)+[(float(model.lowerPositionLimit[model.idx_qs[model.getJointId(n)]]),float(model.upperPositionLimit[model.idx_qs[model.getJointId(n)]])) for n in active[6:]]
kin=PinocchioKinematics(robot,'rh_palm',actuated_joint_names=active,reference_q=np.zeros(8),
    actuated_position_limits=limits,
    passive_joint_positions=passive,gripper_prefix='rh_',floor_normal=(0,0,1),floor_offset_m=0,
    collision_pairs=8,collision_min_distance_m=.001)
rows=[]
seed=np.load(args.seed,allow_pickle=False)['commands'][:,:8] if args.seed else None
for i,(target_p,target_r) in enumerate(targets):
    kin.set_frame(i)
    prior=rows[-1] if rows else initial
    def residual(q):
        p,r=kin.pose(q)
        return np.r_[(p-target_p)*100,Rotation.from_matrix(target_r@r.T).as_rotvec()*10,
            np.minimum(kin.floor_margins(q)-.003,0)*1000,(q-prior)*.02]
    cached={}
    def constrained(q):
        if 'q' not in cached or not np.array_equal(q,cached['q']):
            p,r,jp,jw=kin.pose_jacobian(q)
            fm,fj=kin.floor_linearization(q)
            cm,cj=kin.collision_linearization(q)
            cached['q']=q.copy()
            cached['fun']=np.r_[(p-target_p)*100,Rotation.from_matrix(target_r@r.T).as_rotvec()*10,
                np.minimum(fm-.003,0)*1000,np.minimum(cm-.00001,0)*2000,(q-prior)*.02]
            cached['jac']=np.vstack((jp*100,-jw*10,fj*(fm<.003)[:,None]*1000,
                cj*(cm<.00001)[:,None]*2000,np.eye(8)*.02))
        return cached
    start=seed[i] if seed is not None else prior
    fitted=least_squares((lambda q:constrained(q)['fun']) if args.collision_aware else residual,
        np.clip(start,kin.q_min+1e-7,kin.q_max-1e-7),
        jac=(lambda q:constrained(q)['jac']) if args.collision_aware else '2-point',
        bounds=(kin.q_min+1e-7,kin.q_max-1e-7),max_nfev=100)
    rows.append(fitted.x.astype(np.float32).astype(float))
    if i%20==0:print(json.dumps({'frame':i,'total':len(commands),'residual':float(np.linalg.norm(fitted.fun))}),flush=True)
q=np.asarray(rows)
all_names=[*active,*names[6:]]
all_commands=np.column_stack((q,commands[:,6:])).astype(np.float32)
speed_limits=np.array([model.velocityLimit[model.idx_vs[model.getJointId(n)]] for n in all_names])
times,velocity_margin=retime_commands(source_times,all_commands,speed_limits)
margins=trajectory_constraint_margins(kin,q,float(np.median(np.diff(times)))/1e6,workers=8)
margins['velocity']=velocity_margin
positions=[];angles=[]
for i,row in enumerate(q):
    kin.set_frame(i);p,r=kin.pose(row)
    positions.append(float(np.linalg.norm(p-targets[i][0])))
    angles.append(float(Rotation.from_matrix(targets[i][1]@r.T).magnitude()))
passed=max(positions)<=.0015 and max(angles)<=np.deg2rad(1) and min(margins.values())>=-1e-7
report={'accepted_kinematic_control':bool(passed),'hardware_or_physics_success':False,
    'collision_aware_ik':args.collision_aware,'nominal_reference':'active joints zero, source passive fingers at first frame',
    'frames':len(q),'source_sha256':expected,'source_urdf':str(old_urdf),'new_urdf':str(urdf),
    'reference':'frozen achieved Cartesian palm poses; not raw human angles or joint-angle copy',
    'finger_commands_bitwise_unchanged':bool(np.array_equal(all_commands[:,8:],commands[:,6:])),
    'self_collision_clearance_m':.001,'clearance_policy':'matched prior experiment; not the newer 5 mm profile',
    'position_rmse_mm':float(np.sqrt(np.mean(np.square(positions)))*1000),
    'position_max_mm':max(positions)*1000,'orientation_max_deg':float(np.rad2deg(max(angles))),
    'constraint_margins':margins,'source_duration_s':(source_times[-1]-source_times[0])/1e6,
    'duration_s':(times[-1]-times[0])/1e6,'coordinate_frame':'hocap_tag_1'}
np.savez_compressed(root/'candidate.npz',commands=all_commands,joint_names=all_names,timestamps=times,
    source_timestamps=recording_times,reference_timestamps=source_times,
    base_position=base,base_rpy_deg=base_rpy,target_positions=np.asarray([t[0] for t in targets]),
    target_rotations=np.asarray([t[1] for t in targets]),position_error_m=positions,orientation_error_rad=angles)
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
assert digest(source)==expected
print(json.dumps(report),flush=True)
