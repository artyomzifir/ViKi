"""Single-frame IK branch diagnostic; never a trajectory/grasp certificate."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from viki.contracts import Episode
from viki.retarget import load_archive,plan_episode
from viki.retarget.solver import PinocchioKinematics,BatchWeights,_linearize_pose
from viki.retarget.robots import normalize_robot

root=Path('data/datasets/hocap_full_rig_shadow_20261123')
ep=Episode(Path(json.loads((root/'split.json').read_text())['episode']))
run_id='20261124T111812-dbb7aba6f00c';directory=ep.intermediates_dir/'runs/retarget'/run_id
manifest=json.loads((directory/'manifest.json').read_text())
urdf=next(Path(e['path']) for e in manifest['inputs'] if e['path'].endswith('ur10_shadow.urdf'))
model=pin.buildModelFromUrdf(str(urdf))
robot=SimpleNamespace(model=model,collision_model=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.COLLISION),visual_model=None)
with load_archive(plan_episode(ep,'ur10-shadow-seed').plan_h5) as a:
    base=np.asarray(a['base_position_calibration']);R=Rotation.from_euler('xyz',a['base_rpy_deg_calibration'],degrees=True).as_matrix()
    arm_seed=np.asarray(a['q'])
with np.load(directory/'initial.npz') as a:p=a['target_position'];r=a['target_rotation'];prior=a['joint_prior']
with np.load(directory/'solver_state.npz') as a:
    states=a['q'];names=json.loads(str(a['joint_names_json']))
indices=[model.idx_qs[model.getJointId(n)] for n in names]
rc=normalize_robot('ur10');home=np.r_[rc.home_q,np.zeros(len(names)-6)]
limits=np.column_stack([model.lowerPositionLimit[indices],model.upperPositionLimit[indices]])
limits[:6]=rc.position_limits
kin=PinocchioKinematics(robot,'rh_palm',actuated_joint_names=names,actuated_position_limits=limits,
    reference_q=home,passive_joint_positions={'rh_THJ3':np.zeros(len(p)),'rh_LFJ5':np.zeros(len(p))},
    gripper_prefix='rh_',floor_normal=(0,0,1),floor_offset_m=0.,collision_pairs=8,collision_min_distance_m=.005)
rng=np.random.default_rng(42);rows=[]
for frame in (0,int(np.argmax(p[:,2])),len(p)-1):
    kin.set_frame(frame);target_p=(p[frame]-base)@R;target_r=R.T@r[frame]
    starts=[states[frame,:6],arm_seed[frame],home[:6]]+[rng.uniform(kin.q_min[:6],kin.q_max[:6]) for _ in range(12)]
    for finger_source,fingers in [('optimized_checkpoint',states[frame,6:]),('human_joint_prior',prior[frame,6:]),('neutral',np.zeros(len(names)-6))]:
        for index,start in enumerate(starts):
            def configuration(arm):return np.r_[arm,fingers]
            def linearize(arm):return _linearize_pose(kin,configuration(arm),target_p,target_r,BatchWeights(orientation=.01))
            solved=least_squares(lambda arm:linearize(arm)[0],np.clip(start,kin.q_min[:6],kin.q_max[:6]),
                jac=lambda arm:linearize(arm)[1][:,:6],bounds=(kin.q_min[:6],kin.q_max[:6]),max_nfev=300,
                ftol=1e-10,xtol=1e-10,gtol=1e-10)
            q=configuration(solved.x);achieved,rotation=kin.pose(q)
            floor_values=kin.floor_margins(q);floor=float(floor_values.min());collision=float(kin.collision_margins(q).min())
            geometry=[g for g in kin.collision_model.geometryObjects if int(g.parentJoint)!=0]
            minimum_index=int(floor_values.argmin())
            item={'frame':frame,'finger_source':finger_source,'start':index,'q':q.tolist(),
                'position_error_mm':float(np.linalg.norm(achieved-target_p)*1000),
                'orientation_error_deg':float(np.linalg.norm(Rotation.from_matrix(target_r.T@rotation).as_rotvec())*180/np.pi),
                'floor_margin_m':floor,'collision_margin_m':collision,
                'lowest_floor_body':str(geometry[minimum_index].name) if minimum_index<len(geometry) else 'task point'}
            rows.append(item)
    print(json.dumps({'frame':frame,'geometric_solutions':sum(x['position_error_mm']<1 and x['orientation_error_deg']<1 for x in rows if x['frame']==frame),
        'feasible_geometric_solutions':sum(x['position_error_mm']<1 and x['orientation_error_deg']<1 and x['floor_margin_m']>=0 and x['collision_margin_m']>=0 for x in rows if x['frame']==frame)}),flush=True)
out=root/'diagnostics/shadow_branches_ur_limits_20261124.json'
out.write_text(json.dumps({'protocol':'single-frame unconstrained pose IK then exact mesh checks; no velocity/contact/trajectory certification',
    'source_run_id':run_id,'solutions':rows},indent=2)+'\n')
