"""Read a durable Shadow iterate with FK only; no optimization or certification."""
from pathlib import Path
import argparse,json
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
from viki.contracts import Episode
from viki.retarget import load_archive,plan_episode

p=argparse.ArgumentParser(__doc__);p.add_argument('run_id');args=p.parse_args()
root=Path('data/datasets/hocap_full_rig_shadow_20261123')
ep=Episode(Path(json.loads((root/'split.json').read_text())['episode']))
directory=ep.intermediates_dir/'runs/retarget'/args.run_id
manifest=json.loads((directory/'manifest.json').read_text())
urdf=next(Path(e['path']) for e in manifest['inputs'] if e['path'].endswith('ur10_shadow.urdf'))
model=pin.buildModelFromUrdf(str(urdf));data=model.createData();frame=model.getFrameId('rh_palm')
with load_archive(plan_episode(ep,'ur10-shadow-seed').plan_h5) as a:
    base=np.asarray(a['base_position_calibration']);R=Rotation.from_euler('xyz',a['base_rpy_deg_calibration'],degrees=True).as_matrix()
with np.load(directory/'initial.npz') as a:target=a['target_position']
with np.load(directory/'solver_state.npz') as a:
    states=a['q'];names=json.loads(str(a['joint_names_json']));iteration=int(a['iteration']);objective=float(a['objective'])
positions=[];rotations=[]
for state in states:
    q=pin.neutral(model)
    for n,value in zip(names,state):q[model.idx_qs[model.getJointId(n)]]=value
    pin.forwardKinematics(model,data,q);pin.updateFramePlacements(model,data)
    positions.append(R@np.asarray(data.oMf[frame].translation)+base)
    rotations.append(R@np.asarray(data.oMf[frame].rotation))
positions=np.stack(positions);error=np.linalg.norm(positions-target,axis=1)
result={'run_id':args.run_id,'iteration':iteration,'objective':objective,'frames':len(states),
    'position_rmse_mm':float(np.sqrt(np.mean(error**2))*1000),'position_p95_mm':float(np.percentile(error,95)*1000),
    'median_signed_achieved_minus_target_xyz_mm':(np.median(positions-target,axis=0)*1000).tolist(),
    'meaning':'checkpoint FK tracking diagnostic only; no independent constraint check'}
(root/'diagnostics'/f'shadow_{args.run_id}_{iteration:03d}.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
