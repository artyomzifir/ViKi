"""Enforce the existing clearance/reserves exactly on flagged full-path states.

No constraint is relaxed. The checked prefix and passive finger commands stay
fixed. The full retarget runner must validate and retime the updated checkpoint
before it can produce an accepted candidate or a video.
"""
import json
import argparse
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import shutil
import numpy as np
import pinocchio as pin
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from viki.retarget import normalize_robot
from viki.retarget.solver import PinocchioKinematics
from viki.runs import atomic_json

ROOT = Path('data/full_shadow_20261203/control')
_KIN = None
_COMMANDS = None


def _collision_at_frame(i):
    _KIN.set_frame(i)
    return i, float(_KIN.collision_margins(_COMMANDS[i, :8]).min())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--frames', type=int, nargs='+')
    args = parser.parse_args()
    report = json.loads((ROOT/'report.json').read_text())
    with np.load(ROOT/'candidate.npz') as a:
        commands, targets, rotations = a['commands'].copy(), a['target_positions'].copy(), a['target_rotations'].copy()
        names = [str(n) for n in a['joint_names']]
    model = pin.buildModelFromUrdf(report['new_urdf'])
    robot = SimpleNamespace(model=model,
        collision_model=pin.buildGeomFromUrdf(model, report['new_urdf'], pin.GeometryType.COLLISION))
    rc = normalize_robot('ur10')
    limits = list(rc.position_limits)+[(float(model.lowerPositionLimit[model.idx_qs[model.getJointId(n)]]),
        float(model.upperPositionLimit[model.idx_qs[model.getJointId(n)]])) for n in names[6:8]]
    kin = PinocchioKinematics(robot, 'rh_palm', actuated_joint_names=tuple(names[:8]),
        actuated_position_limits=limits, reference_q=np.zeros(8),
        passive_joint_positions={name: commands[:, j+8].astype(float) for j, name in enumerate(names[8:])},
        gripper_prefix='rh_', floor_normal=(0, 0, 1), collision_pairs=8, collision_min_distance_m=.001)
    if args.frames is None:
        global _KIN, _COMMANDS
        _KIN, _COMMANDS = kin, commands
        # Fork gives every worker its own mutable Pinocchio/FCL state.
        with multiprocessing.get_context('fork').Pool(8) as pool:
            measured = pool.map(_collision_at_frame, range(len(commands)))
        frames = [i for i, margin in measured if margin < 0]
        atomic_json(ROOT/'bad_frames.json', frames)
    else:
        frames = args.frames
    if not frames:
        print('No clearance violations; checkpoint unchanged', flush=True)
        return
    if any(i < 190 or i >= len(commands) for i in frames):
        raise ValueError('invalid frame or immutable checked prefix')
    with np.load(ROOT/'ik_checkpoint.npz') as a:
        checkpoint = {k: a[k].copy() for k in a.files}
    ledger = []
    for i in frames:
        kin.set_frame(i)
        original = commands[i, :8].astype(float)
        prior = commands[i-1, :8].astype(float)
        cache = {}
        def evaluate(q):
            if 'q' not in cache or not np.array_equal(q, cache['q']):
                p, r, jp, jw = kin.pose_jacobian(q)
                residual = np.r_[(p-targets[i])*100, Rotation.from_matrix(rotations[i]@r.T).as_rotvec()*10, (q-prior)*.02]
                jac = np.vstack((jp*100, -jw*10, np.eye(8)*.02))
                fm, fj = kin.floor_linearization(q)
                cm, cj = kin.collision_linearization(q)
                cache.update(q=q.copy(), loss=.5*float(residual@residual), grad=jac.T@residual,
                    margins=np.r_[fm-.003, cm-.00001], jacobian=np.vstack((fj, cj)))
            return cache
        fitted = minimize(lambda q: evaluate(q)['loss'], original,
            jac=lambda q: evaluate(q)['grad'], method='SLSQP',
            bounds=list(zip(kin.q_min+1e-7, kin.q_max-1e-7)),
            constraints=[{'type': 'ineq', 'fun': lambda q: evaluate(q)['margins'],
                'jac': lambda q: evaluate(q)['jacobian']}], options={'maxiter': 100, 'ftol': 1e-12})
        row = fitted.x.astype(np.float32).astype(float)
        p, r = kin.pose(row)
        fm, cm = kin.floor_margins(row).min(), kin.collision_margins(row).min()
        delta_p = float(np.linalg.norm(p-targets[i]))
        delta_r = float(Rotation.from_matrix(rotations[i]@r.T).magnitude())
        value = {'frame': i, 'optimizer_success': bool(fitted.success), 'message': fitted.message,
            'floor_m': float(fm), 'collision_margin_m': float(cm), 'position_error_mm': delta_p*1000,
            'orientation_error_deg': float(np.rad2deg(delta_r)), 'max_joint_change_rad': float(np.abs(row-original).max())}
        print(json.dumps(value), flush=True)
        if fm < 0 or cm < 0 or delta_p > .0015 or delta_r > np.deg2rad(1):
            raise RuntimeError('same-constraint local refinement failed')
        checkpoint['q'][i] = row
        ledger.append(value)
    shutil.copyfile(ROOT/'candidate.npz', ROOT/'candidate_before_clearance_refinement.npz')
    shutil.copyfile(ROOT/'report.json', ROOT/'report_before_clearance_refinement.json')
    np.savez_compressed(ROOT/'ik_checkpoint.npz', **checkpoint)
    atomic_json(ROOT/'clearance_refinement.json', {'constraints_unchanged': True,
        'method': 'exact-inequality SLSQP with unchanged pose/temporal weights, fixed finger commands', 'frames': ledger})


if __name__ == '__main__':
    main()
