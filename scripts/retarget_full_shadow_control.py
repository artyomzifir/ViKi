"""Extend the checked Shadow control to the complete four-object recording.

Retains the full vendor assembly, base, 1-mm clearance, direction-based finger
fit, framewise constrained IK and per-segment URDF-speed retiming. The checked
190-state prefix is immutable. No physical object dynamics are inferred.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from experiments.shadow_hand_fit import fit_shadow, HUMAN_FROM_SHADOW
from experiments.shadow_timing import retime_commands
from viki.retarget import normalize_robot
from viki.retarget.frames import calibration_to_robot, calibration_rotation_to_robot
from viki.retarget.solver import PinocchioKinematics, trajectory_constraint_margins
from viki.runs import atomic_json, file_hash
from rig_stack_common import CONTROL, SOURCE, SPLIT

OUT = Path('data/full_shadow_20261203/control')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage', choices=['fingers', 'solve', 'all'], default='all')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prefix_hash = file_hash(CONTROL/'candidate.npz')
    prefix_report = json.loads((CONTROL/'report.json').read_text())
    if not prefix_report['accepted_kinematic_control']:
        raise ValueError('prefix was not accepted')
    with np.load(CONTROL/'candidate.npz') as a:
        prefix = {k: a[k].copy() for k in a.files}
    cln = Path(SPLIT['episode'])/'cln.npz'
    with np.load(cln) as a:
        clean = {k: a[k].copy() for k in a.files}
    source_times = clean['timestamps']
    n, frozen = len(source_times), len(prefix['commands'])
    if n != 831 or not np.array_equal(source_times[:frozen], prefix['source_timestamps']):
        raise ValueError('full episode and checked prefix source times differ')
    names = [str(n) for n in prefix['joint_names']]
    if args.stage in ['fingers', 'all'] and not (OUT/'finger_fit.npz').exists():
        # The same anatomical fitting code used by the original checked pilot.
        old_model = pin.buildModelFromUrdf(prefix_report['source_urdf'])
        collision = pin.buildGeomFromUrdf(old_model, prefix_report['source_urdf'], pin.GeometryType.COLLISION)
        fitted = fit_shadow(clean, old_model, collision)
        fingers = np.column_stack([fitted[name] for name in names[8:]]).astype(np.float32)
        fingers[:frozen] = prefix['commands'][:, 8:]
        # Continue from the archived hand posture through the following rest.
        for i in range(frozen, min(frozen+20, n)):
            u = (i-frozen+1)/20
            w = u*u*(3-2*u)
            fingers[i] = (1-w)*fingers[frozen-1]+w*fingers[i]
        np.savez_compressed(OUT/'finger_fit.npz', commands=fingers, joint_names=names[8:],
            source_timestamps=source_times, prefix_sha256=prefix_hash, cln_sha256=file_hash(cln))
    if args.stage == 'fingers':
        return
    with np.load(OUT/'finger_fit.npz') as a:
        if str(a['prefix_sha256']) != prefix_hash or str(a['cln_sha256']) != file_hash(cln):
            raise ValueError('finger fit inputs changed')
        fingers = a['commands'].copy()
    with np.load(SOURCE/'supplied_meshes/tracks.npz') as a:
        object_poses = a['poses_world'].astype(float)
        object_ids = [str(n) for n in a['object_ids']]
        if not np.array_equal(a['timestamps_us'], source_times) or not a['valid'].all():
            raise ValueError('object and hand tracks differ')
    target_p = clean['hand_fit_positions'].astype(float)
    human_r = clean['hand_fit_rotations'].astype(float)
    target_r = human_r.copy()
    phases = []
    carry = np.zeros(n, bool)
    for j, object_id in enumerate(object_ids):
        z = object_poses[:, j, 2, 3]
        lifted = np.flatnonzero(z > np.median(z[:15])+.01)
        groups = np.split(lifted, np.flatnonzero(np.diff(lifted)>1)+1)
        groups = [g for g in groups if len(g)>=20]
        if len(groups) != 1:
            raise ValueError('ambiguous lift phase for '+object_id)
        start, end = int(groups[0][0]), int(groups[0][-1])
        first, last = max(0, start-19), min(n-1, end+25)
        anchor = start
        poses = object_poses[:, j]
        local_p = poses[anchor, :3, :3].T@(target_p[anchor]-poses[anchor, :3, 3])
        local_r = poses[anchor, :3, :3].T@human_r[anchor]
        relative_p = poses[:, :3, 3]+poses[:, :3, :3]@local_p
        relative_r = poses[:, :3, :3]@local_r
        weight = np.zeros(n)
        weight[first:start+1] = np.linspace(0, 1, start-first+1)
        weight[start:end+1] = 1
        weight[end:last+1] = np.linspace(1, 0, last-end+1)
        for i in range(first, last+1):
            w = weight[i]
            target_p[i] = (1-w)*target_p[i]+w*relative_p[i]
            target_r[i] = Slerp([0, 1], Rotation.from_matrix([human_r[i], relative_r[i]]))([w]).as_matrix()[0]
        carry[start:end+1] = True
        phases.append({'object_id': object_id, 'approach_blend': first, 'lift_start': start,
            'lift_end': end, 'release_blend_end': last, 'anchor': anchor})
    phases.sort(key=lambda row: row['lift_start'])
    target_r = target_r@HUMAN_FROM_SHADOW
    base_p, base_rpy = prefix['base_position'], prefix['base_rpy_deg']
    target_p = calibration_to_robot(target_p, base_p, base_rpy)
    target_r = calibration_rotation_to_robot(target_r, base_rpy)
    target_p[:frozen] = prefix['target_positions']
    target_r[:frozen] = prefix['target_rotations']
    atomic_json(OUT/'protocol.json', {'frames': n, 'frozen_prefix_frames': frozen,
        'frozen_prefix_sha256': prefix_hash, 'phases': phases, 'base_position': base_p.tolist(),
        'base_rpy_deg': base_rpy.tolist(), 'new_urdf': prefix_report['new_urdf'],
        'self_collision_clearance_m': .001, 'floor_reserve_m': .003,
        'ik_max_nfev': 100, 'pose_position_weight': 100, 'pose_rotation_weight': 10,
        'floor_penalty_weight': 1000, 'collision_penalty_weight': 2000,
        'temporal_weight': .02, 'collision_reserve_m': .00001,
        'finger_fit': 'same segment-direction anatomical fit as original pilot; frozen checked prefix',
        'target': 'same object-relative palm construction for each observed lift',
        'scene_object_collision_constraints': False, 'hardware_or_physics_success': False,
        'inputs': {str(p): file_hash(p) for p in [cln, SOURCE/'supplied_meshes/tracks.npz', CONTROL/'candidate.npz']}})
    model = pin.buildModelFromUrdf(prefix_report['new_urdf'])
    robot = SimpleNamespace(model=model,
        collision_model=pin.buildGeomFromUrdf(model, prefix_report['new_urdf'], pin.GeometryType.COLLISION))
    rc = normalize_robot('ur10')
    active = tuple(names[:8])
    limits = list(rc.position_limits)+[(float(model.lowerPositionLimit[model.idx_qs[model.getJointId(name)]]),
        float(model.upperPositionLimit[model.idx_qs[model.getJointId(name)]])) for name in active[6:]]
    kin = PinocchioKinematics(robot, 'rh_palm', actuated_joint_names=active,
        actuated_position_limits=limits, reference_q=np.zeros(8),
        passive_joint_positions={name: fingers[:, j].astype(float) for j, name in enumerate(names[8:])},
        gripper_prefix='rh_', floor_normal=(0, 0, 1), floor_offset_m=0,
        collision_pairs=8, collision_min_distance_m=.001)
    rows = list(prefix['commands'][:, :8].astype(float))
    checkpoint = OUT/'ik_checkpoint.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as a:
            if str(a['protocol_sha256']) != file_hash(OUT/'protocol.json'):
                raise ValueError('checkpoint protocol differs')
            rows = list(a['q'].astype(float))
    started = time.monotonic()
    for i in range(len(rows), n):
        kin.set_frame(i)
        prior = rows[-1]
        cached = {}
        def constrained(q):
            if 'q' not in cached or not np.array_equal(q, cached['q']):
                p, r, jp, jw = kin.pose_jacobian(q)
                fm, fj = kin.floor_linearization(q)
                cm, cj = kin.collision_linearization(q)
                cached['q'] = q.copy()
                cached['fun'] = np.r_[(p-target_p[i])*100,
                    Rotation.from_matrix(target_r[i]@r.T).as_rotvec()*10,
                    np.minimum(fm-.003, 0)*1000, np.minimum(cm-.00001, 0)*2000, (q-prior)*.02]
                cached['jac'] = np.vstack((jp*100, -jw*10, fj*(fm<.003)[:, None]*1000,
                    cj*(cm<.00001)[:, None]*2000, np.eye(8)*.02))
            return cached
        # When the collision penalty is inactive its residual and Jacobian are
        # zero. Solve that smooth branch cheaply, then measure the exact mesh
        # clearance. Only a violating candidate needs repeated FCL Jacobians.
        # Every saved frame still receives the identical final mesh check.
        fast_cache = {}
        def smooth_branch(q):
            if 'q' not in fast_cache or not np.array_equal(q, fast_cache['q']):
                p, r, jp, jw = kin.pose_jacobian(q)
                fm, fj = kin.floor_linearization(q)
                fast_cache['q'] = q.copy()
                fast_cache['fun'] = np.r_[(p-target_p[i])*100,
                    Rotation.from_matrix(target_r[i]@r.T).as_rotvec()*10,
                    np.minimum(fm-.003, 0)*1000, (q-prior)*.02]
                fast_cache['jac'] = np.vstack((jp*100, -jw*10,
                    fj*(fm<.003)[:, None]*1000, np.eye(8)*.02))
            return fast_cache
        start = np.clip(prior, kin.q_min+1e-7, kin.q_max-1e-7)
        fitted = least_squares(lambda q: smooth_branch(q)['fun'], start,
            jac=lambda q: smooth_branch(q)['jac'], bounds=(kin.q_min+1e-7, kin.q_max-1e-7), max_nfev=100)
        if kin.collision_margins(fitted.x).min() < .00001:
            fitted = least_squares(lambda q: constrained(q)['fun'],
            np.clip(prior, kin.q_min+1e-7, kin.q_max-1e-7), jac=lambda q: constrained(q)['jac'],
            bounds=(kin.q_min+1e-7, kin.q_max-1e-7), max_nfev=100)
        rows.append(fitted.x.astype(np.float32).astype(float))
        if i % 20 == 0 or i == n-1:
            p, r = kin.pose(rows[-1])
            print(json.dumps({'stage': 'full_shadow_ik', 'frame': i, 'total': n,
                'position_error_mm': float(np.linalg.norm(p-target_p[i])*1000),
                'floor_m': float(kin.floor_margins(rows[-1]).min()),
                'collision_margin_m': float(kin.collision_margins(rows[-1]).min()),
                'elapsed_s': round(time.monotonic()-started, 2)}), flush=True)
            np.savez_compressed(checkpoint, q=np.asarray(rows), protocol_sha256=file_hash(OUT/'protocol.json'))
    q = np.asarray(rows)
    commands = np.column_stack((q, fingers)).astype(np.float32)
    speed_limits = np.array([model.velocityLimit[model.idx_vs[model.getJointId(name)]] for name in names])
    clock = source_times.copy()
    clock[:frozen] = prefix['timestamps']
    clock[frozen:] += prefix['timestamps'][-1]-prefix['source_timestamps'][-1]
    times, velocity_margin = retime_commands(clock, commands, speed_limits)
    margins = trajectory_constraint_margins(kin, q, float(np.median(np.diff(times)))/1e6, workers=8)
    margins['velocity'] = velocity_margin
    positions, angles = [], []
    for i, row in enumerate(q):
        kin.set_frame(i)
        p, r = kin.pose(row)
        positions.append(float(np.linalg.norm(p-target_p[i])))
        angles.append(float(Rotation.from_matrix(target_r[i]@r.T).magnitude()))
    positions, angles = np.asarray(positions), np.asarray(angles)
    phase_metrics = []
    for phase in phases:
        span = slice(phase['lift_start'], phase['lift_end']+1)
        phase_metrics.append({**phase, 'palm_tracking_rmse_mm': float(np.sqrt(np.mean(positions[span]**2))*1000),
            'palm_tracking_max_mm': float(positions[span].max()*1000),
            'palm_orientation_max_deg': float(np.rad2deg(angles[span].max()))})
    accepted = bool(min(margins.values()) >= -1e-7 and positions.max() <= .02 and
        positions[carry].max() <= .0015 and angles[carry].max() <= np.deg2rad(1))
    result = {**prefix_report, 'schema': 'viki_full_shadow_control_v1',
        'accepted_kinematic_control': accepted, 'frames': n,
        'source_sha256': file_hash(cln),
        'reference': 'checked achieved-pose prefix, then full fitted hand with object-relative lift phases',
        'source_inputs': json.loads((OUT/'protocol.json').read_text())['inputs'],
        'source_duration_s': float((source_times[-1]-source_times[0])/1e6),
        'duration_s': float((times[-1]-times[0])/1e6), 'phases': phase_metrics,
        'position_rmse_mm': float(np.sqrt(np.mean(positions**2))*1000),
        'position_max_mm': float(positions.max()*1000), 'orientation_max_deg': float(np.rad2deg(angles.max())),
        'constraint_margins': margins, 'frozen_prefix_sha256': prefix_hash,
        'frozen_prefix_commands_unchanged': bool(np.array_equal(commands[:frozen], prefix['commands'])),
        'frozen_prefix_timestamps_unchanged': bool(np.array_equal(times[:frozen], prefix['timestamps'])),
        'frozen_prefix_finger_commands_bitwise_unchanged': bool(np.array_equal(commands[:frozen, 8:], prefix['commands'][:, 8:])),
        'acceptance': {'carry_position_max_m': .0015, 'carry_orientation_max_deg': 1,
            'all_position_max_m': .02, 'constraint_tolerance': 1e-7},
        'synthesis_ready': False, 'scene_object_collision_constraints': False}
    result.pop('finger_commands_bitwise_unchanged', None)
    np.savez_compressed(OUT/'candidate.npz', commands=commands, joint_names=names, timestamps=times,
        source_timestamps=source_times, base_position=base_p, base_rpy_deg=base_rpy,
        target_positions=target_p, target_rotations=target_r, position_error_m=positions,
        orientation_error_rad=angles)
    atomic_json(OUT/'report.json', result)
    if file_hash(CONTROL/'candidate.npz') != prefix_hash:
        raise ValueError('checked prefix changed')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
