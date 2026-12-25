"""RQ3 orchestration and content-addressed IK cache, isolated from ViKi stages."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from . import arm
from .arm_metrics import score
from .design import canonical
from .rq3_config import ROOT, binding_paths, load_input, local_path
from .storage import code_fingerprint, digest, output_hashes, run_store, write_json


def transform(ep, points, base):
    from viki.retarget.frames import base_rotation, calibration_to_robot
    from viki.benchmark.hocap_retarget_batch import _hand_to_ee_rpy_deg
    p, r, valid = arm.poses(points)
    p = calibration_to_robot(p, base['position_m'], base['rpy_deg'])
    align = Rotation.from_euler('xyz', _hand_to_ee_rpy_deg(ep), degrees=True).as_matrix()
    r = np.einsum('ij,tjk,kl->til', base_rotation(base['rpy_deg']).T, r, align)
    return p, r, valid


def filtered(q_raw, kin):
    window = min(7, len(q_raw) if len(q_raw) % 2 else len(q_raw) - 1)
    sg = savgol_filter(q_raw, window, 2, axis=0, mode='interp') if window >= 3 else q_raw.copy()
    return sg, np.clip(sg, kin.q_min, kin.q_max)


def validate_selection(selection, *, diagnostic=False):
    if not selection or selection.get('status') not in (('selected', 'diagnostic') if diagnostic else ('selected',)):
        raise ValueError('3.4 requires a feasible frozen D9 selection')
    selected = selection.get('common', {})
    method, ablation = selected.get('method'), selected.get('ablation')
    allowed = ('C0', 'C3', 'C4', 'C5', 'C6') if method in ('B1', 'B2') else tuple(f'C{i}' for i in range(8))
    if method not in ('B1', 'B2', 'B3', 'B4') or ablation not in allowed:
        raise ValueError('invalid selected B/C')
    return method, ablation


def cached_solve(ep, data, settings, robot, method, ablation, *, root=ROOT):
    """B1 and B2 use a single causal solve. P2 cache also spans series 3.1/3.4."""
    base, frame = settings['bases'][robot], settings['tracking_frames'][robot]
    solve_method = 'B1' if method in ('B1', 'B2') else method
    # Selection metadata and a series label do not change a numerical problem.
    numerical = {k: settings[k] for k in ('episode', 'frames', 'start_frame', 'perception',
                 'bases', 'tracking_frames', 'confidence_policy', 'geometry')}
    numerical.pop('geometry')
    numerical['solver_environment']=settings.get('solver_environment')
    numerical['solver_options']=settings.get('solver_options')
    numerical['weight_overrides']=settings.get('weight_overrides')
    numerical['array_sha256']={name: hashlib.sha256(
        canonical(dict(shape=np.shape(data[name]),dtype=str(np.asarray(data[name]).dtype))).encode()
        + np.ascontiguousarray(data[name]).tobytes()).hexdigest()
        for name in ('points','times','confidence')}
    numerical.update(arm=robot, method=solve_method, ablation=ablation,
                     source=data['source'], bindings=settings['bindings'],
                     code_sha256=code_fingerprint(root))
    # Provenance manifests may differ after selection; only arrays/models define the solve.
    numerical['bindings'] = {k: v for k, v in settings['bindings'].items()
                             if not k.endswith(('selection.json', 'manifest.json', 'geometry.json', 'bases.json'))}
    key = hashlib.sha256(canonical(numerical).encode()).hexdigest()
    output = root / 'data/numerical-research/RQ-3/cache' / key
    paths = binding_paths(settings, root)
    # Selection is bound by the caller, but does not force the same IK to run again.
    paths = [p for p in paths if not p.name.endswith(('selection.json', 'manifest.json', 'geometry.json', 'bases.json'))]
    with run_store(output, numerical, root, paths) as manifest:
        reused = manifest['attempts'][-1]['reused_outputs']
        if not reused:
            started = time.monotonic()
            arrays, info, _ = arm.run(ep, data['points'], data['times'], robot,
                solve_method, ablation, base, confidence=data['confidence'], tracking_frame=frame,
                options=settings.get('solver_options'),
                weight_overrides=settings.get('weight_overrides'))
            if solve_method == 'B1':
                _, kin = arm.kinematics(robot, base, tracking_frame=frame)
                arrays['q_sg'], arrays['q_filtered'] = filtered(arrays['q_raw'], kin)
            np.savez_compressed(output / 'arm.npz', **arrays)
            info.update(solve_seconds=time.monotonic() - started,
                        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.)
            write_json(output / 'solver.json', info)
            manifest['outputs'] = output_hashes(output)
    with np.load(output / 'arm.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    info = json.loads((output / 'solver.json').read_text())
    if method == 'B2':
        arrays['q'] = arrays['q_filtered'].copy()
    arrays['q_final'] = arrays['q'].copy()
    info.update(method=method, cache_key=key, cache_reused=reused,
                q_raw_sha256=hashlib.sha256(arrays['q_raw'].tobytes()).hexdigest(),
                sg_clip_max_rad=float(np.max(np.abs(arrays['q_sg'] - arrays['q_filtered']))) if method == 'B2' else 0.,
                velocity_repair_pre_commands_available='q_pre_repair' in arrays)
    return arrays, info


def execute(condition, ep, settings, work, *, root=ROOT):
    if settings['episode'] != condition.episode:
        raise ValueError('protocol episode differs from requested condition')
    factors = dict(condition.factors)
    robot, method = factors['arm'], factors['method']
    ablation = factors.get('ablation', 'C0')
    if method == 'selected':
        method, ablation = validate_selection(settings.get('selection'), diagnostic=bool(settings['diagnostic_window'] and
            settings['split']=='D9' and 4<=settings['frames']<=16))
    data = load_input(ep, settings, factors['source'], root)
    arrays, solver = cached_solve(ep, data, settings, robot, method, ablation, root=root)
    base, frame = settings['bases'][robot], settings['tracking_frames'][robot]
    _, kin = arm.kinematics(robot, base, tracking_frame=frame)
    if list(arrays['joint_names']) != list(kin.joint_names):
        raise ValueError('archived joint order differs from loaded model')
    geometry = json.loads(local_path(settings['geometry'], root).read_text())['models'][robot]
    observed = data['observed'] if factors['source'] == 'P2' else arrays['valid']
    metrics, checks = score(kin, arrays, settings['acceptance'],
        reference=transform(ep, data['reference'], base), vi=transform(ep, data['vi'], base),
        observed=observed, reach_bound=geometry['conservative_reach_m'])
    if method == 'B2':
        before, _ = score(kin, arrays | {'q': arrays['q_raw']}, settings['acceptance'], observed=observed)
        after, _ = score(kin, arrays | {'q': arrays['q_sg']}, settings['acceptance'], observed=observed)
        metrics.update(before_sg=before, after_sg_before_clip=after)
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / 'arm.npz', **arrays)
    np.savez_compressed(work / 'checks.npz', **checks)
    row = dict(solver=solver, **metrics, arm=robot, method=method, ablation=ablation,
               source=factors['source'], confidence_policy=settings['confidence_policy'],
               split=settings['split'], diagnostic_window=settings['diagnostic_window'],
               solver_converged=solver['solver_converged'], computation_complete=True,
               full_protocol=settings)
    write_json(work / 'metrics.json', row)
    return [row]
