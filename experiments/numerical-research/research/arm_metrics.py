"""Independent RQ3 scoring of archived commands, using actual source intervals.

No IK is called here. All retained collision pairs are checked, including pairs
outside the eight nearest barriers used by the optimizer.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def statistics(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return dict(count=int(values.size), mean=float(values.mean()) if values.size else None,
                median=float(np.median(values)) if values.size else None,
                sum_squared=float(values @ values),
                rmse=float(np.sqrt(np.mean(values**2))) if values.size else None,
                p95=float(np.percentile(values, 95)) if values.size else None,
                maximum=float(values.max()) if values.size else None)


def errors(p, r, target_p, target_r, eligible):
    valid = np.asarray(eligible, bool) & np.isfinite(target_p).all(1) & np.isfinite(target_r).all((1, 2))
    valid &= np.isfinite(p).all(1) & np.isfinite(r).all((1, 2))
    position, angle = np.full(len(p), np.nan), np.full(len(p), np.nan)
    position[valid] = np.linalg.norm(p[valid] - target_p[valid], axis=1) * 1000
    if valid.any():
        angle[valid] = np.rad2deg(Rotation.from_matrix(
            np.swapaxes(target_r[valid], 1, 2) @ r[valid]).magnitude())
    return position, angle


def smoothness(q, times):
    """Finite differences live at successive interval midpoints, in seconds."""
    t = (np.asarray(times) - times[0]).astype(float) / 1e6
    value = np.asarray(q, float)
    result = dict(path_rad=float(np.linalg.norm(np.diff(value, axis=0), axis=1).sum()),
                  path_per_axis_rad=np.abs(np.diff(value, axis=0)).sum(0).tolist())
    for name in ('velocity', 'acceleration', 'jerk'):
        value = np.diff(value, axis=0) / np.diff(t)[:, None]
        t = (t[1:] + t[:-1]) / 2
        result[name + '_rms'] = float(np.sqrt(np.mean(np.sum(value**2, axis=1)))) if len(value) else None
        result[name + '_rms_per_axis'] = np.sqrt(np.mean(value**2, axis=0)).tolist() if len(value) else None
        result[name + '_samples'] = len(value)
    return result


def all_collision_margins(kin, q):
    if not hasattr(kin, 'pin'):  # small analytic models used in functional tests
        return np.asarray(kin.collision_margins(q), float)
    configuration = kin._configuration(q)
    kin.pin.computeDistances(kin.model, kin.data, kin.collision_model,
                             kin.collision_data, configuration)
    return np.asarray([d.min_distance - .001 for d in kin.collision_data.distanceResults], float)


def score(kin, arrays, policy, *, reference=None, vi=None, observed=None, reach_bound=None):
    """Return JSON metrics plus per-frame arrays. Missing geometry fails closed."""
    from .rq3_config import validate_policy
    validate_policy(policy)
    q, times = np.asarray(arrays['q'], float), np.asarray(arrays['timestamps'])
    if q.ndim != 2 or q.shape != (len(times), kin.nq) or len(times) < 2 or not np.isfinite(q).all():
        raise ValueError('invalid archived commands')
    dt = np.diff(times).astype(float) / 1e6
    if np.any(~np.isfinite(dt)) or np.any(dt <= 0):
        raise ValueError('invalid archived timestamps')
    actual = [kin.pose(row) for row in q]
    p, r = np.asarray([a[0] for a in actual]), np.asarray([a[1] for a in actual])
    joint = np.minimum(q - kin.q_min, kin.q_max - q).min(axis=1)
    floor, collision = [], []
    for row in q:
        f, c = np.asarray(kin.floor_margins(row)), all_collision_margins(kin, row)
        floor.append(float(f.min()) if f.size else np.nan)
        collision.append(float(c.min()) if c.size else np.nan)
    floor, collision = np.asarray(floor), np.asarray(collision)
    speed = np.abs(np.diff(q, axis=0)) / dt[:, None]
    velocity = (kin.velocity_limit - speed).min(axis=1)
    segment_ok = velocity >= -policy['velocity_epsilon_rad_s']
    frame_ok = (joint >= -policy['joint_epsilon_rad']) & (floor >= -policy['geometry_epsilon_m']) & (collision >= -policy['geometry_epsilon_m'])
    frame_ok[:-1] &= segment_ok
    frame_ok[1:] &= segment_ok
    source_valid = np.asarray(arrays['valid'], bool) & (np.asarray(arrays['confidence']) > 0)
    pe, ae = errors(p, r, arrays['target_position'], arrays['target_rotation'], source_valid)
    checks = dict(achieved_position=p, achieved_rotation=r, position_mm=pe, orientation_deg=ae,
                  joint_margin_rad=joint, floor_margin_m=floor, collision_margin_m=collision,
                  velocity_margin_rad_s=velocity, source_valid=source_valid, kinematic_frame=frame_ok)
    info = dict(frames=len(q), required_frames=len(q), source_frames=int(source_valid.sum()),
                source_coverage=float(source_valid.mean()), kinematic_valid=bool(frame_ok.all()),
                kinematic_frames=int(frame_ok.sum()), kinematic_frame_fraction=float(frame_ok.mean()),
                velocity_segments=len(velocity), velocity_valid_segments=int(segment_ok.sum()),
                joint_violating_frames=int((joint < -policy['joint_epsilon_rad']).sum()),
                floor_violating_frames=int((floor < -policy['geometry_epsilon_m']).sum()),
                collision_violating_frames=int((collision < -policy['geometry_epsilon_m']).sum()),
                geometry_missing_frames=int((~np.isfinite(floor) | ~np.isfinite(collision)).sum()),
                smoothness=smoothness(q, times), acceptance_status=policy['status'])
    for name, values in [('position_mm', pe), ('orientation_deg', ae)]:
        info[name] = statistics(values)
    for name, values in [('joint_rad', joint), ('floor_m', floor), ('collision_m', collision), ('velocity_rad_s', velocity)]:
        info['minimum_' + name] = float(np.nanmin(values)) if np.isfinite(values).any() else None
    accuracy = source_valid & (pe <= policy['position_frame_mm']) & (ae <= policy['orientation_frame_deg'])
    checks['accuracy_frame'] = accuracy
    info['accuracy_frames'] = int(accuracy.sum())
    info['accuracy_frame_fraction'] = float(accuracy.mean())
    # Acceptance uses per-frame mean errors (mean over the trajectory), not a
    # requirement that every single noisy frame stays below the frame cap.
    position_limit = policy.get('position_mean_mm', policy['position_rmse_mm'])
    orientation_limit = policy.get('orientation_mean_deg', policy['orientation_rmse_deg'])
    info['accuracy_pass'] = bool(source_valid.any()
        and source_valid.mean() >= policy['minimum_source_coverage']
        and info['position_mm']['mean'] <= position_limit
        and info['orientation_deg']['mean'] <= orientation_limit)
    # Geometry remains mandatory on every frame; coverage remains a separate metric.
    info['episode_accepted'] = bool(frame_ok.all() and info['accuracy_pass'] and source_valid.all())
    observed = source_valid.copy() if observed is None else np.asarray(observed, bool) & source_valid
    for label, mask in [('observed', observed), ('filled', source_valid & ~observed)]:
        info[label] = dict(frames=int(mask.sum()), position_mm=statistics(pe[mask]), orientation_deg=statistics(ae[mask]))
    if reference is not None:
        gp, gr, gv = reference
        common = gv & source_valid
        for label, mask in [('reference', gv), ('reference_common', common)]:
            rp, ra = errors(p, r, gp, gr, mask)
            checks[label + '_position_mm'], checks[label + '_orientation_deg'] = rp, ra
            info[label] = dict(position_mm=statistics(rp), orientation_deg=statistics(ra))
        if vi is not None:
            vp, vr, vv = vi
            mask = gv & vv
            vp_error, vr_error = errors(vp, vr, gp, gr, mask)
            checks['vi_reference_position_mm'], checks['vi_reference_orientation_deg'] = vp_error, vr_error
            # Both P1 and P2 Q-vs-G are also measured on the same V/G support.
            qp, qr = errors(p, r, gp, gr, mask)
            checks['paired_position_mm'], checks['paired_orientation_deg'] = qp, qr
            info['paired_reference'] = dict(position_mm=statistics(qp), orientation_deg=statistics(qr))
            info['vi_reference'] = dict(position_mm=statistics(vp_error), orientation_deg=statistics(vr_error))
            info['common_frames'] = int(mask.sum())
    if reach_bound is not None:
        outside = source_valid & (np.linalg.norm(arrays['target_position'], axis=1) > reach_bound)
        info['outside_conservative_reach_frames'] = int(outside.sum())
        info['reach_bound_m'] = float(reach_bound)
        checks['outside_conservative_reach'] = outside
    return info, checks
