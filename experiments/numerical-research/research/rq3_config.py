"""RQ3-only protocol, source bindings and input validation."""
from pathlib import Path
import json
import numpy as np

from .design import conditions
from .storage import digest, write_json
from .smoke import episode_path

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = 'viki_rq3_v1'
PALM = [0, 5, 9, 17]


def solver_environment():
    from importlib.metadata import version, PackageNotFoundError
    import platform
    packages = {}
    for name in ('numpy','scipy','pin','pin-pink','qpsolvers','osqp','coal','hpp-fcl','robot_descriptions'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), packages=packages)


def verify_environment(settings):
    if settings.get('solver_environment') is not None and settings['solver_environment'] != solver_environment():
        raise ValueError('solver environment differs from pinned protocol; generate a new version')


def split(episode):
    return 'D9' if episode.split('-')[0] in ('subject_1', 'subject_2') else 'E19'


def local_path(value, root=ROOT):
    value = str(value)
    if value.startswith('/app/'):
        value = value[5:]
    path = Path(value)
    return path if path.is_absolute() else root / path


def relative(path, root=ROOT):
    return str(Path(path).resolve().relative_to(root.resolve()))


DEFAULT_SOLVER_OPTIONS = {'qp_tolerance': None, 'velocity_repair_max_excess_rad_s': 1e-3}


def validate_weight_overrides(overrides=None):
    from .rq3_weights import validate_weights
    return validate_weights(overrides)


def validate_solver_options(options=None):
    """Complete and validate explicit numerical-solver settings for a protocol."""
    values = dict(DEFAULT_SOLVER_OPTIONS)
    if options:
        unknown = set(options) - set(DEFAULT_SOLVER_OPTIONS)
        if unknown:
            raise ValueError(f'unknown solver options: {sorted(unknown)}')
        values.update(options)
    tolerance = values['qp_tolerance']
    if tolerance is not None and (isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float)) or not np.isfinite(tolerance)
            or tolerance <= 0):
        raise ValueError('qp_tolerance must be null or positive finite')
    excess = values['velocity_repair_max_excess_rad_s']
    if (isinstance(excess, bool) or not isinstance(excess, (int, float))
            or not np.isfinite(excess) or excess <= 0):
        raise ValueError('velocity_repair_max_excess_rad_s must be positive finite')
    return values


def acceptance_proposal():
    """Engineering proposal, not a threshold selected from evaluation results."""
    return dict(status='proposed', position_frame_mm=50.0, orientation_frame_deg=25.0,
                position_rmse_mm=30.0, orientation_rmse_deg=25.0,
                position_mean_mm=30.0, orientation_mean_deg=20.0,
                minimum_source_coverage=1.0, joint_epsilon_rad=1e-7,
                velocity_epsilon_rad_s=1e-7, geometry_epsilon_m=1e-7)


def validate_policy(policy):
    keys = ('position_frame_mm', 'orientation_frame_deg', 'position_rmse_mm',
            'orientation_rmse_deg', 'joint_epsilon_rad', 'velocity_epsilon_rad_s',
            'geometry_epsilon_m', 'minimum_source_coverage')
    for optional in ('position_mean_mm', 'orientation_mean_deg'):
        if optional in policy:
            keys = (*keys, optional)
    for key in keys:
        v = policy.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0:
            raise ValueError(f'acceptance needs finite nonnegative {key}')
    if not 0 <= policy['minimum_source_coverage'] <= 1:
        raise ValueError('invalid minimum_source_coverage')
    if policy.get('status') not in ('proposed', 'frozen'):
        raise ValueError('acceptance status must be proposed or frozen')


def binding_paths(settings, root=ROOT):
    paths = []
    for name, sha in settings['bindings'].items():
        path = local_path(name, root).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != sha:
            raise ValueError(f'RQ3 input binding mismatch: {name}')
        paths.append(path)
    return paths


def source_descriptor(ep, episode, root=ROOT):
    """Bind the existing eight-view T3 result; prefer CLN only after comparison."""
    rq1 = next(r for r in conditions(1, root / 'tools/hocap_pnp_plan.json')
               if r.episode == episode and r.series == '1.3' and dict(r.factors)['method'] == 'T3')
    directory = root / 'experiments/numerical-research/RQ-1/conditions' / rq1.key
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete' or manifest.get('condition_status') != 'complete':
        raise ValueError(f'RQ1 T3 not complete for {episode}')
    artifact = local_path(manifest['artifacts_path'], root) / 'hand.npz'
    artifact_name = relative(artifact, root)
    if manifest.get('artifact_outputs', {}).get(artifact_name) != digest(artifact):
        raise ValueError(f'RQ1 T3 artifact integrity mismatch for {episode}')
    with np.load(artifact, allow_pickle=False) as rq, np.load(ep / 'cln.npz', allow_pickle=False) as cln:
        if not np.array_equal(rq['timestamps'], cln['timestamps']):
            raise ValueError('RQ1 and CLN clocks differ')
        xyz, baseline = rq['xyz'], cln['smoothed_points']
        same = xyz.shape == baseline.shape and np.array_equal(np.isfinite(xyz), np.isfinite(baseline))
        diff = float(np.nanmax(np.abs(xyz - baseline))) if same and np.isfinite(xyz).any() else None
        equivalent = same and diff is not None and diff <= 1e-7
        from .smoke import check_clock
        if not np.array_equal(cln['timestamps'], check_clock(ep, 0, len(xyz))):
            raise ValueError('raw and reconstructed clocks differ')
        from viki.contracts import LM
        with np.load(ep/'gt/joints3d_world.npz', allow_pickle=False) as gt:
            meta = json.loads((ep/'meta.json').read_text())
            if str(cln['coordinate_frame']) != 'hocap_tag_1' or str(gt['world_frame']) != 'hocap_tag_1':
                raise ValueError('world-frame mismatch')
            if list(gt['joint_order']) != [lm.name for lm in LM] or not np.array_equal(cln['landmark_ids'], np.arange(21)):
                raise ValueError('landmark order mismatch')
            if meta.get('hocap_mano_sides_meta') != [str(gt['handedness'])]:
                raise ValueError('handedness mismatch')
            if not np.array_equal(gt['frame_index'], np.arange(len(xyz))):
                raise ValueError('reference frame indices differ')
            handedness = str(gt['handedness'])
    return dict(profile='hocap-mediapipe-triangulated-v1/F5/T3',
                rq1_condition=rq1.key, rq1_run_key=manifest['run_key'],
                rq1_manifest=relative(manifest_path, root), artifact=artifact_name,
                cln=relative(ep / 'cln.npz', root), use_cln=bool(equivalent),
                cln_max_difference_m=diff, equivalence_tolerance_m=1e-7,
                confidence_policy='cln_omega' if equivalent else 'mean_palm_confidence',
                world_frame='hocap_tag_1', landmark_ids=list(range(21)), handedness=handedness,
                timestamp_unit='microsecond', frames=len(xyz))


def load_input(ep, settings, source, root=ROOT):
    from viki.contracts import LM
    verify_environment(settings)
    binding_paths(settings, root)
    if source not in ('P1', 'P2'):
        raise ValueError('unknown source')
    episode = settings['episode']
    if settings.get('split',split(episode)) != split(episode):
        raise ValueError('protocol split mismatch')
    if settings.get('diagnostic_window') and settings['frames'] not in range(4,17):
        raise ValueError('diagnostic window must be 4–16 frames')
    if settings.get('rq3_schema') != SCHEMA:
        raise ValueError('invalid RQ3 schema')
    if split(episode) == 'E19' and (settings['acceptance']['status'] != 'frozen'
                                   or settings['placement_status'] != 'frozen'):
        raise ValueError('freeze acceptance and placement before E19 execution')
    validate_policy(settings['acceptance'])
    start, count = settings['start_frame'], settings['frames']
    if type(start) is not int or type(count) is not int or start < 0 or count < 2:
        raise ValueError('invalid frame window')
    span = slice(start, start + count)
    desc = settings['perception']
    with np.load(ep / 'cln.npz', allow_pickle=False) as cln, np.load(
            local_path(desc['artifact'], root), allow_pickle=False) as rq, np.load(
            ep / 'gt/joints3d_world.npz', allow_pickle=False) as gt:
        if str(cln['coordinate_frame']) != 'hocap_tag_1' or str(gt['world_frame']) != 'hocap_tag_1':
            raise ValueError('world-frame mismatch')
        if list(gt['joint_order']) != [lm.name for lm in LM] or not np.array_equal(cln['landmark_ids'], np.arange(21)):
            raise ValueError('landmark order mismatch')
        meta = json.loads((ep / 'meta.json').read_text())
        if meta.get('hocap_mano_sides_meta') != [str(gt['handedness'])]:
            raise ValueError('handedness mismatch')
        times = cln['timestamps'][span].copy()
        if len(times) != count or np.any(np.diff(times) <= 0) or not np.array_equal(times, rq['timestamps'][span]):
            raise ValueError('source clock mismatch')
        from .smoke import check_clock
        if not np.array_equal(times, check_clock(ep, start, count)):
            raise ValueError('raw and reconstructed clocks differ')
        if not np.array_equal(gt['frame_index'][span], np.arange(start, start + count)):
            raise ValueError('reference frame indices differ')
        if desc['use_cln']:
            vi = cln['smoothed_points'][span].copy()
            if not np.allclose(vi, rq['xyz'][span], rtol=0, atol=desc['equivalence_tolerance_m'], equal_nan=True):
                raise ValueError('CLN no longer matches pinned RQ1 T3')
            confidence = cln['omega'][span].copy()
        else:
            vi = rq['xyz'][span].copy()
            confidence = np.mean(rq['confidence'][span][:, PALM], axis=1)
        observed = (rq['confidence'][span][:, PALM] > 0).all(axis=1)
        reference = gt['joints_world'][span].copy()
        reference[~gt['valid'][span]] = np.nan
    meta = json.loads((ep / 'meta.json').read_text())
    if meta.get('source') != 'hocap' or meta['id'] != ep.name:
        raise ValueError('unexpected source episode metadata')
    from .arm import poses
    _, _, vi_valid = poses(vi)
    _, _, ref_valid = poses(reference)
    if confidence.shape != (count,) or not np.isfinite(confidence).all() or np.any((confidence<0)|(confidence>1)):
        raise ValueError('invalid source confidence')
    points = reference if source == 'P1' else vi
    omega = ref_valid.astype(float) if source == 'P1' else np.where(vi_valid, confidence, 0.)
    if settings['confidence_policy'] == 'common':
        omega = (vi_valid & ref_valid & (confidence > 0)).astype(float)
    elif settings['confidence_policy'] != 'native':
        raise ValueError('unknown confidence_policy')
    return dict(points=points, times=times, confidence=omega, observed=observed,
                reference=reference, vi=vi, source=source)


def make_settings(ep, episode, placement, geometry_path, source, *, frames=None,
                  start=0, confidence_policy='native', selection=None, solver_options=None,
                  weight_overrides=None, root=ROOT):
    total = len(json.loads((ep / 'raw/timestamps.json').read_text()))
    count = total - start if frames is None else frames
    if count < 2 or start < 0 or start + count > total:
        raise ValueError('window exceeds episode')
    paths = [ep / 'cln.npz', ep / 'meta.json', ep / 'raw/timestamps.json',
             ep / 'gt/joints3d_world.npz', local_path(source['artifact'], root),
             local_path(source['rq1_manifest'], root), geometry_path]
    settings = dict(rq3_schema=SCHEMA, version='rq3-v1', episode=episode,
                    split=split(episode), frames=count, start_frame=start,
                    diagnostic_window=frames is not None,
                    perception=source, bases=placement['bases'],
                    placement_status=placement['status'],
                    tracking_frames=placement['tracking_frames'],
                    acceptance=placement['acceptance'], confidence_policy=confidence_policy,
                    selection=selection, solver_options=validate_solver_options(solver_options),
                    weight_overrides=validate_weight_overrides(weight_overrides),
                    geometry=relative(geometry_path, root),
                    bindings={relative(p, root): digest(p) for p in paths})
    return settings
