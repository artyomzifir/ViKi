"""RQ3 checks with known answers and deliberate failures, no expensive IK matrix."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'experiments/numerical-research'))
metrics = importlib.import_module('research.arm_metrics')
config = importlib.import_module('research.rq3_config')
rq3 = importlib.import_module('research.rq3')
report = importlib.import_module('research.rq3_report')
runner = importlib.import_module('run_rq3')


class AnalyticArm:
    nq = 1
    q_min, q_max, velocity_limit = np.array([-1.]), np.array([1.]), np.array([.5])
    joint_names = ['joint']

    def pose(self, q):
        return np.array([q[0], 0., 1.]), Rotation.from_euler('z', q[0]).as_matrix()

    def floor_margins(self, q):
        return np.array([1.])

    def collision_margins(self, q):
        return np.array([.1])


def commands(q=(0., .1, .2, .3), times=(0, 1000000, 2000000, 3000000)):
    k = AnalyticArm()
    poses = [k.pose([v]) for v in q]
    return dict(q=np.asarray(q)[:, None], timestamps=np.asarray(times), confidence=np.ones(len(q)),
                target_position=np.asarray([v[0] for v in poses]),
                target_rotation=np.asarray([v[1] for v in poses]), valid=np.ones(len(q), bool))


def test_scoring_recomputes_fk_and_detects_known_pose_error():
    a = commands()
    good, _ = metrics.score(AnalyticArm(), a, config.acceptance_proposal())
    assert good['episode_accepted'] and good['position_mm']['rmse'] == 0
    a['q'] += .1
    a['achieved_position'] = a['target_position'].copy()  # deliberately stale cached FK
    bad, checks = metrics.score(AnalyticArm(), a, config.acceptance_proposal())
    assert bad['position_mm']['rmse'] == pytest.approx(100.)
    assert bad['orientation_deg']['rmse'] == pytest.approx(np.rad2deg(.1))
    assert not bad['accuracy_pass'] and bad['kinematic_valid']
    assert (checks['position_mm'] > 99).all()


def test_actual_segment_clock_detects_violation_hidden_by_median_dt():
    a = commands(q=(0., .1, .2, .3), times=(0, 1000000, 1100000, 2100000))
    score, checks = metrics.score(AnalyticArm(), a, config.acceptance_proposal())
    assert score['velocity_valid_segments'] == 2
    assert checks['velocity_margin_rad_s'][1] == pytest.approx(-.5)
    assert score['kinematic_frames'] == 2 and not score['episode_accepted']
    assert score['smoothness']['velocity_rms'] == pytest.approx(np.sqrt(1.02 / 3))


def test_missing_targets_and_absent_geometry_cannot_pass():
    a = commands()
    a['confidence'][1] = 0
    a['valid'][2] = False
    score, checks = metrics.score(AnalyticArm(), a, config.acceptance_proposal(), observed=np.array([1, 0, 0, 0], bool))
    assert score['position_mm']['count'] == 2
    assert score['source_coverage'] == .5 and not score['episode_accepted']
    assert np.isnan(checks['position_mm'][1:3]).all()
    assert score['observed']['frames'] == score['filled']['frames'] == 1
    kin = AnalyticArm()
    kin.collision_margins = lambda q: np.array([])
    missing, _ = metrics.score(kin, commands(), config.acceptance_proposal())
    assert missing['geometry_missing_frames'] == 4 and not missing['kinematic_valid']


def test_zero_geometry_margins_and_joint_violations_are_distinct():
    kin = AnalyticArm()
    kin.floor_margins = lambda q: np.array([-.002])
    score, _ = metrics.score(kin, commands(q=(0., 0., 1.1, 1.1)), config.acceptance_proposal())
    assert score['floor_violating_frames'] == 4
    assert score['joint_violating_frames'] == 2
    assert not score['kinematic_valid']


def test_short_signal_has_no_invented_jerk():
    result = metrics.smoothness(np.array([[0.], [.2]]), np.array([0, 200000]))
    assert result['velocity_rms'] == pytest.approx(1.)
    assert result['acceleration_rms'] is None and result['jerk_rms'] is None


def test_input_binding_detects_modified_source(tmp_path):
    path = tmp_path / 'input.npz'
    path.write_bytes(b'original')
    from research.storage import digest
    settings = {'bindings': {'input.npz': digest(path)}}
    assert config.binding_paths(settings, tmp_path) == [path]
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='binding mismatch'):
        config.binding_paths(settings, tmp_path)


def test_b1_b2_cache_solves_once_and_preserves_raw_commands(tmp_path, monkeypatch):
    data = dict(points=np.zeros((8, 21, 3)), times=np.arange(8)*100000, confidence=np.ones(8), source='P2')
    settings = dict(episode='subject_1-20231025_165502', frames=8, start_frame=0, perception={},
        bases={'ur10': {}}, tracking_frames={'ur10': 'tool0'}, confidence_policy='native', geometry='geometry.json', bindings={})
    raw = np.array([0., .02, -.02, .02, -.02, .02, -.02, 0.])[:, None]
    calls = []
    def solve(*args, **kwargs):
        calls.append(1)
        return dict(q=raw, q_raw=raw), dict(solver_converged=True), []
    monkeypatch.setattr(rq3.arm, 'run', solve)
    monkeypatch.setattr(rq3.arm, 'kinematics', lambda *a, **k: (None, AnalyticArm()))
    a, first = rq3.cached_solve(tmp_path, data, settings, 'ur10', 'B1', 'C0', root=tmp_path)
    b, second = rq3.cached_solve(tmp_path, data, settings, 'ur10', 'B2', 'C0', root=tmp_path)
    assert len(calls) == 1 and not first['cache_reused'] and second['cache_reused']
    assert first['cache_key'] == second['cache_key']
    assert np.array_equal(a['q_raw'], b['q_raw']) and not np.allclose(a['q'], b['q'])
    changed = settings | {'confidence_policy':'common'}
    _, third = rq3.cached_solve(tmp_path, data, changed, 'ur10', 'B1', 'C0', root=tmp_path)
    assert len(calls)==2 and third['cache_key']!=first['cache_key']
    npz = tmp_path / 'data/numerical-research/RQ-3/cache' / first['cache_key'] / 'arm.npz'
    npz.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='integrity'):
        rq3.cached_solve(tmp_path, data, settings, 'ur10', 'B2', 'C0', root=tmp_path)
    assert len(calls) == 2


def d9_results():
    from research.design import conditions
    placement = json.loads((config.ROOT / 'experiments/numerical-research/RQ-3/bases.json').read_text())
    placement['selection_policy']['status'] = 'frozen'
    placement['acceptance']['status'] = 'frozen'
    rows = []
    for c in conditions(3, config.ROOT / 'tools/hocap_pnp_plan.json'):
        if c.series != '3.1-3.3' or config.split(c.episode) != 'D9':
            continue
        f = dict(c.factors)
        rows.append(dict(request=dict(key=c.key, episode=c.episode, variant='native'), status='complete',
            diagnostic_window=False, episode_accepted=True, position_mm={'rmse': 1 if f['method']=='B4' else 10},
            orientation_deg={'rmse': 2.}, smoothness={'jerk_rms': 1.}, solver={'solve_seconds': 1.},
            arm=f['arm'], method=f['method'], ablation=f['ablation'], code_sha256='same', manifest_sha256=c.key,
            full_protocol=dict(selection_policy=placement['selection_policy'], acceptance=placement['acceptance'],
                bases=placement['bases'], tracking_frames=placement['tracking_frames'], placement_status='frozen', bindings={})))
    return rows


def test_selection_uses_all_full_d9_and_ignores_poisoned_e19_payload():
    rows = d9_results()
    selected = report.select_d9(rows + [dict(request=dict(key='E19-poison', variant='native'))])
    assert selected['expected'] == selected['available'] == 468
    assert selected['common']['method'] == selected['ur10']['method'] == 'B4'
    assert not selected['E19_used']
    rows[0]['diagnostic_window'] = True
    assert report.select_d9(rows)['status'] == 'incomplete'


def test_no_feasible_selection_is_not_presented_as_success():
    rows = d9_results()
    for row in rows:
        row['episode_accepted'] = False
    selected = report.select_d9(rows)
    assert selected['status'] == 'diagnostic_only' and selected['common'] is None
    with pytest.raises(ValueError, match='feasible'):
        rq3.validate_selection(selected)


def test_runner_groups_cache_consumers_and_dry_run_never_executes(tmp_path, monkeypatch):
    rows = [dict(episode='subject_1-e', arm='ur10', method=m, ablation='C0', source='P2', variant='native', split='D9')
            for m in ['B1', 'B4', 'B2']]
    assert [r['method'] for r in runner.groups(rows)[0]] == ['B1', 'B2']
    from research.storage import write_csv
    index = tmp_path / 'index.csv'
    write_csv(index, rows)
    monkeypatch.setattr(runner, 'run_group', lambda *a: pytest.fail('dry planning ran IK'))
    assert runner.main(['--index', str(index)]) == 0


def test_participant_aggregation_does_not_count_frames_or_episodes_as_people():
    rows = [dict(request={'episode': ep}, position_mm={'rmse': v}) for ep, v in
            [('subject_1-a', 0), ('subject_1-b', 0), ('subject_2-a', 30)]]
    aggregate = report.interval(rows, 'position_rmse_mm', 1000)
    assert aggregate['mean'] == 15. and aggregate['participants'] == 2
    assert aggregate['participant_values'] == {'subject_1': 0., 'subject_2': 30.}


def test_input_rejects_clock_and_handedness_mismatch_before_solving(tmp_path):
    from viki.contracts import LM
    ep = tmp_path / 'episode'
    (ep / 'gt').mkdir(parents=True)
    (ep / 'raw').mkdir()
    times = np.arange(4) * 100000
    points = np.zeros((4, 21, 3))
    points[:, 5] = [1, 0, 0]; points[:, 9] = [0, 1, 0]; points[:, 17] = [-1, 0, 0]
    np.savez(ep / 'cln.npz', timestamps=times, coordinate_frame='hocap_tag_1',
             landmark_ids=np.arange(21), smoothed_points=points, omega=np.ones(4))
    np.savez(ep / 'source.npz', timestamps=times, xyz=points, confidence=np.ones((4, 21)))
    np.savez(ep / 'gt/joints3d_world.npz', world_frame='hocap_tag_1',
        frame_index=np.arange(4), joint_order=np.asarray([lm.name for lm in LM]),
        handedness='left', joints_world=points, valid=np.ones((4, 21), bool))
    (ep / 'meta.json').write_text(json.dumps(dict(id=ep.name, source='hocap', hocap_mano_sides_meta=['left'])))
    (ep / 'raw/timestamps.json').write_text(json.dumps([{'sync_us': int(t)} for t in times]))
    settings = dict(bindings={}, episode='subject_1-20231025_165502', rq3_schema=config.SCHEMA,
        start_frame=0, frames=4, acceptance=config.acceptance_proposal(), placement_status='candidate',
        confidence_policy='native', perception=dict(artifact='episode/source.npz', use_cln=True, equivalence_tolerance_m=1e-7))
    loaded = config.load_input(ep, settings, 'P2', tmp_path)
    assert np.array_equal(loaded['times'], times)
    omega = np.ones(4); omega[1]=0
    np.savez(ep / 'cln.npz', timestamps=times, coordinate_frame='hocap_tag_1',
             landmark_ids=np.arange(21), smoothed_points=points, omega=omega)
    common = settings | {'confidence_policy':'common'}
    p1, p2 = config.load_input(ep, common, 'P1', tmp_path), config.load_input(ep, common, 'P2', tmp_path)
    assert np.array_equal(p1['confidence'], p2['confidence'])
    assert p1['confidence'].tolist()==[1,0,1,1]
    (ep / 'raw/timestamps.json').write_text(json.dumps([{'sync_us': int(t + 1)} for t in times]))
    with pytest.raises(ValueError, match='clocks differ'):
        config.load_input(ep, settings, 'P2', tmp_path)
    (ep / 'meta.json').write_text(json.dumps(dict(id=ep.name, source='hocap', hocap_mano_sides_meta=['right'])))
    with pytest.raises(ValueError, match='handedness mismatch'):
        config.load_input(ep, settings, 'P1', tmp_path)


def test_failures_stay_in_requested_denominator_and_e19_is_blocked(tmp_path):
    request=dict(episode='subject_1-a',split='D9',series='3.1-3.3',arm='ur10',method='B4',ablation='C0',source='P2',variant='native')
    done=dict(request=request,status='complete',episode_accepted=True,source_coverage=1.,
              position_mm={'rmse':1.},orientation_deg={'rmse':1.},smoothness={'jerk_rms':1.},solver={'solve_seconds':1.})
    failed=dict(request=request|{'episode':'subject_1-b'},status='failed')
    summary=report.aggregate([done,failed],100)
    assert all(r['requested']==2 and r['completed']==1 and r['accepted_over_requested']==.5 for r in summary)
    assert all(r['episode_accepted']['mean']==.5 for r in summary)
    path=tmp_path/'protocol.json'
    settings=dict(bindings={},placement_status='candidate',acceptance=config.acceptance_proposal())
    path.write_text(json.dumps(settings))
    from research.storage import digest
    with pytest.raises(ValueError,match='E19 blocked'):
        runner.preflight(dict(protocol=str(path),protocol_sha256=digest(path),split='E19'),tmp_path)


def test_short_diagnostic_method_cannot_become_final_selection():
    diagnostic=dict(status='diagnostic',common=dict(method='B4',ablation='C0'))
    assert rq3.validate_selection(diagnostic,diagnostic=True)==('B4','C0')
    with pytest.raises(ValueError,match='feasible'):
        rq3.validate_selection(diagnostic)
    with pytest.raises(ValueError,match='invalid selected'):
        rq3.validate_selection(dict(status='diagnostic',common=dict(method='B1',ablation='C1')),diagnostic=True)


def test_changed_library_version_blocks_resume_before_any_solve(tmp_path):
    environment=config.solver_environment()
    environment['packages']['numpy']='a different version'
    path=tmp_path/'protocol.json'
    path.write_text(json.dumps(dict(solver_environment=environment,bindings={})))
    from research.storage import digest
    with pytest.raises(ValueError,match='environment differs'):
        runner.preflight(dict(protocol=str(path),protocol_sha256=digest(path)),tmp_path)


def test_solver_options_are_validated_and_enter_the_solve_cache_key(tmp_path, monkeypatch):
    from dataclasses import asdict
    from research import arm
    options = config.validate_solver_options({'qp_tolerance': 1e-7})
    assert options == {'qp_tolerance': 1e-7, 'velocity_repair_max_excess_rad_s': 1e-3}
    with pytest.raises(ValueError, match='unknown solver options'):
        config.validate_solver_options({'nonsense': 1})
    weights, batch = arm.settings('C7', options=options)
    assert asdict(batch)['qp_tolerance'] == 1e-7
    assert asdict(weights)['velocity'] == 0.0 and asdict(weights)['acceleration'] == 0.0
    data = dict(points=np.zeros((8, 21, 3)), times=np.arange(8) * 100000, confidence=np.ones(8), source='P2')
    settings = dict(episode='subject_1-20231025_165502', frames=8, start_frame=0, perception={},
        bases={'ur10': {}}, tracking_frames={'ur10': 'tool0'}, confidence_policy='native',
        geometry='geometry.json', bindings={}, solver_options=options)
    raw = np.zeros((8, 1))
    seen = []
    def solve(*args, **kwargs):
        seen.append(kwargs.get('options'))
        return dict(q=raw, q_raw=raw), dict(solver_converged=True), []
    monkeypatch.setattr(rq3.arm, 'run', solve)
    monkeypatch.setattr(rq3.arm, 'kinematics', lambda *a, **k: (None, AnalyticArm()))
    _, first = rq3.cached_solve(tmp_path, data, settings, 'ur10', 'B3', 'C7', root=tmp_path)
    changed = settings | {'solver_options': config.validate_solver_options({'qp_tolerance': 1e-8})}
    _, second = rq3.cached_solve(tmp_path, data, changed, 'ur10', 'B3', 'C7', root=tmp_path)
    assert seen == [options, changed['solver_options']]
    assert first['cache_key'] != second['cache_key']


def test_weight_overrides_validate_enter_cache_and_expand_grid(tmp_path, monkeypatch):
    from research.rq3_weights import grid_combinations, validate_weights
    from research import arm
    assert validate_weights({'velocity': 0.0}) == {'velocity': 0.0}
    with pytest.raises(ValueError, match='unknown cost weights'):
        validate_weights({'torque': 1.0})
    with pytest.raises(ValueError, match='non-negative'):
        validate_weights({'velocity': -1.0})
    with pytest.raises(ValueError, match='cannot both be zero'):
        validate_weights({'position': 0.0, 'orientation': 0.0})
    spec = {'grid': {'velocity': [0.0, 1.0], 'acceleration': [2e-5], 'posture': [0.0, 1e-4]}}
    combos = grid_combinations(spec)
    assert len(combos) == 4 and len({c['combo_id'] for c in combos}) == 4
    assert combos[0]['weight_overrides'] == {'velocity': 0.0, 'acceleration': 2e-5, 'posture': 0.0}
    weights, _ = arm.settings('C0', weight_overrides={'velocity': 0.5, 'acceleration': 0.0})
    assert weights.velocity == 0.5 and weights.acceleration == 0.0 and weights.position == 1.0
    data = dict(points=np.zeros((8, 21, 3)), times=np.arange(8) * 100000, confidence=np.ones(8), source='P2')
    settings = dict(episode='subject_1-20231025_165502', frames=8, start_frame=0, perception={},
        bases={'ur10': {}}, tracking_frames={'ur10': 'tool0'}, confidence_policy='native',
        geometry='geometry.json', bindings={}, solver_options=config.validate_solver_options({'qp_tolerance': 1e-7}),
        weight_overrides={'velocity': 0.5})
    raw = np.zeros((8, 1))
    seen = []
    def solve(*args, **kwargs):
        seen.append(kwargs.get('weight_overrides'))
        return dict(q=raw, q_raw=raw), dict(solver_converged=True), []
    monkeypatch.setattr(rq3.arm, 'run', solve)
    monkeypatch.setattr(rq3.arm, 'kinematics', lambda *a, **k: (None, AnalyticArm()))
    _, first = rq3.cached_solve(tmp_path, data, settings, 'ur10', 'B3', 'C0', root=tmp_path)
    changed = settings | {'weight_overrides': {'velocity': 0.05}}
    _, second = rq3.cached_solve(tmp_path, data, changed, 'ur10', 'B3', 'C0', root=tmp_path)
    assert seen == [{'velocity': 0.5}, {'velocity': 0.05}]
    assert first['cache_key'] != second['cache_key']
