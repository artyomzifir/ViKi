"""Pin RQ3 geometry and generate requests without running IK."""
import json
from pathlib import Path

import numpy as np

from . import arm
from .design import conditions
from .rq3 import validate_selection
from .rq3_config import ROOT, make_settings, relative, solver_environment, source_descriptor, split
from .smoke import episode_path
from .storage import digest, write_csv, write_json


DEFAULT_BASES = ROOT / 'experiments/numerical-research/RQ-3/bases.json'


def geometry_manifest(placement, root=ROOT):
    import platform
    assets = arm.asset_paths(('ur10', 'iiwa14'))
    models = {}
    for robot, axes in [('ur10', 6), ('iiwa14', 7)]:
        cfg, kin = arm.kinematics(robot, placement['bases'][robot],
                                  tracking_frame=placement['tracking_frames'][robot])
        if kin.nq != axes or len(cfg.joint_names) != axes:
            raise ValueError('pure-arm axis count mismatch')
        frame = kin.model.frames[kin.model.getFrameId(placement['tracking_frames'][robot])]
        # Triangle inequality along the flange's ancestor chain is an outer bound.
        reach, joint = float(np.linalg.norm(frame.placement.translation)), int(frame.parentJoint)
        while joint:
            reach += float(np.linalg.norm(kin.model.jointPlacements[joint].translation))
            joint = int(kin.model.parents[joint])
        pairs = [[kin.collision_model.geometryObjects[p.first].name,
                  kin.collision_model.geometryObjects[p.second].name]
                 for p in kin.collision_model.collisionPairs]
        models[robot] = dict(description=cfg.description, joint_names=list(cfg.joint_names),
            home_q=list(cfg.home_q), q_min=kin.q_min.tolist(), q_max=kin.q_max.tolist(),
            velocity_limit_rad_s=kin.velocity_limit.tolist(), velocity_scale=1,
            tracking_frame=placement['tracking_frames'][robot], gripper_attached=False,
            adapter_attached=False, collision_pairs=pairs, optimizer_nearest_pairs=8,
            conservative_reach_m=reach, collision_min_distance_m=.001,
            excluded_pair_policy='same/adjacent joints or nominal home contact <= 1mm + 1e-6m',
            floor_policy='z=0 world; all moving collision bodies and tracked flange; fixed pedestal excluded')
    return dict(schema='viki_rq3_geometry_v1', models=models,
                solver_environment=solver_environment(),
                hardware=dict(machine=platform.machine(), platform=platform.platform()),
                assets={relative(p, root): digest(p) for p in assets})


def generate(dataset, out, *, phase='matrix', subset='H28', episodes=None,
             frames=None, start=0, bases=DEFAULT_BASES, selection=None, common=False,
             diagnostic_method=None, diagnostic_ablation='C0', results=None,
             solver_options=None, weight_overrides=None, methods=None, ablations=None,
             root=ROOT):
    out = Path(out).resolve()
    if not out.is_relative_to((root / 'data').resolve()):
        raise ValueError('protocols belong under project data/')
    if (out / 'index.csv').exists():
        raise ValueError('protocol directory exists; choose a fresh --out')
    if frames is not None and not 4 <= frames <= 16:
        raise ValueError('diagnostic window requires 4–16 frames')
    if phase not in ('matrix', 'perception') or common and phase != 'perception':
        raise ValueError('common-confidence controls belong to perception phase')
    placement = json.loads(Path(bases).read_text())
    if placement['world_frame'] != 'hocap_tag_1':
        raise ValueError('unsupported placement world frame')
    for robot in ('ur10', 'iiwa14'):
        if placement['bases'][robot] != dict(position_m=[0, -.65, 0], rpy_deg=[0, 0, 90]):
            raise ValueError('placement change needs a separately documented candidate')
        if placement['tracking_frames'][robot] != arm.default_tracking_frame(robot):
            raise ValueError('unexpected flange convention')
    picked = json.loads(Path(selection).read_text()) if selection else None
    if picked is not None and weight_overrides is None:
        weight_overrides = (picked.get('common') or {}).get('weight_overrides')
    diagnostic = diagnostic_method is not None
    if diagnostic:
        if phase != 'perception' or frames is None or subset != 'D9' or selection:
            raise ValueError('diagnostic method override requires perception, D9, 4–16 frames and no selection file')
        picked = dict(status='diagnostic', common=dict(method=diagnostic_method, ablation=diagnostic_ablation),
                      scope='bounded functionality check; not a D9 method selection')
    if phase == 'perception':
        validate_selection(picked, diagnostic=diagnostic)
        if not diagnostic and (placement['status'] != 'frozen' or placement['acceptance']['status'] != 'frozen'):
            raise ValueError('freeze placement and acceptance before 3.4')
    geometry = geometry_manifest(placement, root)
    if phase=='perception' and not diagnostic:
        if picked.get('acceptance') != placement['acceptance'] or picked.get('placement') != {k:placement[k] if k!='placement_status' else placement['status'] for k in ('bases','tracking_frames','placement_status')}:
            raise ValueError('selection belongs to different acceptance or placement')
        if picked.get('assets') != {k:v for k,v in geometry['assets'].items() if k.startswith('models/')} or picked.get('policy') != placement['selection_policy']:
            raise ValueError('selection belongs to different models or ranking policy')
        from .storage import code_fingerprint
        if picked.get('code_sha256') != code_fingerprint(root):
            raise ValueError('selection belongs to different code')
    out.mkdir(parents=True, exist_ok=True)
    geometry_path = out / 'geometry.json'
    write_json(geometry_path, geometry)
    rows = [r for r in conditions(3, root / 'tools/hocap_pnp_plan.json')
            if (r.series == '3.4') == (phase == 'perception')
            and (subset == 'H28' or split(r.episode) == subset)
            and (not episodes or r.episode in episodes)
            and (not methods or dict(r.factors).get('method') in methods)
            and (not ablations or dict(r.factors).get('ablation', 'C0') in ablations)]
    if not rows:
        raise ValueError('no matching requests')
    cache, index = {}, []
    for row in rows:
        if row.episode not in cache:
            ep = episode_path(dataset, row.episode)
            descriptor = source_descriptor(ep, row.episode, root)
            settings = make_settings(ep, row.episode, placement, geometry_path, descriptor,
                frames=frames, start=start, confidence_policy='common' if common else 'native',
                selection=picked, solver_options=solver_options,
                weight_overrides=weight_overrides, root=root)
            settings['solver_environment']=geometry['solver_environment']
            settings['bindings'].update(geometry['assets'])
            settings['bindings'][relative(Path(bases), root)] = digest(bases)
            if selection:
                settings['bindings'][relative(Path(selection), root)] = digest(selection)
            # IK options, tie rules and acceptance travel with the protocol, not mutable config.
            settings['selection_policy'] = placement['selection_policy']
            cache[row.episode] = settings
        settings = cache[row.episode]
        request = row.key + ('-common' if common else '')
        path = out / (request + '.json')
        write_json(path, settings)
        result = (out / 'conditions' / request if frames is not None else
                  root / 'experiments/numerical-research/RQ-3' /
                  ('controls' if common else 'conditions') / row.key)
        if results is not None:
            result = Path(results).resolve() / request
            if not (result.is_relative_to((root/'data').resolve()) or result.is_relative_to((root/'experiments/numerical-research/RQ-3').resolve())):
                raise ValueError('results must stay under data/ or RQ-3/')
        index.append(dict(key=row.key, request_id=request, episode=row.episode, split=split(row.episode),
            series=row.series, **dict(row.factors), variant='common' if common else 'native',
            protocol=relative(path, root), output=relative(result, root),
            protocol_sha256=digest(path), diagnostic_window=frames is not None))
    write_json(out/'perception.json', {ep:s['perception'] for ep,s in cache.items()})
    write_csv(out / 'index.csv', index)
    summary = dict(phase=phase, subset=subset, conditions=len(index), diagnostic_window=frames is not None,
                   code_execution='no IK executed', placement_status=placement['status'],
                   acceptance_status=placement['acceptance']['status'],
                   cln_equivalent_episodes=sum(s['perception']['use_cln'] for s in cache.values()),
                   episodes=len(cache), common_confidence_control=common,
                   solver_options=next(iter(cache.values()))['solver_options'] if cache else None,
                   weight_overrides=next(iter(cache.values()))['weight_overrides'] if cache else None)
    write_json(out / 'summary.json', summary)
    return summary
