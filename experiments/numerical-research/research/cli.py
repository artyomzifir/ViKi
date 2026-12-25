"""Explicit planning and small archive diagnostics for RQ1–3."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import time

from .design import conditions, PENDING, C5
from .storage import run_store, write_json, write_csv

ROOT = Path(__file__).resolve().parents[3]


def main(rq, argv=None):
    parser = argparse.ArgumentParser(description=f'RQ{rq} condition planning and bounded archive diagnostics')
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--plan', action='store_true', help='write requested conditions and blockers, without calculation')
    actions.add_argument('--smoke', action='store_true', help='score one small archive window; no algorithm experiment')
    actions.add_argument('--check-algorithms', action='store_true', help='run existing algorithms on 4–16 frames of one episode')
    actions.add_argument('--condition', help='execute exactly one condition key from --plan, using --protocol')
    actions.add_argument('--profile-check', action='store_true',
                         help='RQ1 only: reproduce the pinned triangulation profile on selected or all H28 episodes')
    parser.add_argument('--episode', help='exact pinned HO-Cap episode ID (default: first C5; profile-check: all H28)')
    parser.add_argument('--frames', type=int, default=8, help='smoke window size, 2 through 32')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/datasets/hocap_eightview')
    parser.add_argument('--archives', type=Path, help='read-only HO-Cap archive mount, required for RQ2 algorithm check')
    parser.add_argument('--protocol', type=Path, help='explicit JSON settings for one condition; no implicit defaults')
    parser.add_argument('--out', type=Path, help='diagnostic directory under data/; defaults to a dedicated RQ directory')
    args = parser.parse_args(argv)
    if not 2 <= args.frames <= 32 or args.start_frame < 0:
        parser.error('smoke requires 2 <= frames <= 32 and start-frame >= 0')
    if args.check_algorithms and not 4 <= args.frames <= 16:
        parser.error('algorithm check is limited to 4–16 frames')
    if args.condition and args.protocol is None:
        parser.error('--condition requires --protocol')
    if args.profile_check and rq!=1:
        parser.error('--profile-check is supported only for RQ1')
    if not args.profile_check and args.episode is None:
        args.episode=C5[0]
    label='profile-check' if args.profile_check else ('plan' if args.plan else ('algorithms' if args.check_algorithms else 'smoke'))
    name=f'condition-{args.condition}' if args.condition else f'{label}-{args.episode}-{args.start_frame}-{args.frames}'
    default_output=(ROOT/'experiments/numerical-research'/f'RQ-{rq}'/'conditions'/args.condition
                    if args.condition else ROOT/'data/numerical-research'/f'RQ-{rq}'/name)
    output = args.out or default_output
    output = output.resolve()
    # Smoke must never be confused with the committed final result folders.
    final_root=(ROOT/'experiments/numerical-research'/f'RQ-{rq}').resolve()
    if not output.is_relative_to((ROOT / 'data').resolve()) and not (
        args.condition and output.is_relative_to(final_root)
    ):
        parser.error('--out must be under data/; a condition may also write its own RQ result folder')
    plan = ROOT / 'tools/hocap_pnp_plan.json'
    try:
        rows = None if args.profile_check else conditions(rq, plan)
        selected=None
        settings=None
        if args.condition:
            selected=next((r for r in rows if r.key==args.condition),None)
            if selected is None:raise ValueError('unknown condition key')
            settings=json.loads(args.protocol.read_text())
            args.episode=selected.episode
            args.frames=int(settings['frames'])
            args.start_frame=int(settings.get('start_frame',0))
        if not args.profile_check:
            episode_ids = {row.episode for row in rows}
            if args.episode not in episode_ids:
                raise ValueError('episode not part of this RQ design')
        inputs = [plan]
        if args.profile_check:
            episode_ids = ([args.episode] if args.episode is not None else
                           [s['id'] for s in json.loads(plan.read_text())['sequences']])
            from .smoke import episode_path, input_paths
            for episode in episode_ids:
                inputs.extend(input_paths(episode_path(args.dataset.resolve(), episode), 1))
        if args.smoke or args.check_algorithms or args.condition:
            from .smoke import episode_path, input_paths
            ep = episode_path(args.dataset.resolve(), args.episode)
            if not ep.resolve().is_relative_to((ROOT / 'data').resolve()):
                raise ValueError('dataset must be inside project data/')
            inputs.extend(input_paths(ep, rq))
            if args.check_algorithms or args.condition:
                for name in ('rec.npz','raw/intrinsics.json','raw/extrinsics.json'):
                    path=ep/name
                    if path not in inputs:inputs.append(path)
                if rq==2:
                    if args.archives is None:raise ValueError('--archives required for RQ2 algorithm check')
                    inputs.append(args.archives.resolve()/f'{args.episode}.tar')
                if rq==3:
                    from .arm import asset_paths
                    inputs.extend(asset_paths([dict(selected.factors)['arm']] if selected else ['ur10','iiwa14']))
        if args.condition:
            inputs.append(args.protocol.resolve())
            if rq==3 and settings.get('rq3_schema')=='viki_rq3_v1':
                from .rq3_config import binding_paths, verify_environment
                verify_environment(settings)
                inputs.extend(binding_paths(settings,ROOT))
            if settings.get('manual_prompts'):inputs.append(Path(settings['manual_prompts']).resolve())
            if rq==2 and settings.get('m2_prompts'):
                inputs.append(Path(settings['m2_prompts']).resolve())
            for path in settings.get('segmentation_runs',{}).values():
                source=Path(path).resolve()
                inputs.append(source/'meta.json')
                inputs.extend(sorted((source/'semantic_cloud').glob('*.npz')))
            if selected.series=='2.1':
                inputs.append(ROOT/'models/reconstruction/sam2.1_hiera_small.pt')
        specification = dict(schema='viki_numerical_research_v1', rq=rq,
                             mode=('profile_check' if args.profile_check else (
                                 'condition' if args.condition else ('plan' if args.plan else (
                                 'algorithm_check' if args.check_algorithms else 'archive_diagnostic')))),
                             episode=None if (args.plan or (args.profile_check and args.episode is None)) else args.episode,
                             start_frame=None if args.plan else args.start_frame,
                             frames=None if args.plan else args.frames,
                             condition_key=args.condition)
        with run_store(output, specification, ROOT, inputs) as manifest:
            if manifest['attempts'][-1]['reused_outputs']:
                print(json.dumps(dict(output=str(output), mode=specification['mode'], status='reused')))
                return 0 if manifest.get('condition_status','complete')=='complete' else 3
            write_json(output / 'protocol.json', specification)
            if args.plan:
                records = [dict(key=r.key, **r.as_dict(), status='blocked',
                                reason=[PENDING[b] for b in r.requires]) for r in rows]
                write_csv(output / 'conditions.csv', records)
                write_json(output / 'summary.json', dict(mode='plan', requested=len(rows),
                           by_series=dict(Counter(r.series for r in rows)), computed=0,
                           blockers=PENDING))
            elif args.condition:
                from .execute import run,MissingInput
                from .algorithm_check import clean_json
                artifacts=output/'artifacts' if output.is_relative_to((ROOT/'data').resolve()) else (
                    ROOT/'data/numerical-research'/f'RQ-{rq}'/'artifacts'/manifest['run_key'])
                manifest['artifacts_path']=str(artifacts)
                try:
                    values=run(selected,ep,settings,artifacts,
                               args.archives.resolve() if args.archives else None)
                except MissingInput as exc:
                    values=[dict(status='blocked',reason=str(exc))]
                for value in values:
                    value.update(key=selected.key,series=selected.series,episode=args.episode,
                                 factors=dict(selected.factors),mode='condition')
                    value.setdefault('status','complete')
                write_csv(output/'results.csv',clean_json(values))
                write_csv(output/'failures.csv',[v for v in values if v['status']!='complete'])
                manifest['condition_status']='complete' if all(v['status']=='complete' for v in values) else 'blocked'
                write_json(output/'summary.json',dict(mode='condition',rows=len(values),condition_key=selected.key,
                           status=manifest['condition_status']))
                if not artifacts.is_relative_to(output):
                    from .storage import digest
                    manifest['artifact_outputs']={str(p.relative_to(ROOT)):digest(p)
                        for p in artifacts.rglob('*') if p.is_file() and not p.is_symlink()}
            elif args.profile_check:
                from .algorithm_check import clean_json
                from .hand import profile_check
                values=[]
                for episode in episode_ids:
                    values.append(profile_check(episode_path(args.dataset.resolve(), episode)))
                write_csv(output/'results.csv',clean_json(values))
                write_csv(output/'failures.csv',[])
                write_json(output/'summary.json',dict(mode='profile_check',rows=len(values),
                    max_abs_coordinate_mm=max((v['max_abs_coordinate_mm'] or 0) for v in values),
                    max_delta_mpjpe_mm=max((abs(v['delta_mpjpe_mm']) for v in values
                                            if v['delta_mpjpe_mm'] is not None),default=None)))
                manifest['condition_status']='complete'
            elif args.check_algorithms:
                from .algorithm_check import run
                passed=run(rq,ep,args.episode,args.start_frame,args.frames,output,
                           args.archives.resolve() if args.archives else None)
                if not passed:raise RuntimeError('algorithm checks have failed conditions; inspect results.csv')
            else:
                from .smoke import run
                started = time.monotonic()
                values, notes = run(ep, rq, args.start_frame, args.frames)
                for value in values:
                    value.update(episode=args.episode, rq=rq, status='complete', run_key=manifest['run_key'])
                write_csv(output / 'results.csv', values)
                write_csv(output / 'failures.csv', [])
                write_json(output / 'summary.json', dict(mode='archive_diagnostic', frames=args.frames,
                           rows=len(values), algorithm_conditions_computed=0,
                           seconds=time.monotonic()-started, notes=notes,
                           python=platform.python_version()))
            # Output integrity can be checked independently and on restart.
            from .storage import output_hashes
            manifest['outputs'] = output_hashes(output)
        status=manifest.get('condition_status','complete')
        print(json.dumps(dict(output=str(output), mode=specification['mode'], status=status)))
        return 0 if status=='complete' else 3
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
        print(f'RQ{rq}: {exc}', file=sys.stderr)
        return 2
