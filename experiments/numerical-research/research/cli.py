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
    parser.add_argument('--episode', default=C5[0], help='exact pinned HO-Cap episode ID')
    parser.add_argument('--frames', type=int, default=8, help='smoke window size, 2 through 32')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/datasets/hocap_eightview')
    parser.add_argument('--out', type=Path, help='diagnostic directory under data/; defaults to a dedicated RQ directory')
    args = parser.parse_args(argv)
    if not 2 <= args.frames <= 32 or args.start_frame < 0:
        parser.error('smoke requires 2 <= frames <= 32 and start-frame >= 0')
    output = args.out or ROOT / 'data/numerical-research' / f'RQ-{rq}' / ('plan' if args.plan else f'smoke-{args.episode}-{args.start_frame}-{args.frames}')
    output = output.resolve()
    # Smoke must never be confused with the committed final result folders.
    if not output.is_relative_to((ROOT / 'data').resolve()):
        parser.error('--out must be under the project data/ directory')
    plan = ROOT / 'tools/hocap_pnp_plan.json'
    try:
        rows = conditions(rq, plan)
        episode_ids = {row.episode for row in rows}
        if args.episode not in episode_ids:
            raise ValueError('episode not part of this RQ design')
        inputs = [plan]
        if args.smoke:
            from .smoke import episode_path, input_paths
            ep = episode_path(args.dataset.resolve(), args.episode)
            if not ep.resolve().is_relative_to((ROOT / 'data').resolve()):
                raise ValueError('dataset must be inside project data/')
            inputs.extend(input_paths(ep, rq))
        specification = dict(schema='viki_numerical_research_v1', rq=rq,
                             mode='plan' if args.plan else 'archive_diagnostic',
                             episode=None if args.plan else args.episode,
                             start_frame=None if args.plan else args.start_frame,
                             frames=None if args.plan else args.frames)
        with run_store(output, specification, ROOT, inputs) as manifest:
            if manifest['attempts'][-1]['reused_outputs']:
                print(json.dumps(dict(output=str(output), mode=specification['mode'], status='reused')))
                return 0
            write_json(output / 'protocol.json', specification)
            if args.plan:
                records = [dict(key=r.key, **r.as_dict(), status='blocked',
                                reason=[PENDING[b] for b in r.requires]) for r in rows]
                write_csv(output / 'conditions.csv', records)
                write_json(output / 'summary.json', dict(mode='plan', requested=len(rows),
                           by_series=dict(Counter(r.series for r in rows)), computed=0,
                           blockers=PENDING))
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
            from .storage import digest
            manifest['outputs'] = {p.name: digest(p) for p in output.iterdir()
                                   if p.is_file() and p.name not in ('.lock', 'manifest.json')}
        print(json.dumps(dict(output=str(output), mode=specification['mode'], status='complete')))
        return 0
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f'RQ{rq}: {exc}', file=sys.stderr)
        return 2
