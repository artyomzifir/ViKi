"""RQ3 aggregation and D9-only selection. Never calls an IK solver."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .design import canonical, conditions
from .rq3_config import ROOT, binding_paths, local_path, split
from .storage import digest, write_csv, write_json


METRICS = dict(position_rmse_mm=('position_mm', 'rmse'),
               orientation_rmse_deg=('orientation_deg', 'rmse'),
               jerk_rms=('smoothness', 'jerk_rms'), solve_seconds=('solver', 'solve_seconds'))


def metric(row, name):
    value = row
    for part in METRICS.get(name, (name,)):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def checked_result(directory, root=ROOT):
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete' or manifest.get('condition_status') != 'complete':
        raise ValueError('computation not complete')
    for name, sha in manifest.get('outputs', {}).items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path) != sha:
            raise ValueError('result integrity mismatch')
    for name, sha in manifest.get('artifact_outputs', {}).items():
        if digest(local_path(name, root)) != sha:
            raise ValueError('artifact integrity mismatch')
    artifacts = local_path(manifest['artifacts_path'], root)
    row = json.loads((artifacts / 'metrics.json').read_text())
    binding_paths(row['full_protocol'], root)
    row.update(code_sha256=manifest['code_sha256'], manifest_sha256=digest(manifest_path),
               manifest_path=str(manifest_path), checks_path=str(artifacts / 'checks.npz'))
    return row


def collect(index, root=ROOT):
    result = []
    for request in index:
        row = dict(request=request, status='missing', reason='no complete result')
        try:
            computed = checked_result(local_path(request['output'], root), root)
            if computed['full_protocol']['episode'] != request['episode']:
                raise ValueError('episode mismatch')
            protocol = local_path(request['protocol'], root)
            if digest(protocol) != request['protocol_sha256']:
                raise ValueError('index protocol mismatch')
            if json.loads(protocol.read_text()) != computed['full_protocol']:
                raise ValueError('result uses another protocol')
            row.update(computed, status='complete', reason='')
        except (OSError, ValueError, KeyError) as exc:
            row.update(status='missing' if isinstance(exc, FileNotFoundError) else 'failed', reason=str(exc))
        result.append(row)
    return result


def participant_values(rows, name):
    # First average within episode (e.g. both robots), then within participant.
    episodes = defaultdict(list)
    for row in rows:
        value = metric(row, name)
        if value is not None and np.isfinite(value):
            episodes[row['request']['episode']].append(float(value))
    participants = defaultdict(list)
    for episode, values in episodes.items():
        participants[episode.split('-')[0]].append(float(np.mean(values)))
    return {p: float(np.mean(v)) for p, v in participants.items()}


def interval(rows, name, repetitions=10000, seed=2026):
    values = participant_values(rows, name)
    v = np.asarray(list(values.values()))
    if not len(v):
        return dict(mean=None, low=None, high=None, participants=0, participant_values=values)
    rng = np.random.default_rng(seed)
    samples = v[rng.integers(0, len(v), size=(repetitions, len(v)))].mean(1)
    return dict(mean=float(v.mean()), low=float(np.percentile(samples, 2.5)) if len(v) > 1 else None,
                high=float(np.percentile(samples, 97.5)) if len(v) > 1 else None,
                participants=len(v), participant_values=values)


def aggregate(records, repetitions=10000):
    groups = defaultdict(list)
    for row in records:
        r = row['request']
        for subset in ('H28', r['split']):
            groups[(subset, r['series'], r['arm'], r['method'], r.get('ablation', ''),
                    r['source'], r['variant'])].append(row)
    output = []
    for key, group in sorted(groups.items()):
        subset, series, robot, method, ablation, source, variant = key
        done = [r for r in group if r['status'] == 'complete']
        summary = dict(subset=subset, series=series, arm=robot, method=method, ablation=ablation,
                       source=source, variant=variant, requested=len(group), completed=len(done),
                       failed=sum(r['status'] == 'failed' for r in group),
                       missing=sum(r['status'] == 'missing' for r in group),
                       accepted=sum(bool(r['episode_accepted']) for r in done),
                       accepted_over_requested=sum(bool(r['episode_accepted']) for r in done) / len(group),
                       inference_unit='participant clustered; episode means',
                       orientation_rmse_deg=interval(done, 'orientation_rmse_deg', repetitions),
                       position_rmse_mm=interval(done, 'position_rmse_mm', repetitions))
        for name in ('jerk_rms', 'solve_seconds', 'episode_accepted', 'source_coverage'):
            summary[name] = interval(done, name, repetitions)
        # A failed/missing requested calculation cannot disappear from acceptance CI.
        acceptance_rows = [dict(request=r['request'], episode_accepted=bool(
            r['status']=='complete' and r['episode_accepted'])) for r in group]
        summary['episode_accepted'] = interval(acceptance_rows, 'episode_accepted', repetitions)
        output.append(summary)
    return output


def select_d9(records, root=ROOT):
    expected = [r for r in conditions(3, root / 'tools/hocap_pnp_plan.json')
                if r.series == '3.1-3.3' and split(r.episode) == 'D9']
    expected_keys = {r.key for r in expected}
    # Do not even inspect E19 payloads when making the selection.
    d9 = [r for r in records if r['request']['key'] in expected_keys and r['request']['variant'] == 'native']
    available = {r['request']['key']: r for r in d9 if r['status'] == 'complete' and not r['diagnostic_window']}
    base = dict(schema='viki_rq3_selection_v1', expected=len(expected), available=len(available),
                episodes=sorted({r.episode for r in expected}), split='D9', E19_used=False)
    if set(available) != expected_keys or len(d9) != len(expected):
        return base | dict(status='incomplete', reason='requires every full-length D9 matrix condition (468)')
    rows = list(available.values())
    policies = {canonical(r['full_protocol']['selection_policy']) for r in rows}
    codes = {r['code_sha256'] for r in rows}
    acceptance = {canonical(r['full_protocol']['acceptance']) for r in rows}
    placements = {canonical({k: r['full_protocol'][k] for k in ('bases', 'tracking_frames', 'placement_status')}) for r in rows}
    geometries = {canonical({k:v for k,v in r['full_protocol']['bindings'].items() if k.startswith('models/')}) for r in rows}
    if len(policies) != 1 or len(codes) != 1 or len(acceptance) != 1 or len(placements) != 1 or len(geometries) != 1:
        return base | dict(status='incompatible', reason='mixed code, models, thresholds, placement or selection policy')
    for episode in {r.episode for r in expected}:
        signatures = {canonical({k:r['full_protocol'].get(k) for k in ('perception','frames','start_frame','confidence_policy')})
                      for r in rows if r['request']['episode']==episode}
        if len(signatures)!=1:
            return base | dict(status='incompatible', reason='mixed perception inputs/windows within an episode')
    policy = json.loads(next(iter(policies)))
    if not policy['equal_robot_weight'] or policy['order'] != ['episode_accepted','position_rmse_mm','orientation_rmse_deg','jerk_rms','solve_seconds','ID']:
        raise ValueError('unsupported selection policy')
    if policy['status'] != 'frozen' or json.loads(next(iter(acceptance)))['status'] != 'frozen' or any(
            r['full_protocol']['placement_status'] != 'frozen' for r in rows):
        return base | dict(status='unfrozen', reason='freeze candidate protocol before final D9 selection')

    def ranking(robot=None):
        grouped = defaultdict(list)
        for row in rows:
            if robot is None or row['arm'] == robot:
                grouped[row['method'], row['ablation']].append(row)
        ranked = []
        for (method, ablation), values in grouped.items():
            # Equal robots within each episode, then equal participants.
            item = dict(method=method, ablation=ablation,
                        feasible=all(r['episode_accepted'] for r in values))
            for name in policy['order'][:-1]:
                vals = list(participant_values(values, name).values())
                item[name] = float(np.mean(vals)) if vals else None
            ranked.append(item)
        def key(item):
            result = []
            for name in policy['order'][:-1]:
                value = item[name]
                quant = policy['tie_quantization'][name]
                score = np.inf if value is None else round(value / quant)
                result.append(-score if name == 'episode_accepted' else score)
            return (*result, item['method'], item['ablation'])
        return sorted(ranked, key=key)

    common, ur10 = ranking(), ranking('ur10')
    feasible = next((r for r in common if r['feasible']), None)
    ur_feasible = next((r for r in ur10 if r['feasible']), None)
    return base | dict(status='selected' if feasible else 'diagnostic_only', common=feasible,
        ur10=ur_feasible, ranking=common, ur10_ranking=ur10, policy=policy,
        code_sha256=next(iter(codes)), acceptance=json.loads(next(iter(acceptance))),
        placement=json.loads(next(iter(placements))), assets=json.loads(next(iter(geometries))),
        input_manifests={r['request']['key']: r['manifest_sha256'] for r in rows})


def paired(records):
    """Per-episode deltas, with missing pairs retained explicitly."""
    lookup = {(r['request']['episode'], r['request']['arm'], r['request']['method'],
               r['request'].get('ablation', ''), r['request']['source'], r['request']['variant']): r for r in records}
    output = []
    for row in records:
        r = row['request']
        other = None
        if r['series'] == '3.1-3.3' and r.get('ablation') != 'C0':
            other = lookup.get((r['episode'], r['arm'], r['method'], 'C0', r['source'], r['variant']))
            kind = '3.3 ablation minus C0'
        elif r['series'] == '3.4' and r['source'] == 'P2':
            other = lookup.get((r['episode'], r['arm'], r['method'], '', 'P1', r['variant']))
            kind = '3.4 P2 minus P1'
        else:
            continue
        delta = dict(episode=r['episode'], arm=r['arm'], method=r['method'],
                     ablation=r.get('ablation', ''), variant=r['variant'], comparison=kind,
                     status='complete' if other and row['status'] == other['status'] == 'complete' else 'missing_pair')
        if delta['status'] == 'complete':
            if r['series'] == '3.4':
                for name in ('position_mm', 'orientation_deg'):
                    a, b = row['paired_reference'][name]['rmse'], other['paired_reference'][name]['rmse']
                    delta['paired_reference_' + name] = a - b if a is not None and b is not None else None
            for name in METRICS:
                a, b = metric(row, name), metric(other, name)
                delta[name] = a - b if a is not None and b is not None else None
        output.append(delta)
    return output


def paired_summary(pairs, repetitions):
    groups = defaultdict(list)
    for row in pairs:
        for subset in ('H28', split(row['episode'])):
            key = (subset, row['arm'], row['method'], row['ablation'], row['variant'], row['comparison'])
            groups[key].append(row)
    output = []
    for key, rows in sorted(groups.items()):
        subset, robot, method, ablation, variant, comparison = key
        complete = [r | dict(request=dict(episode=r['episode'])) for r in rows if r['status']=='complete']
        item = dict(subset=subset, arm=robot, method=method, ablation=ablation, variant=variant,
                    comparison=comparison, requested_pairs=len(rows), complete_pairs=len(complete))
        for name in (*METRICS, 'paired_reference_position_mm', 'paired_reference_orientation_deg'):
            # Paired rows contain scalar differences, not the nested single-condition metrics.
            sample = [dict(request=r['request'], difference=r.get(name)) for r in complete]
            item[name] = interval(sample, 'difference', repetitions)
        output.append(item)
    return output


def figures(records, paired_rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    done = [r for r in records if r['status'] == 'complete']
    if not done:
        return
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for robot, marker in [('ur10', 'o'), ('iiwa14', '^')]:
        rows = [r for r in done if r['arm'] == robot and metric(r, 'jerk_rms') is not None]
        ax.scatter([metric(r, 'jerk_rms') for r in rows], [metric(r, 'position_rmse_mm') for r in rows],
                   marker=marker, label=robot, alpha=.65)
    ax.set(xlabel='Joint jerk RMS [rad/s³]', ylabel='Own-target position RMSE [mm]')
    ax.legend(); fig.tight_layout()
    fig.savefig(out / 'accuracy-smoothness.png', dpi=160); fig.savefig(out / 'accuracy-smoothness.pdf'); plt.close(fig)
    ids = sorted({r['request']['episode'] for r in records})
    variants = sorted({(r['request']['arm'], r['request']['method'], r['request'].get('ablation', ''),
                       r['request']['source'], r['request']['variant']) for r in records})
    values = np.full((len(ids), len(variants)), np.nan)
    for r in done:
        request = r['request']
        col = variants.index((request['arm'], request['method'], request.get('ablation', ''), request['source'], request['variant']))
        values[ids.index(request['episode']), col] = float(r['episode_accepted'])
    fig, ax = plt.subplots(figsize=(max(8, len(variants) * .22), max(3, len(ids) * .2)))
    ax.imshow(values, vmin=0, vmax=1, cmap='RdYlGn', aspect='auto')
    ax.set_xticks(range(len(variants)), ['/'.join(v) for v in variants], rotation=90, fontsize=6)
    ax.set_yticks(range(len(ids)), ids, fontsize=6)
    ax.set_title('Episode acceptance; blank = incomplete. Discrete commands only.')
    fig.tight_layout(); fig.savefig(out / 'acceptance.png', dpi=160); plt.close(fig)
    for label, field in [('own-target','position_rmse_mm'), ('reference-common','paired_reference_position_mm')]:
        pairs = [r for r in paired_rows if r['status'] == 'complete' and r.get(field) is not None]
        if not pairs:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(range(len(pairs)), [r[field] for r in pairs])
        ax.axhline(0, color='black', linewidth=.6)
        ax.set(xlabel='Episode/arm comparison', ylabel=f'Paired {label} RMSE difference [mm]')
        fig.tight_layout(); fig.savefig(out / f'paired-{label}.png', dpi=160); plt.close(fig)


def report(index_paths, out, *, repetitions=10000, root=ROOT):
    requests = []
    for path in index_paths:
        with Path(path).open() as stream:
            requests.extend(csv.DictReader(stream))
    if len({r['request_id'] for r in requests}) != len(requests):
        raise ValueError('duplicate request IDs across report indexes')
    records = collect(requests, root)
    out = Path(out).resolve()
    if not (out.is_relative_to((root/'data').resolve()) or
            out.is_relative_to((root/'experiments/numerical-research/RQ-3').resolve())):
        raise ValueError('report must stay under data/ or RQ-3/')
    if out.exists():
        raise ValueError('report directory exists; choose a fresh version')
    out.mkdir(parents=True, exist_ok=True)
    flat = []
    for r in records:
        row = dict(r['request'], status=r['status'], reason=r['reason'])
        if r['status'] == 'complete':
            row.update({k:v for k,v in r.items() if k not in ('request','full_protocol','manifest_path','checks_path')})
            row.update({name: metric(r, name) for name in (*METRICS, 'episode_accepted', 'source_coverage', 'kinematic_valid', 'solver_converged')})
            row.update(position=r['position_mm'], orientation=r['orientation_deg'],
                       q_raw_sha256=r['solver']['q_raw_sha256'], cache_key=r['solver']['cache_key'],
                       cache_reused=r['solver']['cache_reused'])
        flat.append(row)
    write_csv(out / 'results.csv', flat)
    write_csv(out / 'failures.csv', [r for r in flat if r['status'] != 'complete'])
    summaries = aggregate(records, repetitions)
    pairs = paired(records)
    pair_summaries = paired_summary(pairs, repetitions)
    write_csv(out / 'paired.csv', pairs)
    write_csv(out / 'tables/3.1.csv', [r for r in summaries if r['series'] == '3.1-3.3'])
    write_csv(out / 'tables/3.2.csv', [r for r in summaries if r['series'] == '3.1-3.3' and r['ablation'] == 'C0'])
    write_csv(out / 'tables/3.3.csv', [r for r in pairs if r['comparison'].startswith('3.3')])
    write_csv(out / 'tables/3.4.csv', [r for r in summaries if r['series'] == '3.4'])
    write_csv(out / 'tables/3.3-paired-summary.csv', [r for r in pair_summaries if r['comparison'].startswith('3.3')])
    write_csv(out / 'tables/3.4-paired-summary.csv', [r for r in pair_summaries if r['comparison'].startswith('3.4')])
    tex = [r'\begin{tabular}{llllrr}', r'Split & Arm & Method & Ablation & Complete/requested & Accepted \\']
    for r in summaries:
        if r['series']=='3.1-3.3' and r['ablation']=='C0':
            cells = [r['subset'], r['arm'], r['method'], r['ablation'],
                     f"{r['completed']}/{r['requested']}", str(r['accepted'])]
            tex.append(' & '.join(cells) + r' \\')
    tex.append(r'\end{tabular}')
    from .storage import atomic_text
    atomic_text(out/'tables/3.2.tex', '\n'.join(tex)+'\n')
    selection = select_d9(records, root)
    write_json(out / 'selection.json', selection)
    write_json(out / 'summary.json', dict(requested=len(records), complete=sum(r['status'] == 'complete' for r in records),
        diagnostic_windows=sum(r.get('diagnostic_window', False) for r in records),
        selection_status=selection['status'], aggregation=summaries, paired_effects=pair_summaries,
        bootstrap=dict(unit='participant cluster after episode averaging', seed=2026, repetitions=repetitions),
        p95_policy='per-episode P95 in results; never averaged as a pooled P95',
        geometry_assumption='table z=0; discrete commands; no between-frame guarantee',
        interpretation='H28 descriptive; E19 was used in historical placement geometry summary'))
    figures(records, pairs, out / 'figures')
    from .storage import code_fingerprint, output_hashes
    write_json(out/'manifest.json',dict(schema='viki_rq3_report_v1', IK_executed=False,
        code_sha256=code_fingerprint(root), indexes={str(p):digest(p) for p in index_paths},
        source_manifests={r['request']['request_id']:r['manifest_sha256'] for r in records if r['status']=='complete'},
        outputs=output_hashes(out)))
    return dict(requested=len(records), complete=sum(r['status'] == 'complete' for r in records), selection=selection['status'])
