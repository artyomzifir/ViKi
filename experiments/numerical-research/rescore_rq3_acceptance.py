"""Recompute RQ3 D9 acceptance from saved checks without running IK.

Combines the original D9 matrix (non-C7) with the qp_tolerance=1e-7 C7 rerun and
applies the frozen mean-error acceptance policy. The C7 TL condition stays
explicitly reported as timeout/incomplete.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from research.rq3_config import ROOT, local_path
from research.storage import write_csv, write_json


def _load_result(checks_path, metrics_path):
    with np.load(checks_path, allow_pickle=False) as c:
        pe = np.asarray(c['position_mm'], float)
        ae = np.asarray(c['orientation_deg'], float)
        sv = np.asarray(c['source_valid'], bool)
        fk = np.asarray(c['kinematic_frame'], bool)
    metrics = json.loads(Path(metrics_path).read_text())
    valid_pe, valid_ae = pe[sv], ae[sv]
    mean_pos = float(valid_pe.mean()) if valid_pe.size else None
    mean_ori = float(valid_ae.mean()) if valid_ae.size else None
    median_pos = float(np.median(valid_pe)) if valid_pe.size else None
    median_ori = float(np.median(valid_ae)) if valid_ae.size else None
    coverage = float(metrics.get('source_coverage', 0.0))
    accuracy_pass = bool(sv.any() and coverage >= 1.0
                         and mean_pos is not None and mean_pos <= 30.0
                         and mean_ori is not None and mean_ori <= 20.0)
    accepted = bool(fk.all() and accuracy_pass and sv.all())
    return dict(mean_position_mm=mean_pos, median_position_mm=median_pos,
                mean_orientation_deg=mean_ori, median_orientation_deg=median_ori,
                position_rmse_mm=metrics.get('position_mm', {}).get('rmse'),
                orientation_rmse_deg=metrics.get('orientation_deg', {}).get('rmse'),
                jerk_rms=metrics.get('smoothness', {}).get('jerk_rms'),
                kinematic_valid=bool(metrics.get('kinematic_valid')),
                solver_converged=bool(metrics.get('solver_converged')),
                source_coverage=coverage,
                accuracy_pass_mean20=accuracy_pass,
                episode_accepted_mean20=accepted)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old-results', type=Path, default=ROOT / 'experiments/numerical-research/RQ-3/reports/d9-20261224-v1/results.csv')
    p.add_argument('--c7-index', type=Path, default=ROOT / 'data/numerical-research/RQ-3/c7-qp1e-7-v2/index.csv')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    old = list(csv.DictReader(args.old_results.open()))
    c7_index = {r['key']: r for r in csv.DictReader(args.c7_index.open()) if r['ablation'] == 'C7'}
    rows = []
    # New C7 outputs replace old C7 rows, including the TL condition.
    for key, request in c7_index.items():
        output = local_path(request['output'])
        manifest_path = output / 'manifest.json'
        if manifest_path.is_file() and json.loads(manifest_path.read_text()).get('condition_status') == 'complete':
            checks = output / 'artifacts' / 'checks.npz'
            metrics = output / 'artifacts' / 'metrics.json'
            data = _load_result(checks, metrics)
            status = 'complete'
        else:
            data = dict(mean_position_mm=None, median_position_mm=None,
                        mean_orientation_deg=None, median_orientation_deg=None,
                        position_rmse_mm=None, orientation_rmse_deg=None, jerk_rms=None,
                        kinematic_valid=None, solver_converged=None, source_coverage=None,
                        accuracy_pass_mean20=False, episode_accepted_mean20=False)
            status = 'timeout'
        rows.append(dict(key=key, episode=request['episode'], arm=request['arm'],
                         method=request['method'], ablation='C7', source=request['source'],
                         variant=request['variant'], status=status, **data))
    # Non-C7 rows come from the archived D9 matrix.
    for row in old:
        if row['ablation'] == 'C7':
            continue
        if row['status'] != 'complete' or not row.get('checks_path'):
            rows.append(dict(key=row['key'], episode=row['episode'], arm=row['arm'],
                             method=row['method'], ablation=row['ablation'], source=row['source'],
                             variant=row['variant'], status=row['status'],
                             mean_position_mm=None, median_position_mm=None,
                             mean_orientation_deg=None, median_orientation_deg=None,
                             position_rmse_mm=None, orientation_rmse_deg=None, jerk_rms=None,
                             kinematic_valid=None, solver_converged=None, source_coverage=None,
                             accuracy_pass_mean20=False, episode_accepted_mean20=False))
            continue
        checks = local_path(row['checks_path'])
        metrics = checks.parent / 'metrics.json'
        data = _load_result(checks, metrics)
        rows.append(dict(key=row['key'], episode=row['episode'], arm=row['arm'],
                         method=row['method'], ablation=row['ablation'], source=row['source'],
                         variant=row['variant'], status='complete', **data))
    rows.sort(key=lambda r: (r['episode'], r['arm'], r['method'], r['ablation']))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'rescored_conditions.csv', rows)
    # summaries by ablation, arm and method on complete rows; keep timeout count.
    def summarize(keyfn):
        groups = {}
        for r in rows:
            groups.setdefault(keyfn(r), []).append(r)
        result = []
        for key, values in sorted(groups.items()):
            ok = [v for v in values if v['status'] == 'complete']
            result.append(dict(**dict(zip(('ablation','arm','method'), key if isinstance(key, tuple) else (key, '',''))),
                requested=len(values), complete=len(ok),
                timeout=sum(v['status'] == 'timeout' for v in values),
                failed=sum(v['status'] not in ('complete','timeout') for v in values),
                accepted=sum(v['episode_accepted_mean20'] for v in ok),
                mean_position_mm=float(np.mean([v['mean_position_mm'] for v in ok])) if ok else None,
                mean_orientation_deg=float(np.mean([v['mean_orientation_deg'] for v in ok])) if ok else None))
        return result
    write_csv(out / 'summary_by_ablation.csv', summarize(lambda r: r['ablation']))
    write_csv(out / 'summary_by_arm_method.csv', summarize(lambda r: (r['ablation'], r['arm'], r['method'])))
    write_csv(out / 'summary_by_arm.csv', summarize(lambda r: (r['ablation'], r['arm'], '')))
    write_json(out / 'summary.json', dict(
        d9_conditions=len(rows), complete=sum(r['status'] == 'complete' for r in rows),
        timeout=sum(r['status'] == 'timeout' for r in rows),
        failed=sum(r['status'] not in ('complete', 'timeout') for r in rows),
        accepted_by_ablation={k['ablation']: k['accepted'] for k in summarize(lambda r: r['ablation'])},
        acceptance=dict(position_mean_mm=30.0, orientation_mean_deg=20.0,
                        minimum_source_coverage=1.0, note='mean per-frame errors; geometry all frames'),
        note='C7 TL condition kept as timeout; no IK executed'))
    print(json.dumps(dict(d9_conditions=len(rows), complete=sum(r['status'] == 'complete' for r in rows),
                          timeout=sum(r['status'] == 'timeout' for r in rows),
                          accepted_by_ablation={k['ablation']: k['accepted'] for k in summarize(lambda r: r['ablation'])})))


if __name__ == '__main__':
    main()
