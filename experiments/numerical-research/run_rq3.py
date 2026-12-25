"""RQ3 resumable runner. Default is dry planning; --execute is mandatory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

from research.rq3_config import ROOT, binding_paths, local_path, verify_environment
from research.storage import digest, write_csv, write_json


def groups(rows):
    """Keep B1/B2 consumers of one cache entry on the same worker."""
    result = {}
    for row in rows:
        method = 'sequential_pair' if row['method'] in ('B1', 'B2') else row['method']
        key = (row.get('combo_id', ''), row['episode'], row['arm'], method,
               row.get('ablation', ''), row.get('source', ''), row['variant'])
        result.setdefault(key, []).append(row)
    return [sorted(g, key=lambda r: r['method']) for g in result.values()]


def preflight(row, root=ROOT):
    protocol = local_path(row['protocol'], root)
    if digest(protocol) != row['protocol_sha256']:
        raise ValueError('protocol fingerprint differs from index')
    settings = json.loads(protocol.read_text())
    verify_environment(settings)
    binding_paths(settings, root)
    if row['split'] == 'E19' and (settings['placement_status'] != 'frozen' or
                                  settings['acceptance']['status'] != 'frozen'):
        raise ValueError('E19 blocked until placement and acceptance are frozen')
    return settings


def run_group(rows, dataset, root=ROOT):
    records = []
    for row in rows:
        started = time.monotonic()
        output = local_path(row['output'], root)
        try:
            preflight(row, root)
            manifest_path = output / 'manifest.json'
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text())
                if manifest.get('status') == 'complete' and manifest.get('condition_status') == 'complete':
                    record = dict(request_id=row['request_id'], key=row['key'], status='complete',
                                  seconds=0.0, reason='reused')
                    if row.get('combo_id'):
                        record['combo_id'] = row['combo_id']
                    records.append(record)
                    continue
            log = output.parent / 'logs' / (row['request_id'] + '.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(root / 'experiments/numerical-research/RQ-3.py'),
                '--condition', row['key'], '--protocol', str(local_path(row['protocol'], root)),
                '--out', str(output), '--dataset', str(dataset)]
            with log.open('w') as stream:
                code = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT).returncode
            status = 'complete' if code == 0 else 'blocked' if code == 3 else 'failed'
            reason = '' if code == 0 else f'exit {code}; see {log}'
        except (ValueError, KeyError, OSError) as exc:
            status, reason = 'blocked', str(exc)
        record = dict(request_id=row['request_id'], key=row['key'], status=status,
                      seconds=time.monotonic() - started, reason=reason)
        if row.get('combo_id'):
            record['combo_id'] = row['combo_id']
        records.append(record)
    return records


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=ROOT / 'data/datasets/hocap_eightview')
    p.add_argument('--subset', choices=['D9', 'E19', 'H28'], default='D9')
    p.add_argument('--episode', action='append')
    p.add_argument('--method', action='append')
    p.add_argument('--ablation', action='append')
    p.add_argument('--limit', type=int)
    p.add_argument('--workers', type=int, default=10, help='parallel condition groups (default: 10)')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if args.workers < 1 or args.workers > 10 or args.limit is not None and args.limit < 1:
        p.error('workers must be 1–10 and limit positive')
    with args.index.open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if (args.subset == 'H28' or r['split'] == args.subset)
                and (not args.episode or r['episode'] in args.episode)
                and (not args.method or r['method'] in args.method)
                and (not args.ablation or r.get('ablation') in args.ablation)]
    if args.limit:
        rows = rows[:args.limit]
    work = groups(rows)
    print(json.dumps(dict(requests=len(rows), groups=len(work), execute=args.execute,
                          workers=args.workers, index=str(args.index))))
    if not args.execute:
        return 0
    if not rows:
        p.error('no matching requests')
    records = []
    # Executor.map yields in index order; each independent group has its own cache lock.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for completed in pool.map(lambda g: run_group(g, args.dataset.resolve()), work):
            records.extend(completed)
            write_csv(args.index.parent / 'runner-results.csv', records)
            print(json.dumps(completed), flush=True)
    write_json(args.index.parent / 'runner-summary.json', dict(requested=len(rows),
        complete=sum(r['status'] == 'complete' for r in records),
        failed=sum(r['status'] == 'failed' for r in records),
        blocked=sum(r['status'] == 'blocked' for r in records)))
    return 0 if all(r['status'] == 'complete' for r in records) else 2


if __name__ == '__main__':
    raise SystemExit(main())
