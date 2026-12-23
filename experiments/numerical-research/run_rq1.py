"""Run RQ1 condition protocols with a fixed-size local worker pool."""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def select_rows(path, series=None, episodes=None, limit=None):
    rows = list(csv.DictReader(Path(path).open()))
    wanted_series = {s.strip() for s in (series or []) for s in s.split(',') if s.strip()}
    wanted_episodes = {e.strip() for e in (episodes or []) for e in e.split(',') if e.strip()}
    if wanted_series:
        rows = [r for r in rows if r['series'] in wanted_series]
    if wanted_episodes:
        rows = [r for r in rows if r['episode'] in wanted_episodes]
    if limit is not None:
        rows = rows[:limit]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocols-dir', type=Path,
                        default='data/numerical-research/RQ-1/protocols')
    parser.add_argument('--index', type=Path, default=None)
    parser.add_argument('--series', action='append', help='repeat or pass comma-separated series')
    parser.add_argument('--episode', action='append', help='repeat or pass comma-separated episode IDs')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--out-root', type=Path,
                        default='experiments/numerical-research/RQ-1/conditions')
    parser.add_argument('--log-dir', type=Path,
                        default='data/numerical-research/RQ-1/logs')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    protocols_dir = args.protocols_dir if args.protocols_dir.is_absolute() else ROOT / args.protocols_dir
    index = args.index if args.index is not None else protocols_dir / 'index.csv'
    index = index if index.is_absolute() else ROOT / index
    out_root = args.out_root if args.out_root.is_absolute() else ROOT / args.out_root
    log_dir = args.log_dir if args.log_dir.is_absolute() else ROOT / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    rows = select_rows(index, args.series, args.episode, args.limit)
    if not rows:
        parser.error('no conditions selected')
    script = ROOT / 'experiments/numerical-research/RQ-1.py'
    def one(row):
        key = row['key']
        protocol = row['protocol']
        out = out_root / key
        started = time.monotonic()
        proc = subprocess.run([sys.executable, str(script), '--condition', key,
                               '--protocol', protocol, '--out', str(out)],
                              cwd=ROOT, capture_output=True, text=True)
        elapsed = time.monotonic() - started
        log = log_dir / f'{key}.log'
        log.write_text(f'$ {key}\nreturncode={proc.returncode}\n'
                       f'--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n')
        return dict(key=key, series=row['series'], episode=row['episode'],
                    status='complete' if proc.returncode == 0 else 'failed',
                    returncode=proc.returncode, seconds=elapsed,
                    log=str(log.relative_to(ROOT)) if log.is_relative_to(ROOT) else str(log))
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, row): row for row in rows}
        for future in as_completed(futures):
            record = future.result()
            results.append(record)
            print(f"{record['status']:8s} {record['series']} {record['key'][:12]} "
                  f"{record['seconds']:.1f}s {record['episode']}", flush=True)
    results.sort(key=lambda r: (r['series'], r['key']))
    failures = [r for r in results if r['status'] != 'complete']
    summary = dict(requested=len(rows), completed=len(results) - len(failures),
                   failed=len(failures), workers=args.workers,
                   failures=failures, results=results)
    summary_path = log_dir.parent / 'run-summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(f"completed={summary['completed']} failed={summary['failed']} "
          f"(summary: {summary_path})", flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
