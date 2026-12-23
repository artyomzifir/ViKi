"""Atomic, locked diagnostic runs with immutable input fingerprints."""
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from .design import canonical


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest_stream(stream)


def _digest_stream(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if Path(temp).exists():
            Path(temp).unlink()


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    import io
    out = io.StringIO()
    names = sorted(set().union(*(row.keys() for row in rows))) if rows else ['key', 'status', 'reason']
    writer = csv.DictWriter(out, fieldnames=names)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: canonical(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
    atomic_text(path, out.getvalue())


def code_fingerprint(root):
    # Include dirty code content. Git SHA alone cannot identify uncommitted changes.
    paths = sorted([*root.glob('viki/**/*.py'), *root.glob('experiments/numerical-research/**/*.py')])
    h = hashlib.sha256()
    for path in paths:
        h.update(path.relative_to(root).as_posix().encode() + b'\0' + bytes.fromhex(digest(path)))
    return h.hexdigest()


def output_hashes(output):
    return {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*'))
            if p.is_file() and not p.is_symlink() and p.name not in ('.lock', 'manifest.json')}


@contextmanager
def run_store(output, specification, root, inputs):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'another process owns {output}') from None
        binding = dict(specification=specification, code_sha256=code_fingerprint(root),
                       inputs={str(p.relative_to(root) if p.is_relative_to(root) else p): digest(p) for p in inputs})
        key = hashlib.sha256(canonical(binding).encode()).hexdigest()
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            if previous.get('run_key') != key:
                raise ValueError('output belongs to different code, inputs or options; select another --out')
            manifest = previous
            for name, sha in manifest.get('outputs', {}).items():
                target = (output / name).resolve()
                if not target.is_relative_to(output.resolve()) or not target.is_file() or digest(target) != sha:
                    raise ValueError('saved output integrity check failed; select another --out')
            for name,sha in manifest.get('artifact_outputs',{}).items():
                target=(root/name).resolve()
                if not target.is_relative_to((root/'data').resolve()) or not target.is_file() or digest(target)!=sha:
                    raise ValueError('saved artifact integrity check failed; select another --out')
        else:
            manifest = dict(binding, run_key=key, status='pending', attempts=[])
        reusable = manifest['status'] == 'complete' and bool(manifest.get('outputs'))
        attempt = {'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
                   'reused_outputs': reusable}
        manifest['attempts'].append(attempt)
        manifest['status'] = 'running'
        try:
            manifest['git_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except subprocess.CalledProcessError:
            manifest['git_sha'] = None
        write_json(manifest_path, manifest)
        try:
            yield manifest
            # Verify source files still match after computation.
            if any(digest(root / p) != sha for p, sha in binding['inputs'].items()):
                raise ValueError('source inputs changed during run')
        except BaseException as exc:
            manifest['status'] = attempt['status'] = 'failed'
            attempt['reason'] = f'{type(exc).__name__}: {exc}'
            write_json(output / 'run_failure.json', dict(key=key, status='failed', reason=attempt['reason']))
            if not (output / 'failures.csv').exists():
                write_csv(output / 'failures.csv', [dict(key=key, status='failed', reason=attempt['reason'])])
            raise
        else:
            manifest['status'] = attempt['status'] = 'complete'
        finally:
            attempt['finished_utc'] = datetime.now(timezone.utc).isoformat()
            write_json(manifest_path, manifest)
