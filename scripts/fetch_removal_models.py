"""Download pinned local removal models and verify Hugging Face LFS hashes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import requests

ROOT = Path('models/reconstruction/removal')
MODELS = {
    'flux': ('black-forest-labs/FLUX.2-klein-base-4B', 'a3b4f4849157f664bdbc776fd7453c2783562f4d'),
    'lora': ('fal/flux-2-klein-4B-object-remove-lora', '0e3f58790356bf1319b263fc56b333c294b42ff7'),
    'migan': ('andraniksargsyan/migan', '406830d0fa60666da0071c342ad2fbc8f30c5c64'),
}


def selected(kind, name):
    if kind == 'flux':
        return name in {'LICENSE.md', 'README.md', 'model_index.json'} or name.startswith(('text_encoder/', 'transformer/', 'vae/', 'scheduler/', 'tokenizer/'))
    if kind == 'lora':
        return name in {'README.md', 'kDEkt5q7tDLKOpQJIVMPx_pytorch_lora_weights_comfy_converted.safetensors'}
    return name in {'README.md', 'LICENSE', 'migan_pipeline_v2.onnx'}


def download(item):
    kind, repo, revision, row = item
    name = row['rfilename']
    path = ROOT / kind / name
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = row.get('lfs', {}).get('sha256')
    size = row.get('size')
    if path.exists() and (size is None or path.stat().st_size == size):
        actual = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else digest(path)
        if expected is None or actual == expected:
            return {'path': str(path), 'sha256': actual, 'bytes': path.stat().st_size}
    temp = path.with_suffix(path.suffix + '.download')
    for attempt in range(3):
        try:
            response = requests.get(f'https://huggingface.co/{repo}/resolve/{revision}/{name}',
                                    params={'download': 'true', 'viki_retry': attempt}, stream=True, timeout=(30, 180))
            response.raise_for_status()
            sha = hashlib.sha256()
            with temp.open('wb') as stream:
                for block in response.iter_content(4 * 1024 * 1024):
                    stream.write(block)
                    sha.update(block)
            if expected and sha.hexdigest() != expected:
                raise ValueError(f'checksum mismatch: {repo}/{name}')
            if size and temp.stat().st_size != size:
                raise ValueError(f'size mismatch: {repo}/{name}')
            temp.replace(path)
            print(json.dumps({'downloaded': name, 'bytes': path.stat().st_size}), flush=True)
            return {'path': str(path), 'sha256': sha.hexdigest(), 'bytes': path.stat().st_size}
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    inputs = []
    for kind, (repo, revision) in MODELS.items():
        response = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=60)
        response.raise_for_status()
        rows = [r for r in response.json()['siblings'] if selected(kind, r['rfilename'])]
        total = sum(r.get('size', 0) for r in rows)
        print(json.dumps({'model': kind, 'bytes': total, 'files': len(rows)}), flush=True)
        inputs.extend((kind, repo, revision, r) for r in rows)
    with ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(download, inputs))
    (ROOT / 'downloads.json').write_text(json.dumps({'revisions': MODELS, 'files': files}, indent=2) + '\n')


if __name__ == '__main__':
    main()
