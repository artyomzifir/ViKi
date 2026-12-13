"""Metric definitions and orchestrators for saved-scene backend comparisons.

The metric helpers are pure numpy/OpenCV; GPU rendering and training are
imported lazily inside the orchestrators so ``import viki.benchmark`` never
loads Torch.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np


def workspace_mask(ep, frame):
    with np.load(ep.cln_npz) as a:
        wrist = a['hand_fit_positions']
    low = wrist[:, :2].min(0) - .2
    high = wrist[:, :2].max(0) + .2
    corners = np.array([[low[0], low[1], 0], [high[0], low[1], 0],
                        [high[0], high[1], 0], [low[0], high[1], 0]])
    points = (corners - frame.T_world_camera[:3, 3]) @ frame.T_world_camera[:3, :3]
    pixels = points @ frame.K.T
    pixels = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int32)
    mask = np.zeros(frame.depth_m.shape, np.uint8)
    cv2.fillConvexPoly(mask, pixels, 1)
    return mask.astype(bool)


def stats():
    return dict(rgb_error=0., rgb_count=0, depth_error=0., depth_count=0,
                covered_depth_error=0., covered_depth_count=0, covered_rgb_count=0,
                common_depth_error=0., common_depth_count=0)


def score(prediction, frame, rgb_mask, depth_mask, common, totals):
    rgb, z, alpha = prediction
    rgb_error = np.square(rgb - frame.rgb.astype(np.float32) / 255).sum(-1)
    z_error = np.square(z - np.nan_to_num(frame.depth_m, nan=0.))
    covered = alpha > .5
    totals['rgb_error'] += float(rgb_error[rgb_mask].sum())
    totals['rgb_count'] += int(rgb_mask.sum())
    totals['covered_rgb_count'] += int((covered & rgb_mask).sum())
    totals['depth_error'] += float(z_error[depth_mask].sum())
    totals['depth_count'] += int(depth_mask.sum())
    totals['covered_depth_error'] += float(z_error[depth_mask & covered].sum())
    totals['covered_depth_count'] += int((depth_mask & covered).sum())
    totals['common_depth_error'] += float(z_error[depth_mask & common].sum())
    totals['common_depth_count'] += int((depth_mask & common).sum())


def metrics(totals, frames, pixels):
    def rmse(error, count):
        return float(np.sqrt(error / count)) if count else None
    n = totals['rgb_count']
    return {'psnr_db': float(-10 * np.log10(max(totals['rgb_error'] / (3 * n), 1e-12))) if n else None,
            'rgb_evaluated_fraction': n / (frames * pixels),
            'alpha_coverage': totals['covered_rgb_count'] / n if n else None,
            'depth_rmse_m': rmse(totals['depth_error'], totals['depth_count']),
            'evaluated_depth_fraction': totals['depth_count'] / (frames * pixels),
            'depth_covered_rmse_m': rmse(totals['covered_depth_error'], totals['covered_depth_count']),
            'depth_covered_fraction': totals['covered_depth_count'] / (frames * pixels),
            'depth_common_rmse_m': rmse(totals['common_depth_error'], totals['common_depth_count']),
            'depth_common_fraction': totals['common_depth_count'] / (frames * pixels)}


def _run_scene_backend_comparison(out: Path, root: Path, experiment: Path) -> None:
    import torch

    from viki.contracts import Episode
    from viki.perception import RecordedSceneReader
    from viki.reconstruction import (
        recover_compile_lock,
        render_gaussian_model,
    )
    from viki.runs import atomic_json, artifact, file_hash

    split = json.loads((root / 'split.json').read_text())
    ep = Episode(Path(split['episode']))
    evaluation = json.loads((experiment / '2dgs/evaluated.json').read_text())
    evaluated = Path(evaluation['path'])
    surface = json.loads((experiment / 'tsdf/surface.json').read_text())
    first = json.loads((root / 'trained_result.json').read_text())
    trained = json.loads((experiment / '2dgs/trained.json').read_text())
    inputs = [ep.cln_npz, evaluated / 'evaluation.json', evaluated / 'masks',
              Path(surface['path']) / 'surface.ply', Path(surface['path']) / 'renders',
              Path(first['path']) / 'model.npz', Path(trained['path']) / 'model.npz']
    alternatives = {}
    for name in ('tsdf_stride30', 'tsdf_filtered', 'tsdf_filtered_full'):
        path = experiment / name / 'surface.json'
        if path.is_file():
            value = json.loads(path.read_text())
            alternatives[name] = value
            inputs += [Path(value['path']) / 'surface.ply', Path(value['path']) / 'renders']
    fingerprints = [artifact(ep, p) for p in inputs]
    camera = split['heldout_camera']
    recover_compile_lock()
    out.mkdir(parents=True, exist_ok=True)
    with RecordedSceneReader(Episode(Path(split['evaluation_episode']))) as reader:
        first_frame = reader.read(camera, 0, max_width=640)
        K = torch.tensor(first_frame.K, dtype=torch.float32, device='cuda')
        V = torch.tensor(np.linalg.inv(first_frame.T_world_camera), dtype=torch.float32, device='cuda')
        h, w = first_frame.depth_m.shape
        with np.load(Path(first['path']) / 'model.npz') as a:
            model = {k: torch.tensor(a[k], device='cuda') for k in a.files}
        with torch.inference_mode():
            rgb, alpha, _ = render_gaussian_model(model, K, V, w, h)
        rendered = rgb[0].cpu().numpy()
        predictions = {'3dgs': (rendered[..., :3], rendered[..., 3], alpha[0, ..., 0].cpu().numpy())}
        for name, path in [('2dgs', evaluated / f'previews/{camera}-render.npz'),
                           ('tsdf', Path(surface['path']) / f'renders/{camera}.npz')]:
            with np.load(path) as a:
                predictions[name] = (a['rgb'], a['depth'], a['alpha'])
        for name, value in alternatives.items():
            with np.load(Path(value['path']) / f'renders/{camera}.npz') as a:
                predictions[name] = (a['rgb'], a['depth'], a['alpha'])
        common = np.logical_and.reduce([p[2] > .5 for p in predictions.values()])
        region = workspace_mask(ep, first_frame)
        totals = {name: {region_name: stats() for region_name in ('background', 'workspace')}
                  for name in predictions}
        montage = []
        n = reader.frame_count(camera)
        for i in range(n):
            frame = reader.read(camera, i, max_width=640)
            with np.load(evaluated / f'masks/{camera}-{i:06d}.npz') as a:
                observed = ~a['foreground']
            for name, prediction in predictions.items():
                for region_name, area in [('background', np.ones_like(observed)), ('workspace', region)]:
                    rgb_mask = observed & area
                    score(prediction, frame, rgb_mask, rgb_mask & frame.depth_valid, common, totals[name][region_name])
            if i in (0, n // 2, n - 1):
                panels = [frame.rgb.copy()] + [np.uint8(p[0].clip(0, 1) * 255) for p in predictions.values()]
                for panel, label in zip(panels, ['recorded'] + list(predictions)):
                    cv2.putText(panel, f'{label} frame {i}', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 0, 0), 2)
                montage.append(np.concatenate(panels, axis=1))
                if i == n // 2 and 'tsdf_filtered_full' in predictions:
                    names = ['recorded'] + list(predictions)
                    chosen = [panels[names.index(name)] for name in ('recorded', '3dgs', '2dgs', 'tsdf_filtered_full')]
                    overview = np.concatenate((np.concatenate(chosen[:2], axis=1),
                                               np.concatenate(chosen[2:], axis=1)), axis=0)
                    cv2.imwrite(str(out / 'overview.jpg'), cv2.cvtColor(overview, cv2.COLOR_RGB2BGR))
        result = {'evaluation_role': 'development', 'frames': n, 'camera': camera,
                  'mask_run': evaluation['run_id'], 'training_2dgs': trained['run_id'],
                  'training_3dgs': first['run_id'], 'tsdf': surface['run_id'], 'alternative_surfaces': alternatives,
                  'inputs': fingerprints, 'split_sha256': file_hash(root / 'split.json'),
                  'protocol': 'Identical saved SAM2+temporal masks; captured depth; native renderers. Missing depth renders count as zero. Covered and common-support depths reported separately. Workspace is projected fit-wrist XY bounds +20cm on world z=0.',
                  'methods': {name: {area: metrics(s, n, h*w) for area, s in areas.items()}
                              for name, areas in totals.items()}}
        atomic_json(out / 'comparison.json', result)
        cv2.imwrite(str(out / 'comparison.jpg'), cv2.cvtColor(np.concatenate(montage), cv2.COLOR_RGB2BGR))
        print(json.dumps(result['methods']), flush=True)


def run_scene_backend_comparison(
    out: Path,
    root: Path = Path('data/datasets/hocap_full_rig_shadow_20261123'),
    experiment: Path = Path('data/scene_backends_20261202'),
) -> None:
    from viki.reconstruction import exclusive_scene_gpu
    exclusive_scene_gpu(lambda: _run_scene_backend_comparison(out, root, experiment))()


def run_scene_training_orchestrator(
    out: Path, *, backend: str = '2dgs', iterations: int = 30000,
    evaluate_run: str | None = None, resume_run: str | None = None,
    root: Path = Path('data/datasets/hocap_full_rig_shadow_20261123'),
) -> dict:
    from viki.contracts import Episode, GaussianTrainingConfig
    from viki.reconstruction import evaluate_gaussian_scene, train_gaussian_scene

    split = json.loads((root / 'split.json').read_text())
    ep = Episode(Path(split['episode']))
    clean = json.loads((root / 'clean_result.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    last = [0.]

    def progress(**values):
        if time.monotonic() - last[0] > 15 or values.get('frame') == values.get('total'):
            print(json.dumps(values), flush=True)
            with (out / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(values) + '\n')
            last[0] = time.monotonic()

    if evaluate_run:
        result = evaluate_gaussian_scene(ep, evaluate_run,
            Episode(Path(split['evaluation_episode'])), evaluation_role='development', report=progress)
        (out / 'evaluated.json').write_text(json.dumps(result, indent=2) + '\n')
    else:
        cfg = GaussianTrainingConfig(backend=backend, adaptive=True,
            iterations=iterations, max_gaussians=1000000, sh_degree=3,
            checkpoint_every=500, gpu_memory_fraction=.85)
        result = train_gaussian_scene(ep, clean['run_id'], cfg, report=progress,
                                      resume_run_id=resume_run)
        (out / 'trained.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result


__all__ = [
    "metrics",
    "run_scene_backend_comparison",
    "run_scene_training_orchestrator",
    "score",
    "stats",
    "workspace_mask",
]
