"""Run depth-supervised backend comparisons against the frozen seven-view input.

Execute in the scene-gpu image. Existing eighth-camera results made this a
 development comparison. Source RGB-D, masks, cameras and metric scale are fixed.
"""
import argparse
import json
from pathlib import Path
import time

from viki.contracts import Episode, GaussianTrainingConfig
from viki.reconstruction import train_gaussian_scene, evaluate_gaussian_scene


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--backend', choices=['3dgs', '2dgs'], default='2dgs')
    parser.add_argument('--iterations', type=int, default=30000)
    parser.add_argument('--evaluate-run')
    parser.add_argument('--resume-run')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path('data/datasets/hocap_full_rig_shadow_20261123')
    split = json.loads((root / 'split.json').read_text())
    ep = Episode(Path(split['episode']))
    clean = json.loads((root / 'clean_result.json').read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    last = [0.]

    def progress(**values):
        if time.monotonic() - last[0] > 15 or values.get('frame') == values.get('total'):
            print(json.dumps(values), flush=True)
            with (args.out / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(values) + '\n')
            last[0] = time.monotonic()

    if args.evaluate_run:
        result = evaluate_gaussian_scene(ep, args.evaluate_run,
            Episode(Path(split['evaluation_episode'])), evaluation_role='development', report=progress)
        (args.out / 'evaluated.json').write_text(json.dumps(result, indent=2) + '\n')
    else:
        cfg = GaussianTrainingConfig(backend=args.backend, adaptive=True,
            iterations=args.iterations, max_gaussians=1000000, sh_degree=3,
            checkpoint_every=500, gpu_memory_fraction=.85)
        result = train_gaussian_scene(ep, clean['run_id'], cfg, report=progress,
                                      resume_run_id=args.resume_run)
        (args.out / 'trained.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
