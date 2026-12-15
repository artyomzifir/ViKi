"""Run depth-supervised backend comparisons against the frozen seven-view input.

Execute in the scene-gpu image. Existing eighth-camera results made this a
 development comparison. Source RGB-D, masks, cameras and metric scale are fixed.
"""
import argparse
from pathlib import Path

from viki.benchmark import run_scene_training_orchestrator


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--backend', choices=['3dgs', '2dgs'], default='2dgs')
    parser.add_argument('--iterations', type=int, default=30000)
    parser.add_argument('--evaluate-run')
    parser.add_argument('--resume-run')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run_scene_training_orchestrator(
        args.out, backend=args.backend, iterations=args.iterations,
        evaluate_run=args.evaluate_run, resume_run=args.resume_run,
    )


if __name__ == '__main__':
    main()
