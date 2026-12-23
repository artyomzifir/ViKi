"""Generate per-condition protocol JSON files for the RQ1 condition matrix."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research.protocols import write_rq1_protocols  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path,
                        default=ROOT / 'data/datasets/hocap_eightview')
    parser.add_argument('--plan', type=Path, default=ROOT / 'tools/hocap_pnp_plan.json')
    parser.add_argument('--camera-sets', type=Path,
                        default=ROOT / 'experiments/numerical-research/RQ-1/camera_sets.json')
    parser.add_argument('--out', type=Path, default='data/numerical-research/RQ-1/protocols')
    parser.add_argument('--wrist-speed-threshold', type=float, default=None,
                        help='override wrist_speed_threshold_m_s from the selection file')
    args = parser.parse_args(argv)
    summary = write_rq1_protocols(args.dataset, args.plan, args.camera_sets,
                                  args.out, root=ROOT,
                                  wrist_speed_threshold=args.wrist_speed_threshold)
    print(f"Wrote {summary['conditions']} protocols to {summary['output']} "
          f"(threshold={summary['wrist_speed_threshold_m_s']} m/s)")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
