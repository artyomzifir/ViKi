"""Run the HO-Cap PnP hand-pose benchmark from flat mirror archives.

Stage one sequence at a time. Detect eight views once, then reuse the selected
per-camera observations for the two-view comparison without a second inference.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from viki.benchmark import (
    HOCAP_MEDIAPIPE_TRI_V1,
    HOCAP_STABLE_FUSED_HAND_V4,
    run_batch,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("/app/tools/hocap_pnp_plan.json"))
    parser.add_argument("--out", type=Path, default=Path("/app/data/datasets/hocap_stable_fused_v4"))
    parser.add_argument("--profile", choices=(HOCAP_STABLE_FUSED_HAND_V4, HOCAP_MEDIAPIPE_TRI_V1),
                        default=HOCAP_STABLE_FUSED_HAND_V4)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--views", nargs="+", choices=("pair", "eight"), default=("eight", "pair"))
    parser.add_argument("--retain-media", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_batch(args.archives, args.plan, args.out, max_frames=args.max_frames,
              limit=args.limit, views=tuple(args.views), retain_media=args.retain_media,
              profile=args.profile)


if __name__ == "__main__":
    main()
