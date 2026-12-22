"""[stub] RQ-8: Coverage and Yield of Dataset Expansion.

Which requested embodiment, viewpoint and appearance variants pass checks?
Protocol: paper/thesis/chapters/chapter3.tex, sec:hocap-method.
Research question: paper/thesis/chapters/chapter1.tex, sec:rq.
"""

from pathlib import Path

from _runner import run_cli

RESULTS_DIR = Path(__file__).resolve().with_suffix("")


def run(results_dir: Path) -> None:
    """Run RQ-8 measurements and write artifacts under results_dir."""
    raise NotImplementedError("RQ-8 numerical experiment is not implemented yet")


if __name__ == "__main__":
    run_cli(run, description=__doc__, results_dir=RESULTS_DIR)
