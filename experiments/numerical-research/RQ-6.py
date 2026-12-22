"""[stub] RQ-6: 3DGS Reconstruction and Novel-View Fidelity.

How do capture views affect reconstruction and held-out-view fidelity?
Protocol: paper/thesis/chapters/chapter3.tex, sec:hocap-method.
Research question: paper/thesis/chapters/chapter1.tex, sec:rq.
"""

from pathlib import Path

from _runner import run_cli

RESULTS_DIR = Path(__file__).resolve().with_suffix("")


def run(results_dir: Path) -> None:
    """Run RQ-6 measurements and write artifacts under results_dir."""
    raise NotImplementedError("RQ-6 numerical experiment is not implemented yet")


if __name__ == "__main__":
    run_cli(run, description=__doc__, results_dir=RESULTS_DIR)
