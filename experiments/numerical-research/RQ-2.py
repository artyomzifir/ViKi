"""RQ2 orchestration. Use --plan or --smoke. Algorithm runs await API approval."""
from pathlib import Path

from research.cli import main

RESULTS_DIR = Path(__file__).resolve().with_suffix("")


def run(results_dir: Path) -> None:
    """Full algorithm experiments require approval of the project API changes."""
    raise NotImplementedError("RQ-2 full experiment execution awaits project API approval")


if __name__ == "__main__":
    raise SystemExit(main(2))
