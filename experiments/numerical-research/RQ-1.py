"""RQ1 condition planning, archive diagnostics and algorithm adapters."""
from pathlib import Path

from research.cli import main

RESULTS_DIR = Path(__file__).resolve().with_suffix("")


def run(results_dir: Path, *, condition_key: str, protocol: Path, archives: Path | None = None) -> int:
    """Execute one explicit condition. Full studies require an external scheduler."""
    args = ["--condition", condition_key, "--protocol", str(protocol), "--out", str(results_dir)]
    if archives is not None:
        args += ["--archives", str(archives)]
    return main(1, args)


if __name__ == "__main__":
    raise SystemExit(main(1))
