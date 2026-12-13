"""Public surface of the benchmark refactor.

NOT RUN as part of the refactor hand-off: these tests only assert the public API
and that importing :mod:`viki.benchmark` does not pull in Torch. Report byte
comparison against archived outputs and metric fixtures are run by the root
agent, not here.
"""

from __future__ import annotations

import subprocess
import sys


PUBLIC = (
    "build_results_report",
    "build_retarget_report",
    "build_tables",
    "stage_sequence",
    "reuse_camera_tracks",
    "run_batch",
    "build_oracle_cloud",
    "run_oracle_sequence",
    "run_object_batch",
    "run_retarget_batch",
    "prepare_named_probe",
    "run_named_plan_probe",
    "metrics",
    "score",
    "stats",
    "workspace_mask",
    "run_scene_backend_comparison",
    "run_scene_training_orchestrator",
)


def test_public_callables_are_exported():
    import viki.benchmark as benchmark

    for name in PUBLIC:
        assert name in benchmark.__all__
        assert callable(getattr(benchmark, name))


def test_import_does_not_load_torch():
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys, viki.benchmark; assert 'torch' not in sys.modules, 'torch imported eagerly'"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
