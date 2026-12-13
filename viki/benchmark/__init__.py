"""
viki.benchmark
--------------
External-dataset ingestion for validating ViKi's perception tract against a
ground-truthed source. Nothing here is part of ``viki run``; these modules only
read a published dataset and emit standard capture-time episodes plus
ground-truth arrays that the existing ``extract -> prepare -> hand-fit`` tract
can consume unmodified.

Currently one importer: :mod:`viki.benchmark.hocap` (HO-Cap, arXiv:2406.06843,
CC BY 4.0).
"""

from __future__ import annotations

from viki.benchmark.hocap import ImportResult, import_sequence, render_report
from viki.benchmark.evaluate import evaluate_episode
from viki.benchmark.photographic import (
    DIAGNOSTIC_PROFILE,
    diagnostic_input_paths,
    write_diagnostic_frames,
)
from viki.benchmark.fixture import (
    FixtureError,
    FixtureFileResult,
    FixtureVerifyReport,
    load_fixture,
    sha256_file,
    verify_fixture,
)

__all__ = [
    "ImportResult",
    "import_sequence",
    "render_report",
    "evaluate_episode",
    "FixtureError",
    "FixtureFileResult",
    "FixtureVerifyReport",
    "load_fixture",
    "sha256_file",
    "verify_fixture",
    "DIAGNOSTIC_PROFILE",
    "diagnostic_input_paths",
    "write_diagnostic_frames",
]
