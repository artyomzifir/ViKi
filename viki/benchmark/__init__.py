"""
viki.benchmark
--------------
External-dataset ingestion for validating ViKi's perception tract against a
ground-truthed source. Nothing here is part of ``viki run``; these modules only
read a published dataset and emit standard capture-time episodes plus
ground-truth arrays that the existing ``extract -> prepare -> hand-fit`` tract
can consume unmodified, or turn already-written benchmark artifacts into
lossless reports.

Currently one importer: :mod:`viki.benchmark.hocap` (HO-Cap, arXiv:2406.06843,
CC BY 4.0). Batch/probe/report/scene-backend helpers live in dedicated modules
and are exported lazily, so importing this package never pulls in Torch or the
reconstruction stack.
"""

from __future__ import annotations

import importlib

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
    # HO-Cap hand benchmark
    "ALL_CAMERAS",
    "FRAME_FILE",
    "MODEL",
    "PAIR_BY_HAND",
    "HOCAP_MEDIAPIPE_TRI_V1",
    "HOCAP_STABLE_FUSED_HAND_V4",
    "reuse_camera_tracks",
    "run_batch",
    "stage_sequence",
    # HO-Cap oracle-mask object benchmark (oracle input only)
    "build_oracle_cloud",
    "run_oracle_sequence",
    "run_object_batch",
    # HO-Cap retarget batch and named probe
    "HAND_TO_EE_RPY_DEG",
    "prepare_named_probe",
    "run_named_plan_probe",
    "run_retarget_batch",
    # Lossless reports and thesis tables
    "DESCRIPTORS",
    "EPISODE_FILES",
    "OUTPUT",
    "SNAPSHOT",
    "STATUS_FILES",
    "build_results_report",
    "build_retarget_report",
    "build_tables",
    # Saved-scene backend comparison (lazy GPU import)
    "metrics",
    "run_scene_backend_comparison",
    "run_scene_training_orchestrator",
    "score",
    "stats",
    "workspace_mask",
]

_LAZY = {
    "ALL_CAMERAS": ("viki.benchmark.hocap_batch", "ALL_CAMERAS"),
    "FRAME_FILE": ("viki.benchmark.hocap_batch", "FRAME_FILE"),
    "MODEL": ("viki.benchmark.hocap_batch", "MODEL"),
    "PAIR_BY_HAND": ("viki.benchmark.hocap_batch", "PAIR_BY_HAND"),
    "HOCAP_MEDIAPIPE_TRI_V1": ("viki.perception", "HOCAP_MEDIAPIPE_TRI_V1"),
    "HOCAP_STABLE_FUSED_HAND_V4": ("viki.perception", "HOCAP_STABLE_FUSED_HAND_V4"),
    "reuse_camera_tracks": ("viki.benchmark.hocap_batch", "reuse_camera_tracks"),
    "run_batch": ("viki.benchmark.hocap_batch", "run_batch"),
    "stage_sequence": ("viki.benchmark.hocap_batch", "stage_sequence"),
    "build_oracle_cloud": ("viki.benchmark.hocap_oracle", "build_oracle_cloud"),
    "run_oracle_sequence": ("viki.benchmark.hocap_oracle", "run_oracle_sequence"),
    "run_object_batch": ("viki.benchmark.hocap_object_batch", "run_object_batch"),
    "HAND_TO_EE_RPY_DEG": ("viki.benchmark.hocap_retarget_batch", "HAND_TO_EE_RPY_DEG"),
    "prepare_named_probe": ("viki.benchmark.hocap_named_plan_probe", "prepare_named_probe"),
    "run_named_plan_probe": ("viki.benchmark.hocap_named_plan_probe", "run_named_plan_probe"),
    "run_retarget_batch": ("viki.benchmark.hocap_retarget_batch", "run_retarget_batch"),
    "DESCRIPTORS": ("viki.benchmark.reports", "DESCRIPTORS"),
    "EPISODE_FILES": ("viki.benchmark.reports", "EPISODE_FILES"),
    "OUTPUT": ("viki.benchmark.reports", "OUTPUT"),
    "SNAPSHOT": ("viki.benchmark.reports", "SNAPSHOT"),
    "STATUS_FILES": ("viki.benchmark.reports", "STATUS_FILES"),
    "build_results_report": ("viki.benchmark.reports", "build_results_report"),
    "build_retarget_report": ("viki.benchmark.reports", "build_retarget_report"),
    "build_tables": ("viki.benchmark.reports", "build_tables"),
    "metrics": ("viki.benchmark.scene_backends", "metrics"),
    "run_scene_backend_comparison": ("viki.benchmark.scene_backends", "run_scene_backend_comparison"),
    "run_scene_training_orchestrator": ("viki.benchmark.scene_backends", "run_scene_training_orchestrator"),
    "score": ("viki.benchmark.scene_backends", "score"),
    "stats": ("viki.benchmark.scene_backends", "stats"),
    "workspace_mask": ("viki.benchmark.scene_backends", "workspace_mask"),
}


def __getattr__(name: str):
    try:
        module_name, attribute = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
