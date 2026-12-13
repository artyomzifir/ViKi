"""Focused cases for the legacy prefix schema and source lineage in retarget.

These cases are intentionally not part of a full-suite run for this task.  They
pin the two distinctions the real R1 fixture exposed:

* the legacy candidate may carry the documented optional ``reference_timestamps``
  beside ``CONTROL_KEYS``, and that clock and the complete saved mapping are
  preserved as lineage without rewriting the file;
* ``report.json["source_sha256"]`` is the older polished *command* artifact and
  is never compared with ``cfg.prefix_source_sha256``, the independent CLN
  binding of this episode.
"""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from viki.contracts import ArticulatedRetargetConfig, Episode
from viki.retarget import config_from_articulated_options
from viki.retarget.articulated import _prefix_control
from viki.retarget.control_archive import SHADOW_HAND_WRIST_JOINTS
from viki.retarget.robots import normalize_robot

_OLDER_COMMAND_SHA = (
    "84a870d67441c9257fc995ed23b801e2bb5d84aec3160cb43e540ccdb4ec7fc7"
)
_FRAME = "hocap_tag_1"
_FRAMES = 3


def _joint_names() -> list[str]:
    return [*normalize_robot("ur10").joint_names, *SHADOW_HAND_WRIST_JOINTS]


def _candidate(extra: dict | None = None) -> dict:
    names = _joint_names()
    frames = _FRAMES
    timestamps = np.asarray([0, 500_000, 1_000_000], dtype=np.int64)
    control = {
        "commands": np.zeros((frames, len(names)), dtype=np.float32),
        "joint_names": np.asarray(names),
        "timestamps": timestamps,
        "source_timestamps": np.asarray([10, 500_010, 1_000_010], dtype=np.int64),
        "base_position": np.zeros(3, dtype=np.float64),
        "base_rpy_deg": np.zeros(3, dtype=np.float64),
        "target_positions": np.zeros((frames, 3), dtype=np.float64),
        "target_rotations": np.array([np.eye(3)] * frames, dtype=np.float64),
        "position_error_m": np.zeros(frames, dtype=np.float64),
        "orientation_error_rad": np.zeros(frames, dtype=np.float64),
    }
    control.update(extra or {})
    return control


def _write_case(tmp_path: Path, control: dict, report: dict):
    root = tmp_path / "episode"
    # Every call rewrites cln/control/report, so sharing a parent is safe and
    # lets negative cases call this helper twice at one tmp_path.
    root.mkdir(parents=True, exist_ok=True)
    (root / "cln.npz").write_bytes(b"cln-bytes")
    control_file = tmp_path / "candidate.npz"
    np.savez(control_file, **control)
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(report))
    return root, control_file, report_file


def _config(control_file: Path, report_file: Path) -> ArticulatedRetargetConfig:
    cfg = config_from_articulated_options(
        {
            "method": "shadow-verified-continuation-v1",
            "assembly_urdf": "/tmp/assembly.urdf",
            "fitting_urdf": "/tmp/fitting.urdf",
            "base_position": [0.0, 0.0, 0.0],
            "prefix_control": str(control_file),
            "prefix_report": str(report_file),
            "prefix_sha256": "0" * 64,
            "prefix_source_sha256": "0" * 64,
        }
    )
    return dataclasses.replace(
        cfg,
        prefix_sha256=hashlib.sha256(control_file.read_bytes()).hexdigest(),
        prefix_source_sha256=hashlib.sha256(
            (control_file.parent / "episode" / "cln.npz").read_bytes()
        ).hexdigest(),
    )


def _report(**fields) -> dict:
    base = {
        "accepted_kinematic_control": True,
        "coordinate_frame": _FRAME,
        "source_sha256": _OLDER_COMMAND_SHA,
        "frames": _FRAMES,
        "duration_s": 1.0,
    }
    base.update(fields)
    return base


def test_legacy_reference_clock_and_older_origin_are_preserved_as_lineage(tmp_path):
    control = _candidate(
        {"reference_timestamps": np.asarray([5, 500_005, 1_000_005], dtype=np.int64)}
    )
    root, control_file, report_file = _write_case(tmp_path, control, _report())
    prefix, summary, _, _, _, lineage = _prefix_control(
        Episode(root), _config(control_file, report_file), _FRAME
    )
    assert "reference_timestamps" in prefix  # complete mapping kept, not dropped
    assert summary["frames"] == _FRAMES
    assert lineage["older_control_origin_sha256"] == _OLDER_COMMAND_SHA
    assert lineage["optional_reference_clock"]["frames"] == _FRAMES
    assert "declared by pinned config only" in lineage["source_episode"]["report_proof"]


def test_report_carried_cln_digest_is_verified_when_present(tmp_path):
    control = _candidate()
    report = _report()
    root, control_file, report_file = _write_case(tmp_path, control, report)
    cln_sha = hashlib.sha256((root / "cln.npz").read_bytes()).hexdigest()
    report_file.write_text(json.dumps({**report, "episode_cln_sha256": cln_sha}))
    _, _, _, _, _, lineage = _prefix_control(
        Episode(root), _config(control_file, report_file), _FRAME
    )
    assert lineage["source_episode"]["report_proof"].startswith("verified")

    report_file.write_text(json.dumps({**report, "episode_cln_sha256": "f" * 64}))
    with pytest.raises(ValueError, match="CLN digest"):
        _prefix_control(Episode(root), _config(control_file, report_file), _FRAME)


def test_undocumented_extra_key_is_rejected(tmp_path):
    control = _candidate({"mystery": np.zeros(_FRAMES, dtype=np.int64)})
    root, control_file, report_file = _write_case(tmp_path, control, _report())
    with pytest.raises(ValueError, match="undocumented keys"):
        _prefix_control(Episode(root), _config(control_file, report_file), _FRAME)


def test_reference_clock_must_be_integer_and_row_aligned(tmp_path):
    control = _candidate(
        {"reference_timestamps": np.asarray([1.0, 2.0, 3.0], dtype=np.float64)}
    )
    root, control_file, report_file = _write_case(tmp_path, control, _report())
    with pytest.raises(ValueError, match="integer microseconds"):
        _prefix_control(Episode(root), _config(control_file, report_file), _FRAME)

    control = _candidate(
        {"reference_timestamps": np.zeros(_FRAMES + 1, dtype=np.int64)}
    )
    root, control_file, report_file = _write_case(tmp_path, control, _report())
    with pytest.raises(ValueError, match="align"):
        _prefix_control(Episode(root), _config(control_file, report_file), _FRAME)
