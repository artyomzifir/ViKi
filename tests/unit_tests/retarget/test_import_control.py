"""Focused regression cases for verified-control import (written, not run).

The refusal cases need no robotics stack; the one success case skips without
Pinocchio/Pink and the vendor UR10+Shadow assembly.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from viki.contracts import Episode
from viki.retarget import import_control_episode
from viki.retarget.control_archive import SHADOW_HAND_WRIST_JOINTS
from viki.retarget.robots import normalize_robot
from viki.runs import file_hash

ARM = tuple(normalize_robot("ur10").joint_names)
HAND = SHADOW_HAND_WRIST_JOINTS


def _episode(tmp_path, frames=5):
    root = tmp_path / "episode"
    root.mkdir()
    times = np.arange(frames, dtype=np.int64) * 33333 + 1_700_000_000_000_000
    np.savez(
        root / "cln.npz",
        timestamps=times,
        positions=np.zeros((frames, 21, 3), dtype=np.float32),
        rotations=np.repeat(np.eye(3)[None, None], frames, axis=0).repeat(21, axis=1).astype(np.float32),
        hand_fit_positions=np.zeros((frames, 21, 3), dtype=np.float32),
        hand_fit_rotations=np.repeat(np.eye(3)[None, None], frames, axis=0).repeat(21, axis=1).astype(np.float32),
        coordinate_frame=np.asarray("hocap_tag_1"),
    )
    names = (*ARM, *HAND)
    control = {
        # The control-archive profile only accepts commands saved as float32;
        # a float64 fixture is refused before any provenance check runs.
        "commands": np.zeros((frames, len(names)), dtype=np.float32),
        "joint_names": np.asarray(names),
        "timestamps": times - 1000,
        "source_timestamps": times,
        "base_position": np.array([0.0, -1.0, 0.0]),
        "base_rpy_deg": np.zeros(3),
        "target_positions": np.linspace([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], frames),
        "target_rotations": np.repeat(np.eye(3)[None], frames, axis=0),
        "position_error_m": np.linspace(0.001, 0.002, frames),
        "orientation_error_rad": np.linspace(0.01, 0.02, frames),
    }
    control_path = tmp_path / "control.npz"
    np.savez(control_path, **control)
    report = {
        "schema": "test_report_v1",
        "accepted_kinematic_control": True,
        "coordinate_frame": "hocap_tag_1",
        "frames": frames,
        "source_sha256": file_hash(root / "cln.npz"),
        "source_inputs": {},
    }
    urdf_path = tmp_path / "assembly.urdf"
    urdf_path.write_text(
        '<robot name="x"><link name="l"><visual><geometry>'
        '<mesh filename="missing.obj"/></geometry></visual></link></robot>'
    )
    # The persisted report must carry the verified URDF identity of the URDF
    # actually supplied; otherwise every case is refused for an unspecified
    # assembly before its own field is examined.
    report["new_urdf"] = str(urdf_path)
    report["new_urdf_sha256"] = file_hash(urdf_path)
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report))
    return Episode(root=root), control_path, report_path, urdf_path, control, report


def _call(ep, control_path, report_path, urdf_path, **overrides):
    options = {
        "control_path": control_path,
        "report_path": report_path,
        "urdf_path": urdf_path,
        "plan_id": "imported-checked",
        "expected_control_sha256": file_hash(Path(control_path)),
    }
    options.update(overrides)
    return import_control_episode(ep, **options)


def _assert_no_run(ep):
    assert not (ep.intermediates_dir / "runs").exists()
    assert not (ep.root / "plans.json").exists()


def test_invalid_plan_id_and_pose_source_are_rejected_before_any_run(tmp_path):
    ep, control_path, report_path, urdf_path, _, _ = _episode(tmp_path)
    with pytest.raises(ValueError, match="plan ID"):
        _call(ep, control_path, report_path, urdf_path, plan_id="../escape")
    with pytest.raises(ValueError, match="human_pose_source"):
        _call(ep, control_path, report_path, urdf_path, human_pose_source="robot")
    _assert_no_run(ep)


def test_control_hash_and_report_acceptance_are_mandatory(tmp_path):
    ep, control_path, report_path, urdf_path, _, report = _episode(tmp_path)
    with pytest.raises(ValueError, match="expected_control_sha256"):
        _call(ep, control_path, report_path, urdf_path, expected_control_sha256="0" * 64)
    report["accepted_kinematic_control"] = False
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="accepted_kinematic_control"):
        _call(ep, control_path, report_path, urdf_path)
    _assert_no_run(ep)


def test_report_world_and_source_hash_must_match_the_episode(tmp_path):
    ep, control_path, report_path, urdf_path, _, report = _episode(tmp_path)
    report["coordinate_frame"] = ""
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coordinate_frame"):
        _call(ep, control_path, report_path, urdf_path)
    report["coordinate_frame"] = "hocap_tag_1"
    report["source_sha256"] = "1" * 64
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="source_sha256"):
        _call(ep, control_path, report_path, urdf_path)
    _assert_no_run(ep)


def test_rows_and_source_clock_must_match_cln(tmp_path):
    ep, control_path, report_path, urdf_path, control, report = _episode(tmp_path)
    report["frames"] = 4
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="report frames"):
        _call(ep, control_path, report_path, urdf_path)
    report["frames"] = 5
    report_path.write_text(json.dumps(report))
    control["source_timestamps"] = control["source_timestamps"] + 1
    np.savez(control_path, **control)
    with pytest.raises(ValueError, match="source_timestamps"):
        _call(ep, control_path, report_path, urdf_path)
    _assert_no_run(ep)


def test_declared_hand_fit_requires_that_track(tmp_path):
    ep, control_path, report_path, urdf_path, _, report = _episode(tmp_path)
    with np.load(ep.cln_npz) as cln:
        reduced = {key: cln[key] for key in cln.files if not key.startswith("hand_fit")}
    np.savez(ep.cln_npz, **reduced)
    # Only the declared hand-fit track is missing; the recorded provenance is
    # re-bound to the rewritten cln.npz so the hand_fit check is the one reached.
    report["source_sha256"] = file_hash(ep.cln_npz)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="hand_fit"):
        _call(ep, control_path, report_path, urdf_path, human_pose_source="hand_fit")
    _assert_no_run(ep)


def test_cln_world_must_equal_report_source_world(tmp_path):
    ep, control_path, report_path, urdf_path, _, report = _episode(tmp_path)
    with np.load(ep.cln_npz) as cln:
        rewritten = {key: cln[key] for key in cln.files}
    rewritten["coordinate_frame"] = np.asarray("other_world")
    np.savez(ep.cln_npz, **rewritten)
    # Keep clock and hashes matching so only the declared world differs.
    report["source_sha256"] = file_hash(ep.cln_npz)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coordinate_frame"):
        _call(ep, control_path, report_path, urdf_path)
    _assert_no_run(ep)


def test_alter_urdf_is_rejected_before_any_run(tmp_path):
    ep, control_path, report_path, urdf_path, _, _ = _episode(tmp_path)
    # The report still declares the canonical assembly; the caller supplies a
    # different one, which must be refused by byte identity, not by name.
    altered = tmp_path / "altered.urdf"
    altered.write_text(
        '<robot name="altered"><link name="l"><visual><geometry>'
        '<mesh filename="missing.obj"/></geometry></visual></link></robot>'
    )
    with pytest.raises(ValueError, match="verified URDF identity"):
        _call(ep, control_path, report_path, altered)
    _assert_no_run(ep)


def test_report_must_declare_a_verifiable_urdf_identity(tmp_path):
    ep, control_path, report_path, urdf_path, _, report = _episode(tmp_path)
    report.pop("new_urdf")
    report.pop("new_urdf_sha256")
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="no verifiable URDF identity"):
        _call(ep, control_path, report_path, urdf_path)
    report["new_urdf_sha256"] = "0" * 64
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="verified URDF identity"):
        _call(ep, control_path, report_path, urdf_path)
    _assert_no_run(ep)


def test_success_case_tags_source_pose_and_writes_v10(tmp_path):
    pytest.importorskip("pinocchio")
    pytest.importorskip("pink")
    root = Path(__file__).resolve().parents[3] / "models" / "robot_descriptions"
    candidates = sorted(root.glob("shadow_hand/*/ur10_shadow.urdf"))
    if not candidates:
        pytest.skip("vendor UR10+Shadow assembly is not present")
    ep, control_path, report_path, _, _, report = _episode(tmp_path)
    report["new_urdf"] = str(candidates[0])
    report["new_urdf_sha256"] = file_hash(candidates[0])
    report_path.write_text(json.dumps(report))
    result = _call(
        ep, control_path, report_path, candidates[0], human_pose_source="hand_fit"
    )
    assert Path(result).is_file()
    assert (ep.root / "plans.json").is_file()
    import h5py

    with h5py.File(result, "r") as plan:
        assert plan.attrs["archive_format"] == "viki_plan_hdf5_v10"
        assert int(plan["schema_version"][()]) == 10
        assert plan["source_pose"][()].decode() == "hand_fit"
