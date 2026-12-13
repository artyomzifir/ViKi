"""Durability contract of the public hand-fit wrapper (no optimizer changes)."""

import numpy as np
import pytest

from viki.perception import hand_fit as hf


def _small_cln(ep, T=4):
    np.savez_compressed(
        ep.cln_npz,
        positions=np.linspace([0, 0, 0.5], [0.05, 0, 0.5], T).astype(np.float32),
        rotations=np.tile(np.eye(3), (T, 1, 1)).astype(np.float32),
        valid=np.ones(T, bool),
        omega=np.ones(T, np.float32),
        gripper=np.zeros(T, bool),
        timestamps=(np.arange(T) * 33_000).astype(np.int64),
        smoothed_points=np.zeros((T, 21, 3), np.float32),
        raw_points=np.zeros((T, 21, 3), np.float32),
        landmark_ids=np.arange(21, dtype=np.int32),
        coordinate_frame="robot_base",
    )


def _episode(tmp_path):
    from viki.episode import new_episode

    ep = new_episode(tmp_path)
    _small_cln(ep)
    return ep


def test_fit_hand_episode_no_fit_raises_and_preserves_source(tmp_path):
    ep = _episode(tmp_path)
    before = ep.cln_npz.read_bytes()

    with pytest.raises(hf.HandFitNoFitError, match="no fit produced"):
        hf.fit_hand_episode(ep)

    assert ep.cln_npz.read_bytes() == before
    assert "hand_fit_joint_angles" not in np.load(ep.cln_npz).files


def test_preflight_rejects_unknown_nested_and_cloud_keys(tmp_path):
    ep = _episode(tmp_path)
    # Start from the complete, otherwise valid request shape so each negative
    # case reaches its intended refusal instead of failing on the empty block.
    snapshot = hf._fit_config_json()
    bad_fit = {**snapshot, "fit": {**snapshot["fit"], "not_a_setting": 1}}
    with pytest.raises(ValueError, match="unknown hand_fit fit field"):
        hf.fit_hand_input_preflight(ep, bad_fit)
    bad_cloud = {**snapshot, "cloud": {**snapshot["cloud"], "CLOUD_NOT_A_SETTING": False}}
    with pytest.raises(ValueError, match="exactly the known CLOUD"):
        hf.fit_hand_input_preflight(ep, bad_cloud)


def test_no_fit_leaves_symlinked_source_target_untouched(tmp_path):
    ep = _episode(tmp_path)
    target = tmp_path / "external-cln.npz"
    target.write_bytes(ep.cln_npz.read_bytes())
    ep.cln_npz.unlink()
    ep.cln_npz.symlink_to(target)
    before = target.read_bytes()

    with pytest.raises(hf.HandFitNoFitError):
        hf.fit_hand_episode(ep)

    assert target.read_bytes() == before
    assert ep.cln_npz.is_symlink()


def test_fit_hand_episode_cancel_gate_does_not_publish(tmp_path, monkeypatch):
    from viki.runs import execution_hooks

    ep = _episode(tmp_path)
    before = ep.cln_npz.read_bytes()

    def fake_fit(work_ep, cfg=None, report=None):
        with np.load(work_ep.cln_npz, allow_pickle=True) as archive:
            data = {key: archive[key] for key in archive.files}
        data["hand_fit_joint_angles"] = np.zeros((len(data["positions"]), 3), np.float32)
        np.savez_compressed(work_ep.cln_npz, **data)
        return str(work_ep.cln_npz)

    monkeypatch.setattr(hf, "_refine_cln_inplace", fake_fit)

    def cancel(_run):
        raise KeyboardInterrupt("worker cancelled")

    with execution_hooks(before_complete=cancel):
        with pytest.raises(KeyboardInterrupt):
            hf.fit_hand_episode(ep)

    # Cancellation wins before publication: the active artifact is untouched.
    assert ep.cln_npz.read_bytes() == before
