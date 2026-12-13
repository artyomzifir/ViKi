"""Framewise constrained palm solver: constants, branch and failure paths.

These cases were authored with the M3c extraction but **not executed** by Goose;
root runs them.  The optimizer is replaced by a deterministic stub so the tests
pin the objective, the smooth->exact-collision->constrained branch, the float32
prior roundtrip and the original full frame indices without needing Pinocchio.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import viki.retarget.framewise as fw
from viki.retarget import (
    FRAMEWISE_PROFILES,
    SHADOW_FRAMEWISE_V1,
    FramewiseProfile,
    get_framewise_profile,
    solve_framewise_targets,
)


class _Kinematics:
    nq = 1
    q_min = np.array([-1.0])
    q_max = np.array([1.0])

    def __init__(self, collision_margin=1.0):
        self.frames = []
        self.collision = float(collision_margin)

    def set_frame(self, frame):
        self.frames.append(int(frame))

    def pose(self, q):
        return np.array([q[0], 0.0, 0.0]), np.eye(3)

    def pose_jacobian(self, q):
        return (np.array([q[0], 0.0, 0.0]), np.eye(3),
                np.array([[1.0], [0.0], [0.0]]), np.zeros((3, 1)))

    def floor_margins(self, q):
        return np.array([0.0])

    def floor_linearization(self, q):
        return np.array([0.0]), np.array([[1.0]])

    def collision_margins(self, q):
        return np.array([self.collision])

    def collision_linearization(self, q):
        return np.array([self.collision]), np.array([[0.0]])


def _result(x, *, success=True, status=1, nfev=3, message="ok"):
    return SimpleNamespace(
        x=np.atleast_1d(np.asarray(x, dtype=float)),
        success=success,
        status=status,
        nfev=nfev,
        message=message,
    )


def _patch_solver(monkeypatch, factory):
    calls = []

    def least_squares(fun, start, jac, bounds, max_nfev):
        calls.append(
            SimpleNamespace(fun=fun, jac=jac, start=np.asarray(start, float),
                            bounds=bounds, max_nfev=max_nfev)
        )
        return factory(fun, calls[-1], len(calls) - 1)

    monkeypatch.setattr(fw, "least_squares", least_squares)
    return calls


def _targets(frames, positions=None, rotations=None):
    if positions is None:
        positions = np.zeros((frames, 3))
    if rotations is None:
        rotations = np.tile(np.eye(3), (frames, 1, 1))
    return positions, rotations


def test_profile_is_immutable_registered_and_preserves_old_constants():
    profile = SHADOW_FRAMEWISE_V1
    assert profile.name == "shadow-framewise-v1"
    assert profile.pose_position_weight == 100.0
    assert profile.pose_rotation_weight == 10.0
    assert profile.floor_reserve_m == 0.003
    assert profile.floor_penalty_weight == 1000.0
    assert profile.collision_reserve_m == 0.00001
    assert profile.collision_penalty_weight == 2000.0
    assert profile.temporal_weight == 0.02
    assert profile.max_nfev == 100
    assert profile.bound_inset == 1e-7
    assert get_framewise_profile(profile.name) is profile
    assert FRAMEWISE_PROFILES[profile.name] is profile
    with pytest.raises(ValueError, match="unsupported framewise profile"):
        solve_framewise_targets(
            _Kinematics(), np.zeros((1, 3)), np.eye(3)[None],
            initial_q=np.zeros(1), profile=replace(profile, temporal_weight=0.03),
        )
    with pytest.raises(ValueError, match="unknown framewise profile"):
        get_framewise_profile("nope")


def test_smooth_objective_and_jacobian_match_archived_weights(monkeypatch):
    calls = _patch_solver(monkeypatch, lambda fun, call, index: _result(call.start))
    kin = _Kinematics()
    positions, rotations = _targets(1)
    q, diagnostics = solve_framewise_targets(
        kin, positions, rotations, initial_q=np.array([0.0])
    )
    assert q.shape == (1, 1) and q.dtype == np.float32
    call = calls[0]
    assert call.max_nfev == 100
    np.testing.assert_allclose(call.bounds[0], [-1.0 + 1e-7])
    np.testing.assert_allclose(call.bounds[1], [1.0 - 1e-7])
    np.testing.assert_allclose(
        call.fun(np.array([0.0])),
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0],
    )
    np.testing.assert_allclose(
        call.jac(np.array([0.0])),
        [[100.0], [0.0], [0.0], [0.0], [0.0], [0.0], [1000.0], [0.02]],
    )
    assert diagnostics[0]["branch"] == "smooth"
    assert diagnostics[0]["optimizer_success"] is True


def test_exact_collision_measurement_triggers_constrained_restart_from_prior(monkeypatch):
    def factory(fun, call, index):
        return _result(0.1 if index == 0 else 0.2)

    calls = _patch_solver(monkeypatch, factory)
    kin = _Kinematics(collision_margin=-0.001)
    q, diagnostics = solve_framewise_targets(
        kin, np.zeros((1, 3)), np.eye(3)[None], initial_q=np.array([0.0])
    )
    assert len(calls) == 2
    np.testing.assert_allclose(calls[1].start, calls[0].start)
    np.testing.assert_allclose(q, np.array([[np.float32(0.2)]]))
    diagnostic = diagnostics[0]
    assert diagnostic["branch"] == "constrained"
    assert diagnostic["fallback_triggered"] is True
    assert diagnostic["smooth"]["success"] is True
    assert diagnostic["constrained"]["success"] is True
    assert diagnostic["collision_margin_m"] == -0.001


def test_float32_roundtrip_is_the_next_prior_and_indices_are_full(monkeypatch):
    first = 0.123456789123

    def factory(fun, call, index):
        return _result(first if index == 0 else call.start)

    _patch_solver(monkeypatch, factory)
    kin = _Kinematics()
    q, diagnostics = solve_framewise_targets(
        kin, np.zeros((2, 3)), np.tile(np.eye(3), (2, 1, 1)),
        initial_q=np.array([0.0]),
    )
    rounded = np.float64(np.float32(first))
    np.testing.assert_allclose(q[0, 0], np.float32(first))
    np.testing.assert_allclose(q[1, 0], np.float32(rounded))
    np.testing.assert_array_equal(kin.frames, [0, 1])
    assert [row["frame"] for row in diagnostics] == [0, 1]


def test_frozen_prefix_is_copied_without_solving_and_keeps_original_frames(monkeypatch):
    calls = _patch_solver(monkeypatch, lambda fun, call, index: _result(call.start))
    kin = _Kinematics()
    prefix = np.array([[0.25], [0.5]], dtype=np.float32)
    seen = []
    q, diagnostics = solve_framewise_targets(
        kin, np.zeros((4, 3)), np.tile(np.eye(3), (4, 1, 1)),
        initial_q=np.array([0.0]), frozen_prefix_q=prefix,
        checkpoint=lambda frame, rows: seen.append((frame, rows.copy())),
    )
    np.testing.assert_array_equal(q[:2], prefix)
    np.testing.assert_array_equal(kin.frames, [2, 3])
    assert [row["frame"] for row in diagnostics] == [2, 3]
    assert [frame for frame, _rows in seen] == [2, 3]
    np.testing.assert_array_equal(seen[0][1][:2], prefix)
    assert seen[0][1].shape == (3, 1)


def test_optimizer_termination_is_not_reported_as_feasibility(monkeypatch):
    _patch_solver(monkeypatch, lambda fun, call, index: _result(call.start, success=False,
                                                                status=0, nfev=100))
    _, diagnostics = solve_framewise_targets(
        _Kinematics(), np.zeros((1, 3)), np.eye(3)[None], initial_q=np.array([0.0])
    )
    diagnostic = diagnostics[0]
    assert diagnostic["optimizer_success"] is False
    assert diagnostic["optimizer_status"] == 0
    assert diagnostic["optimizer_nfev"] == 100
    assert diagnostic["max_nfev"] == 100
    assert diagnostic["position_error_m"] == 0.0


@pytest.mark.parametrize("bad", [
    np.zeros((1, 2)),
    np.full((1, 3), np.nan),
    np.zeros((2, 3)),
])
def test_bad_targets_are_rejected(bad):
    with pytest.raises(ValueError):
        solve_framewise_targets(
            _Kinematics(), bad, np.eye(3)[None], initial_q=np.array([0.0])
        )


def test_reflected_rotation_is_rejected():
    reflection = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="proper rotations"):
        solve_framewise_targets(
            _Kinematics(), np.zeros((1, 3)), reflection[None],
            initial_q=np.array([0.0]),
        )


def test_states_and_prefix_are_range_and_dimension_checked():
    positions, rotations = _targets(2)
    with pytest.raises(ValueError, match="initial_q"):
        solve_framewise_targets(
            _Kinematics(), positions, rotations, initial_q=np.array([2.0])
        )
    with pytest.raises(ValueError, match="frozen_prefix_q"):
        solve_framewise_targets(
            _Kinematics(), positions, rotations, initial_q=np.array([0.0]),
            frozen_prefix_q=np.array([[2.0]], dtype=np.float32),
        )
    with pytest.raises(ValueError, match="longer"):
        solve_framewise_targets(
            _Kinematics(), positions, rotations, initial_q=np.array([0.0]),
            frozen_prefix_q=np.zeros((3, 1), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="frozen_prefix_q"):
        solve_framewise_targets(
            _Kinematics(), positions, rotations, initial_q=np.array([0.0]),
            frozen_prefix_q=np.zeros((1, 2), dtype=np.float32),
        )


def test_callback_cancellation_propagates(monkeypatch):
    _patch_solver(monkeypatch, lambda fun, call, index: _result(call.start))

    def cancel(frame, rows):
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        solve_framewise_targets(
            _Kinematics(), np.zeros((1, 3)), np.eye(3)[None],
            initial_q=np.array([0.0]), checkpoint=cancel,
        )

    def cancel_report(row):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        solve_framewise_targets(
            _Kinematics(), np.zeros((1, 3)), np.eye(3)[None],
            initial_q=np.array([0.0]), report=cancel_report,
        )
