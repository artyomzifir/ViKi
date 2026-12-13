"""Bounded clearance refinement: profile, objective, guards and postcheck.

These cases were authored with the M3d extraction and **not executed** by
Goose; root runs them.  ``minimize`` is replaced by a deterministic stub so the
tests pin the archived objective/constraints/bounds/options, the full frame
indices, the float32 cast before the postcheck and the refusal paths without
needing Pinocchio.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import viki.retarget.refinement as rf
from viki.retarget import (
    CLEARANCE_REFINEMENT_PROFILES,
    SHADOW_CLEARANCE_REFINEMENT_V1,
    ClearanceRefinementProfile,
    get_clearance_refinement_profile,
    refine_clearance_frames,
)


class _Kinematics:
    nq = 1
    q_min = np.array([-1.0])
    q_max = np.array([1.0])

    def __init__(self, floor_margin=0.01, collision_margin=0.001):
        self.frames = []
        self.pose_calls = []
        self.floor = float(floor_margin)
        self.collision = float(collision_margin)

    def set_frame(self, frame):
        self.frames.append(int(frame))

    def pose(self, q):
        self.pose_calls.append(np.asarray(q, dtype=float).copy())
        return np.array([q[0], 0.0, 0.0]), np.eye(3)

    def pose_jacobian(self, q):
        return (np.array([q[0], 0.0, 0.0]), np.eye(3),
                np.array([[1.0], [0.0], [0.0]]), np.zeros((3, 1)))

    def floor_margins(self, q):
        return np.array([self.floor])

    def floor_linearization(self, q):
        return np.array([0.01]), np.array([[1.0]])

    def collision_margins(self, q):
        return np.array([self.collision])

    def collision_linearization(self, q):
        return np.array([0.001]), np.array([[0.0]])


def _result(x, *, success=True, message="ok"):
    return SimpleNamespace(
        x=np.atleast_1d(np.asarray(x, dtype=float)), success=success, message=message
    )


def _patch_minimize(monkeypatch, factory):
    calls = []

    def minimize(fun, x0, jac, method, bounds, constraints, options):
        calls.append(
            SimpleNamespace(
                fun=fun,
                jac=jac,
                start=np.asarray(x0, dtype=float),
                bounds=np.asarray(bounds, dtype=float),
                constraints=constraints,
                options=dict(options),
                method=method,
            )
        )
        return factory(calls[-1], len(calls) - 1)

    monkeypatch.setattr(rf, "minimize", minimize)
    return calls


def _path(values):
    return np.asarray(values, dtype=np.float32).reshape(-1, 1)


def _targets(frames, positions, rotations=None):
    if rotations is None:
        rotations = np.tile(np.eye(3), (frames, 1, 1))
    values = np.asarray(positions, dtype=float)
    assert values.shape == (frames,)
    targets = np.zeros((frames, 3))
    targets[:, 0] = values
    return targets, rotations


def test_profile_is_immutable_registered_and_preserves_archived_constants():
    profile = SHADOW_CLEARANCE_REFINEMENT_V1
    assert profile.name == "shadow-clearance-refinement-v1"
    assert profile.pose_position_weight == 100.0
    assert profile.pose_rotation_weight == 10.0
    assert profile.temporal_weight == 0.02
    assert profile.floor_reserve_m == 0.003
    assert profile.collision_reserve_m == 0.00001
    assert profile.bound_inset == 1e-7
    assert profile.maxiter == 100
    assert profile.ftol == 1e-12
    assert profile.pose_position_tolerance_m == 0.0015
    assert profile.pose_rotation_tolerance_rad == pytest.approx(np.deg2rad(1.0))
    assert get_clearance_refinement_profile(profile.name) is profile
    assert CLEARANCE_REFINEMENT_PROFILES[profile.name] is profile
    with pytest.raises(AttributeError):
        profile.temporal_weight = 0.03
    with pytest.raises(ValueError, match="unknown clearance-refinement profile"):
        get_clearance_refinement_profile("nope")
    with pytest.raises(ValueError, match="unsupported clearance-refinement profile"):
        refine_clearance_frames(
            _Kinematics(), _path([0.2]), *_targets(1, [0.25]), frames=[],
            profile=rf.ClearanceRefinementProfile(
                **{**profile.__dict__, "name": "shadow-clearance-refinement-v1"}
            ),
        )


def test_exact_objective_constraints_bounds_and_options(monkeypatch):
    calls = _patch_minimize(monkeypatch, lambda call, index: _result(0.25))
    kin = _Kinematics()
    q, ledger = refine_clearance_frames(
        kin, _path([0.2, 0.2]), *_targets(2, [0.25, 0.25]), frames=[1]
    )
    assert q.dtype == np.float32 and q.shape == (2, 1)
    call = calls[0]
    assert call.method == "SLSQP"
    assert call.options == {"maxiter": 100, "ftol": 1e-12}
    assert call.bounds.shape == (1, 2)
    np.testing.assert_allclose(call.bounds, [[-1.0 + 1e-7, 1.0 - 1e-7]])
    np.testing.assert_array_equal(call.start, [np.float64(np.float32(0.2))])
    np.testing.assert_allclose(call.constraints[0]["fun"](np.array([0.0])),
                               [0.01 - 0.003, 0.001 - 0.00001])
    np.testing.assert_allclose(call.constraints[0]["jac"](np.array([0.0])),
                               [[1.0], [0.0]])
    residual = np.array([100.0 * (0.5 - 0.25), 0.0, 0.0, 0.0, 0.0, 0.0,
                         0.02 * (0.5 - 0.2)])
    assert call.fun(np.array([0.5])) == pytest.approx(0.5 * float(residual @ residual))
    gradient = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02])
    assert call.jac(np.array([0.5]))[0] == pytest.approx(float(residual @ gradient))
    assert ledger[0]["frame"] == 1
    assert kin.frames == [1]


def test_frames_are_refused_when_duplicate_noninteger_or_out_of_range():
    positions, rotations = _targets(3, [0.0, 0.0, 0.0])
    kin = _Kinematics()
    for frames, match in (
        ([1, 1], "duplicate"),
        ([1.5], "integers"),
        ([True], "integers"),
        ([3], "outside"),
        ([-1], "outside"),
        ([0], "no previous"),
        ([1], "frozen prefix"),
    ):
        prefix = 2 if match == "frozen prefix" else 0
        with pytest.raises((TypeError, ValueError), match=match):
            refine_clearance_frames(
                kin, _path([0.1, 0.1, 0.1]), positions, rotations,
                frames=frames, frozen_prefix_frames=prefix,
            )
    with pytest.raises(ValueError, match="must have shape"):
        refine_clearance_frames(kin, np.zeros((2, 2), np.float32), *_targets(3, [0, 0, 0]),
                                frames=[1])
    with pytest.raises(ValueError, match="orthonormal"):
        refine_clearance_frames(
            kin, _path([0.1, 0.1]), *_targets(2, [0.1, 0.1], np.tile(np.ones((3, 3)), (2, 1, 1))),
            frames=[1],
        )


def test_prefix_is_bitwise_full_indices_and_float32_is_postchecked(monkeypatch):
    fitted = 0.123456789123

    def factory(call, index):
        # Every selected row must land on its target; a prior input row would
        # miss the tracking target and trip the postcheck (tested separately).
        return _result(fitted)

    _patch_minimize(monkeypatch, factory)
    kin = _Kinematics()
    q_in = _path([0.25, 0.3, 0.05, 0.4])
    before = q_in.copy()
    positions, rotations = _targets(4, [0.0, fitted, fitted, 0.0])
    seen = []
    q, ledger = refine_clearance_frames(
        kin, q_in, positions, rotations, frames=[2, 1], frozen_prefix_frames=1,
        report=lambda value: seen.append(dict(value)),
    )
    stored = np.float32(fitted)
    np.testing.assert_array_equal(q[:1], q_in[:1])
    np.testing.assert_array_equal(q[1], np.array([stored], np.float32))
    np.testing.assert_array_equal(q[3], q_in[3])
    np.testing.assert_array_equal(q_in, before)
    assert kin.frames == [1, 2]
    assert [row["frame"] for row in ledger] == [1, 2]
    assert [value["frame"] for value in seen] == [1, 2]
    # The row handed to the postcheck is the stored float32 value, not fitted.x.
    assert any(np.array_equal(call, np.array([stored])) for call in kin.pose_calls)
    assert ledger[0]["position_error_mm"] == pytest.approx(0.0, abs=1e-3)
    assert ledger[0]["orientation_error_deg"] == pytest.approx(0.0, abs=1e-6)
    assert ledger[0]["max_joint_change_rad"] == pytest.approx(abs(float(stored) - 0.3))
    assert ledger[0]["floor_m"] == 0.01 and ledger[0]["collision_margin_m"] == 0.001


def test_previous_refined_row_is_the_next_prior(monkeypatch):
    calls = _patch_minimize(
        monkeypatch, lambda call, index: _result(0.5 if index == 0 else call.start)
    )
    kin = _Kinematics()
    stored = float(np.float32(0.5))
    positions, rotations = _targets(3, [0.0, 0.5, 0.9])
    _, ledger = refine_clearance_frames(
        kin, _path([0.2, 0.4, 0.9]), positions, rotations, frames=[1, 2]
    )
    assert kin.frames == [1, 2]
    # SLSQP still starts from the requested row, as in the archived loop.
    np.testing.assert_array_equal(calls[0].start, [np.float64(np.float32(0.4))])
    np.testing.assert_array_equal(calls[1].start, [np.float64(np.float32(0.9))])
    # The temporal term of frame 2 uses the refined float32 row of frame 1.
    probe = 0.7
    gradient = calls[1].jac(np.array([probe]))[0]
    # gradient = 100**2 * (probe - target) + 0.02**2 * (probe - prior)
    prior = probe - (gradient - 100.0**2 * (probe - 0.9)) / 0.02**2
    assert prior == pytest.approx(stored, abs=1e-9)
    assert [row["frame"] for row in ledger] == [1, 2]


def test_failed_postcheck_raises_and_reports_optimizer_success_separately(monkeypatch):
    _patch_minimize(monkeypatch, lambda call, index: _result(0.5, success=False,
                                                             message="iteration limit"))
    kin = _Kinematics(collision_margin=-0.002)
    with pytest.raises(RuntimeError, match="same-constraint local refinement failed"):
        refine_clearance_frames(
            kin, _path([0.2, 0.2]), *_targets(2, [0.0, 0.5]), frames=[1]
        )
    kin = _Kinematics()
    _patch_minimize(monkeypatch, lambda call, index: _result(0.9, success=False,
                                                             message="iteration limit"))
    with pytest.raises(RuntimeError, match="same-constraint local refinement failed"):
        refine_clearance_frames(
            kin, _path([0.2, 0.2]), *_targets(2, [0.0, 0.5]), frames=[1]
        )
