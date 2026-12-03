"""Paper objective helpers and a small whole-trajectory solve."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from viki.retarget.cost import (
    difference_matrix,
    huber_irls_weights,
    huber_loss,
    joint_difference_matrix,
)
from viki.retarget.solver import (
    BatchOptions,
    BatchWeights,
    _local_floor_support,
    solve_sequential_baseline,
    solve_trajectory,
)


class LinearXY:
    nq = 2
    q_min = np.array([-2.0, -2.0])
    q_max = np.array([2.0, 2.0])
    velocity_limit = np.array([20.0, 20.0])
    q_reference = np.zeros(2)

    def pose(self, q):
        return np.array([q[0], q[1], 0.0]), np.eye(3)

    def integrate(self, q, dq):
        return np.asarray(q) + np.asarray(dq)

    def collision_linearization(self, q):
        return np.empty(0), np.empty((0, 2))


class RevoluteZ:
    nq = 1
    q_min = np.array([-np.pi])
    q_max = np.array([np.pi])
    velocity_limit = np.array([20.0])
    q_reference = np.zeros(1)

    def pose(self, q):
        return np.zeros(3), Rotation.from_rotvec([0.0, 0.0, q[0]]).as_matrix()

    def integrate(self, q, dq):
        return np.asarray(q) + np.asarray(dq)

    def collision_linearization(self, q):
        return np.empty(0), np.empty((0, 1))


class LinearZFloor:
    nq = 1
    q_min = np.array([-1.0])
    q_max = np.array([1.0])
    velocity_limit = np.array([20.0])
    q_reference = np.array([0.2])

    def pose(self, q):
        return np.array([0.0, 0.0, q[0]]), np.eye(3)

    def integrate(self, q, dq):
        return np.asarray(q) + np.asarray(dq)

    def collision_linearization(self, q):
        return np.empty(0), np.empty((0, 1))

    def floor_margins(self, q):
        return np.array([q[0]])

    def floor_linearization(self, q):
        return self.floor_margins(q), np.ones((1, 1))


class NonlinearCollision:
    nq = 1
    q_min = np.array([-1.0])
    q_max = np.array([1.0])
    velocity_limit = np.array([20.0])
    q_reference = np.array([0.4])

    def pose(self, q):
        return np.array([q[0], 0.0, 0.0]), np.eye(3)

    def integrate(self, q, dq):
        return np.asarray(q) + np.asarray(dq)

    def collision_margins(self, q):
        return np.array([0.25 - q[0] ** 2])

    def collision_linearization(self, q):
        return self.collision_margins(q), np.array([[-2.0 * q[0]]])


class CountingCollision(NonlinearCollision):
    def __init__(self):
        self.exact_calls = 0
        self.linearization_calls = 0

    @staticmethod
    def _margin(q):
        return np.array([0.25 - q[0] ** 2])

    def collision_margins(self, q):
        self.exact_calls += 1
        return self._margin(q)

    def collision_linearization(self, q):
        self.linearization_calls += 1
        return self._margin(q), np.array([[-2.0 * q[0]]])


def test_difference_operators_are_velocity_and_acceleration():
    x = np.array([0.0, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(difference_matrix(4, 1, 0.5) @ x, [1, 1, 1])
    np.testing.assert_allclose(difference_matrix(4, 2, 0.5) @ x, [0, 0])


def test_huber_is_quadratic_then_linear():
    np.testing.assert_allclose(huber_loss(np.array([0.5, 2.0]), 1.0), [0.125, 1.5])
    np.testing.assert_allclose(huber_irls_weights(np.array([0.5, 2.0]), 1.0), [1, np.sqrt(0.5)])


def test_floor_support_points_cover_mesh_and_common_primitives():
    vertices = np.array([[1.0, 0.0, -0.2], [-1.0, 0.0, 0.4], [0.0, 1.0, 0.1]])
    np.testing.assert_allclose(
        _local_floor_support(("vertices", vertices), np.array([0.0, 0.0, 1.0])),
        vertices[0],
    )
    np.testing.assert_allclose(
        _local_floor_support(("box", np.array([1.0, 2.0, 3.0])), np.ones(3)),
        [-1.0, -2.0, -3.0],
    )
    np.testing.assert_allclose(
        _local_floor_support(("cylinder", (0.3, 0.7)), np.array([0.0, 0.0, 1.0])),
        [0.0, 0.0, -0.7],
    )
    np.testing.assert_allclose(
        _local_floor_support(("cylinder", (0.3, 0.7)), np.array([1.0, 0.0, 0.0])),
        [-0.3, 0.0, 0.0],
    )
    direction = np.array([0.0, 0.6, 0.8])
    np.testing.assert_allclose(
        _local_floor_support(("capsule", (0.3, 0.7)), direction),
        -0.3 * direction + np.array([0.0, 0.0, -0.7]),
    )


def test_batch_solver_tracks_all_frames_in_one_problem():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    target = np.array([[0.0, 0.0, 0.0], [0.1, 0.05, 0.0], [0.2, 0.1, 0.0]])
    result = solve_trajectory(
        LinearXY(), target, np.tile(np.eye(3), (3, 1, 1)), np.ones(3), 0.1,
        BatchWeights(position=1, orientation=0, velocity=1e-5, acceleration=0, posture=0),
        BatchOptions(max_iterations=4, max_step_rad=0.2, collision_enabled=False),
    )
    assert result.q.shape == (3, 2)
    np.testing.assert_allclose(result.achieved_position[:, :2], target[:, :2], atol=2e-3)
    assert result.position_error_m.max() < 0.003
    totals = np.asarray([item["total"] for item in result.objective_history])
    assert np.all(np.diff(totals) <= 1e-10)


def test_batch_solver_enforces_inter_frame_velocity_limits():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    kinematics = LinearXY()
    kinematics.velocity_limit = np.array([0.25, 0.25])
    result = solve_trajectory(
        kinematics,
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.tile(np.eye(3), (3, 1, 1)),
        np.ones(3),
        0.1,
        BatchWeights(
            position=1.0,
            orientation=0.0,
            velocity=0.0,
            acceleration=0.0,
            posture=0.0,
        ),
        BatchOptions(max_iterations=5, collision_enabled=False),
    )
    assert float(np.max(np.abs(np.diff(result.q, axis=0) / 0.1))) <= 0.25 + 1e-7


def test_reported_objective_uses_the_final_trajectory_consistently():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    target = np.array([[0.8, 0.0, 0.0], [1.0, 0.0, 0.0]])
    dt = 0.1
    weights = BatchWeights(
        position=1.0,
        orientation=0.0,
        velocity=0.2,
        acceleration=0.0,
        posture=0.1,
    )
    options = BatchOptions(
        huber_delta=2.0,
        max_iterations=1,
        max_step_rad=0.2,
        collision_enabled=False,
    )
    result = solve_trajectory(
        LinearXY(),
        target,
        np.tile(np.eye(3), (2, 1, 1)),
        np.ones(2),
        dt,
        weights,
        options,
    )
    q_flat = result.q.reshape(-1)
    d1 = joint_difference_matrix(2, 2, 1, dt)
    expected_data = float(
        np.sum(huber_loss(result.position_error_m, options.huber_delta))
    )
    expected_velocity = float(weights.velocity * np.dot(d1 @ q_flat, d1 @ q_flat))
    expected_posture = float(weights.posture * np.dot(q_flat, q_flat))
    assert result.objective_terms == pytest.approx({
        "data": expected_data,
        "velocity": expected_velocity,
        "acceleration": 0.0,
        "posture": expected_posture,
        "total": expected_data + expected_velocity + expected_posture,
    })
    assert result.objective == pytest.approx(result.objective_terms["total"])
    assert result.objective_history[-1] == result.objective_terms


def test_zero_confidence_target_has_no_data_term_even_with_a_floor():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    target = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    result = solve_trajectory(
        LinearXY(),
        target,
        np.tile(np.eye(3), (3, 1, 1)),
        np.array([1.0, 0.0, 1.0]),
        0.1,
        BatchWeights(
            position=1.0,
            orientation=0.0,
            velocity=0.1,
            acceleration=0.0,
            posture=0.0,
        ),
        BatchOptions(
            huber_delta=2.0,
            confidence_floor=0.5,
            max_iterations=3,
            collision_enabled=False,
        ),
    )
    np.testing.assert_allclose(result.q, 0.0, atol=1e-9)
    assert result.objective_terms["data"] == pytest.approx(0.0)


def test_batch_solver_tracks_so3_orientation_term():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    angles = np.array([0.0, 0.2, 0.4])
    target_rotations = Rotation.from_rotvec(
        np.column_stack((np.zeros(3), np.zeros(3), angles))
    ).as_matrix()
    result = solve_trajectory(
        RevoluteZ(), np.zeros((3, 3)), target_rotations, np.ones(3), 0.1,
        BatchWeights(position=0, orientation=1, velocity=1e-6, acceleration=0, posture=0),
        BatchOptions(max_iterations=5, max_step_rad=0.2, collision_enabled=False),
    )
    np.testing.assert_allclose(result.q[:, 0], angles, atol=2e-3)
    assert np.rad2deg(result.orientation_error_rad.max()) < 0.2


def test_floor_is_a_hard_constraint_when_target_is_below_zero():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    result = solve_trajectory(
        LinearZFloor(), np.array([[0.0, 0.0, -0.3]]), np.eye(3)[None],
        np.ones(1), 0.1,
        BatchWeights(position=1, orientation=0, velocity=0, acceleration=0, posture=0),
        BatchOptions(max_iterations=5, max_step_rad=0.2, collision_enabled=False),
    )
    assert result.achieved_position[0, 2] >= -1e-9
    assert result.min_floor_margin >= -1e-9
    assert 0.3 <= result.position_error_m[0] < 0.31


def test_collision_is_rechecked_after_the_nonlinear_step():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    result = solve_trajectory(
        NonlinearCollision(),
        np.array([[1.0, 0.0, 0.0]]),
        np.eye(3)[None],
        np.ones(1),
        0.1,
        BatchWeights(position=1, orientation=0, velocity=0, acceleration=0, posture=0),
        BatchOptions(max_iterations=4, max_step_rad=0.2, collision_enabled=True),
    )
    assert result.q[0, 0] <= 0.5 + 1e-9
    assert result.min_collision_margin >= -1e-9


def test_current_collision_margin_is_reused_from_linearization():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    kinematics = CountingCollision()
    result = solve_trajectory(
        kinematics,
        np.array([[0.45, 0.0, 0.0]]),
        np.eye(3)[None],
        np.ones(1),
        0.1,
        BatchWeights(position=1, orientation=0, velocity=0, acceleration=0, posture=0),
        BatchOptions(max_iterations=1, max_step_rad=0.05, collision_enabled=True),
    )
    assert result.min_collision_margin >= -1e-9
    assert kinematics.linearization_calls == 1
    # One exact candidate acceptance check plus one final safety check. The
    # current trajectory is not swept a second time after linearisation.
    assert kinematics.exact_calls == 2


def test_sequential_baseline_reports_post_smoothing_constraint_violations():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    kinematics = LinearXY()
    kinematics.velocity_limit = np.array([0.5, 0.5])
    target = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    result = solve_sequential_baseline(
        kinematics,
        target,
        np.tile(np.eye(3), (3, 1, 1)),
        np.ones(3),
        0.1,
        BatchWeights(
            position=1.0,
            orientation=0.0,
            velocity=0.1,
            acceleration=0.1,
            posture=0.0,
        ),
        BatchOptions(
            max_iterations=6,
            max_step_rad=0.2,
            collision_enabled=False,
        ),
        smoothing_window=1,
    )
    assert result.q.shape == (3, 2)
    assert result.position_error_m.max() < 1e-3
    assert result.constraint_margins["velocity"] < 0.0
    assert result.objective_terms["velocity"] > 0.0
    assert result.objective_terms["total"] == pytest.approx(
        sum(
            result.objective_terms[key]
            for key in ("data", "velocity", "acceleration", "posture")
        )
    )


def test_sequential_baseline_holds_last_command_without_observation():
    pytest.importorskip("qpsolvers")
    if "osqp" not in pytest.importorskip("qpsolvers").available_solvers:
        pytest.skip("OSQP backend unavailable")
    result = solve_sequential_baseline(
        LinearXY(),
        np.array([[0.8, 0.0, 0.0], [-1.5, 0.0, 0.0], [0.8, 0.0, 0.0]]),
        np.tile(np.eye(3), (3, 1, 1)),
        np.array([1.0, 0.0, 1.0]),
        0.1,
        BatchWeights(
            position=1.0,
            orientation=0.0,
            velocity=0.0,
            acceleration=0.0,
            posture=0.1,
        ),
        BatchOptions(max_iterations=6, collision_enabled=False),
        smoothing_window=1,
    )
    np.testing.assert_allclose(result.q[1], result.q[0])

class FrameAwareConstraint:
    nq = 1
    q_min = np.array([-1.0])
    q_max = np.array([1.0])
    velocity_limit = np.array([2.0])

    def __init__(self):
        self.frame = 0

    def set_frame(self, frame):
        self.frame = frame

    def floor_margins(self, q):
        return np.array([q[0] + self.frame * 0.01])

    def collision_margins(self, q):
        return np.array([0.5 - q[0] ** 2 - self.frame * 0.001])


def test_parallel_constraint_margins_match_serial_with_passive_frame_indices():
    from viki.retarget.solver import trajectory_constraint_margins

    q = np.array([[-0.2], [0.1], [0.3], [-0.1], [0.4], [0.2]])
    frames = np.array([5, 4, 3, 2, 1, 0])
    serial = trajectory_constraint_margins(FrameAwareConstraint(), q, 0.1, frame_indices=frames)
    parallel = trajectory_constraint_margins(
        FrameAwareConstraint(), q, 0.1, frame_indices=frames, workers=2
    )
    assert parallel == serial
    with pytest.raises(ValueError, match="workers"):
        trajectory_constraint_margins(FrameAwareConstraint(), q, 0.1, workers=0)


def test_per_frame_joint_prior_preserves_an_unobserved_articulated_coordinate():
    class ArmAndFinger(LinearXY):
        def pose(self,q):return np.array([q[0],0.,0.]),np.eye(3)
    reference=np.column_stack([np.zeros(5),np.linspace(.1,.5,5)])
    result=solve_trajectory(ArmAndFinger(),np.zeros((5,3)),np.tile(np.eye(3),(5,1,1)),np.ones(5),.1,
        BatchWeights(position=1,orientation=0,velocity=0,acceleration=0,posture=1),BatchOptions(max_iterations=20),
        reference_trajectory=reference)
    np.testing.assert_allclose(result.q,reference,atol=1e-4)
    with pytest.raises(ValueError,match='reference_trajectory'):
        solve_trajectory(ArmAndFinger(),np.zeros((5,3)),np.tile(np.eye(3),(5,1,1)),np.ones(5),.1,
            BatchWeights(),BatchOptions(),reference_trajectory=np.zeros((4,2)))


def test_checkpoint_survives_report_cancellation_and_warm_recovers_same_target():
    target=np.tile([.8,-.3,0.],(4,1));rotations=np.tile(np.eye(3),(4,1,1))
    weights=BatchWeights(orientation=0,velocity=0,acceleration=0,posture=.001)
    opts=BatchOptions(max_iterations=30,max_step_rad=.05)
    states=[]
    def checkpoint(q,iteration,objective):states.append((q.copy(),iteration,objective))
    def cancelled(**values):
        if values.get('stage')=='retarget_solve' and values['frame']==3:raise KeyboardInterrupt('test interruption')
    with pytest.raises(KeyboardInterrupt):
        solve_trajectory(LinearXY(),target,rotations,np.ones(4),.1,weights,opts,checkpoint_callback=checkpoint,report=cancelled)
    assert states[-1][1]==3 and np.isfinite(states[-1][0]).all()
    previous=states[-1][0].copy()
    recovered=solve_trajectory(LinearXY(),target,rotations,np.ones(4),.1,weights,opts,initial_q=previous)
    complete=solve_trajectory(LinearXY(),target,rotations,np.ones(4),.1,weights,opts)
    np.testing.assert_allclose(recovered.q,complete.q,atol=1e-6)
    np.testing.assert_array_equal(previous,states[-1][0])


def test_collision_optimization_buffer_tightens_the_original_clearance():
    result=solve_trajectory(NonlinearCollision(),np.array([[.8,0,0]]),np.eye(3)[None],np.ones(1),.1,
        BatchWeights(orientation=0,velocity=0,acceleration=0,posture=0),
        BatchOptions(max_iterations=30,qp_tolerance=1e-7,collision_buffer_m=.01))
    assert result.min_collision_margin>=.00999
    assert result.q[0,0]<=np.sqrt(.24)+1e-5


def test_optional_buffer_does_not_make_a_physically_feasible_narrow_gap_infeasible():
    class NarrowGap(LinearXY):
        def collision_margins(self,q):return np.array([.00025-q[1],.00025+q[1]])
        def collision_linearization(self,q):
            return self.collision_margins(q),np.array([[0.,-1.],[0.,1.]])
    result=solve_trajectory(NarrowGap(),np.array([[.3,0,0]]),np.eye(3)[None],np.ones(1),.1,
        BatchWeights(orientation=0,velocity=0,acceleration=0,posture=0),
        BatchOptions(max_iterations=20,qp_tolerance=1e-8,collision_buffer_m=.001))
    np.testing.assert_allclose(result.q[0],[.3,0],atol=1e-4)
    assert result.min_collision_margin>=.000249


def test_rejected_large_proposal_is_stalled_not_converged(monkeypatch):
    # Simulate a bad local QP direction: every positive step increases the
    # exact target loss. Backtracking to zero must not certify convergence.
    import viki.retarget.solver as solver
    monkeypatch.setattr(solver, '_solve_qp', lambda *a, **kw: np.array([.2, 0.]))
    result=solve_trajectory(LinearXY(),np.array([[-.8,0,0]]),np.eye(3)[None],np.ones(1),.1,
        BatchWeights(orientation=0,velocity=0,acceleration=0,posture=0),BatchOptions())
    assert not result.converged
    assert result.termination_reason=='stalled'
    assert result.iterations==1
    np.testing.assert_array_equal(result.q,np.zeros((1,2)))


def test_floor_optimization_buffer_restores_margin_without_relaxing_physical_floor():
    class CurvedFloor(NonlinearCollision):
        def collision_linearization(self,q):return np.empty(0),np.empty((0,1))
        def floor_margins(self,q):return np.array([.25-q[0]**2])
        def floor_linearization(self,q):return self.floor_margins(q),np.array([[-2*q[0]]])
    result=solve_trajectory(CurvedFloor(),np.array([[.8,0,0]]),np.eye(3)[None],np.ones(1),.1,
        BatchWeights(orientation=0,velocity=0,acceleration=0,posture=0),
        BatchOptions(max_iterations=30,qp_tolerance=1e-7,floor_buffer_m=.01),initial_q=np.array([[.5]]))
    assert result.min_floor_margin>=.00999
    assert result.q[0,0]<=np.sqrt(.24)+1e-5


def test_quadratic_solver_matches_exact_reported_energy_with_all_regularizers():
    target=np.array([[.8,.2,0],[-.4,.6,0],[.3,-.5,0],[.9,.1,0]])
    dt=.1;weights=BatchWeights(orientation=0,velocity=.03,acceleration=.001,posture=.4)
    d1=difference_matrix(len(target),1,dt).toarray()
    d2=difference_matrix(len(target),2,dt).toarray()
    h=(1+2*weights.posture)*np.eye(len(target))+2*weights.velocity*d1.T@d1+2*weights.acceleration*d2.T@d2
    expected=np.linalg.solve(h,target[:,:2])
    result=solve_trajectory(LinearXY(),target,np.tile(np.eye(3),(len(target),1,1)),np.ones(len(target)),dt,
        weights,BatchOptions(max_iterations=30,huber_delta=10,collision_enabled=False,qp_tolerance=1e-8))
    np.testing.assert_allclose(result.q,expected,atol=1e-5)
    assert result.converged


def test_buffer_allows_descent_along_a_curved_boundary_without_physical_penetration():
    class Disk(LinearXY):
        def collision_margins(self,q):return np.array([1.-np.dot(q,q)])
        def collision_linearization(self,q):return self.collision_margins(q),-2*np.asarray(q)[None]
    states=[]
    result=solve_trajectory(Disk(),np.array([[.6,.8,0]]),np.eye(3)[None],np.ones(1),.1,
        BatchWeights(orientation=0,velocity=0,acceleration=0,posture=0),
        BatchOptions(max_iterations=50,huber_delta=10,qp_tolerance=1e-8,collision_buffer_m=.01),
        initial_q=np.array([[np.sqrt(.99),0.]]),checkpoint_callback=lambda q,*_:states.append(q.copy()))
    np.testing.assert_allclose(result.q[0],np.sqrt(.99)*np.array([.6,.8]),atol=.001)
    assert all(1.-float(np.sum(q*q))>=.005-1e-8 for q in states)
