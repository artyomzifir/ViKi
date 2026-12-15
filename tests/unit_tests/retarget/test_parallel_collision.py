import numpy as np
import pytest
from viki.retarget.parallel import ParallelCollisionKinematics
from viki.retarget.solver import _trajectory_min_collision_margin


class PassiveGeometry:
    nq=2
    def set_frame(self,index):self.index=index
    def collision_linearization(self,q):
        return np.array([q[0]+self.index,q[1]-self.index]),np.array([[1.,0],[0,1.]])
    def collision_margins(self,q):return self.collision_linearization(q)[0]
    def floor_linearization(self,q):return np.array([q.sum()+self.index]),np.array([[1.,1.]])


def test_parallel_collision_sweeps_preserve_frame_order_jacobians_and_margins():
    base=PassiveGeometry();q=np.arange(30,dtype=float).reshape(15,2)*.1
    parallel=ParallelCollisionKinematics(base,workers=2)
    rows=parallel.trajectory_collision_linearization(q)
    for i,(m,j) in enumerate(rows):
        base.set_frame(i);expected=base.collision_linearization(q[i])
        np.testing.assert_array_equal(m,expected[0]);np.testing.assert_array_equal(j,expected[1])
    frames=np.arange(len(q))[::-1]
    assert _trajectory_min_collision_margin(parallel,q,frames)==_trajectory_min_collision_margin(base,q,frames)
    with pytest.raises(ValueError):ParallelCollisionKinematics(base,workers=0)
