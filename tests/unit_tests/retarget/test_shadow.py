from types import SimpleNamespace
import numpy as np
import pytest
from viki.retarget.shadow import shadow_commands


def test_shadow_mapping_keeps_all_fingers_and_records_limit_clipping():
    names=['universe']+[f'rh_{f}J{j}' for f in ('FF','MF','RF','LF') for j in (4,3,2,1)]+[f'rh_THJ{j}' for j in (5,4,3,2,1)]+['rh_LFJ5']
    model=SimpleNamespace(names=names,idx_qs=list(range(len(names))),getJointId=names.index,
        lowerPositionLimit=np.full(len(names),-.5),upperPositionLimit=np.full(len(names),.5))
    human=np.zeros((3,20));human[:,4:8]=[.1,.2,.3,.9];human[:,12]=-.8
    source_names=["thumb_abd","thumb_cmc","thumb_mcp","thumb_ip"]+[f"{f}_{a}" for f in ("index","middle","ring","pinky") for a in ("abd","mcp","pip","dip")]
    commands,order,clipped=shadow_commands(human,model,source_joint_names=source_names)
    assert len(order)==22
    np.testing.assert_array_equal(commands['rh_FFJ3'],[.2]*3)
    np.testing.assert_array_equal(commands['rh_FFJ1'],[.5]*3)
    assert clipped['rh_FFJ1']==3 and clipped['rh_RFJ4']==3
    assert not commands['rh_THJ3'].any() and not commands['rh_LFJ5'].any()
    with pytest.raises(ValueError,match='finite'):
        shadow_commands(np.full((1,20),np.nan),model,source_joint_names=source_names)


def test_shadow_velocity_warm_start_is_feasible_and_preserves_original_prior():
    from viki.retarget.shadow import velocity_feasible_initial
    prior=np.array([[0.,1.],[1.,0.],[0.,1.],[1.,0.]])
    before=prior.copy()
    initial=velocity_feasible_initial(prior,np.zeros(2),np.ones(2),np.array([1.,2.]),.1)
    assert np.all(np.abs(np.diff(initial,axis=0))<=np.array([.1,.2])+1e-12)
    assert initial.min()>=0 and initial.max()<=1
    np.testing.assert_array_equal(prior,before)


def test_keyframe_warm_start_checks_unsampled_frames_and_full_objective():
    from viki.retarget.shadow import _select_warm_start
    class ObstacleAtMiddle:
        nq=1
        q_min=np.array([-2.]);q_max=np.array([2.]);velocity_limit=np.array([20.])
        def set_frame(self,index):self.index=index
        def collision_margins(self,q):return np.array([.2-q[0]]) if self.index==1 else np.array([1.])
    initial=np.zeros((3,1));proposal=np.full((3,1),.8)
    selected,objective,checks=_select_warm_start(ObstacleAtMiddle(),initial,proposal,.1,
        lambda q:float(np.square(q-.8).sum()),workers=1)
    # Both endpoints are clear, but the intervening frame rejects the coarse
    # path. Retain the best fully feasible blend, not the last tested blend.
    assert not checks[0]['feasible_all_frames']
    np.testing.assert_allclose(selected,.2)
    assert objective<np.square(initial-.8).sum()
    np.testing.assert_array_equal(initial,np.zeros((3,1)))
