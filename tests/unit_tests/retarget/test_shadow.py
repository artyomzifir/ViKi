from types import SimpleNamespace
import numpy as np
import pytest
from viki.retarget.shadow import shadow_commands


def test_vendor_mount_transfers_frames_and_retains_complete_articulated_wrist():
    import xml.etree.ElementTree as ET
    from viki.retarget.shadow import _attach_vendor_shadow, _fixed_link_transform
    arm = ET.fromstring('''<robot><link name="wrist_3_link"/><link name="tool0"/>
      <joint name="tool" type="fixed"><parent link="wrist_3_link"/><child link="tool0"/>
      <origin xyz="0 0 0" rpy="0 0 1.5707963267948966"/></joint></robot>''')
    reference = ET.fromstring('''<robot>
      <joint name="flange" type="fixed"><parent link="ra_wrist_3_link"/><child link="ra_flange"/>
      <origin xyz="0 0 0" rpy="0 -1.5707963267948966 1.5707963267948966"/></joint>
      <joint name="mount" type="fixed"><parent link="ra_flange"/><child link="rh_forearm"/>
      <origin xyz="0.012 0 0" rpy="1.5707963267948966 0 1.5707963267948966"/></joint></robot>''')
    shadow = ET.fromstring('''<robot><link name="world"/><link name="rh_forearm"/>
      <link name="rh_wrist"/><link name="rh_palm"/>
      <joint name="rh_world_joint" type="fixed"><parent link="world"/><child link="rh_forearm"/></joint>
      <joint name="rh_WRJ2" type="revolute"><parent link="rh_forearm"/><child link="rh_wrist"/>
      <origin xyz="0 -0.010 0.21301"/><axis xyz="0 1 0"/><limit lower="-1" upper="1"/></joint>
      <joint name="rh_WRJ1" type="revolute"><parent link="rh_wrist"/><child link="rh_palm"/>
      <origin xyz="0 0 0.034"/><axis xyz="1 0 0"/><limit lower="-1" upper="1"/></joint></robot>''')
    _attach_vendor_shadow(arm, shadow, reference)
    actual = _fixed_link_transform(arm, 'wrist_3_link', 'rh_forearm')
    expected = _fixed_link_transform(reference, 'ra_wrist_3_link', 'rh_forearm')
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(actual[:3, :3], np.diag([-1., -1., 1.]), atol=1e-12)
    np.testing.assert_allclose(actual[:3, 3], [0, 0, .012], atol=1e-12)
    with pytest.raises(ValueError,match='moving joint'):
        _fixed_link_transform(arm,'wrist_3_link','rh_palm')
    assert arm.find("link[@name='rh_forearm']") is not None
    assert arm.find("link[@name='rh_wrist']") is not None
    assert arm.find("joint[@name='rh_WRJ1']").get('type') == 'revolute'
    assert arm.find("joint[@name='rh_WRJ2']").get('type') == 'revolute'
    assert arm.find("joint[@name='rh_WRJ1']/limit") is not None
    assert arm.find("joint[@name='viki_flange_to_shadow_palm']") is None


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


def test_complete_shadow_mapping_retains_two_explicit_wrist_coordinates():
    fingers=[f'rh_{f}J{j}' for f in ('FF','MF','RF','LF') for j in (4,3,2,1)]+[f'rh_THJ{j}' for j in (5,4,3,2,1)]+['rh_LFJ5']
    names=['universe','rh_WRJ2','rh_WRJ1',*fingers]
    model=SimpleNamespace(names=names,idx_qs=list(range(len(names))),getJointId=names.index,
        lowerPositionLimit=np.full(len(names),-.5),upperPositionLimit=np.full(len(names),.5))
    source=["thumb_abd","thumb_cmc","thumb_mcp","thumb_ip"]+[f"{f}_{a}" for f in ("index","middle","ring","pinky") for a in ("abd","mcp","pip","dip")]
    commands,order,_=shadow_commands(np.zeros((2,20)),model,source_joint_names=source)
    assert len(order)==24
    assert not commands['rh_WRJ1'].any() and not commands['rh_WRJ2'].any()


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
