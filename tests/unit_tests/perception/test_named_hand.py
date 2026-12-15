import json
from types import SimpleNamespace
import numpy as np
import pytest
from viki.contracts import Episode
from viki.perception import hand_model as hm,load_fitted_hand_joints
from viki.retarget.shadow import shadow_commands


def test_real_pinocchio_layout_maps_each_human_finger_by_name(tmp_path):
    pin=pytest.importorskip('pinocchio')
    fingers=('thumb','index','middle','ring','pinky')
    params=hm.HandParams(root_xyz={f:np.array([.04,.02*i,0.]) for i,f in enumerate(fingers)},
        root_rpy={f:np.zeros(3) for f in fingers},bone_len={f:np.array([.035,.025,.02]) for f in fingers},
        radius={f:np.full(3,.008) for f in fingers})
    hand=hm.build(params)
    q=np.tile(pin.neutral(hand.model),(2,1))
    for name,value in {'index_mcp':.23,'thumb_abd':.13,'pinky_abd':-.17}.items():
        q[:,hand.model.idx_qs[hand.model.getJointId(name)]]=value
    ep=Episode(tmp_path/'episode');ep.root.mkdir()
    np.savez(ep.cln_npz,timestamps=np.array([0,33333]),hand_fit_joint_angles=q,
        geometry_hand_params_json=json.dumps(params.as_dict()))
    before=ep.cln_npz.read_bytes()
    track=load_fitted_hand_joints(ep)
    assert track.joint_names[0]=='index_abd'  # parser order differs from FINGERS insertion order
    names=['universe']+[f'rh_{f}J{j}' for f in ('FF','MF','RF','LF') for j in (4,3,2,1)]+[f'rh_THJ{j}' for j in (5,4,3,2,1)]+['rh_LFJ5']
    model=SimpleNamespace(names=names,idx_qs=list(range(len(names))),getJointId=names.index,
        lowerPositionLimit=np.full(len(names),-1.),upperPositionLimit=np.full(len(names),1.))
    commands,_,_=shadow_commands(track.joint_angles,model,source_joint_names=track.joint_names)
    np.testing.assert_allclose(commands['rh_FFJ3'],.23)
    np.testing.assert_allclose(commands['rh_THJ5'],.13)
    np.testing.assert_allclose(commands['rh_LFJ4'],-.17)
    assert ep.cln_npz.read_bytes()==before
    # Even a different serialized column order must produce the same commands.
    reverse=np.arange(20)[::-1]
    reordered,_,_=shadow_commands(track.joint_angles[:,reverse],model,source_joint_names=tuple(track.joint_names[i] for i in reverse))
    for name in commands:np.testing.assert_array_equal(commands[name],reordered[name])


def test_unnamed_fitted_coordinates_are_rejected_instead_of_guessed(tmp_path):
    ep=Episode(tmp_path);np.savez(ep.cln_npz,timestamps=[0],hand_fit_joint_angles=np.zeros((1,27)))
    with pytest.raises(ValueError,match='no named joint layout'):
        load_fitted_hand_joints(ep)
