"""Functional tests of RQ-only adapters with known geometry and motion."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'experiments/numerical-research'))
hand=importlib.import_module('research.hand')
objects=importlib.import_module('research.objects')
arm=importlib.import_module('research.arm')


def scene():
    from viki.perception.triangulate import _Cam
    k=np.array([[400.,0,320],[0,400.,240],[0,0,1]])
    cams={}
    for name,x in [('a',-.1),('b',.1)]:
        transform=np.eye(4);transform[0,3]=x
        cams[name]=_Cam(name,dict(K=k,dist=[0]*5,T_wc=transform))
    point=np.array([.02,.04,1.])
    obs=dict(uv=[],lm_score=[],depth_m=[],depth_valid=[],depth_spread_m=[],host_timestamp_us=[])
    rgbd={};rows={}
    for i,c in enumerate(cams):
        rows[c,0]=i
        obs['uv'].append(np.tile(cams[c].project(point)[0],(21,1)))
        obs['lm_score'].append(np.ones(21));obs['depth_m'].append(np.ones(21))
        obs['depth_valid'].append(np.ones(21,bool));obs['depth_spread_m'].append(np.zeros(21))
        obs['host_timestamp_us'].append(i)
        rgbd[c,i]=(np.tile(point,(21,1)),np.ones(21)*(1 if c=='a' else 3))
    obs={k:np.asarray(v) for k,v in obs.items()}
    return dict(times=np.array([0]),start=0,obs=obs,cams=cams,rows=rows,rgbd=rgbd),point


def test_hand_linear_robust_and_rgbd_use_selected_views():
    data,point=scene()
    for method in ('F1','F2','F3','F4'):
        xyz,confidence=hand.reconstruct(data,['a','b'],method)
        assert np.allclose(xyz,point,atol=1e-6)
        assert (confidence>0).all()
    data['rgbd']['b',1]=(np.tile(point+[.04,0,0],(21,1)),np.ones(21)*3)
    mean,_=hand.reconstruct(data,['a','b'],'F1')
    weighted,_=hand.reconstruct(data,['a','b'],'F2')
    assert mean[0,0,0]==pytest.approx(.04)
    assert weighted[0,0,0]==pytest.approx(.05)
    one,_=hand.reconstruct(data,['a'],'RGBD')
    assert np.allclose(one,point)
    missing,confidence=hand.reconstruct(data,['a'],'F5',shift_camera='a',shift_frames=1)
    assert np.isnan(missing).all() and (confidence==0).all()


def test_object_baselines_track_known_rigid_motion_and_exclude_anchor():
    rng=np.random.default_rng(2026)
    cloud=rng.normal(size=(200,3))*.014
    clouds=[cloud+np.array([.001*i,0,0]) for i in range(4)]
    reference=np.tile(np.eye(4),(4,1,1))
    reference[:,0,3]=np.arange(4)*.001
    for method in ('O2','O3','O4'):
        pred=objects.baseline(clouds,method)
        assert np.isfinite(pred).all()
        m=objects.evaluate(pred,reference,np.ones(4,bool),0)
        assert m['translation_mean_mm']<.01
        assert m['matched_count']==3
    static=objects.evaluate(objects.baseline(clouds,'O1'),reference,np.ones(4,bool),0)
    assert static['translation_mean_mm']==pytest.approx(2.)
    assert np.isnan(objects.baseline([np.empty((0,3))]*4,'O3')).all()


def test_object_evaluation_uses_one_alignment_after_rotation():
    reference=np.tile(np.eye(4),(4,1,1));reference[:,0,3]=np.arange(4)*.01
    offset=np.eye(4);offset[:3,:3]=Rotation.from_euler('z',40,degrees=True).as_matrix()
    offset[:3,3]=[.1,.2,.3]
    prediction=reference@offset
    assert objects.evaluate(prediction,reference,np.ones(4,bool),0)['translation_mean_mm']<1e-6
    prediction[-1,0,3]+=.03
    assert objects.evaluate(prediction,reference,np.ones(4,bool),0)['translation_mean_mm']>9.


def test_rq1_geometry_speed_and_shift_helpers():
    from types import SimpleNamespace
    h=importlib.import_module('research.hand')
    cams={c:SimpleNamespace(C=np.array([x,y,0.5]))
          for c,(x,y) in {'a':(1.,0.),'b':(0.,1.),'c':(-1.,0.)}.items()}
    obs={'lm_score':np.ones((3,21)),'uv':np.zeros((3,21,2)),
         'host_timestamp_us':np.zeros(3,int)}
    data=dict(cams=cams,start=0,times=np.arange(6)*1000000,
              obs=obs,rows={('a',0):0,('b',0):1,('c',0):2},rgbd={},
              reference=np.zeros((6,21,3)),reference_valid=np.ones((6,21),bool))
    g=h.camera_geometry(data,('a','b','c'))
    assert g['optical_center_distance_m_count']==3
    assert g['ray_angle_deg_count']==3
    assert g['angular_coverage_deg']>0 and g['joint_views_max']==3
    losses=h.view_losses(data,('a','b','c'))
    assert losses['reference_joints_no_rgbd_lift']==21 and losses['reference_joints_no_views']==105
    data['reference'][:,0,0]=np.array([0.,.005,.02,.05,.06,.07])
    masks=h.speed_frame_masks(data,.02)
    assert masks['slow'].sum()>0 and masks['fast'].sum()>0
    d=importlib.import_module('research.design')
    nested={'2':['a','b'],'4':['a','b','c','d'],'8':['a','b','c','d','e','f','g','h']}
    execute=importlib.import_module('research.execute')
    assert execute.validate_camera_sets({'camera_sets':nested})[2]==('a','b')
    with pytest.raises(execute.MissingInput,match='nested'):
        execute.validate_camera_sets({'camera_sets':{'2':['a','z'],'4':nested['4'],'8':nested['8']}})


def test_rq1_protocol_generator_uses_frozen_windows_and_sets():
    protocols=importlib.import_module('research.protocols')
    sets={'2':['a','b'],'4':['a','b','c','d'],'8':['a','b','c','d','e','f','g','h']}
    assert protocols.rq1_protocol('1.1',676,sets,.06)=={'frames':676,'start_frame':0}
    p=protocols.rq1_protocol('1.2',676,sets,.06)
    assert p['frames']==676 and p['start_frame']==0 and p['camera_sets']==sets
    p=protocols.rq1_protocol('1.4',676,sets,.06)
    assert p['frames']==666 and p['start_frame']==5
    assert p['wrist_speed_threshold_m_s']==.06
    with pytest.raises(ValueError,match='threshold'):
        protocols.rq1_protocol('1.4',676,sets,None)


def test_rq1_runner_filters_protocol_index():
    import csv, tempfile
    runners=importlib.import_module('research.numerical_runner') if False else None
    # runner lives at top level; import by path
    import importlib.util
    path=Path(__file__).resolve().parents[3]/'experiments/numerical-research/run_rq1.py'
    spec=importlib.util.spec_from_file_location('run_rq1',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as tmp:
        idx=Path(tmp)/'index.csv'
        with idx.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['key','series','episode','factors','protocol'])
            w.writeheader()
            for key,series,ep in [('a','1.1','e1'),('b','1.2','e1'),('c','1.1','e2')]:
                w.writerow(dict(key=key,series=series,episode=ep,factors='{}',protocol='p.json'))
        assert [r['key'] for r in module.select_rows(idx,['1.1'],None,None)]==['a','c']
        assert [r['key'] for r in module.select_rows(idx,['1.1'],['e2'],None)]==['c']
        assert [r['key'] for r in module.select_rows(idx,None,None,2)]==['a','b']


def test_default_tracking_frame_keeps_outward_flange_normal():
    assert arm.default_tracking_frame('ur10')=='tool0'
    assert arm.default_tracking_frame('iiwa14')=='iiwa_link_ee_kuka'
    assert arm.default_tracking_frame('iiwa14_description')=='iiwa_link_ee_kuka'


def test_quadratic_cost_is_existing_huber_quadratic_branch():
    from viki.retarget.cost import huber_loss,huber_irls_weights
    _,options=arm.settings('C5')
    residual=np.array([0.,.04,3.,100.])
    assert np.array_equal(huber_loss(residual,options.huber_delta),.5*residual**2)
    assert np.array_equal(huber_irls_weights(residual,options.huber_delta),np.ones(4))
    assert arm.settings('C1')[0].velocity==0
    assert arm.settings('C6')[0].orientation==0


def test_sequential_bounds_constrain_transitions_and_are_restored(monkeypatch):
    from types import SimpleNamespace
    kin=SimpleNamespace(q_min=np.array([-2.]),q_max=np.array([2.]),q_reference=np.zeros(1),velocity_limit=np.array([.5]))
    def solve(k,*args,**kwargs):
        return SimpleNamespace(q=k.q_max[None].copy())
    monkeypatch.setattr(arm,'solve_trajectory',solve)
    weights,opts=arm.settings('C0')
    q,_=arm.sequential(kin,np.zeros((4,3)),np.tile(np.eye(3),(4,1,1)),np.ones(4),.1,weights,opts)
    assert np.all(np.abs(np.diff(q[:,0]))<=.05+1e-12)
    assert np.array_equal(kin.q_min,[-2.]) and np.array_equal(kin.q_max,[2.])


def test_mask_scores_keep_initial_assignment_and_count_later_switch():
    masks=importlib.import_module('research.masks')
    ref=np.zeros((3,4,4),int);ref[:,:2,:2]=1;ref[:,2:,2:]=2
    pred=np.stack([ref==1,ref==2],axis=1)
    pred[1:]=pred[1:,::-1]
    result=masks.score([101,102],pred,ref,automatic=True)
    first=result[0]
    assert first['assigned_prediction_id']==101
    assert first['iou_mean']==pytest.approx(1/3)
    assert first['id_switches']==1
    assert result[2]['visible_frames']==0 and result[2]['iou_mean'] is None
    missing=masks.score([],np.zeros((3,0,4,4),bool),ref,automatic=True)
    assert missing[0]['iou_mean']==0 and missing[0]['missed_visible_frames']==3


def test_one_condition_preserves_empty_source_frames(monkeypatch,tmp_path):
    execute=importlib.import_module('research.execute')
    design=importlib.import_module('research.design')
    data,point=scene()
    data['times']=np.array([0,33333])
    data['reference']=np.tile(point,(2,21,1));data['reference_valid']=np.ones((2,21),bool)
    monkeypatch.setattr(hand,'load',lambda *args:data)
    condition=design.Condition(1,'1.1','fixture',(('cameras',('a','b')),('method','F3')),())
    result=execute.run(condition,tmp_path,dict(frames=2),tmp_path/'work')
    assert result[0]['matched_count']==21 and result[0]['reference_count']==42
    assert result[0]['coverage']==.5
    with np.load(tmp_path/'work/hand.npz') as output:
        assert np.isnan(output['xyz'][1]).all()
        assert np.array_equal(output['timestamps'],[0,33333])


def test_m2_table_plane_depth_background_and_fallback():
    import cv2
    from research import m2_prompts
    K=np.array([[400.,0,320],[0,400.,240],[0,0,1]])
    dist=np.zeros(5)
    # Camera at z=1 looking down at the world table plane z=0.
    T=np.eye(4);T[:3,:3]=np.diag([1.,-1.,-1.]);T[:3,3]=[0.,0.,1.]
    depth=np.full((240,640),1000,np.uint16)
    depth[80:140,250:350]=500  # object above the table
    plane=m2_prompts.fit_table_plane(depth,K,dist,T,iterations=100,min_inliers=100)
    assert plane['method']=='ransac'
    assert abs(plane['normal'][2])>0.99 and abs(plane['z0'])<1e-3
    background=m2_prompts.plane_depth_mm(depth.shape,K,dist,T,plane['normal'],plane['offset'])
    assert np.allclose(background,1000,rtol=0,atol=1)
    # No valid depth -> known table plane fallback, still usable for a depth plate.
    empty=np.zeros((240,640),np.uint16)
    fallback=m2_prompts.fit_table_plane(empty,K,dist,T)
    assert fallback['method']=='fallback_known_table' and fallback['normal']==[0.,0.,1.]
    plate=m2_prompts.plane_depth_mm(empty.shape,K,dist,T,fallback['normal'],fallback['offset'])
    assert np.allclose(plate,1000,rtol=0,atol=1)


def test_oracle_box_prompt_is_tight_and_validation_free():
    from research import masks
    label=np.zeros((10,12),bool);label[2:5,3:7]=True
    assert masks.boxes_from_mask(label)==[3,2,7,5]
    assert masks.boxes_from_mask(np.zeros((10,12),bool)) is None
