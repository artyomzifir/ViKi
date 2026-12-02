import json

import numpy as np
import pytest

from viki.contracts import ScenePreparationConfig,SceneCleaningConfig,ObjectAssetConfig
from viki.perception import load_recorded_object_track
from viki.reconstruction import (prepare_scene_inputs,clean_scene_inputs,build_scene_objects,
    object_asset_artifact,load_object_asset_motion,reconstruction_artifact)
from viki.reconstruction.objects import fuse_object_surfaces,projected_object_mask
from viki.retarget import write_hdf5_archive
from viki.retarget.plans import register_plan
from viki.runs import recording,atomic_json,freshness
from viki.synthesis import save_scene_recipe


class NoPerson:
    metadata={'backend':'synthetic_fixture'}
    def __call__(self,rgb):
        return {key:np.zeros(rgb.shape[:2],bool) for key in ('person','objects')}


@pytest.fixture
def object_scene(recorded_episode):
    ep=recorded_episode
    ep.segmentation_dir.mkdir(parents=True)
    xx,yy=np.meshgrid(np.linspace(-.08,.08,33),np.linspace(-.08,.08,33))
    prior=np.column_stack((xx.ravel(),yy.ravel(),np.zeros(xx.size)))
    np.savez_compressed(ep.object_models_npz,schema='viki_object_models_v2',
        object_ids=np.array([2]),object_labels=np.array(['manipulated_object']),
        model_offsets=np.array([0,len(prior)]),model_xyz_object=prior,
        rotation_world_object=np.tile(np.eye(3),(3,1,1,1)),
        translation_world=np.array([[[0,0,1.]],[[0,0,1.01]],[[0,0,1.02]]]),
        track_confidence=np.array([[1.],[.1],[1.]]),contact=np.zeros((3,1),bool),metrics_json='{"source":"synthetic"}')
    prepared=prepare_scene_inputs(ep,ScenePreparationConfig(max_frames=3,max_width=96,max_points=1000))
    clean=clean_scene_inputs(ep,prepared['run_id'],SceneCleaningConfig(inpaint_backend='telea',dilate_px=0),segmenter=NoPerson())
    # 96px fixture: one depth pixel spans 12.5mm, so its diagonal needs a
    # different edge budget from the 640px production observations.
    asset=build_scene_objects(ep,clean['run_id'],ObjectAssetConfig(voxel_m=.005,min_frame_support=1,max_edge_m=.04))
    return ep,prepared['run_id'],clean['run_id'],asset['run_id']


def _trained(ep,clean_id):
    source=reconstruction_artifact(ep,clean_id,'scene.json')
    scene=json.loads(source.read_text())
    with recording(ep,'scene_train',config={'backend':'synthetic_fixture'},inputs=[source]) as run:
        run.add_dependency('scene_clean',clean_id)
        scene.update(run_id=run.run_id,gaussian_seed='gaussians.ply')
        scene['metrics']['trained_gaussians']=True
        atomic_json(run.directory/'scene.json',scene)
        (run.directory/'gaussians.ply').write_bytes((source.parent/'gaussians_init.ply').read_bytes())
        run.complete([run.directory/'scene.json',run.directory/'gaussians.ply'])
        return run.run_id


def _plan(ep,stamps):
    n=len(stamps)
    with recording(ep,'retarget',config={'backend':'synthetic_fixture'}) as run:
        path=run.directory/'plan.h5'
        write_hdf5_archive(path,{'q':np.zeros((n,2)),'timestamps':np.asarray(stamps,dtype=np.int64),'fps':15.,
            'coordinate_frame':'rig','robot_key':'fixture','gripper_model':'fixture','gripper_command':np.zeros((n,1)),
            'robot_joint_placements_calibration':np.tile(np.eye(4),(n,1,1,1)),
            'robot_visuals_json':json.dumps([{'parent_joint':0,'placement':np.eye(4).tolist(),
                                           'primitive':{'type':'sphere','radius':.01}}])})
        run.complete([path]);run_id=run.run_id
    register_plan(ep,'fixture',run_id)
    return run_id


def test_object_asset_uses_measured_surface_excludes_holdout_and_keeps_uncertainty(object_scene):
    ep,_,_,asset=object_scene
    meta=json.loads(object_asset_artifact(ep,asset,'objects.json').read_text())
    assert meta['metrics']['vertices']>20 and meta['metrics']['triangles']>10
    assert not meta['metrics']['watertight']
    assert not meta['prior_provenance']['pose_estimated_by_asset_stage']
    evaluation=json.loads(object_asset_artifact(ep,asset,'evaluation.json').read_text())
    assert all(o['frame']!=1 for o in evaluation['observations'])
    with np.load(object_asset_artifact(ep,asset,'surface.npz')) as data:
        assert len(data['xyz_object'])!=33**2  # not a copy of supplied prior
        assert np.isfinite(data['xyz_object']).all()
        assert np.max(np.abs(data['xyz_object'][:,2]))<1e-5
    motion=load_object_asset_motion(ep,asset)
    assert motion.timestamps_us==[0,66667,133334]
    assert motion.valid==[True,False,True]
    with pytest.raises(ValueError,match='escapes'):
        object_asset_artifact(ep,asset,'../../../../meta.json')


def test_reclean_masks_target_and_does_not_trust_bad_pose_frames(object_scene):
    ep,prepared,_,asset=object_scene
    cleaned=clean_scene_inputs(ep,prepared,SceneCleaningConfig(inpaint_backend='telea',dilate_px=0,object_run_id=asset),segmenter=NoPerson())
    path=reconstruction_artifact(ep,cleaned['run_id'],'scene.json')
    scene=json.loads(path.read_text())
    assert scene['object_run_id']==asset
    assert scene['metrics']['excluded_object_id']==2
    record=next(r for r in scene['observations'] if r['frame']==1)
    with np.load(path.parent/record['path']) as data:
        assert not data['observed_rgb'].any()
        # Unknown object-covered surface has no fabricated metric depth.
        assert np.isnan(data['depth_m'][32,48])
        assert data['depth_weight'][32,48]==0


def test_recipe_requires_object_free_background_and_exact_clock(object_scene):
    ep,prepared,old_clean,asset=object_scene
    old_scene=_trained(ep,old_clean)
    with pytest.raises(ValueError,match='reclean'):
        save_scene_recipe(ep,old_scene,object_run_id=asset)
    clean=clean_scene_inputs(ep,prepared,SceneCleaningConfig(inpaint_backend='telea',dilate_px=0,object_run_id=asset),segmenter=NoPerson())
    scene=_trained(ep,clean['run_id'])
    bad_plan=_plan(ep,[0,66668,133334])
    with pytest.raises(ValueError,match='exact plan timestamps'):
        save_scene_recipe(ep,scene,plan_id=bad_plan,object_run_id=asset)
    plan=_plan(ep,[0,66667,133334])
    recipe=save_scene_recipe(ep,scene,plan_id=plan)
    assert recipe['object_run_id']==asset
    assert recipe['validation']['invalid_object_frames']==1
    assert recipe['validation']['grasp_success']=='unverified'
    assert 'object_assets' not in recipe['pending']
    assert 'object_motion_composition' not in recipe['pending']
    assert not recipe['synthesis_ready']
    ep.object_models_npz.write_bytes(b'changed prior')
    assert freshness(ep,'scene_prepare',recipe['run_id'])['state']=='stale'


def test_voxel_support_counts_times_not_number_of_cameras():
    cfg=ObjectAssetConfig(voxel_m=.005,min_frame_support=2)
    xyz=np.array([[0,0,0],[.001,0,0],[.002,0,0],[.01,0,0],[.011,0,0]],float)
    _,_,_,support=fuse_object_surfaces(xyz,np.zeros((5,3)),np.empty((0,3),int),np.array([0,0,1,0,0]),cfg)
    assert support.tolist()==[2]


def test_projected_envelope_respects_nearer_occluder_and_camera_plane():
    depth=np.ones((64,64));depth[:32]=.5
    K=np.array([[80.,0,31.5],[0,80.,31.5],[0,0,1]])
    pose=np.eye(4);pose[2,3]=1
    bounds={'min':[-.1,-.1,-.05],'max':[.1,.1,.05]}
    mask=projected_object_mask(depth,K,np.eye(4),pose,bounds)
    assert not mask[:32].any() and mask[32:].any()
    pose[2,3]=0
    assert not projected_object_mask(depth,K,np.eye(4),pose,bounds).any()


def test_object_track_rejects_clock_mismatch_and_unknown_id(object_scene):
    ep,_,_,_=object_scene
    with pytest.raises(ValueError,match='unknown'):
        load_recorded_object_track(ep,99)
    (ep.raw_dir/'timestamps.json').write_text('[{"sync_us":0}]')
    with pytest.raises(ValueError,match='clock'):
        load_recorded_object_track(ep,2)
