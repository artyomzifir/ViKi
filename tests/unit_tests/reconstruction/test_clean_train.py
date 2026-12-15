import json
import numpy as np
import pytest

from viki.contracts import ScenePreparationConfig, SceneCleaningConfig, GaussianTrainingConfig
from viki.reconstruction import prepare_scene_inputs, clean_scene_inputs, reconstruction_artifact
from viki.reconstruction.clean import temporal_background
from viki.reconstruction.sampling import split_observations
from viki.reconstruction.train import validate_training_config, write_gaussians
from viki.runs import freshness


class Segmenter:
    metadata = {'backend':'synthetic_fixture'}
    def __call__(self,rgb):
        person = np.zeros(rgb.shape[:2],bool)
        person[10:14,10:14] = True
        return {'person':person,'objects':np.zeros_like(person)}


def test_temporal_completion_excludes_holdout_and_keeps_unknown_depth():
    rgb = np.zeros((3,8,8,3),np.uint8)
    rgb[0] = [255,0,0]; rgb[1] = [0,255,0]; rgb[2] = [0,0,255]
    z = np.ones((3,8,8),np.float32)
    z[0,2:4,2:4] = .5
    person = np.zeros((3,8,8),bool)
    person[:,5:7,5:7] = True
    excluded,motion,plate,plate_z,support,rgb_support = temporal_background(rgb,z,person,np.zeros_like(person),
                        threshold_m=.03,dilate_px=0,reference_indices=[0,1])
    assert motion[0,2:4,2:4].all()
    np.testing.assert_array_equal(plate[2,2],[0,255,0])
    assert not support[5:7,5:7].any()
    assert np.isnan(plate_z[5:7,5:7]).all()
    assert excluded[:,5:7,5:7].all()
    assert np.isfinite(plate_z[2,2])


def test_cleaned_dataset_keeps_source_and_propagates_freshness(recorded_episode):
    prepared = prepare_scene_inputs(recorded_episode,ScenePreparationConfig(max_frames=3,max_width=48,max_points=1000))
    source = reconstruction_artifact(recorded_episode,prepared['run_id'],'scene.json')
    before = source.read_bytes()
    result = clean_scene_inputs(recorded_episode,prepared['run_id'],SceneCleaningConfig(dilate_px=0,inpaint_backend="telea"),segmenter=Segmenter())
    output = reconstruction_artifact(recorded_episode,result['run_id'],'scene.json')
    scene = json.loads(output.read_text())
    assert scene['metrics']['human_mask_applied']
    assert len(scene['metrics']['temporal_holdout']) == 2
    assert not scene['metrics']['trained_gaussians']
    with np.load(output.parent/scene['observations'][0]['path']) as data:
        assert np.isnan(data['depth_m'][10:14,10:14]).all()
        assert (data['depth_weight'][10:14,10:14]==0).all()
        assert (data['support_kind'][10:14,10:14]==3).all()
        assert (data['rgb_weight'][10:14,10:14]==.05).all()
    with np.load(output.parent/'seed.npz') as seed:
        assert np.isfinite(seed['xyz']).all()
        # The middle frame (depth 1.01 m) was held out BEFORE seed construction.
        assert set(np.round(seed['xyz'][:,2],2).tolist()) <= {np.float32(1.).item(),np.float32(1.02).item()}
    assert source.read_bytes() == before
    np.save(recorded_episode.raw_dir/'a_depth/000000.npy',np.zeros((64,96),np.uint16))
    assert freshness(recorded_episode,'scene_clean',result['run_id'])['state']=='stale'


def test_training_split_is_per_camera_and_does_not_fabricate_holdout():
    entries = [{'camera':c,'frame':i} for c in ['a','b'] for i in range(5)]
    train,holdout = split_observations(entries)
    assert len(train)==8
    assert holdout==[{'camera':'a','frame':2},{'camera':'b','frame':2}]
    assert not any(e in holdout for e in train)
    assert split_observations(entries[:2])[1] == []


@pytest.mark.parametrize('kwargs',[{'depth_weight':0},{'iterations':0},{'max_gaussians':-1},{'sh_degree':4}])
def test_training_requires_measured_depth_and_bounded_options(kwargs):
    with pytest.raises(ValueError):
        validate_training_config(GaussianTrainingConfig(**kwargs))


def test_gaussian_ply_preserves_sh_layout(tmp_path):
    params={'means':np.ones((2,3),np.float32),'sh':np.arange(24,dtype=np.float32).reshape(2,4,3),
            'log_scales':np.zeros((2,3),np.float32),'quats':np.tile([1,0,0,0],(2,1)),
            'opacity_logits':np.ones(2)}
    target=tmp_path/'gaussians.ply'
    write_gaussians(target,params)
    data=target.read_bytes()
    assert b'property float f_rest_8\n' in data
    assert b'element vertex 2\n' in data
    payload=data.split(b'end_header\n',1)[1]
    values=np.frombuffer(payload,dtype='<f4').reshape(2,-1)
    np.testing.assert_array_equal(values[0,6:9],params['sh'][0,0])
    np.testing.assert_array_equal(values[0,9:18],params['sh'][0,1:].T.reshape(-1))


def test_rgb_completion_keeps_observed_colour_when_depth_is_missing():
    rgb=np.full((3,8,8,3),[70,100,130],np.uint8)
    depth=np.ones((3,8,8),np.float32)
    depth[:,1:3,1:3]=np.nan
    mask=np.zeros((3,8,8),bool)
    _,_,plate,z,support,rgb_support=temporal_background(rgb,depth,mask,mask,
                     threshold_m=.03,dilate_px=0,reference_indices=[0,2])
    assert not support[1:3,1:3].any()
    assert rgb_support[1:3,1:3].all()
    np.testing.assert_array_equal(plate[1,1],[70,100,130])
    assert np.isnan(z[1:3,1:3]).all()


def test_restorer_never_replaces_measured_rgb_or_supplies_depth(recorded_episode):
    class Restorer:
        metadata={'backend':'synthetic_restorer'}
        def __call__(self,rgb,holes):
            # Deliberately changes ALL pixels. The orchestrator must preserve
            # measured colours independently of a provider's implementation.
            return np.full_like(rgb,[255,0,255])
    source=prepare_scene_inputs(recorded_episode,ScenePreparationConfig(max_frames=3,max_width=48,max_points=1000))
    result=clean_scene_inputs(recorded_episode,source['run_id'],SceneCleaningConfig(dilate_px=0,inpaint_backend='lama'),
                              segmenter=Segmenter(),restorer=Restorer())
    path=reconstruction_artifact(recorded_episode,result['run_id'],'scene.json')
    scene=json.loads(path.read_text())
    with np.load(path.parent/scene['observations'][0]['path']) as a:
        np.testing.assert_array_equal(a['rgb'][10,10],[255,0,255])
        assert not np.array_equal(a['rgb'][20,20],[255,0,255])
        assert np.isnan(a['depth_m'][10,10])
        assert a['depth_weight'][10,10]==0
        assert not a['observed_rgb'][10,10]


def test_gpu_lease_is_reentrant_per_thread_and_released_after_failure():
    from concurrent.futures import ThreadPoolExecutor
    from viki.reconstruction.resources import scene_gpu_lease

    def contend():
        with scene_gpu_lease():
            return 'acquired'

    with pytest.raises(RuntimeError,match='intentional'):
        with scene_gpu_lease():
            # Same thread: nested dispatch reuses the held OS lock.
            with scene_gpu_lease():
                pass
            # A different thread is a real contender and must be refused by
            # the OS lock, not by a mock.
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(contend)
                with pytest.raises(RuntimeError,match='another scene GPU task'):
                    future.result(timeout=5)
            raise RuntimeError('intentional')
    # The outer failure released the OS lock: reacquiring proves it.
    with scene_gpu_lease():
        pass


def test_full_frame_mode_and_tiled_dilation_keep_the_same_temporal_masks(recorded_episode):
    class EdgeMasks:
        def __call__(self,rgb):
            person=np.zeros(rgb.shape[:2],bool);person[7:18,11:18]=True
            return {'person':person,'objects':np.zeros_like(person)}
    prepared=prepare_scene_inputs(recorded_episode,ScenePreparationConfig(max_frames=0,max_width=48,max_points=1000))
    source=reconstruction_artifact(recorded_episode,prepared['run_id'],'scene.json')
    scene=json.loads(source.read_text());assert len(scene['observations'])==6
    cleaned=clean_scene_inputs(recorded_episode,prepared['run_id'],SceneCleaningConfig(dilate_px=3,inpaint_backend='telea'),segmenter=EdgeMasks())
    target=reconstruction_artifact(recorded_episode,cleaned['run_id'],'scene.json')
    rows=[r for r in scene['observations'] if r['camera']=='a'];rgb=[];z=[]
    for row in rows:
        with np.load(source.parent/row['path']) as a: rgb.append(a['rgb']);z.append(a['depth_m'])
    person=np.stack([EdgeMasks()(r)['person'] for r in rgb])
    expected=temporal_background(np.stack(rgb),np.stack(z),person,np.zeros_like(person),threshold_m=.03,dilate_px=3,reference_indices=[0,2])
    for i,row in enumerate(rows):
        with np.load(target.parent/f"masks/a-{row['frame']:06d}.npz") as masks:
            np.testing.assert_array_equal(masks['excluded'],expected[0][i])


def test_adaptive_training_rejects_nonfinite_or_excessive_memory_fraction():
    for fraction in (float('nan'),0,.99):
        with pytest.raises(ValueError,match='gpu_memory_fraction'):
            validate_training_config(GaussianTrainingConfig(adaptive=True,gpu_memory_fraction=fraction))


def test_novel_camera_protocol_rejects_camera_overlap_before_rendering():
    from viki.reconstruction.evaluate import assert_disjoint_cameras
    assert_disjoint_cameras(['a','b'],['c'])
    with pytest.raises(ValueError,match='used in fitting'):
        assert_disjoint_cameras(['a','b'],['b'])


@pytest.mark.parametrize('kwargs',[{'geometry_anchor_weight':-.1},{'anchor_sigma_m':0},
                                   {'geometry_anchor_weight':.01,'adaptive':False}])
def test_geometry_anchor_configuration_is_explicit_and_validated(kwargs):
    with pytest.raises(ValueError):
        validate_training_config(GaussianTrainingConfig(**kwargs))
