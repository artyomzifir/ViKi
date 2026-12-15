import json

import numpy as np
import pytest

from viki.contracts import ScenePreparationConfig
from viki.reconstruction import prepare_scene_inputs, reconstruction_artifact, list_reconstructions
from viki.runs import freshness


def test_preparation_publishes_metric_inputs_and_provenance(recorded_episode):
    before = (recorded_episode.raw_dir/'a_depth/000000.npy').read_bytes()
    result = prepare_scene_inputs(recorded_episode, ScenePreparationConfig(max_frames=2, max_width=48, max_points=1000))
    run = result['run_id']
    scene_path = reconstruction_artifact(recorded_episode, run, 'scene.json')
    scene = json.loads(scene_path.read_text())
    assert len(scene['observations']) == 4
    assert scene['metrics']['asset_kind'] == 'measured_rgbd_initialization'
    assert not scene['metrics']['synthesis_ready']
    assert scene['depth_convention'] == 'optical_axis_z'
    with np.load(scene_path.parent / scene['observations'][0]['path']) as data:
        assert np.nanmedian(data['depth_m']) == pytest.approx(1.)
    assert (recorded_episode.raw_dir/'a_depth/000000.npy').read_bytes() == before
    assert list_reconstructions(recorded_episode)[0]['freshness']['state'] == 'current'
    np.save(recorded_episode.raw_dir/'a_depth/000000.npy', np.full((64,96), 2000, np.uint16))
    assert freshness(recorded_episode, 'reconstruction', run)['state'] == 'stale'
    with pytest.raises(ValueError, match='escapes'):
        reconstruction_artifact(recorded_episode, run, '../../../../../meta.json')


def test_cancelled_stage_does_not_publish_completed_artifacts(recorded_episode):
    def cancelled(**_):
        raise KeyboardInterrupt('cancelled')
    with pytest.raises(KeyboardInterrupt):
        prepare_scene_inputs(recorded_episode, ScenePreparationConfig(max_frames=1), report=cancelled)
    runs = list_reconstructions(recorded_episode)
    assert runs[0]['state'] == 'interrupted'
    with pytest.raises(ValueError, match='not complete'):
        reconstruction_artifact(recorded_episode, runs[0]['run_id'], 'inputs.json')


def test_repeated_preparation_reuses_only_matching_complete_run(recorded_episode):
    cfg = ScenePreparationConfig(max_frames=1, max_width=48, max_points=1000)
    first = prepare_scene_inputs(recorded_episode, cfg)
    second = prepare_scene_inputs(recorded_episode, cfg)
    assert first['run_id'] == second['run_id']
    assert second['reused']
    with reconstruction_artifact(recorded_episode, first['run_id'], 'gaussians_init.ply').open('rb') as stream:
        header = stream.read(600)
    assert b'property float opacity' in header
    assert b'comment untrained measured RGB-D initialization' in header


def test_recipe_preserves_camera_revision_and_follows_upstream_staleness(recorded_episode):
    from viki.synthesis import save_scene_recipe, list_scene_recipes
    result = prepare_scene_inputs(recorded_episode, ScenePreparationConfig(max_frames=1, max_width=48, max_points=1000))
    first = save_scene_recipe(recorded_episode, result['run_id'], exposure_ev=1.)
    cameras = [dict(c) for c in first['cameras']]
    cameras[0] = {**cameras[0], 'id':'custom'}
    second = save_scene_recipe(recorded_episode, result['run_id'], cameras=cameras)
    assert second['run_id'] != first['run_id']
    assert first['cameras'][0]['id'] == 'a'
    assert not first['synthesis_ready']
    assert first['appearance']['exposure_ev'] == 1.
    assert all(r['freshness']['state'] == 'current' for r in list_scene_recipes(recorded_episode))
    np.save(recorded_episode.raw_dir/'a_depth/000000.npy', np.zeros((64,96),np.uint16))
    assert all(r['freshness']['state'] == 'stale' for r in list_scene_recipes(recorded_episode))
    with pytest.raises(ValueError, match='stale'):
        save_scene_recipe(recorded_episode, result['run_id'])


def test_camera_rig_rejects_nonrigid_pose(recorded_episode):
    from viki.synthesis import save_scene_recipe
    result = prepare_scene_inputs(recorded_episode, ScenePreparationConfig(max_frames=1, max_width=48, max_points=1000))
    scene = json.loads(reconstruction_artifact(recorded_episode, result['run_id'], 'scene.json').read_text())
    camera = scene['cameras'][0]
    camera['T_world_camera'][0][0] = 2
    with pytest.raises(ValueError, match='rigid'):
        save_scene_recipe(recorded_episode, result['run_id'], cameras=[camera])


def test_scene_inputs_do_not_depend_on_a_concurrent_hand_stage(recorded_episode):
    def write_hand(**_):
        if not recorded_episode.cln_npz.exists(): np.savez(recorded_episode.cln_npz,positions=np.ones((3,3)))
    result=prepare_scene_inputs(recorded_episode,ScenePreparationConfig(max_frames=0,max_width=48,max_points=1000),report=write_hand)
    assert freshness(recorded_episode,'reconstruction',result['run_id'])['state']=='current'
    np.savez(recorded_episode.cln_npz,positions=np.zeros((3,3)))
    assert freshness(recorded_episode,'reconstruction',result['run_id'])['state']=='current'
