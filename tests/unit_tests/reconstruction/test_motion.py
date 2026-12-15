"""Scene/plan alignment, archived timing and exact-run isolation."""
import json
from pathlib import Path

import numpy as np
import pytest

from viki.contracts import ScenePreparationConfig
from viki.reconstruction import prepare_scene_inputs, reconstruction_artifact
from viki.retarget import write_hdf5_archive, select_plan
from viki.retarget.plans import register_plan
from viki.runs import recording, atomic_json, freshness
from viki.synthesis import scene_plan_motion, save_scene_recipe


def composition_inputs(ep, **plan_overrides):
    prepared = prepare_scene_inputs(ep,ScenePreparationConfig(max_frames=1,max_width=48,max_points=1000))
    source = reconstruction_artifact(ep,prepared['run_id'],'scene.json')
    scene = json.loads(source.read_text())
    with recording(ep,'scene_train',config={'backend':'synthetic_fixture'},inputs=[source]) as run:
        run.add_dependency('reconstruction',prepared['run_id'])
        scene.update(run_id=run.run_id,gaussian_seed='gaussians.ply')
        scene['metrics'].update(trained_gaussians=True,asset_kind='trained_gaussians')
        atomic_json(run.directory/'scene.json',scene)
        (run.directory/'gaussians.ply').write_bytes((source.parent/'gaussians_init.ply').read_bytes())
        run.complete([run.directory/'scene.json',run.directory/'gaussians.ply'])
        scene_id = run.run_id
    poses = np.tile(np.eye(4),(3,2,1,1))
    poses[:,1,0,3] = [.1,.2,.3]
    plan = {'q':np.arange(6).reshape(3,2), 'q_approach':np.ones((4,2)),
            'timestamps':np.array([1000000,1040000,1100000]),'fps':25.,
            'coordinate_frame':'rig','robot_key':'fixture_arm','gripper_model':'fixture_tool',
            'gripper_command':np.array([[0.],[.3],[.7]]),
            'robot_joint_placements_calibration':poses,
            'robot_visuals_json':json.dumps([{'parent_joint':1,'placement':np.eye(4).tolist(),
                                             'primitive':{'type':'box','size':[.01,.02,.03]}}]),
            **plan_overrides}
    with recording(ep,'retarget',config={'backend':'synthetic_fixture'}) as run:
        path = run.directory/'plan.h5'
        write_hdf5_archive(path,plan)
        run.complete([path])
        plan_id = run.run_id
    register_plan(ep,'fixture',plan_id)
    return scene_id,plan_id,path


def test_motion_preserves_demo_timing_commands_and_world_poses(recorded_episode):
    scene,plan,_ = composition_inputs(recorded_episode,metrics_json=json.dumps({'position_rmse_mm':228.}),solver_status='stalled')
    result = scene_plan_motion(recorded_episode,scene,plan)
    assert result.plan_run_id == plan
    assert result.timestamps_us == [1000000,1040000,1100000]
    assert len(result.q) == 3  # approach is not spliced into demo placements
    assert result.gripper_command == [[0.],[.3],[.7]]
    assert result.robot_joint_placements[2][1][0][3] == .3
    assert result.tracking_metrics['position_rmse_mm']==228.
    assert result.solver_status=='stalled'
    recipe=save_scene_recipe(recorded_episode,scene,plan_id=plan)
    assert recipe['robot_motion']['tracking_metrics']==result.tracking_metrics
    assert recipe['robot_motion']['solver_status']=='stalled'


def test_legacy_metrics_archived_fk_is_exposed_top_level(recorded_episode):
    legacy = {
        'command_source': 'computed_control',
        'archived_fk': {
            'position_rmse_mm': 228.0,
            'position_max_mm': 231.0,
            'position_p95_mm': 230.0,
            'orientation_rmse_rad': .01,
            'orientation_max_rad': .02,
        },
    }
    scene,plan,_ = composition_inputs(recorded_episode,metrics_json=json.dumps(legacy))
    result = scene_plan_motion(recorded_episode,scene,plan)
    for key,value in legacy['archived_fk'].items():
        assert result.tracking_metrics[key]==value
    # The original nested provenance is preserved unchanged.
    assert result.tracking_metrics['archived_fk']==legacy['archived_fk']


@pytest.mark.parametrize('overrides,reason',[
    ({'coordinate_frame':'hocap_tag_1'},'alignment'),
    ({'timestamps':np.array([0,0,1])},'increasing'),
    ({'timestamps':np.array([0.,.04,.1])},'floating point'),
    ({'robot_joint_placements_calibration':np.zeros((3,2,4,4))},'placements'),
])
def test_motion_rejects_unaligned_or_inconsistent_plan(recorded_episode,overrides,reason):
    scene,plan,_ = composition_inputs(recorded_episode,**overrides)
    with pytest.raises(ValueError,match=reason):
        scene_plan_motion(recorded_episode,scene,plan)


def test_recipe_pins_motion_independently_of_active_plan(recorded_episode):
    scene,first,path = composition_inputs(recorded_episode)
    _,second,_ = composition_inputs(recorded_episode)
    select_plan(recorded_episode,second)
    recipe = save_scene_recipe(recorded_episode,scene,plan_id=first)
    assert recipe['plan_run_id'] == first
    assert not recipe['synthesis_ready']
    assert not recipe['robot_motion']['approach_included']
    assert 'robot_plan_composition' not in recipe['pending']
    directory = recorded_episode.intermediates_dir/'runs/scene_prepare'/recipe['run_id']
    with np.load(directory/'motion.npz') as data:
        np.testing.assert_array_equal(data['timestamps_us'],[1000000,1040000,1100000])
    assert freshness(recorded_episode,'scene_prepare',recipe['run_id'])['state']=='current'
    path.write_bytes(b'changed upstream plan')
    assert freshness(recorded_episode,'scene_prepare',recipe['run_id'])['state']=='stale'


def test_rig_scene_inverts_archived_calibration_anchor_once(recorded_episode):
    anchor = np.eye(4)
    anchor[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
    anchor[:3,3] = [1,2,3]
    poses = np.tile(anchor,(3,2,1,1))
    scene,plan,_ = composition_inputs(recorded_episode,coordinate_frame='calibration_base',
                    T_calibration_rig=anchor,robot_joint_placements_calibration=poses)
    result = scene_plan_motion(recorded_episode,scene,plan)
    assert result.coordinate_frame == 'rig'
    assert result.source_coordinate_frame == 'calibration_base'
    np.testing.assert_allclose(result.robot_joint_placements,np.tile(np.eye(4),(3,2,1,1)),atol=1e-8)
    np.testing.assert_allclose(result.T_scene_plan,np.linalg.inv(anchor))


def _v10_alignment_plan(recorded_episode, *, config=None, metrics=None, **overrides):
    anchor = np.eye(4)
    anchor[:3, :3] = [[0,-1,0],[1,0,0],[0,0,1]]
    anchor[:3, 3] = [1,2,3]
    payload = dict(schema_version=10, coordinate_frame='calibration_base',
                   T_calibration_rig=anchor,
                   robot_joint_placements_calibration=np.tile(anchor,(3,2,1,1)),
                   joint_names_json=json.dumps(['fixture_shoulder','fixture_elbow']),
                   gripper_command_names_json=json.dumps(['fixture_gripper']),
                   source_timestamps_us=np.array([1000000,1040000,1100000],dtype=np.int64),
                   source_frame_indices=np.array([0,1,2],dtype=np.int64))
    if config is not None:
        payload['config_json'] = json.dumps(config)
    if metrics is not None:
        payload['metrics_json'] = json.dumps(metrics)
    payload.update(overrides)
    return composition_inputs(recorded_episode, **payload)


def test_v10_same_world_load_does_not_require_alignment(recorded_episode):
    scene,plan,_ = _v10_alignment_plan(recorded_episode, coordinate_frame='rig',
                                       config_json=json.dumps({'rig_alignment_available': False}))
    result = scene_plan_motion(recorded_episode,scene,plan)
    assert result.coordinate_frame == 'rig'
    assert result.source_coordinate_frame == 'rig'
    np.testing.assert_allclose(result.T_scene_plan,np.eye(4))


def test_v10_cross_world_requires_declared_alignment(recorded_episode):
    scene,plan,_ = _v10_alignment_plan(recorded_episode,
        config={'rig_alignment_available': False},
        metrics={'rig_alignment_available': False})
    with pytest.raises(ValueError,match='rig_alignment_available'):
        scene_plan_motion(recorded_episode,scene,plan)
    scene,plan,_ = _v10_alignment_plan(recorded_episode)
    with pytest.raises(ValueError,match='rig_alignment_available'):
        scene_plan_motion(recorded_episode,scene,plan)


def test_v10_cross_world_accepts_explicit_available_alignment(recorded_episode):
    scene,plan,_ = _v10_alignment_plan(recorded_episode,
        config={'rig_alignment_available': True},
        metrics={'rig_alignment_available': True})
    result = scene_plan_motion(recorded_episode,scene,plan)
    assert result.coordinate_frame == 'rig'
    assert result.source_coordinate_frame == 'calibration_base'
    np.testing.assert_allclose(result.T_scene_plan,
        np.linalg.inv(np.array([[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]],float)))


def test_v10_conflicting_alignment_declarations_are_refused(recorded_episode):
    scene,plan,_ = _v10_alignment_plan(recorded_episode,
        config={'rig_alignment_available': True},
        metrics={'rig_alignment_available': False})
    with pytest.raises(ValueError,match='rig_alignment_available'):
        scene_plan_motion(recorded_episode,scene,plan)
