import json

import numpy as np
import pytest

from viki.perception import RecordedSceneReader, inspect_recording


def test_metric_registration_clock_and_resize(recorded_episode):
    with RecordedSceneReader(recorded_episode) as reader:
        assert reader.inspect()['ready']
        obs = reader.read('b', 1, max_width=48)
        assert obs.rgb.shape == (32, 48, 3)
        np.testing.assert_allclose(obs.depth_m[10, 10], 1.01)
        np.testing.assert_allclose(obs.K, [[40, 0, 23.5], [0, 40, 15.5], [0, 0, 1]])
        np.testing.assert_allclose(obs.T_world_camera[:3, 3], [0.1, 0, 0])
        assert obs.timestamp_us == 66667
        assert not obs.depth_valid[0, 0]
        assert np.isnan(obs.depth_m[0, 0])
        with pytest.raises(ValueError, match='outside'):
            reader.read('b', -1)
    assert not reader._caps


def test_missing_depth_remains_missing(recorded_episode):
    (recorded_episode.raw_dir/'a_depth/000000.npy').unlink()
    with RecordedSceneReader(recorded_episode) as reader:
        obs = reader.read('a', 0)
        assert not obs.depth_valid.any()
        assert np.isnan(obs.depth_m).all()
        assert obs.registration == 'missing'


def test_native_depth_is_not_resized_into_colour(recorded_episode):
    np.save(recorded_episode.raw_dir/'a_depth/000000.npy', np.ones((10, 12), np.uint16))
    with RecordedSceneReader(recorded_episode) as reader:
        with pytest.raises(ValueError, match='resize is not registration'):
            reader.read('a', 0)


def test_camera_without_intrinsics_is_not_ready(recorded_episode):
    (recorded_episode.raw_dir/'intrinsics.json').write_text('{}')
    result = inspect_recording(recorded_episode)
    assert not result['ready']
    assert result['cameras'][0]['issues']


def test_depth_uses_nearest_surface_after_registration(recorded_episode, monkeypatch):
    class Calibration:
        def color_deproject_maps(self, h, w):
            A = np.zeros((h, w, 3))
            A[..., 2] = 1
            return A, np.zeros_like(A)
    with RecordedSceneReader(recorded_episode) as reader:
        reader._calibrations['a'] = Calibration()
        depth = np.full((64, 96), 2000, np.uint16)
        depth[4, 4] = 750
        np.save(recorded_episode.raw_dir/'a_depth/000000.npy', depth)
        obs = reader.read('a', 0)
        assert obs.depth_valid.sum() == 1
        assert obs.depth_m[32, 48] == pytest.approx(.75)


def test_recorded_world_does_not_follow_legacy_hand_frame_label(recorded_episode):
    np.savez(recorded_episode.cln_npz,coordinate_frame='calibration_base')
    with RecordedSceneReader(recorded_episode) as reader:
        assert reader.read('a',0).coordinate_frame == 'rig'


def test_hocap_recording_has_tag_world_before_hand_preparation(recorded_episode):
    recorded_episode.meta_path.write_text(json.dumps({'source':'hocap','hocap_world_frame':'tag_1'}))
    assert not recorded_episode.cln_npz.exists()
    with RecordedSceneReader(recorded_episode) as reader:
        assert reader.read('a',0).coordinate_frame == 'hocap_tag_1'


def test_default_rig_inspection_cannot_silently_drop_a_declared_camera(recorded_episode):
    recorded_episode.meta_path.write_text(json.dumps({'cameras':{'a':{},'b':{},'missing':{}}}))
    assert not inspect_recording(recorded_episode)['ready']
    with RecordedSceneReader(recorded_episode,('a','b')) as reader:
        assert reader.inspect()['ready']  # deliberate, explicitly selected subset


def test_partial_depth_sequence_is_not_certified_complete(recorded_episode):
    (recorded_episode.raw_dir/'a_depth/000001.npy').unlink()
    report=inspect_recording(recorded_episode)
    assert not report['ready']
    assert 'RGB/depth frame counts differ' in report['cameras'][0]['issues']
