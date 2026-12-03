import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from viki.contracts import GaussianTrainingConfig
from viki.reconstruction.surfels import measured_surfel_quaternions
from viki.reconstruction import validate_training_config


def test_measured_surfels_align_to_a_tilted_metric_plane():
    x, y = np.meshgrid(np.linspace(-.2, .2, 20), np.linspace(-.2, .2, 20))
    xyz = np.column_stack((x.ravel(), y.ravel(), .3 * x.ravel() + .2 * y.ravel() + .8))
    saved = xyz.copy()
    q = measured_surfel_quaternions(xyz)
    frames = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    normal = np.array([-.3, -.2, 1.])
    normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(np.abs(frames[:, :, 2] @ normal), 1., atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(frames), 1., atol=1e-6)
    np.testing.assert_array_equal(xyz, saved)


@pytest.mark.parametrize('cfg', [GaussianTrainingConfig(backend='unknown'),
    GaussianTrainingConfig(backend='2dgs'),
    GaussianTrainingConfig(distortion_weight=float('nan')),
    GaussianTrainingConfig(surface_normal_weight=-1.)])
def test_surface_backend_rejects_unsupported_configuration(cfg):
    with pytest.raises(ValueError):
        validate_training_config(cfg)


def test_legacy_training_defaults_still_select_3dgs():
    cfg = GaussianTrainingConfig(**{'iterations': 3000, 'adaptive': True})
    validate_training_config(cfg)
    assert cfg.backend == '3dgs'
    validate_training_config(GaussianTrainingConfig(backend='2dgs', adaptive=True))


def test_cli_preserves_cleaning_choices_and_surface_backend(recorded_episode, monkeypatch, capsys):
    from viki.cli import _build_parser
    import viki.reconstruction as reconstruction
    seen = {}

    def clean(ep, run, cfg, **kwargs):
        seen['clean'] = cfg
        return {'run_id': 'clean'}

    def train(ep, run, cfg, **kwargs):
        seen['train'] = cfg
        return {'run_id': 'train'}

    monkeypatch.setattr(reconstruction, 'clean_scene_inputs', clean)
    monkeypatch.setattr(reconstruction, 'train_gaussian_scene', train)
    parser = _build_parser()
    args = parser.parse_args(['scene-clean', str(recorded_episode.root), '--source-run', 'prepared',
        '--person-backend', 'sam2', '--keep-static-objects', '--seed-every', '30', '--seed-max-points', '1000000'])
    args.func(args)
    assert seen['clean'].person_backend == 'sam2'
    assert not seen['clean'].semantic_objects
    assert seen['clean'].seed_every == 30
    assert seen['clean'].seed_max_points == 1000000
    args = parser.parse_args(['scene-train', str(recorded_episode.root), '--source-run', 'clean',
                             '--backend', '2dgs', '--adaptive', '--distortion-weight', '.02'])
    args.func(args)
    assert seen['train'].backend == '2dgs'
    assert seen['train'].adaptive
    assert seen['train'].distortion_weight == .02


def test_depth_consistency_respects_occlusion_and_free_space():
    from viki.reconstruction.surfels import visible_depth_support
    depth = np.ones((5, 5), np.float32)
    K = np.array([[10., 0, 2], [0, 10., 2], [0, 0, 1.]])
    points = np.array([[0, 0, 1.], [0, 0, .8], [0, 0, 1.2], [0, 0, -1.], [10, 0, 1.]])
    agree, conflict = visible_depth_support(points, depth, K, np.eye(4))
    np.testing.assert_array_equal(agree, [True, False, False, False, False])
    np.testing.assert_array_equal(conflict, [False, True, False, False, False])
