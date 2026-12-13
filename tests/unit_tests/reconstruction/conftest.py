import json

import cv2
import numpy as np
import pytest

from viki.contracts import Episode


@pytest.fixture
def recorded_episode(tmp_path):
    ep = Episode(tmp_path / 'episode')
    ep.raw_dir.mkdir(parents=True)
    ep.meta_path.write_text(json.dumps({'coordinate_frame': 'rig'}))
    intr, extr = {}, {}
    for camera in ('a', 'b'):
        video = cv2.VideoWriter(str(ep.raw_dir / f'{camera}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 15, (96, 64))
        assert video.isOpened()
        depth_dir = ep.raw_dir / f'{camera}_depth'
        depth_dir.mkdir()
        for frame in range(3):
            rgb = np.full((64, 96, 3), [20, 100, 180], np.uint8)
            video.write(rgb)
            depth = np.full((64, 96), 1000+frame*10, np.uint16)
            depth[0, 0] = 0
            np.save(depth_dir / f'{frame:06d}.npy', depth)
        video.release()
        intr[camera] = {'color': {'fx': 80., 'fy': 80., 'cx': 47.5, 'cy': 31.5, 'width': 96, 'height': 64, 'dist_coeffs': [0]*5}, 'depth_frame': 'color'}
        extr[camera] = {'rvec': [0, 0, 0], 'tvec': [-0.1 if camera == 'b' else 0, 0, 0]}
    (ep.raw_dir / 'intrinsics.json').write_text(json.dumps(intr))
    (ep.raw_dir / 'extrinsics.json').write_text(json.dumps(extr))
    (ep.raw_dir / 'timestamps.json').write_text(json.dumps([{'sync_us': i*66667} for i in range(3)]))
    return ep


@pytest.fixture(autouse=True)
def isolated_scene_gpu_lock(tmp_path, monkeypatch):
    # viki.resources.scene_gpu_lease() derives its lock directory from
    # load().SCENE_JOBS_DIR, so override the user config overlay (not the
    # frozen defaults) to isolate the real lease in tmp_path.
    import viki.config as config
    user_config = config._load_config
    monkeypatch.setattr(
        config, '_load_config',
        lambda: {**user_config(), 'SCENE_JOBS_DIR': str(tmp_path / 'scene_jobs')},
    )
