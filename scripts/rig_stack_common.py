"""Lazy compatibility accessors for the archived rig-stack demonstration.

No pipeline algorithm lives here and no path is read at import time. The
preparation/render scripts are now migration drivers (see ``scripts/README.md``);
the historical constants are resolved only when a legacy client asks for one.
``camera_info`` is a thin wrapper over the public ``RecordedSceneReader``.
"""
import json
from pathlib import Path

from viki.contracts import Episode
from viki.perception import RecordedSceneReader

ROOT = Path('data/rig_stack_20261203')
SOURCE = Path('data/fixed_camera_removal_20261202/view108')
CONTROL = SOURCE / 'regression_control_20261203_collision_aware'
_SPLIT = Path('data/datasets/hocap_full_rig_shadow_20261123/split.json')


def split():
    """The archived rig split; read on demand, never at module import."""
    return json.loads(_SPLIT.read_text())


def cameras():
    value = split()
    return [*value['fit_cameras'], value['heldout_camera']]


def camera_info(camera, *, episode=None):
    """Describe one archived camera through the public recorded reader."""
    value = split()
    if camera not in cameras():
        raise ValueError('camera is not in this rig')
    source = episode or Path(
        value['evaluation_episode'] if camera == value['heldout_camera']
        else value['episode'])
    with RecordedSceneReader(Episode(Path(source))) as reader:
        frame = reader.read(camera, 0, max_width=640)
        native_K, distortion, _ = reader.camera(camera)
        count = reader.frame_count(camera)
        if reader.coordinate_frame != 'hocap_tag_1':
            raise ValueError('camera world differs')
    return {
        'id': camera, 'width': frame.rgb.shape[1], 'height': frame.rgb.shape[0],
        'K': frame.K.tolist(), 'T_world_camera': frame.T_world_camera.tolist(),
        'native_K': native_K.tolist(), 'distortion': distortion.tolist(),
        'source_frames': count, 'episode': str(source),
        'rgb': str(Path(source) / 'raw' / f'{camera}.mp4'),
        'role': ('reserved_camera_demo'
                 if camera == value['heldout_camera'] else 'fit_camera_demo'),
    }


def __getattr__(name):
    # ``from rig_stack_common import CAMERAS`` in remaining experimental clients
    # keeps working without an import-time read.
    if name == 'SPLIT':
        return split()
    if name == 'CAMERAS':
        return cameras()
    raise AttributeError(name)
