"""Shared inputs for the frozen 190-frame, eight-camera render demonstration."""
import json
from pathlib import Path
import cv2,numpy as np
from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.runs import atomic_json,file_hash

ROOT=Path('data/rig_stack_20261203')
SOURCE=Path('data/fixed_camera_removal_20261202/view108')
CONTROL=SOURCE/'regression_control_20261203_collision_aware'
SPLIT=json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
CAMERAS=[*SPLIT['fit_cameras'],SPLIT['heldout_camera']]


def camera_info(camera):
    if camera not in CAMERAS:raise ValueError('camera is not in this rig')
    source=SPLIT['evaluation_episode'] if camera==SPLIT['heldout_camera'] else SPLIT['episode']
    with RecordedSceneReader(Episode(Path(source))) as reader:
        frame=reader.read(camera,0,max_width=640)
        native_K,distortion,_=reader.camera(camera)
        count=reader.frame_count(camera)
        if reader.coordinate_frame!='hocap_tag_1':raise ValueError('camera world differs')
    info={'id':camera,'width':frame.rgb.shape[1],'height':frame.rgb.shape[0],
        'K':frame.K.tolist(),'T_world_camera':frame.T_world_camera.tolist(),
        'native_K':native_K.tolist(),'distortion':distortion.tolist(),'source_frames':count,
        'episode':source,'rgb':str(Path(source)/'raw'/f'{camera}.mp4'),
        'role':'reserved_camera_demo' if camera==SPLIT['heldout_camera'] else 'fit_camera_demo'}
    return info


def rgb_frames(info):
    cap=cv2.VideoCapture(info['rgb'])
    if not cap.isOpened():raise ValueError('cannot decode camera '+info['id'])
    K=np.asarray(info['native_K']);distortion=np.asarray(info['distortion'])
    try:
        for i in range(info['source_frames']):
            ok,bgr=cap.read()
            if not ok:raise ValueError(f'camera {info["id"]} ends at {i}')
            if distortion.size:bgr=cv2.undistort(bgr,K,distortion)
            if bgr.shape[:2]!=(info['height'],info['width']):
                bgr=cv2.resize(bgr,(info['width'],info['height']),interpolation=cv2.INTER_AREA)
            yield i,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:cap.release()


def prepare_inventory():
    ROOT.mkdir(exist_ok=True)
    report=json.loads((CONTROL/'report.json').read_text())
    if not report['accepted_kinematic_control']:raise ValueError('control did not pass kinematics')
    manifest={'schema':'viki_rig_stack_demo_v1','cameras':CAMERAS,'frames':190,
        'control':str(CONTROL/'candidate.npz'),'control_sha256':file_hash(CONTROL/'candidate.npz'),
        'uses_reserved_camera_rgb_for_demo':True,'independent_heldout_evaluation':False,
        'object_motion':'supplied HO-Cap poses, warped to the command clock',
        'background':'independent photographic plate for each captured camera',
        'physics_success':False,'synthesis_ready':False}
    atomic_json(ROOT/'rig_manifest.json',manifest)
    for camera in CAMERAS:
        folder=ROOT/camera;folder.mkdir(exist_ok=True)
        info=camera_info(camera)
        info['rgb_sha256']=file_hash(Path(info['rgb']))
        atomic_json(folder/'camera.json',info)
    return manifest
