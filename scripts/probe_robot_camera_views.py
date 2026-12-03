"""Choose an existing rig view that shows the archived robot assembly clearly."""
import json
from pathlib import Path
import cv2
import numpy as np
from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.synthesis import load_plan_motion
from viki.synthesis.robot_layers import RobotLayerRenderer

root = Path('data/fixed_camera_removal_20261202')
split = json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
ep = Episode(Path(split['episode']))
motion = load_plan_motion(ep, 'ur10-shadow', 'hocap_tag_1')
(root / 'camera_candidates').mkdir(exist_ok=True)
with RecordedSceneReader(ep) as reader:
    for camera in reader.camera_ids:
        f = reader.read(camera, 415)
        c = dict(id=camera, width=f.rgb.shape[1], height=f.rgb.shape[0], K=f.K.tolist(), T_world_camera=f.T_world_camera.tolist())
        render = RobotLayerRenderer(motion, c).render(415)
        linear = render['rgb_premultiplied_linear'].astype(float) + (f.rgb/255.)**2.2*(1-render['alpha'][...,None].astype(float))
        rgb = np.uint8(linear.clip(0,1)**(1/2.2)*255)
        cv2.putText(rgb,camera,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,0,0),2)
        cv2.imwrite(str(root/f'camera_candidates/{camera}.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        print(camera,flush=True)
