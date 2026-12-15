"""Short real-mesh preview of an accepted solver iterate, clearly intermediate."""
import json,shutil,subprocess
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np,pinocchio as pin,imageio_ffmpeg
from viki.contracts import Episode
from viki.retarget import plan_episode,load_archive
from viki.retarget.shadow import _assembly
from viki.retarget.solver import PinocchioKinematics
from viki.retarget.frames import base_transform
from viki.synthesis.robot_layers import MeshLayerRenderer
from viki.render import composite_mesh_layers

root=Path('data/fixed_camera_removal_20261202/view108')
split=json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
ep=Episode(Path(split['episode']))
source=sorted((ep.intermediates_dir/'runs/retarget').glob('20261202*/solver_state.npz'))[-1]
with np.load(source) as a:iteration=int(a['iteration'])
destination=root/f'checkpoint-preview-{source.parent.name}-iter{iteration:03d}'
destination.mkdir(exist_ok=True)
shutil.copy2(source,destination/'state.npz')
with np.load(destination/'state.npz') as a:
    q=a['q'].copy();names=json.loads(str(a['joint_names_json']));timestamps=a['timestamps'].copy()
with load_archive(plan_episode(ep,'ur10-shadow').plan_h5) as a:
    base=base_transform(a['base_position_calibration'],a['base_rpy_deg_calibration'])
urdf,_=_assembly();model=pin.buildModelFromUrdf(str(urdf))
robot=SimpleNamespace(model=model,visual_model=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.VISUAL))
kin=PinocchioKinematics(robot,'rh_palm',actuated_joint_names=tuple(names),reference_q=q[0],
    collision_pairs=0,collision_min_distance_m=.005)
placements=np.asarray([base@kin.joint_placements(row) for row in q])
motion=SimpleNamespace(robot_visuals=kin.visual_geometries(),robot_joint_placements=placements)
layers=json.loads((root/'inputs/layers.json').read_text())
renderer=MeshLayerRenderer(motion,layers['camera_calibration'],table_bounds=[[-.6,-.35],[.6,.35]])
objects=json.loads((root/'object_mesh_layers.json').read_text())
background=json.loads((root/'lama.json').read_text())
bg=cv2.cvtColor(cv2.imread(str(Path(background['path'])/'background.png')),cv2.COLOR_BGR2RGB)
path=destination/'preview.mp4'
encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y',
    '-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r','30','-i','pipe:0','-an',
    '-c:v','libx264','-threads','2','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
try:
    for i in range(150):
        robot_layer=renderer.render(i)
        with np.load(Path(objects['path'])/f'objects/{i:06d}.npz') as a:props={k:a[k] for k in a.files}
        image=composite_mesh_layers(bg,robot_layer,props)
        cv2.putText(image,f'INTERMEDIATE retarget | iteration {iteration}',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,210,80),1)
        cv2.putText(image,'Vendor UR10/Shadow + textured object meshes',(10,465),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,210,80),1)
        encoder.stdin.write(image.tobytes())
        if i in (0,75,149):cv2.imwrite(str(destination/f'frame-{i:03d}.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        if i%30==0:print(json.dumps({'frame':i,'total':150,'iteration':iteration}),flush=True)
finally:encoder.stdin.close()
assert encoder.wait()==0
(destination/'preview.json').write_text(json.dumps({'source_run':source.parent.name,'iteration':iteration,
    'frames':150,'completed_plan':False,'object_poses':'supplied HO-Cap','urdf':str(urdf)},indent=2)+'\n')
print(str(path),flush=True)
