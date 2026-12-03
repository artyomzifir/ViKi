"""Render only an accepted 190-frame migration, preserving its exact action PTS."""
import json,re,subprocess
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np,pinocchio as pin,imageio_ffmpeg
from viki.retarget.solver import PinocchioKinematics
from viki.retarget.frames import base_transform
from viki.synthesis.robot_layers import MeshLayerRenderer
from viki.render import composite_mesh_layers

base_root=Path('data/fixed_camera_removal_20261202/view108')
root=base_root/'regression_control_20261203_collision_aware'
report=json.loads((root/'report.json').read_text())
if not report['accepted_kinematic_control']:
    raise ValueError('migration did not pass kinematic checks; no validated video may be produced')
with np.load(root/'candidate.npz',allow_pickle=False) as a:
    commands=a['commands'].copy();names=tuple(str(n) for n in a['joint_names'])
    stamps=a['timestamps'].copy();base=base_transform(a['base_position'],a['base_rpy_deg'])
model=pin.buildModelFromUrdf(report['new_urdf'])
robot=SimpleNamespace(model=model,visual_model=pin.buildGeomFromUrdf(model,report['new_urdf'],pin.GeometryType.VISUAL))
kin=PinocchioKinematics(robot,'rh_palm',actuated_joint_names=names,reference_q=commands[0],
    collision_pairs=0,collision_min_distance_m=.001)
placements=np.asarray([base@kin.joint_placements(row) for row in commands])
motion=SimpleNamespace(robot_visuals=kin.visual_geometries(),robot_joint_placements=placements)
layers=json.loads((base_root/'inputs/layers.json').read_text())
renderer=MeshLayerRenderer(motion,layers['camera_calibration'],table_bounds=[[-.6,-.35],[.6,.35]])
objects=json.loads((base_root/'object_mesh_layers.json').read_text())
b=json.loads((base_root/'lama.json').read_text())
bg=cv2.cvtColor(cv2.imread(str(Path(b['path'])/'background.png')),cv2.COLOR_BGR2RGB)
frames=root/'frames'
frames.mkdir(exist_ok=False)
for i in range(len(commands)):
    with np.load(Path(objects['path'])/f'objects/{i:06d}.npz') as a:props={k:a[k] for k in a.files}
    combined=composite_mesh_layers(bg,renderer.render(i),props)
    original=cv2.cvtColor(cv2.imread(str(base_root/f'inputs/frames/{i:06d}.jpg')),cv2.COLOR_BGR2RGB)
    cv2.putText(original,'Reference recording | retimed frame',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,0,0),1)
    cv2.putText(combined,'Frozen 190-frame targets | complete Shadow',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(245,245,245),1)
    cv2.putText(combined,'Supplied object poses | kinematic control',(10,465),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,210,80),1)
    image=np.concatenate((original,combined),1)
    cv2.imwrite(str(frames/f'{i:06d}.png'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    if i%30==0:print(json.dumps({'frame':i,'total':len(commands)}),flush=True)
durations=np.r_[np.diff(stamps)/1e6,1/30]
listing=root/'frames.ffconcat'
listing.write_text('ffconcat version 1.0\n'+''.join(
    f'file frames/{i:06d}.png\noption framerate 1000000\nduration {dt:.6f}\n'
    for i,dt in enumerate(durations)))
output=root/'verified_method_full_mount.mp4'
ff=imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ff,'-hide_banner','-loglevel','error','-f','concat','-safe','0','-i',str(listing),
    '-fps_mode','vfr','-enc_time_base','1:1000000','-c:v','libx264','-threads','2',
    '-x264-params','fps=30/1','-bf','0','-crf','20','-pix_fmt','yuv420p',
    '-video_track_timescale','1000000','-movflags','+faststart',str(output)],check=True)
decoded=subprocess.run([ff,'-hide_banner','-i',str(output),'-vf','showinfo','-f','null','-'],capture_output=True,text=True,check=True)
pts=np.array([int(n) for n in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',decoded.stderr)],np.int64)
if not np.array_equal(pts,stamps-stamps[0]):
    raise ValueError('encoded frame clock differs from saved robot commands')
(root/'video_validation.json').write_text(json.dumps({'decoded_frames':len(pts),
    'exact_microsecond_action_pts':True,'source_frames':len(commands),
    'source_object_mesh_run':objects['run_id'],'source_background_run':b['run_id'],
    'kinematic_control_only':True,'physics_success':False},indent=2)+'\n')
print(str(output),flush=True)
