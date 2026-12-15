"""Render the real vendor assembly at home for inspection, not task playback."""
import json
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np,pinocchio as pin
from viki.retarget import normalize_robot
from viki.retarget.shadow import _assembly
from viki.retarget.solver import PinocchioKinematics
from viki.synthesis.robot_layers import MeshLayerRenderer
from viki.render import composite_mesh_layers

root=Path('data/fixed_camera_removal_20261202/view108')
u,_=_assembly()
model=pin.buildModelFromUrdf(str(u))
robot=SimpleNamespace(model=model,visual_model=pin.buildGeomFromUrdf(model,str(u),pin.GeometryType.VISUAL))
q=np.r_[normalize_robot('ur10').home_q,np.zeros(model.nq-6)]
kin=PinocchioKinematics(robot,'rh_palm',actuated_joint_names=tuple(model.names[1:]),reference_q=q,
    collision_pairs=0,collision_min_distance_m=.005)
placements=kin.joint_placements(q)
kin.pose(q)
tool=np.asarray(kin.data.oMf[model.getFrameId('tool0')].homogeneous)
palm=np.asarray(kin.data.oMf[model.getFrameId('rh_palm')].homogeneous)
motion=SimpleNamespace(robot_visuals=kin.visual_geometries(),robot_joint_placements=np.asarray([placements]))
panels=[]
for n,offset in enumerate([[.55,.3,.3],[-.55,-.3,.3],[.03,.22,.02]]):
    target_local=np.array([0,0,.22 if n<2 else .025])
    eye=tool[:3,:3]@np.asarray(offset)+tool[:3,3]
    target=tool[:3,:3]@target_local+tool[:3,3]
    forward=target-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,tool[:3,:3]@np.array([0,0,1.]));right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    camera_pose=np.eye(4);camera_pose[:3,:3]=np.column_stack((right,down,forward));camera_pose[:3,3]=eye
    camera={'width':640,'height':640,'K':[[650,0,319.5],[0,650,319.5],[0,0,1]],'T_world_camera':camera_pose.tolist()}
    layer=MeshLayerRenderer(motion,camera).render(0)
    empty={k:np.zeros_like(v) for k,v in layer.items()};empty['depth_m'][:]=np.inf
    image=composite_mesh_layers(np.full((640,640,3),235,np.uint8),layer,empty)
    cv2.putText(image,['Vendor forearm + wrist + hand','Full 24-coordinate Shadow','Actual flange attachment'][n],(12,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(30,30,30),1)
    cv2.putText(image,'Assembly inspection | home pose',(12,620),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,30,30),1)
    panels.append(image)
image=np.concatenate(panels,axis=1)
cv2.imwrite(str(root/'vendor-mount-audit.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
meta={'urdf':str(u),'robot_coordinates':model.nq,'shadow_coordinates':model.nq-6,
      'tool0_to_palm_neutral':(np.linalg.inv(tool)@palm).tolist(),'trajectory_validation':False}
(root/'vendor-mount-audit.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta),flush=True)
