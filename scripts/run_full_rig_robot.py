"""Full seven-camera UR10/Shadow experiment; archive all commands and meshes."""
from pathlib import Path
import json
from viki.contracts import Episode
from viki.retarget import retarget_episode, retarget_shadow_episode, list_plans

root=Path('data/datasets/hocap_full_rig_shadow_20261123')
ep=Episode(Path(json.loads((root/'split.json').read_text())['episode']))
seed=None
if not any(p['plan_id']=='ur10-shadow-seed' and p['state']=='current' for p in list_plans(ep)):
    seed=retarget_episode(ep,'ur10',plan_id='ur10-shadow-seed',options={
    'gripper':'robotiq_2f85','object_grasp':False,'approach_sec':0,'pose_source':'hand_fit',
    'target_position_anchor':'wrist','base_position':[0,-.65,0],'base_rpy_deg':[0,0,0],
    'hand_to_ee_rpy_deg':[4.325,15.45,-47.922],'velocity_limit_scale':1,
    'max_iterations':60,'collision_workers':8},report=lambda **v:print(v,flush=True))
print('SEED',seed,flush=True)
result=retarget_shadow_episode(ep,report=lambda **v:print(v,flush=True))
(root/'shadow_result.json').write_text(json.dumps({'path':result},indent=2))
print('SHADOW',result,flush=True)
