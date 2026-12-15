"""Render provided HO-Cap textured meshes; supplied dataset poses are explicit."""
import json
from pathlib import Path
import numpy as np
from viki.contracts import Episode
from viki.synthesis import render_camera_objects

root=Path('data/fixed_camera_removal_20261202/view108')
layers=json.loads((root/'inputs/layers.json').read_text())
split=json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
reference=Path('data/datasets/hocap_eightview')/Path(split['episode']).name/'gt/object_poses_world.npz'
out=root/'supplied_meshes'
out.mkdir(exist_ok=True)
with np.load(reference,allow_pickle=False) as a:
    assert np.array_equal(a['frame_index'],np.arange(layers['frames']))
    np.savez_compressed(out/'tracks.npz',poses_world=a['poses_world'],valid=a['valid'],
        object_ids=a['object_ids'],world_frame=a['world_frame'],timestamps_us=layers['timestamps_us'])
assets={'schema':'viki_supplied_mesh_tracks_v1','mesh_root':'data/_hocap_assets/G10_textured',
    'tracks':'tracks.npz','objects':[{'id':f'G10_{i}','mesh':f'G10_{i}.textured_mesh.obj'} for i in range(1,5)],
    'table_bounds':[[-.6,-.35],[.6,.35]],'pose_provenance':{
        'source':str(reference),'kind':'supplied HO-Cap semi-automatic object fits',
        'use':'render demonstration only; not estimated by ViKi, not used to fit/evaluate GS',
        'forbidden_inputs_not_read':['heldout RGB-D','reference masks','eight-camera estimated object models']}}
(out/'assets.json').write_text(json.dumps(assets,indent=2)+'\n')
result=render_camera_objects(Episode(Path(split['episode'])),root/'inputs',out/'assets.json',
    report=lambda **v:print(json.dumps(v),flush=True))
(root/'object_mesh_layers.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
