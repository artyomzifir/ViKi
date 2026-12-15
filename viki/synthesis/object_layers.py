"""Calibrated rendering of supplied textured object meshes and explicit SE(3)."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from viki.runs import recording, atomic_json
from .robot_layers import MeshLayerRenderer


def render_camera_objects(ep,layers_dir,assets_json,*,frames=None,report=None):
    layers_dir=Path(layers_dir)
    source=layers_dir/'layers.json'
    layers=json.loads(source.read_text())
    assets_json=Path(assets_json)
    assets=json.loads(assets_json.read_text())
    tracks=assets_json.parent/assets['tracks']
    with np.load(tracks,allow_pickle=False) as a:
        poses=np.asarray(a['poses_world'],float)
        valid=np.asarray(a['valid'],bool)
        timestamps=np.asarray(a['timestamps_us'])
        names=[str(n) for n in a['object_ids']]
        world=str(a['world_frame'])
    n=layers['frames']
    if world!=layers['coordinate_frame'] or timestamps.tolist()!=layers['timestamps_us']:
        raise ValueError('object meshes and camera must share the exact world and clock')
    if poses.shape!=(n,len(names),4,4) or valid.shape!=(n,len(names)) or not valid.any(1).all():
        raise ValueError('invalid object mesh track layout')
    active=poses[valid]
    if (not np.isfinite(active).all() or not np.allclose(active[:,3],[0,0,0,1]) or
        not np.allclose(active[:,:3,:3].swapaxes(-1,-2)@active[:,:3,:3],np.eye(3),atol=1e-4) or
        not np.allclose(np.linalg.det(active[:,:3,:3]),1,atol=1e-4)):
        raise ValueError('object mesh poses must be rigid transforms')
    visuals=[]
    for asset in assets['objects']:
        if asset['id'] not in names:
            raise ValueError('mesh asset has no supplied track')
        visuals.append({'parent_joint':names.index(asset['id']),'mesh_path':asset['mesh'],
            'placement':asset.get('T_track_mesh',np.eye(4).tolist()),'scale':[1,1,1]})
    motion=SimpleNamespace(robot_visuals=visuals,robot_joint_placements=poses,valid=valid)
    renderer=MeshLayerRenderer(motion,layers['camera_calibration'],mesh_root=assets['mesh_root'],
        unlit=True,table_bounds=assets.get('table_bounds'))
    indices=list(range(n)) if frames is None else list(frames)
    if not indices or len(set(indices))!=len(indices) or any(type(i) is not int or i<0 or i>=n for i in indices):
        raise ValueError('invalid object render indices')
    emit=report or (lambda **_:None)
    with recording(ep,'synthesis',config={'kind':'calibrated_object_mesh_layers',
        'assets':assets,'frames':indices,'texture_policy':'provided baked RGB texture, unlit',
        'pose_estimation_performed':False,'supersampling':2},
        inputs=[source,assets_json,tracks,*renderer.mesh_inputs]) as run:
        folder=run.directory/'objects'
        folder.mkdir()
        for i in indices:
            np.savez_compressed(folder/f'{i:06d}.npz',**renderer.render(i))
            if i%50==0 or i==indices[-1]:
                emit(stage='render_object_meshes',frame=i,total=n,run_id=run.run_id)
        metadata={'frames':indices,'source_frames':n,'timestamps_us':timestamps.tolist(),
            'camera':layers['camera_calibration'],'coordinate_frame':world,
            'assets':assets,'object_representation':'textured triangle meshes with supplied SE(3)',
            'pose_estimation_performed':False,'synthesis_ready':False}
        atomic_json(run.directory/'objects.json',metadata)
        run.complete([folder,run.directory/'objects.json'],metrics={'frames':len(indices),
            'object_assets':len(visuals),'pose_estimation_performed':False,'synthesis_ready':False})
        return {'run_id':run.run_id,'path':str(run.directory)}
