"""Exercise the real CUDA densification/checkpoint path on a tiny RGB-D scene."""
from pathlib import Path
import json
import tempfile
import cv2
import numpy as np
from viki.contracts import Episode, ScenePreparationConfig, SceneCleaningConfig, GaussianTrainingConfig
from viki.reconstruction import prepare_scene_inputs,clean_scene_inputs,train_gaussian_scene

with tempfile.TemporaryDirectory(dir='data',prefix='_adaptive_probe_') as directory:
    ep=Episode(Path(directory));ep.raw_dir.mkdir()
    ep.meta_path.write_text(json.dumps({'coordinate_frame':'rig'}))
    intr={};extr={}
    for camera in ('a','b'):
        video=cv2.VideoWriter(str(ep.raw_dir/f'{camera}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15,(96,64))
        d=ep.raw_dir/f'{camera}_depth';d.mkdir()
        for i in range(3):
            image=np.full((64,96,3),[20,100,180],np.uint8);image[20:40,30:60]=[100,200,40]
            video.write(image);np.save(d/f'{i:06d}.npy',np.full((64,96),1000,np.uint16))
        video.release()
        intr[camera]={'color':{'fx':80.,'fy':80.,'cx':47.5,'cy':31.5,'dist_coeffs':[0]*5},'depth_frame':'color'}
        extr[camera]={'rvec':[0,0,0],'tvec':[-.1 if camera=='b' else 0,0,0]}
    (ep.raw_dir/'intrinsics.json').write_text(json.dumps(intr));(ep.raw_dir/'extrinsics.json').write_text(json.dumps(extr))
    prepared=prepare_scene_inputs(ep,ScenePreparationConfig(max_frames=0,max_width=96,max_points=2000))
    class Masks:
        def __call__(self,rgb): return {'person':np.zeros(rgb.shape[:2],bool),'objects':np.zeros(rgb.shape[:2],bool)}
    cleaned=clean_scene_inputs(ep,prepared['run_id'],SceneCleaningConfig(inpaint_backend='telea'),segmenter=Masks())
    trained=train_gaussian_scene(ep,cleaned['run_id'],GaussianTrainingConfig(iterations=1000,max_gaussians=2000,sh_degree=1,adaptive=True,geometry_anchor_weight=.01),report=lambda **v:print(v,flush=True) if v.get('step',0)%100==1 else None)
    evaluation=json.loads((Path(trained['path'])/'evaluation.json').read_text())
    print('CUDA_ADAPTIVE_PROBE',json.dumps(trained['metrics']),flush=True)
    print('GROWTH_EVENTS',evaluation['growth_events'],flush=True)
