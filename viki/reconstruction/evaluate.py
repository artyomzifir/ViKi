"""Novel-camera evaluation of a frozen GS against recorded measured RGB-D.

A test foreground mask is an independently estimated exclusion region, not a
person-free ground-truth image. Test pixels never update the trained model.
"""
from pathlib import Path
import json
import warnings
import tempfile
import cv2
import numpy as np
from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.runs import recording,raw_inputs,atomic_json,freshness
from .prepare import reconstruction_artifact
from .resources import exclusive_scene_gpu,recover_compile_lock


def assert_disjoint_cameras(fit_cameras,evaluation_cameras):
    overlap=set(fit_cameras)&set(evaluation_cameras)
    if overlap: raise ValueError(f'evaluation cameras were used in fitting: {sorted(overlap)}')
    if not evaluation_cameras: raise ValueError('no held-out camera supplied')


def list_scene_evaluations(ep: Episode):
    results=[]
    for path in sorted((ep.intermediates_dir/'runs/scene_eval').glob('*/manifest.json'),reverse=True):
        run=json.loads(path.read_text())
        results.append({'run_id':run['run_id'],'state':run['state'],'created_at':run['created_at'],
            'training_run_id':run['config']['training_run_id'],'metrics':run.get('metrics'),
            'freshness':freshness(ep,'scene_eval',run['run_id'])})
    return results


@exclusive_scene_gpu
def evaluate_gaussian_scene(ep: Episode,run_id: str,evaluation_ep: Episode,*,report=None,model_dir='models/reconstruction',evaluation_role='test'):
    if evaluation_role not in {"test","development"}:raise ValueError("evaluation_role must be test or development")
    source=reconstruction_artifact(ep,run_id,'scene.json')
    scene=json.loads(source.read_text())
    if source.parent.parent.name!='scene_train' or not scene['metrics']['trained_gaussians']:
        raise ValueError('evaluation needs a frozen trained model')
    if freshness(ep,'scene_train',run_id)['state']!='current': raise ValueError('trained model is stale')
    emit=report or (lambda **_:None)
    with RecordedSceneReader(evaluation_ep) as reader:
        assert_disjoint_cameras([c['id'] for c in scene['cameras']],reader.camera_ids)
        if reader.coordinate_frame!=scene['coordinate_frame']:raise ValueError('test and model worlds differ')
        inspection=reader.inspect()
        if not inspection['ready']:raise ValueError(f'incomplete held-out recording: {inspection}')
        import torch
        recover_compile_lock()
        from .masking import SAMRefinedSegmenter
        with recording(ep,'scene_eval',config={'training_run_id':run_id,'evaluation_role':evaluation_role,'test_episode':str(evaluation_ep.root),
            'protocol':'all held-out frames; independent semantic+SAM2+temporal-depth foreground exclusion; no fitting'},
            inputs=[source,source.parent/'model.npz',*raw_inputs(evaluation_ep)]) as run:
            run.add_dependency('scene_train',run_id)
            model={}
            with np.load(source.parent/'model.npz',allow_pickle=False) as a:
                for name in a.files:model[name]=torch.tensor(a[name],device='cuda')
            segmenter=SAMRefinedSegmenter(model_dir,.3)
            run.add_inputs([segmenter.weights_path,segmenter.sam_weights]);run.save()
            (run.directory/'previews').mkdir()
            (run.directory/'masks').mkdir()
            rows=[];sse=0.;rgb_n=0;depth_sse=0.;depth_n=0
            try:
                for camera in reader.camera_ids:
                    n=reader.frame_count(camera)
                    first=reader.read(camera,0,max_width=640)
                    h,w=first.depth_m.shape
                    K=torch.tensor(first.K,dtype=torch.float32,device='cuda')
                    V=torch.tensor(np.linalg.inv(first.T_world_camera),dtype=torch.float32,device='cuda')
                    with torch.inference_mode():
                        from .surfels import render_gaussian_model
                        output,alpha,_=render_gaussian_model(model,K,V,w,h,
                            backend=scene['metrics'].get('backend','3dgs'))
                    predicted=output[0].float().cpu().numpy();opacity=alpha[0,...,0].cpu().numpy()
                    np.savez_compressed(run.directory/f'previews/{camera}-render.npz',
                                        rgb=predicted[...,:3],depth=predicted[...,3],alpha=opacity)
                    render_rgb=(predicted[...,:3].clip(0,1)*255).astype(np.uint8)
                    cv2.imwrite(str(run.directory/f'previews/{camera}-render.jpg'),cv2.cvtColor(render_rgb,cv2.COLOR_RGB2BGR))
                    # Test-only depth statistics, tiled; never added to the model.
                    with tempfile.TemporaryDirectory(prefix='eval-depth-',dir=run.directory) as working:
                        depths=np.memmap(Path(working)/'depth',mode='w+',dtype=np.float32,shape=(n,h,w))
                        for i in range(n):depths[i]=reader.read(camera,i,max_width=640).depth_m
                        far=np.empty((h,w),np.float32)
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore',RuntimeWarning)
                            for top in range(0,h,8):far[top:top+8]=np.nanpercentile(depths[:,top:top+8],90,axis=0)
                        for i in range(n):
                            frame=reader.read(camera,i,max_width=640)
                            mask=segmenter(frame.rgb)
                            motion=np.isfinite(frame.depth_m)&np.isfinite(far)&(frame.depth_m<far-.03)
                            foreground=mask['person']|motion
                            foreground=cv2.dilate(foreground.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))).astype(bool)
                            valid=~foreground;zd=valid&frame.depth_valid
                            np.savez_compressed(run.directory/f'masks/{camera}-{i:06d}.npz',foreground=foreground)
                            squared=(predicted[...,:3]-frame.rgb.astype(np.float32)/255.)**2
                            rgb_error=float(squared[valid].sum());count=int(valid.sum())*3
                            delta=(predicted[...,3]-frame.depth_m)[zd]
                            zerror=float(np.square(delta).sum());zcount=int(zd.sum())
                            sse+=rgb_error;rgb_n+=count;depth_sse+=zerror;depth_n+=zcount
                            rows.append({'camera':camera,'frame':i,'timestamp_us':frame.timestamp_us,
                                'psnr_background_db':float(-10*np.log10(max(rgb_error/count,1e-12))) if count else None,
                                'depth_rmse_background_m':float(np.sqrt(zerror/zcount)) if zcount else None,
                                'evaluated_rgb_fraction':float(valid.mean()),'evaluated_depth_fraction':float(zd.mean()),
                                'foreground_fraction':float(foreground.mean()),'alpha_coverage':float((opacity[valid]>.5).mean()) if valid.any() else None})
                            if i in {0,n//2,n-1}:
                                overlay=frame.rgb.copy();overlay[foreground]=(overlay[foreground]*.25+[150,0,0]).clip(0,255).astype(np.uint8)
                                montage=np.concatenate([frame.rgb,render_rgb,overlay],axis=1)
                                cv2.imwrite(str(run.directory/f'previews/{camera}-{i:06d}-comparison.jpg'),cv2.cvtColor(montage,cv2.COLOR_RGB2BGR))
                            if i%10==0:emit(stage='evaluate_heldout_camera',camera=camera,frame=i,total=n,run_id=run.run_id)
                        del depths
            finally:segmenter.close()
            metrics={'novel_camera_evaluated':True,'heldout_cameras':reader.camera_ids,'frames':len(rows),
                     'psnr_background_db':float(-10*np.log10(max(sse/rgb_n,1e-12))) if rgb_n else None,
                     'depth_rmse_background_m':float(np.sqrt(depth_sse/depth_n)) if depth_n else None,
                     'reference':'recorded observed pixels outside estimated test foreground',
                     'person_free_ground_truth':False,'heldout_used_for_model_selection':evaluation_role=='development','synthesis_ready':False}
            atomic_json(run.directory/'evaluation.json',{'metrics':metrics,'frames':rows,'training_run_id':run_id,
                'mask_protocol':'SAM2 refined DeepLab person plus nearer-than-90th-percentile depth by 3 cm, dilated 5 px'})
            run.complete([run.directory/'evaluation.json',run.directory/'previews',run.directory/'masks'],metrics=metrics)
            return {'run_id':run.run_id,'path':str(run.directory),'metrics':metrics}
