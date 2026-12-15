"""Post-hoc held-out frame-zero render ablations; no parameter updates.

The reserved camera has already been inspected: these are development
diagnostics, not new test results. The workspace ROI comes from the seven-view
hand track and is not a ground-truth object mask.
"""
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from gsplat import rasterization
from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.reconstruction.masking import SAMRefinedSegmenter
from viki.reconstruction.resources import exclusive_scene_gpu


@exclusive_scene_gpu
def main():
    root=Path('data/datasets/hocap_full_rig_shadow_20261123')
    split=json.loads((root/'split.json').read_text());ep=Episode(Path(split['episode']))
    out=root/'diagnostics/render_ablations_20261124';out.mkdir(exist_ok=False)
    with RecordedSceneReader(Episode(Path(split['evaluation_episode']))) as reader:
        f=reader.read(split['heldout_camera'],0)
    segmenter=SAMRefinedSegmenter('models/reconstruction',.3)
    person=segmenter(f.rgb)['person'];segmenter.close()
    person=cv2.dilate(person.astype(np.uint8),np.ones((11,11),np.uint8)).astype(bool)
    h,w=person.shape
    with np.load(ep.cln_npz) as a:p=a['hand_fit_positions']
    lo=p[:,:2].min(0)-.15;hi=p[:,:2].max(0)+.15
    plane=np.array([[lo[0],lo[1],0],[hi[0],lo[1],0],[hi[0],hi[1],0],[lo[0],hi[1],0]])
    camera=(plane-f.T_world_camera[:3,3])@f.T_world_camera[:3,:3]
    uv=np.rint(camera[:,:2]/camera[:,2:]*np.diag(f.K)[:2]+f.K[:2,2]).astype(np.int32)
    workspace=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(workspace,uv,1)
    regions={'background':~person,'workspace':workspace.astype(bool)&~person}
    K=torch.tensor(f.K,dtype=torch.float32,device='cuda')[None]
    V=torch.tensor(np.linalg.inv(f.T_world_camera),dtype=torch.float32,device='cuda')[None]
    rows=[];images=[f.rgb];labels=['captured']
    for run_id in ('20261123T162018-c8100138089a','20261123T165822-9470f2bd3496'):
        path=ep.intermediates_dir/'runs/scene_train'/run_id/'model.npz'
        with np.load(path) as a:model={k:torch.tensor(a[k],device='cuda') for k in a.files}
        for variant in ('original','SH0','scales_max_10mm'):
            degree=0 if variant=='SH0' else int(np.sqrt(model['sh'].shape[1])-1)
            scales=model['scales'].exp()
            if variant=='scales_max_10mm':scales=scales.clamp_max(.01)
            with torch.inference_mode():
                rgb,alpha,_=rasterization(model['means'],model['quats'],scales,model['opacities'].sigmoid(),
                    model['sh'],V,K,w,h,sh_degree=degree,render_mode='RGB+ED',packed=True,near_plane=.01,far_plane=100.)
            predicted=rgb[0].cpu().numpy();opacity=alpha[0,...,0].cpu().numpy()
            row={'run_id':run_id,'variant':variant,'regions':{}}
            for name,mask in regions.items():
                zmask=mask&f.depth_valid
                mse=np.square(predicted[...,:3]-f.rgb/255.)[mask].mean()
                row['regions'][name]={'pixels':int(mask.sum()),'psnr_db':float(-10*np.log10(max(mse,1e-12))),
                    'alpha_coverage':float((opacity[mask]>.5).mean()),'depth_pixels':int(zmask.sum()),
                    'depth_rmse_m':float(np.sqrt(np.square(predicted[...,3]-f.depth_m)[zmask].mean())) if zmask.any() else None}
            rows.append(row);images.append(np.uint8(predicted[...,:3].clip(0,1)*255));labels.append(run_id+' '+variant)
    for image,label in zip(images,labels):cv2.putText(image,label,(8,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,0,0),1)
    cv2.imwrite(str(out/'comparisons.jpg'),cv2.cvtColor(np.concatenate(images,axis=0),cv2.COLOR_RGB2BGR))
    result={'role':'development','protocol':'single frame; SAM2 person exclusion only; no temporal-motion exclusion; no fitting',
        'frame':0,'camera':split['heldout_camera'],'workspace_plane_polygon_px':uv.tolist(),'renders':rows}
    (out/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
