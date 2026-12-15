"""Read-only RGB-D calibration/coverage diagnostic for the frozen 7/1 split.

No optimizer, GT labels or reconstruction updates. Table metrics are post-hoc
self-consistency diagnostics; they do not replace the whole-image test score.
"""
from contextlib import ExitStack
from pathlib import Path
import argparse,json,hashlib
import cv2
import numpy as np
from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.reconstruction.reprojection import project_support


def xyz_image(frame):
    h,w=frame.depth_m.shape;yy,xx=np.indices((h,w));z=frame.depth_m
    p=np.stack([(xx-frame.K[0,2])*z/frame.K[0,0],(yy-frame.K[1,2])*z/frame.K[1,1],z],axis=-1)
    return p@frame.T_world_camera[:3,:3].T+frame.T_world_camera[:3,3]


def errors(predicted,reference,valid):
    n=int(valid.sum())
    if not n:return {'pixels':0}
    delta=predicted[valid]-reference[valid]
    return {'pixels':n,'median_abs_m':float(np.median(np.abs(delta))),
            'median_signed_predicted_minus_recorded_m':float(np.median(delta)),
            'predicted_behind_recorded_over_3cm_fraction':float((delta>.03).mean()),
            'p95_abs_m':float(np.percentile(np.abs(delta),95)),'rmse_m':float(np.sqrt(np.mean(delta**2)))}


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    root=Path('data/datasets/hocap_full_rig_shadow_20261123');split=json.loads((root/'split.json').read_text())
    ep=Episode(Path(split['episode']));test=Episode(Path(split['evaluation_episode']))
    clean=json.loads((root/'clean_result.json').read_text());clean_dir=ep.intermediates_dir/'runs/scene_clean'/clean['run_id']
    with np.load(ep.cln_npz) as a:hand=a['hand_fit_positions']
    lo=hand[:,:2].min(0)-.2;hi=hand[:,:2].max(0)+.2
    with np.load(clean_dir/'seed.npz') as a:seed_xyz=a['xyz'];seed_rgb=a['rgb']
    rows=[];pairs=[];frames={};points={};table_masks={}
    with ExitStack() as stack:
        fit_reader=stack.enter_context(RecordedSceneReader(ep,split['fit_cameras']))
        eval_reader=stack.enter_context(RecordedSceneReader(test))
        for reader in (fit_reader,eval_reader):
            for camera in reader.camera_ids:
                f=reader.read(camera,0,max_width=640);world=xyz_image(f);xy=world[...,:2]
                roi=f.depth_valid&(xy>=lo).all(-1)&(xy<=hi).all(-1)&(world[...,2]>-.2)&(world[...,2]<.6)
                hsv=cv2.cvtColor(f.rgb,cv2.COLOR_RGB2HSV)
                pale=roi&(hsv[...,1]<100)&(hsv[...,2]>100)
                table=roi&(np.abs(world[...,2])<=.04)
                if camera in split['fit_cameras']:
                    with np.load(clean_dir/f'masks/{camera}-000000.npz') as a:table &= ~a['person']
                    points[camera]=(world[table],f.rgb[table])
                frames[camera]=f;table_masks[camera]=table
                rows.append({'camera':camera,'role':'evaluation' if reader is eval_reader else 'fit',
                    'depth_valid_fraction':float(f.depth_valid.mean()),'workspace_depth_pixels':int(roi.sum()),
                    'camera_center_world_m':f.T_world_camera[:3,3].tolist(),'table_candidate_pixels':int(table.sum()),
                    'pale_workspace_z_quantiles_m':np.percentile(world[...,2][pale],[10,50,90]).tolist() if pale.any() else None})
        for target,f in frames.items():
            for source,(xyz,rgb) in points.items():
                if source==target:continue
                z,_=project_support(xyz,rgb,f.K,f.T_world_camera,*f.depth_m.shape)
                valid=np.isfinite(z)&table_masks[target]
                pairs.append({'source':source,'target':target,**errors(z,f.depth_m,valid)})
        camera=split['heldout_camera'];f=frames[camera]
        z,rgb=project_support(seed_xyz,seed_rgb,f.K,f.T_world_camera,*f.depth_m.shape)
        valid=np.isfinite(z)&table_masks[camera]
        baseline={'projected_pixel_fraction':float(np.isfinite(z).mean()),'table_depth':errors(z,f.depth_m,valid)}
        if valid.any():
            mse=np.square(rgb[valid].astype(float)/255-f.rgb[valid].astype(float)/255).mean()
            baseline['table_rgb_psnr_db']=float(-10*np.log10(max(mse,1e-12)))
        montage=np.concatenate([f.rgb,rgb],axis=1)
        cv2.imwrite(str(args.out/'heldout-measured-seed-projection.jpg'),cv2.cvtColor(montage,cv2.COLOR_RGB2BGR))
    result={'protocol':'post-hoc frame-zero table-plane depth consistency, no training changes',
            'workspace_xy_min':lo.tolist(),'workspace_xy_max':hi.tolist(),'table_world_z_abs_max_m':.04,
            'source_split_sha256':hashlib.sha256((root/'split.json').read_bytes()).hexdigest(),
            'cameras':rows,'pairs':pairs,'fit_seed_to_heldout':baseline}
    (args.out/'consistency.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'cameras':rows,'fit_seed_to_heldout':baseline,'pair_median_abs_m':float(np.median([p['median_abs_m'] for p in pairs if p['pixels']>=100]))},indent=2),flush=True)

if __name__=='__main__':main()
