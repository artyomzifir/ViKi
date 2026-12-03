"""Prepare camera-specific photographic backgrounds for an eight-view demo."""
import argparse,json,multiprocessing,tempfile,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import cv2,numpy as np
from rig_stack_common import ROOT,SOURCE,CONTROL,SPLIT,CAMERAS,prepare_inventory,rgb_frames
from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.reconstruction import reconstruction_artifact
from viki.runs import atomic_json,file_hash,digest


def track_reserved():
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    from viki.reconstruction.resources import scene_gpu_lease
    camera=SPLIT['heldout_camera'];folder=ROOT/camera
    if not torch.cuda.is_available():
        raise RuntimeError('GPU is required for neural steps; CPU fallback is disabled')
    info=json.loads((folder/'camera.json').read_text())
    masks=folder/'person';masks.mkdir(exist_ok=True)
    if len(list(masks.glob('*.npz')))==info['source_frames']:return
    images=folder/'tracking_rgb';images.mkdir(exist_ok=True)
    if len(list(images.glob('*.jpg')))!=info['source_frames']:
        for i,rgb in rgb_frames(info):
            cv2.imwrite(str(images/f'{i:06d}.jpg'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,96])
    seed=folder/'person_seed.npz'
    with scene_gpu_lease(),torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        if not seed.exists():
            from viki.reconstruction.masking import SAMRefinedSegmenter
            seg=SAMRefinedSegmenter('models/reconstruction',.35)
            rgb=cv2.cvtColor(cv2.imread(str(images/'000000.jpg')),cv2.COLOR_BGR2RGB)
            np.savez_compressed(seed,person=seg(rgb)['person']);seg.close()
        checkpoint=Path('models/reconstruction/sam2.1_hiera_small.pt')
        if file_hash(checkpoint)!='6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38':
            raise ValueError('SAM2 checkpoint changed')
        predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',str(checkpoint),device='cuda',apply_postprocessing=False)
        state=predictor.init_state(str(images),offload_video_to_cpu=True,offload_state_to_cpu=True)
        with np.load(seed) as a:person=a['person']
        predictor.add_new_mask(state,frame_idx=0,obj_id=1,mask=person)
        areas=[]
        for index,ids,logits in predictor.propagate_in_video(state):
            person=(logits[0,0]>0).cpu().numpy()
            np.savez_compressed(masks/f'{index:06d}.npz',person=person)
            areas.append(int(person.sum()))
            if index%150==0:print(json.dumps({'stage':'track_reserved_demo','camera':camera,'frame':index,'total':info['source_frames']}),flush=True)
        atomic_json(folder/'person.json',{'backend':'SAM2.1 small video','checkpoint_sha256':file_hash(checkpoint),
            'seed_sha256':file_hash(seed),'seed_source':'automatic DeepLab + SAM2 image refinement',
            'frames':len(areas),'area_min':min(areas),'area_max':max(areas),'reference_masks_used':False})


def foreground_projectors():
    import trimesh
    root=Path('data/_hocap_assets/G10_textured')
    vertices=[np.asarray(trimesh.load(root/f'G10_{i}.textured_mesh.obj',force='mesh').vertices) for i in range(1,5)]
    with np.load(SOURCE/'supplied_meshes/tracks.npz') as a:poses=a['poses_world'].copy()
    return vertices,poses


def project_mask(vertices,poses,camera):
    K=np.asarray(camera['K']);T=np.asarray(camera['T_world_camera'])
    mask=np.zeros((camera['height'],camera['width']),np.uint8)
    for mesh,pose in zip(vertices,poses):
        xyz=((mesh@pose[:3,:3].T+pose[:3,3])-T[:3,3])@T[:3,:3]
        xyz=xyz[xyz[:,2]>.01]
        if len(xyz)<3:continue
        uv=xyz[:,:2]/xyz[:,2:]@K[:2,:2].T+K[:2,2]
        hull=cv2.convexHull(np.clip(np.rint(uv),-10000,10000).astype(np.int32))
        cv2.fillConvexPoly(mask,hull,1)
    return cv2.dilate(mask,np.ones((25,25),np.uint8)).astype(bool)


def make_plate(camera):
    folder=ROOT/camera;info=json.loads((folder/'camera.json').read_text())
    target=folder/'inputs';target.mkdir(exist_ok=True)
    if (target/'layers.json').exists() and (target/'plate.png').exists():return camera
    ep=Episode(Path(SPLIT['episode']))
    result=json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/clean_result.json').read_text())
    clean=reconstruction_artifact(ep,result['run_id'],'scene.json');metadata=json.loads(clean.read_text())
    rows={r['frame']:r for r in metadata['observations'] if r['camera']==camera}
    special={'108222250342':SOURCE/'inputs/masks','117222250549':Path('data/fixed_camera_removal_20261202/inputs/masks')}.get(camera)
    vertices,poses=foreground_projectors()
    count,height,width=info['source_frames'],info['height'],info['width']
    originals=folder/'original_frames';originals.mkdir(exist_ok=True)
    mask_hashes=[];foreground_union=np.zeros((height,width),bool)
    with tempfile.TemporaryDirectory(dir=folder,prefix='plate-work-') as temp:
        rgb=np.memmap(Path(temp)/'rgb',mode='w+',dtype=np.uint8,shape=(count,height,width,3))
        excluded=np.memmap(Path(temp)/'excluded',mode='w+',dtype=bool,shape=(count,height,width))
        for i,colour in rgb_frames(info):
            if camera==SPLIT['heldout_camera']:
                path=folder/f'person/{i:06d}.npz'
                with np.load(path) as a:person=a['person'].copy()
            else:
                path=clean.parent/rows[i]['mask_path']
                with np.load(path) as a:person=a['person'].copy()
            mask_hashes.append(file_hash(path))
            if special and (special/f'{i:06d}.npz').exists():
                path=special/f'{i:06d}.npz'
                with np.load(path) as a:person |= a['masks'][a['ids']==5].any(0)
                mask_hashes.append(file_hash(path))
            object_mask=project_mask(vertices,poses[i],info)
            excluded[i]=cv2.dilate(person.astype(np.uint8),np.ones((13,13),np.uint8)).astype(bool)|object_mask
            foreground_union |= excluded[i]
            rgb[i]=colour
            if i<190:cv2.imwrite(str(originals/f'{i:06d}.jpg'),cv2.cvtColor(colour,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,96])
        if camera=='108222250342':
            # Keep the already reviewed photographic plate for this camera.
            plate=cv2.cvtColor(cv2.imread(str(SOURCE/'inputs/plate.png')),cv2.COLOR_BGR2RGB)
            holes=cv2.imread(str(SOURCE/'inputs/holes.png'),0)>0
        else:
            plate=np.zeros((height,width,3),np.uint8);support=np.zeros((height,width),bool)
            for top in range(0,height,8):
                bottom=min(height,top+8);valid=~excluded[:,top:bottom];colours=rgb[:,top:bottom]
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    median=np.nanmedian(np.where(valid[...,None],colours,np.nan),axis=0)
                delta=np.where(valid,np.abs(colours.astype(float)-median).sum(-1),np.inf)
                index=delta.argmin(0);yy,xx=np.indices(index.shape)
                plate[top:bottom]=colours[index,yy,xx];support[top:bottom]=valid.any(0)
            holes=cv2.dilate((~support).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
            plate[holes]=rgb[0][holes]
        cv2.imwrite(str(target/'plate.png'),cv2.cvtColor(plate,cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(target/'holes.png'),holes.astype(np.uint8)*255)
        del rgb,excluded
    # Use only locally/temporally consistent measured background depth. Unknown
    # depth remains unknown; moving people and all object trajectories are excluded.
    depth_rows=[]
    with RecordedSceneReader(Episode(Path(info['episode'])),(camera,)) as reader:
        for i in [0,count//2,count-1]:depth_rows.append(reader.read(camera,i,max_width=width).depth_m)
    depth=np.asarray(depth_rows)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        median=np.nanmedian(depth,axis=0);spread=np.nanmax(depth,axis=0)-np.nanmin(depth,axis=0)
    valid=(np.isfinite(depth).sum(0)>=2)&(spread<.02)&~foreground_union
    local=cv2.medianBlur(np.nan_to_num(median).astype(np.float32),3)
    valid &= np.isfinite(median)&(np.abs(median-local)<.01)
    K=np.asarray(info['K']);T=np.asarray(info['T_world_camera']);yy,xx=np.indices((height,width))
    rays=np.stack((xx,yy,np.ones_like(xx)),-1)@np.linalg.inv(K).T@T[:3,:3].T
    plane=-T[2,3]/np.where(np.abs(rays[...,2])>1e-8,rays[...,2],np.nan)
    points=T[:3,3]+rays*plane[...,None]
    table=(plane>0)&(np.abs(points[...,0])<.6)&(np.abs(points[...,1])<.35)
    valid[table] &= np.abs(median[table]-plane[table])<.02
    np.savez_compressed(folder/'background_depth.npz',depth_m=np.where(valid,median,np.nan).astype(np.float32),valid=valid)
    with np.load(CONTROL/'candidate.npz') as a:stamps=a['timestamps'].tolist();source_stamps=a['source_timestamps'].tolist()
    calibration={k:info[k] for k in ['id','width','height','K','T_world_camera']}
    atomic_json(target/'layers.json',{'camera':camera,'camera_calibration':calibration,'coordinate_frame':'hocap_tag_1',
        'frames':190,'timestamps_us':stamps,'source_timestamps_us':source_stamps,
        'background_support_frames':count,'hole_fraction':float(holes.mean()),
        'source_rgb':info['rgb'],'source_rgb_sha256':info['rgb_sha256'],'mask_source_hash':digest(mask_hashes),
        'object_mask':'projected mesh convex hull + 12px padding, for background removal only',
        'source_tracks_sha256':file_hash(SOURCE/'supplied_meshes/tracks.npz'),
        'reserved_camera_demo':camera==SPLIT['heldout_camera'],'independent_heldout_evaluation':False,
        'depth_policy':'three-sample temporal and local consistency; workspace-plane consistency check; no depth filling',
        'background_depth_valid_fraction':float(valid.mean())})
    print(json.dumps({'stage':'plate_ready','camera':camera,'holes':float(holes.mean()),'depth_valid':float(valid.mean())}),flush=True)
    return camera


def restore_all(cameras=CAMERAS):
    import torch
    from viki.synthesis import restore_camera_background
    if not torch.cuda.is_available():
        raise RuntimeError('GPU is required for neural restoration; CPU fallback is disabled')
    ep=Episode(Path(SPLIT['episode']))
    for camera in cameras:
        folder=ROOT/camera
        if (folder/'background.json').exists():continue
        if camera=='108222250342':
            result=json.loads((SOURCE/'lama.json').read_text())
        else:
            result=restore_camera_background(ep,folder/'inputs','lama',report=lambda **v:print(json.dumps(v),flush=True))
        background=cv2.imread(str(Path(result['path'])/'background.png'))
        cv2.imwrite(str(folder/'background.png'),background)
        atomic_json(folder/'background.json',{'run_id':result['run_id'],'source':str(Path(result['path'])/'background.png'),
            'sha256':file_hash(folder/'background.png'),'camera':camera,'backend':'lama'})
        print(json.dumps({'stage':'background_ready','camera':camera,'run':result['run_id']}),flush=True)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--stage',choices=['track','plates','restore','all'],default='all');p.add_argument('--workers',type=int,default=3)
    p.add_argument('--cameras',nargs='+',choices=CAMERAS,default=CAMERAS)
    args=p.parse_args();prepare_inventory()
    if args.stage in ['track','all']:track_reserved()
    if args.stage in ['plates','all']:
        errors=[]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures={pool.submit(make_plate,camera):camera for camera in args.cameras}
            for future in as_completed(futures):
                try:future.result()
                except Exception as exc:errors.append((futures[future],str(exc)))
        if errors:raise RuntimeError('plate preparation failed: '+str(errors))
    if args.stage in ['restore','all']:restore_all(args.cameras)


if __name__=='__main__':main()
