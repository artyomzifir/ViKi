"""RQ2 baselines reuse production RGB-D lift, ICP and the full object tracker."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from viki.benchmark import build_oracle_cloud
from viki.perception import build_object_models, ObjectModelConfig
from viki.perception.object_model import _fit_pose
from .smoke import metric_mm


def build_cloud(ep, archive, work, frames):
    meta=json.loads((ep/'intermediates/segmentation/hocap-oracle-v1/meta.json').read_text())
    names=tuple(meta['object_name_by_id'][str(i)] for i in range(1,5))
    build_oracle_cloud(archive,ep,work,object_names=names,frames=frames)
    return names


def observations(root,object_id):
    data=[]
    for path in sorted((root/'semantic_cloud').glob('*.npz')):
        with np.load(path) as a:
            data.append(np.asarray(a['xyz'][a['instance_id']==object_id],float))
    return data


def baseline(clouds,method,cfg=None):
    cfg=cfg or ObjectModelConfig()
    poses=np.full((len(clouds),4,4),np.nan)
    available=[i for i,p in enumerate(clouds) if len(p)>=cfg.min_component_points]
    if not available:return poses
    start=available[0];initial=clouds[start]
    center=np.median(initial,axis=0);fixed=initial-center
    previous_pose=np.eye(4);previous_pose[:3,3]=center
    previous_cloud=initial
    poses[start]=previous_pose
    for t in range(start+1,len(clouds)):
        current=clouds[t]
        if method=='O1':poses[t]=poses[start];continue
        if len(current)<cfg.min_component_points:continue
        pose=np.eye(4)
        if method=='O2':
            pose[:3,3]=np.median(current,axis=0)
        elif method in ('O3','O4'):
            model=previous_cloud if method=='O3' else fixed
            r=np.eye(3) if method=='O3' else previous_pose[:3,:3]
            shift=np.median(current,axis=0)-np.median(previous_cloud,axis=0)
            translation=shift if method=='O3' else previous_pose[:3,3]+shift
            r,tr,dist,_=_fit_pose(model,cKDTree(model),current,r,translation,cfg)
            if np.count_nonzero(dist<=cfg.max_correspondence_m)<cfg.min_component_points:continue
            pose[:3,:3],pose[:3,3]=r,tr
            if method=='O3':pose=pose@previous_pose
        else:raise ValueError('baseline must be O1 through O4')
        poses[t]=pose;previous_pose=pose;previous_cloud=current
    return poses


def evaluate(prediction, reference, valid, anchor):
    """One fixed local gauge, shared anchor and no reassignment after gaps."""
    prediction=prediction.copy()
    finite=np.isfinite(prediction).all((1,2))
    if anchor is None or not finite[anchor] or not valid[anchor]:
        raise ValueError('common anchor is unavailable')
    alignment=np.linalg.solve(prediction[anchor],reference[anchor])
    prediction=prediction@alignment
    eligible=np.asarray(valid,bool).copy();eligible[anchor]=False
    m=metric_mm(prediction[:,:3,3],reference[:,:3,3],eligible)
    m['translation_mean_mm']=m.pop('mpjpe_mm');m['translation_p95_mm']=m.pop('p95_mm')
    pairs=eligible & finite & np.isfinite(reference).all((1,2))
    angles=Rotation.from_matrix(np.swapaxes(prediction[pairs,:3,:3],1,2)@reference[pairs,:3,:3]).magnitude()*180/np.pi if pairs.any() else np.empty(0)
    m.update(rotation_mean_deg=float(angles.mean()) if angles.size else None,
             rotation_p95_deg=float(np.percentile(angles,95)) if angles.size else None,
             anchor_frame=int(anchor))
    return m


def run_m0(ep,archive,work,frames):
    build_cloud(ep,archive,work,frames)
    return run_lifted(ep,work,work,frames,masks='M0')


def run_lifted(ep,source,work,frames,*,masks):
    """Use a pinned semantic-cloud run, without modifying that run."""
    import shutil
    work.mkdir(parents=True,exist_ok=True)
    local=work/'bounded-input'
    cloud=local/'semantic_cloud';cloud.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source/'meta.json',local/'meta.json')
    mapping=json.loads((local/'meta.json').read_text()).get('object_name_by_id')
    expected=json.loads((ep/'intermediates/segmentation/hocap-oracle-v1/meta.json').read_text())['object_name_by_id']
    if mapping!=expected:
        raise ValueError('semantic-cloud run requires the pinned ID-to-HO-Cap-name mapping')
    names=tuple(mapping[str(i)] for i in range(1,5))
    for frame in range(frames):
        source_file=(source/'semantic_cloud'/f'{frame:06d}.npz').resolve()
        if not source_file.is_file():raise FileNotFoundError(source_file)
        target=cloud/f'{frame:06d}.npz'
        if not target.exists():target.symlink_to(source_file)
    cfg=ObjectModelConfig()
    from dataclasses import asdict
    from .storage import write_json
    write_json(work/'object_config.json',asdict(cfg))
    full=build_object_models(local,config=cfg,output=work/'object_models.npz')
    with np.load(full) as a:
        tracks={int(oid):np.tile(np.eye(4),(frames,1,1)) for oid in a['object_ids']}
        for col,oid in enumerate(a['object_ids']):
            tracks[int(oid)][:,:3,:3]=a['rotation_world_object'][:,col]
            tracks[int(oid)][:,:3,3]=a['translation_world'][:,col]
            tracks[int(oid)][a['track_confidence'][:,col]<.35]=np.nan
    with np.load(ep/'gt/object_poses_world.npz') as gt:
        if str(gt['world_frame'])!='hocap_tag_1':raise ValueError('wrong object reference frame')
        gt_names=list(gt['object_ids'].astype(str))
        rows=[];saved={}
        for oid,name in enumerate(names,1):
            points=observations(local,oid)
            predictions={method:baseline(points,method,cfg) for method in ('O1','O2','O3','O4')}
            predictions['O5']=tracks[oid]
            index=gt_names.index(name)
            ref,valid=gt['poses_world'][:frames,index],gt['valid'][:frames,index]
            common=valid.copy()
            for pred in predictions.values():common &= np.isfinite(pred).all((1,2))
            anchors=np.flatnonzero(common);anchor=int(anchors[0]) if anchors.size else None
            for method,pred in predictions.items():
                saved[f'{method}_{oid}']=pred
                if anchor is None:
                    rows.append(dict(object_id=name,method=method,status='unavailable',reason='no shared anchor'))
                else:
                    rows.append(dict(object_id=name,method=method,status='complete',frames=frames,
                        masks=masks,**evaluate(pred,ref,valid,anchor)))
        np.savez_compressed(work/'baseline_tracks.npz',**saved)
    return rows
