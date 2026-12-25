"""RQ2 manual SAM adapter and mask scoring. No new automatic detector."""
import io
import json
from pathlib import Path
import tarfile
import numpy as np
from scipy.optimize import linear_sum_assignment


def reference_masks(archive,camera,frames):
    with tarfile.open(archive) as source:
        for frame in range(frames):
            member=source.extractfile(f'{camera}-{frame:06d}.label.npy')
            if member is None:raise FileNotFoundError('missing HO-Cap label')
            with np.load(io.BytesIO(member.read()),allow_pickle=False) as label:
                yield np.asarray(label['seg_mask'])


def score(predicted_ids,predicted,reference,*,automatic=False,match_iou=.1):
    """One fixed assignment for reporting IoU; switches diagnosed separately."""
    predicted=np.asarray(predicted,bool)
    reference=np.asarray(reference)
    if predicted.ndim!=4 or predicted.shape[0]!=len(reference) or predicted.shape[1]!=len(predicted_ids) or predicted.shape[2:]!=reference.shape[1:]:
        raise ValueError('mask shapes do not share a frame/pixel grid')
    if len(set(predicted_ids))!=len(predicted_ids):raise ValueError('duplicate predicted mask IDs')
    mapping={oid:list(predicted_ids).index(oid) for oid in range(1,5) if oid in predicted_ids}
    ious=np.zeros((len(reference),4,len(predicted_ids)))
    for t,labels in enumerate(reference):
        for i in range(4):
            gt=labels==i+1
            for j in range(len(predicted_ids)):
                union=(gt|predicted[t,j]).sum()
                ious[t,i,j]=(gt&predicted[t,j]).sum()/union if union else 0.
    if automatic:
        mapping={}
        # Freeze on first frame containing at least one match, never rename later.
        for matrix in ious:
            if not matrix.size:break
            rows,cols=linear_sum_assignment(-matrix)
            mapping={int(r)+1:int(c) for r,c in zip(rows,cols) if matrix[r,c]>=match_iou}
            if mapping:break
    records=[]
    for oid in range(1,5):
        index=mapping.get(oid);gt=reference==oid
        prediction=predicted[:,index] if index is not None else np.zeros_like(gt,bool)
        visible=gt.reshape(len(gt),-1).any(1)
        nonempty=prediction.reshape(len(gt),-1).any(1)
        union=(gt|prediction).sum((1,2));intersection=(gt&prediction).sum((1,2))
        valid_iou=intersection[visible]/union[visible]
        switches=0;last=None
        for t in range(len(gt)):
            # Diagnostic association only, it does not change the fixed IoU assignment.
            if not visible[t] or not ious.shape[2]:last=None;continue
            j=int(np.argmax(ious[t,oid-1]));current=j if ious[t,oid-1,j]>=match_iou else None
            switches+=int(current is not None and last is not None and current!=last)
            last=current
        records.append(dict(object_slot=oid,visible_frames=int(visible.sum()),
            iou_mean=float(valid_iou.mean()) if valid_iou.size else None,
            missed_visible_frames=int((visible&~nonempty).sum()),
            false_visible_frames=int((~visible&nonempty).sum()),id_switches=switches,
            assigned_prediction_id=int(predicted_ids[index]) if index is not None else None))
    return records


def sam_track(archive,camera,frames,prompts,work,object_ids=None):
    """Run the existing whole-video SAM path with an explicit prompt mapping."""
    from viki.perception.mask_tracking import CameraMaskTrackingConfig,_run_sam2_video
    if not prompts:raise ValueError('SAM requires at least one prompt')
    prompts={int(k):v for k,v in prompts.items()}
    object_ids=tuple(sorted(prompts)) if object_ids is None else tuple(sorted(object_ids))
    if set(object_ids)!=set(prompts) or not set(object_ids).issubset({1,2,3,4}):
        raise ValueError('invalid prompt IDs')
    normalized={}
    for oid,prompt in prompts.items():
        box=np.asarray(prompt.get('box'),float)
        if box.shape!=(4,) or not np.isfinite(box).all() or not (0<=box[0]<box[2]<=640 and 0<=box[1]<box[3]<=480):
            raise ValueError('prompt box must be valid in original 640x480 HO-Cap RGB')
        points=prompt.get('points');labels=prompt.get('labels')
        entry={'box':box.tolist()}
        if points:
            entry['points']=np.asarray(points,float).tolist()
            entry['labels']=np.asarray(labels,int).tolist() if labels is not None else None
        normalized[oid]=entry
    work.mkdir(parents=True,exist_ok=True)
    images=work/'rgb';images.mkdir(exist_ok=True)
    with tarfile.open(archive) as source:
        for frame in range(frames):
            member=source.extractfile(f'{camera}-{frame:06d}.color.jpg')
            if member is None:raise FileNotFoundError('missing HO-Cap RGB')
            (images/f'{frame:06d}.jpg').write_bytes(member.read())
    result=np.zeros((frames,len(normalized),480,640),bool)
    seen=set()
    def save(index,ids,masks):
        if not 0<=index<frames or index in seen or tuple(ids)!=object_ids:
            raise ValueError('unexpected SAM frame or object IDs')
        result[index]=masks;seen.add(index)
    config=CameraMaskTrackingConfig(camera=camera,person_ids=(),object_ids=object_ids)
    _run_sam2_video(config,images,normalized,{},str(images),frames,save,None)
    if len(seen)!=frames:raise ValueError('SAM returned incomplete frame coverage')
    np.savez_compressed(work/'masks.npz',object_ids=object_ids,masks=result)
    return object_ids,result


def boxes_from_mask(mask):
    """Tight bounding box of a non-empty binary mask in 640x480 RGB coordinates."""
    mask=np.asarray(mask,bool)
    rows,cols=np.nonzero(mask)
    if not len(rows):return None
    x0,x1=int(cols.min()),int(cols.max())+1
    y0,y1=int(rows.min()),int(rows.max())+1
    return [max(0,x0),max(0,y0),min(mask.shape[1],max(x0+1,x1)),min(mask.shape[0],max(y0+1,y1))]


def oracle_prompts(archive,camera,frames,work):
    """M1 oracle: boxes from the M0 reference mask at frame 0 (evaluation control)."""
    if frames<2:raise ValueError('oracle prompts require at least two frames')
    with tarfile.open(archive) as source:
        member=source.extractfile(f'{camera}-000000.label.npy')
        if member is None:raise FileNotFoundError('missing HO-Cap label')
        with np.load(io.BytesIO(member.read()),allow_pickle=False) as label:
            reference=np.asarray(label['seg_mask'])
    prompts={};unavailable=[]
    for oid in range(1,5):
        box=boxes_from_mask(reference==oid)
        if box is None or box[0]>=box[2] or box[1]>=box[3]:
            unavailable.append(dict(object_slot=oid,reason='not visible in frame 0'))
            continue
        prompts[oid]={'box':box,'oracle_reference_slot':oid}
    if not prompts:raise ValueError('no object visible at frame 0 for M1 oracle prompts')
    value={'source_policy':'oracle_m0_boxes','camera':camera,
        'annotator':'M0 reference mask bounding box at frame 0',
        'note':'oracle-box control, not human annotation; used only for controlled comparison',
        'cameras':{camera:{str(k):v for k,v in prompts.items()}},
        'unavailable':unavailable}
    work.mkdir(parents=True,exist_ok=True)
    path=work/'oracle_prompts.json'
    path.write_text(json.dumps(value,indent=2)+'\n')
    return path,prompts,unavailable


def sam_oracle(archive,camera,frames,work):
    path,prompts,unavailable=oracle_prompts(archive,camera,frames,work)
    ids,masks=sam_track(archive,camera,frames,prompts,work)
    return ids,masks,path,unavailable


def sam_m2(ep,archive,camera,frames,work,config=None):
    from .m2_prompts import generate,prompts_for_sam
    path,manifest=generate(ep,archive,work=work,config=config)
    prompts=prompts_for_sam(manifest,camera)
    if not prompts:
        raise ValueError(f'M2 produced no prompts for camera {camera}')
    ids,masks=sam_track(archive,camera,frames,prompts,work)
    return ids,masks,path,manifest
