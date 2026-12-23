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


def sam_manual(archive,camera,frames,prompts_json,work):
    """Call the existing whole-video SAM path on RGB-only frame-0 annotations."""
    from viki.perception.mask_tracking import CameraMaskTrackingConfig,_run_sam2_video
    value=json.loads(Path(prompts_json).read_text())
    if value.get('source_policy')!='manual_rgb':
        raise ValueError('M1 requires source_policy=manual_rgb')
    prompts={int(k):p for k,p in value['cameras'][camera].items()}
    if not prompts or not set(prompts).issubset({1,2,3,4}):raise ValueError('invalid M1 prompt IDs')
    for prompt in prompts.values():
        box=np.asarray(prompt.get('box'),float)
        if box.shape!=(4,) or not np.isfinite(box).all() or not (0<=box[0]<box[2]<=640 and 0<=box[1]<box[3]<=480):
            raise ValueError('M1 boxes must be valid in original 640x480 HO-Cap RGB')
    work.mkdir(parents=True,exist_ok=True)
    images=work/'rgb';images.mkdir(exist_ok=True)
    with tarfile.open(archive) as source:
        for frame in range(frames):
            member=source.extractfile(f'{camera}-{frame:06d}.color.jpg')
            if member is None:raise FileNotFoundError('missing HO-Cap RGB')
            (images/f'{frame:06d}.jpg').write_bytes(member.read())
    result=np.zeros((frames,len(prompts),480,640),bool)
    object_ids=tuple(sorted(prompts));seen=set()
    def save(index,ids,masks):
        if not 0<=index<frames or index in seen or tuple(ids)!=object_ids:
            raise ValueError('unexpected SAM frame or object IDs')
        result[index]=masks;seen.add(index)
    config=CameraMaskTrackingConfig(camera=camera,person_ids=(),object_ids=object_ids)
    _run_sam2_video(config,images,prompts,{},str(images),frames,save,None)
    if len(seen)!=frames:raise ValueError('SAM returned incomplete frame coverage')
    np.savez_compressed(work/'masks.npz',object_ids=object_ids,masks=result)
    return object_ids,result
