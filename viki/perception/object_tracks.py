"""Validated recorded object poses; supplied priors retain their provenance."""
import json

import numpy as np

from viki.contracts import Episode, RecordedObjectTrack
from viki.perception.object_model import OBJECT_MODEL_SCHEMA
from viki.perception.recorded import RecordedSceneReader
from viki.runs import stage_provenance


def inspect_object_tracks(ep: Episode):
    if not ep.object_models_npz.is_file():
        return {"objects":[],"available":False,"reason":"Run scene/object-model perception or supply object_models.npz first."}
    with np.load(ep.object_models_npz,allow_pickle=False) as data:
        if str(data["schema"]) != OBJECT_MODEL_SCHEMA:
            raise ValueError("unsupported object-model schema")
        ids,labels = data["object_ids"],data["object_labels"]
        confidence = data["track_confidence"]
        return {"available":True,"objects":[{"object_id":int(i),"label":str(label),
                    "frames":len(confidence),"median_confidence":float(np.median(confidence[:,j]))}
                    for j,(i,label) in enumerate(zip(ids,labels))],
                "provenance":stage_provenance(ep,"object_model")}


def load_recorded_object_track(ep: Episode, object_id=None) -> RecordedObjectTrack:
    check = stage_provenance(ep,"object_model")
    if check["state"] not in {"current","unknown"}:
        raise ValueError("object-model inputs are stale or incomplete")
    with np.load(ep.object_models_npz,allow_pickle=False) as data:
        if str(data["schema"]) != OBJECT_MODEL_SCHEMA:
            raise ValueError("unsupported object-model schema")
        ids = np.asarray(data["object_ids"])
        labels = np.asarray(data["object_labels"]).astype(str)
        if object_id is None:
            candidates = ids[labels=="manipulated_object"]
            if len(candidates)!=1:
                candidates = ids
            if len(candidates)!=1:
                raise ValueError("select one object ID explicitly")
            object_id = int(candidates[0])
        columns = np.flatnonzero(ids==object_id)
        if len(columns)!=1:
            raise ValueError(f"unknown or duplicate object ID {object_id}")
        j=int(columns[0])
        R=np.asarray(data["rotation_world_object"][:,j],float)
        t=np.asarray(data["translation_world"][:,j],float)
        confidence=np.asarray(data["track_confidence"][:,j],np.float32)
        contact=np.asarray(data["contact"][:,j],bool)
        offsets=np.asarray(data["model_offsets"],int)
        support=np.asarray(data["model_xyz_object"][offsets[j]:offsets[j+1]],np.float32)
        upstream=json.loads(str(data["metrics_json"])) if "metrics_json" in data else {}
        explicit_world=str(data["coordinate_frame"]) if "coordinate_frame" in data else None
    with RecordedSceneReader(ep) as reader:
        world=reader.coordinate_frame
        stamps=np.asarray([int(row["sync_us"]) for row in reader.timestamps],np.int64)
    n=len(stamps)
    if (n<1 or np.any(np.diff(stamps)<=0) or R.shape!=(n,3,3) or t.shape!=(n,3)
            or confidence.shape!=(n,) or contact.shape!=(n,)):
        raise ValueError("object track must share the recorded integer microsecond clock")
    if (not np.isfinite(R).all() or not np.isfinite(t).all() or not np.isfinite(confidence).all()
            or np.any((confidence<0)|(confidence>1)) or not np.allclose(R.swapaxes(-1,-2)@R,np.eye(3),atol=1e-4)
            or not np.allclose(np.linalg.det(R),1,atol=1e-4)):
        raise ValueError("object poses must be finite rigid transforms with valid confidence")
    if explicit_world and explicit_world!=world:
        raise ValueError("object track and recording world frames differ")
    if support.ndim!=2 or support.shape[1]!=3 or len(support)<4 or not np.isfinite(support).all():
        raise ValueError("object model needs a finite canonical surface prior")
    T=np.tile(np.eye(4),(n,1,1));T[:,:3,:3]=R;T[:,:3,3]=t
    metadata=json.loads(ep.meta_path.read_text()) if ep.meta_path.is_file() else {}
    provenance={"stage":check,"model_metrics":upstream,
                "recording_prior":{k:metadata[k] for k in ("probe_source","demo_crop") if k in metadata},
                "world_policy":"declared" if explicit_world else "inherited_recording_world",
                "pose_estimated_by_asset_stage":False}
    return RecordedObjectTrack(int(object_id),str(labels[j]),world,stamps,T,confidence,contact,support,provenance)
