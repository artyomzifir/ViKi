"""Measured coloured object surfaces and explicit recorded pose tracks.

The supplied canonical model is a spatial selection prior, never copied as
reconstructed geometry. Unknown surfaces and low-confidence poses stay unknown.
"""
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree

from viki.contracts import Episode, ObjectAssetConfig, SceneObjectMotion
from viki.perception import load_recorded_object_track
from viki.reconstruction.prepare import reconstruction_artifact
from viki.reconstruction.sampling import split_observations
from viki.runs import recording, atomic_json, freshness, stage_provenance


def validate_object_asset_config(cfg):
    if cfg.object_id is not None and (type(cfg.object_id) is not int or cfg.object_id<=0):
        raise ValueError("object_id must be a positive integer")
    for key,low,high in (("support_distance_m",.001,.03),("voxel_m",.0005,.01),
                         ("min_confidence",.01,1),("max_edge_m",.002,.05)):
        if not np.isfinite(getattr(cfg,key)) or not low<=getattr(cfg,key)<=high:
            raise ValueError(f"{key} must be in [{low},{high}]")
    for key,low,high in (("min_frame_support",1,100),("max_points",100,300000)):
        if type(getattr(cfg,key)) is not int or not low<=getattr(cfg,key)<=high:
            raise ValueError(f"{key} must be an integer in [{low},{high}]")


def object_asset_artifact(ep,run_id,name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",run_id):
        raise ValueError("invalid object asset run ID")
    root=ep.intermediates_dir/"runs/scene_objects"/run_id
    manifest=json.loads((root/"manifest.json").read_text())
    if manifest["state"]!="done":
        raise ValueError("object asset is not complete")
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("object artifact escapes run")
    if not path.is_file():
        raise FileNotFoundError(name)
    return path


def list_object_assets(ep):
    result=[]
    for path in sorted((ep.intermediates_dir/"runs/scene_objects").glob("*/objects.json"),reverse=True):
        manifest=json.loads((path.parent/"manifest.json").read_text())
        if manifest["state"]=="done":
            result.append({**json.loads(path.read_text()),"freshness":freshness(ep,"scene_objects",path.parent.name)})
    return result


def load_object_asset_motion(ep,run_id):
    path=object_asset_artifact(ep,run_id,"objects.json")
    if freshness(ep,"scene_objects",run_id)["state"]!="current":
        raise ValueError("object asset is stale")
    meta=json.loads(path.read_text())
    with np.load(path.parent/"tracks.npz",allow_pickle=False) as a:
        return SceneObjectMotion(run_id,meta["object_id"],meta["coordinate_frame"],
            a["timestamps_us"].tolist(),a["T_world_object"].tolist(),a["confidence"].tolist(),a["valid"].tolist())


def projected_object_mask(depth,K,T_world_camera,T_world_object,bounds,margin_px=2):
    """Conservative projected support envelope, with measured front occluders.

    This is a geometry-guided exclusion mask, not semantic segmentation GT.
    """
    corners=np.asarray(list(itertools.product(*zip(bounds["min"],bounds["max"]))),float)
    world=corners@T_world_object[:3,:3].T+T_world_object[:3,3]
    camera=(world-T_world_camera[:3,3])@T_world_camera[:3,:3]
    mask=np.zeros(depth.shape,np.uint8)
    # Do not invent an image-spanning hull through the near plane.
    if np.any(camera[:,2]<=.01):
        return mask.astype(bool)
    pixels=camera@K.T;pixels=pixels[:,:2]/pixels[:,2:]
    h,w=depth.shape
    if (pixels[:,0].max()<0 or pixels[:,0].min()>=w or pixels[:,1].max()<0 or pixels[:,1].min()>=h):
        return mask.astype(bool)
    hull=cv2.convexHull(np.rint(np.clip(pixels,-1e6,1e6)).astype(np.int32))
    cv2.fillConvexPoly(mask,hull,1)
    if margin_px:
        mask=cv2.dilate(mask,np.ones((2*margin_px+1,)*2,np.uint8))
    # A nearer measured surface is an occluder, not object/background evidence.
    mask[np.isfinite(depth)&(depth<camera[:,2].min()-.015)]=0
    return mask.astype(bool)


def _observation_surface(value,person,pose,tree,cfg):
    z=value["depth_m"];K=value["K"];T=value["T_world_camera"]
    yy,xx=np.indices(z.shape)
    rays=np.stack((xx,yy,np.ones_like(xx)),-1)@np.linalg.inv(K).T
    camera=rays*z[...,None]
    world=camera@T[:3,:3].T+T[:3,3]
    local=(world-pose[:3,3])@pose[:3,:3]
    valid=np.isfinite(z)&(z>0)&~person
    distance=np.full(z.shape,np.inf)
    distance[valid]=tree.query(local[valid],workers=1)[0]
    mask=valid&(distance<=cfg.support_distance_m)
    # One pixel erosion rejects mask/depth boundary mixtures.
    mask=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    indices=np.full(z.shape,-1,np.int64);indices[mask]=np.arange(mask.sum())
    a,b,c,d=indices[:-1,:-1],indices[:-1,1:],indices[1:,:-1],indices[1:,1:]
    faces=np.concatenate((np.stack((a,c,b),-1).reshape(-1,3),np.stack((b,c,d),-1).reshape(-1,3)))
    faces=faces[(faces>=0).all(1)]
    xyz=local[mask].astype(np.float32)
    if len(faces):
        edge=np.linalg.norm(xyz[faces]-xyz[faces[:,[1,2,0]]],axis=2)
        faces=faces[(edge<=cfg.max_edge_m).all(1)]
    return xyz,value["rgb"][mask],faces,mask,distance[mask]


def fuse_object_surfaces(xyz,rgb,faces,frame_ids,cfg):
    """Voxel-average observations; support counts distinct source times."""
    _,inverse=np.unique(np.floor(xyz/cfg.voxel_m).astype(np.int64),axis=0,return_inverse=True)
    n=int(inverse.max())+1
    count=np.bincount(inverse,minlength=n)
    points=np.column_stack([np.bincount(inverse,weights=xyz[:,j],minlength=n)/count for j in range(3)])
    colours=np.column_stack([np.bincount(inverse,weights=rgb[:,j],minlength=n)/count for j in range(3)])
    pairs=np.unique(np.column_stack((inverse,frame_ids)),axis=0)
    support=np.bincount(pairs[:,0],minlength=n)
    keep=np.flatnonzero(support>=cfg.min_frame_support)
    if len(keep)>cfg.max_points:
        raise ValueError("object surface exceeds max_points; increase voxel size")
    mapping=np.full(n,-1,np.int64);mapping[keep]=np.arange(len(keep))
    faces=mapping[inverse[faces]]
    faces=faces[(faces>=0).all(1)]
    faces=faces[(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,2]!=faces[:,0])]
    if len(faces):
        edge=np.linalg.norm(points[keep][faces]-points[keep][faces[:,[1,2,0]]],axis=2)
        faces=faces[(edge<=cfg.max_edge_m).all(1)]
        _,unique=np.unique(np.sort(faces,axis=1),axis=0,return_index=True)
        faces=faces[np.sort(unique)]
    return points[keep].astype(np.float32),np.rint(colours[keep]).astype(np.uint8),faces.astype(np.int32),support[keep]


def _write_mesh(path,xyz,rgb,faces):
    vertices=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for j,k in enumerate(('x','y','z')): vertices[k]=xyz[:,j]
    for j,k in enumerate(('red','green','blue')): vertices[k]=rgb[:,j]
    triangles=np.empty(len(faces),dtype=[('count','u1'),('indices','<i4',(3,))]);triangles['count']=3;triangles['indices']=faces
    with path.open('wb') as f:
        f.write((f"ply\nformat binary_little_endian 1.0\ncomment observed RGB-D surface; unknown sides remain open\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        f.write(vertices.tobytes());f.write(triangles.tobytes())


def build_scene_objects(ep: Episode,source_run_id: str,cfg: ObjectAssetConfig|None=None,*,report=None):
    cfg=cfg or ObjectAssetConfig();validate_object_asset_config(cfg)
    emit=report or (lambda **_:None)
    source=reconstruction_artifact(ep,source_run_id,"scene.json")
    selected_stage=source.parent.parent.name
    if selected_stage not in {"scene_clean","scene_train"} or freshness(ep,selected_stage,source_run_id)["state"]!="current":
        raise ValueError("scene-objects requires current cleaned inputs or a trained scene")
    selected=json.loads(source.read_text())
    clean_path=(reconstruction_artifact(ep,selected["source_run_id"],"scene.json") if selected_stage=="scene_train" else source)
    if clean_path.parent.parent.name!="scene_clean":
        raise ValueError("scene-objects requires foreground masks from scene-clean")
    cleaned=json.loads(clean_path.read_text())
    raw_path=reconstruction_artifact(ep,cleaned["source_run_id"],"scene.json")
    original=json.loads(raw_path.read_text())
    track=load_recorded_object_track(ep,cfg.object_id)
    if track.coordinate_frame!=original["coordinate_frame"]:
        raise ValueError("object track and RGB-D frames are unaligned")
    training,holdout=split_observations(original["observations"])
    inputs=[source,clean_path,clean_path.parent/"masks",raw_path,raw_path.parent/"observations",ep.object_models_npz,
            ep.raw_dir/"timestamps.json",ep.meta_path]
    with recording(ep,"scene_objects",config={"source_run_id":source_run_id,**asdict(cfg)},inputs=inputs) as run:
        run.add_dependency(selected_stage,source_run_id)
        model_check=stage_provenance(ep,"object_model")
        if model_check.get("run_id"):run.add_dependency("object_model",model_check["run_id"])
        (run.directory/"previews").mkdir()
        tree=cKDTree(track.support_xyz_object)
        xyzs=[];rgbs=[];triangles=[];frames=[];summaries=[];offset=0;seen=set()
        for index,record in enumerate(training):
            emit(stage="object_surface",run_id=run.run_id,frame=index,total=len(training))
            frame=record["frame"]
            if frame>=len(track.timestamps_us) or record["timestamp_us"]!=int(track.timestamps_us[frame]):
                raise ValueError("object poses and RGB-D observation clocks differ")
            if track.confidence[frame]<cfg.min_confidence or track.contact[frame]:
                summaries.append({"camera":record["camera"],"frame":frame,"used":False,"reason":"low_confidence_or_contact"});continue
            with np.load(raw_path.parent/record["path"],allow_pickle=False) as a:value={k:a[k] for k in a.files}
            with np.load(clean_path.parent/"masks"/Path(record["path"]).name,allow_pickle=False) as a:person=a["person"]
            xyz,rgb,faces,mask,residual=_observation_surface(value,person,track.T_world_object[frame],tree,cfg)
            if len(xyz):
                xyzs.append(xyz);rgbs.append(rgb);triangles.append(faces+offset);frames.append(np.full(len(xyz),frame));offset+=len(xyz)
            if offset>3000000:raise ValueError("object sample budget exceeded; prepare fewer or smaller frames")
            summaries.append({"camera":record["camera"],"frame":frame,"used":True,"pixels":len(xyz),
                              "residual_to_prior_m":float(np.median(residual)) if len(residual) else None})
            if record["camera"] not in seen:
                canvas=(value["rgb"]*.25).astype(np.uint8);canvas[mask]=value["rgb"][mask]
                cv2.imwrite(str(run.directory/"previews"/f"{record['camera']}.jpg"),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR));seen.add(record["camera"])
        if not xyzs:raise ValueError("no confident, non-contact measured object observations")
        xyz,rgb,faces,support=fuse_object_surfaces(np.concatenate(xyzs),np.concatenate(rgbs),np.concatenate(triangles),np.concatenate(frames),cfg)
        if len(xyz)<20 or len(faces)<10:raise ValueError("insufficient repeated RGB-D surface support to construct an object mesh")
        _write_mesh(run.directory/"object.ply",xyz,rgb,faces)
        np.savez_compressed(run.directory/"surface.npz",xyz_object=xyz,rgb=rgb,faces=faces,frame_support=support)
        valid=track.confidence>=cfg.min_confidence
        np.savez_compressed(run.directory/"tracks.npz",timestamps_us=track.timestamps_us,T_world_object=track.T_world_object,
                            confidence=track.confidence,valid=valid,contact=track.contact)
        # The exclusion envelope must also contain measured points admitted by
        # the correspondence radius, including those just outside the prior.
        bounds={"min":(np.minimum(track.support_xyz_object.min(0),xyz.min(0))-cfg.support_distance_m).tolist(),
                "max":(np.maximum(track.support_xyz_object.max(0),xyz.max(0))+cfg.support_distance_m).tolist()}
        metrics={"vertices":len(xyz),"triangles":len(faces),"measured_samples":offset,"valid_track_fraction":float(valid.mean()),
                 "canonical_geometry":"observed_rgbd_surface","watertight":False,"synthesis_ready":False}
        meta={"schema":"viki_scene_object_v1","run_id":run.run_id,"source_run_id":source_run_id,
              "prepared_run_id":original["run_id"],"object_id":track.object_id,"label":track.label,
              "coordinate_frame":track.coordinate_frame,"units":"metres","mesh":"object.ply","tracks":"tracks.npz",
              "bounds":bounds,"metrics":metrics,"prior_provenance":track.provenance,
              "selection":"pose_guided_measured_depth_near_supplied_surface_prior",
              "holdout_policy":"RGB-D sample exclusion only; supplied track/prior not reestimated or independently held out",
              "temporal_holdout":[{"camera":r["camera"],"frame":r["frame"]} for r in holdout],
              "pending":["unobserved_surfaces","track_and_contact_validation","material_and_lighting"]}
        atomic_json(run.directory/"objects.json",meta)
        atomic_json(run.directory/"evaluation.json",{"observations":summaries,"reference":"supplied_pose_and_surface_prior_not_ground_truth"})
        run.complete([run.directory/n for n in ("objects.json","object.ply","surface.npz","tracks.npz","evaluation.json","previews")],metrics=metrics)
        return {"run_id":run.run_id,"path":str(run.directory),"metrics":metrics}
