"""Neural foreground exclusion and observed temporal background completion."""
from __future__ import annotations

from dataclasses import asdict
import json
import warnings
import tempfile
from pathlib import Path

import cv2
import numpy as np

from viki.contracts import Episode, SceneCleaningConfig, RecordedRGBD
from viki.reconstruction.prepare import reconstruction_artifact, _points, _voxel, _ply, _gaussian_ply
from viki.reconstruction.sampling import split_observations
from viki.reconstruction.resources import exclusive_scene_gpu
from viki.reconstruction.objects import object_asset_artifact, load_object_asset_motion, projected_object_mask
from viki.runs import recording, atomic_json, freshness


def validate_cleaning_config(cfg):
    if cfg.person_backend not in {"deeplab", "sam2"}:
        raise ValueError("person_backend must be deeplab or sam2")
    if not isinstance(cfg.seed_max_points, int) or cfg.seed_max_points < 100:
        raise ValueError("seed_max_points must be at least 100")
    if not isinstance(cfg.seed_every, int) or cfg.seed_every < 1:
        raise ValueError("seed_every must be positive")
    if cfg.inpaint_backend not in {"lama","telea","migan","flux_klein"}:
        raise ValueError("inpaint_backend must be lama, telea, migan or flux_klein")
    for name, lo, hi in (("person_threshold", .01, .99), ("motion_depth_m", .001, .5),
                          ("generated_rgb_weight", 0, .2)):
        value = getattr(cfg, name)
        if not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{name} must be in [{lo},{hi}]")
    if not isinstance(cfg.dilate_px, int) or not 0 <= cfg.dilate_px <= 30:
        raise ValueError("dilate_px must be an integer in [0,30]")


def temporal_background(rgb, depth, person, objects, *, threshold_m, dilate_px, reference_indices=None):
    """Static cameras only. Return a plate sampled from real, unmasked frames.

    Full stacks are bounded by processing one camera at a time. Outliers at
    moving foreground locations are excluded using the far depth percentile.
    """
    reference_indices = list(range(len(depth))) if reference_indices is None else reference_indices
    z = np.where(np.isfinite(depth) & ~person, depth, np.nan)[reference_indices]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels stay unknown
        far = np.nanpercentile(z, 90, axis=0)
    motion = np.isfinite(depth) & np.isfinite(far) & (depth < far - threshold_m)
    excluded = person | objects | motion
    if dilate_px:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*dilate_px+1,)*2)
        excluded = np.stack([cv2.dilate(mask.astype(np.uint8), kernel).astype(bool) for mask in excluded])
    valid = np.isfinite(depth) & (depth > 0) & ~excluded
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.where(valid[reference_indices], depth[reference_indices], np.nan), axis=0)
    error = np.where(valid[reference_indices], np.abs(depth[reference_indices] - median), np.inf)
    index = error.argmin(0)
    yy, xx = np.indices(index.shape)
    supported = valid[reference_indices].any(0)
    plate_rgb = rgb[reference_indices][index, yy, xx].copy()
    plate_z = depth[reference_indices][index, yy, xx].copy()
    plate_z[~supported] = np.nan
    # A deterministic low-weight colour baseline; never invent metric depth.
    # RGB remains measured even where stereo/ToF depth was invalid. Do not ask
    # an inpainting model to invent colour already present in another frame.
    rgb_valid = ~excluded[reference_indices]
    rgb_support = rgb_valid.any(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        median_rgb = np.nanmedian(np.where(rgb_valid[...,None],rgb[reference_indices],np.nan),axis=0)
    error_rgb = np.where(rgb_valid,np.abs(rgb[reference_indices].astype(float)-median_rgb).sum(-1),np.inf)
    colour_index = error_rgb.argmin(0)
    rgb_only = rgb[reference_indices][colour_index,yy,xx]
    plate_rgb[~supported] = rgb_only[~supported]
    holes = ~rgb_support
    if holes.any() and rgb_support.any():
        plate_rgb = cv2.inpaint(plate_rgb, holes.astype(np.uint8)*255, 5, cv2.INPAINT_TELEA)
    elif not rgb_support.any():
        plate_rgb[:] = 0
    return excluded, motion, plate_rgb, plate_z, supported, rgb_support


@exclusive_scene_gpu
def clean_scene_inputs(ep: Episode, source_run_id: str, cfg: SceneCleaningConfig | None = None,
                       *, report=None, segmenter=None, restorer=None):
    cfg = cfg or SceneCleaningConfig()
    validate_cleaning_config(cfg)
    emit = report or (lambda **_: None)
    source = reconstruction_artifact(ep, source_run_id, "scene.json")
    stage = source.parent.parent.name
    if stage != "reconstruction":
        raise ValueError("scene-clean requires an original RGB-D preparation run")
    if freshness(ep, stage, source_run_id)["state"] != "current":
        raise ValueError("source RGB-D inputs are stale")
    scene = json.loads(source.read_text())
    object_meta,object_motion=None,None
    extra_inputs=[]
    if cfg.object_run_id:
        asset=object_asset_artifact(ep,cfg.object_run_id,"objects.json")
        object_meta=json.loads(asset.read_text())
        if object_meta["prepared_run_id"]!=source_run_id or object_meta["coordinate_frame"]!=scene["coordinate_frame"]:
            raise ValueError("object asset must use this prepared RGB-D run and world")
        object_motion=load_object_asset_motion(ep,cfg.object_run_id)
        extra_inputs=[asset,asset.parent/"tracks.npz"]
    with recording(ep, "scene_clean", config={"source_run_id": source_run_id, **asdict(cfg)},
                   inputs=[source, source.parent / "observations",*extra_inputs]) as run:
        run.add_dependency(stage, source_run_id)
        if cfg.object_run_id:run.add_dependency("scene_objects",cfg.object_run_id)
        emit(stage="load_segmentation_model", run_id=run.run_id)
        own_segmenter = segmenter is None
        if segmenter is None:
            from viki.reconstruction.masking import BackgroundSegmenter
            if cfg.person_backend == "sam2":
                from viki.reconstruction.masking import SAMRefinedSegmenter
                segmenter = SAMRefinedSegmenter(cfg.model_dir, cfg.person_threshold)
            else:
                segmenter = BackgroundSegmenter(cfg.model_dir, cfg.person_threshold)
        own_restorer = restorer is None and cfg.inpaint_backend != "telea"
        try:
            run.value["models"] = {"foreground": getattr(segmenter, "metadata", {"backend": "provided_segmenter"})}
            weights = getattr(segmenter, "weights_path", None)
            if weights is not None:
                run.add_inputs([weights])
            if getattr(segmenter,"sam_weights",None) is not None:
                run.add_inputs([segmenter.sam_weights])
            run.save()
            if own_restorer:
                from viki.reconstruction.inpainting import create_restorer
                restorer = create_restorer(cfg.inpaint_backend,cfg.model_dir,report=emit)
            if restorer is not None:
                run.value["models"]["restoration"] = getattr(restorer,"metadata",{"backend":"provided_restorer"})
                weights = getattr(restorer, "weights_paths", [getattr(restorer, "weights_path", None)])
                run.add_inputs([path for path in weights if path is not None])
                run.save()
            for name in ("observations", "masks", "previews"):
                (run.directory / name).mkdir()
            xyz, colors = np.empty((0,3), np.float32), np.empty((0,3), np.uint8)
            total, entries, summaries = len(scene["observations"]), [], []
            training_records, validation_records = split_observations(scene["observations"])
            training_keys = {(r["camera"],r["frame"]) for r in training_records}
            for camera in scene["cameras"]:
                records = [o for o in scene["observations"] if o["camera"] == camera["id"]]
                working = tempfile.TemporaryDirectory(prefix="viki-plate-", dir=run.directory)
                h,w=camera["height"],camera["width"]
                shape=(len(records),h,w)
                def mmap(name,dtype,tail=()):
                    return np.memmap(Path(working.name)/name, mode="w+", dtype=dtype, shape=shape+tail)
                rgb,z=mmap("rgb",np.uint8,(3,)),mmap("z",np.float32)
                person,objects=mmap("person",bool),mmap("objects",bool)
                for j,record in enumerate(records):
                    emit(stage="neural_masks", frame=len(entries)+j, total=total, camera=camera["id"], run_id=run.run_id)
                    with np.load(source.parent / record["path"], allow_pickle=False) as a:
                        value = {k: a[k] for k in a.files}
                    prediction = segmenter(value["rgb"])
                    if not cfg.semantic_objects:
                        prediction["objects"]=np.zeros_like(prediction["person"])
                    if object_motion is not None:
                        i=record["frame"]
                        if i>=len(object_motion.timestamps_us) or record["timestamp_us"]!=object_motion.timestamps_us[i]:
                            raise ValueError("object masks and RGB-D clocks differ")
                        if object_motion.valid[i]:
                            object_mask=projected_object_mask(value["depth_m"],value["K"],value["T_world_camera"],
                                np.asarray(object_motion.T_world_object[i]),object_meta["bounds"])
                        else:
                            # Untrusted poses cannot certify any object-free
                            # pixels in this frame. Use other real references.
                            object_mask=np.ones(value["depth_m"].shape,bool)
                        prediction["objects"]=prediction["objects"]|object_mask
                    for key in ("person", "objects"):
                        if prediction[key].shape != value["depth_m"].shape:
                            raise ValueError("segmentation mask dimensions do not match RGB-D")
                    rgb[j],z[j]=value["rgb"],value["depth_m"]
                    person[j],objects[j]=prediction["person"],prediction["objects"]
                excluded,motion=mmap("excluded",bool),mmap("motion",bool)
                plate=np.empty((h,w,3),np.uint8); plate_z=np.empty((h,w),np.float32)
                support=np.empty((h,w),bool); rgb_support=np.empty((h,w),bool)
                references=[i for i,r in enumerate(records) if (r["camera"],r["frame"]) in training_keys]
                # Exact statistics over all fit times, spatially tiled to bound RAM.
                # Include a halo so mask dilation has identical tile boundaries.
                for top in range(0,h,8):
                    emit(stage="temporal_background",camera=camera["id"],frame=top,total=h,run_id=run.run_id)
                    bottom=min(h,top+8); lo=max(0,top-cfg.dilate_px); hi=min(h,bottom+cfg.dilate_px)
                    result=temporal_background(rgb[:,lo:hi],z[:,lo:hi],person[:,lo:hi],objects[:,lo:hi],
                        threshold_m=cfg.motion_depth_m,dilate_px=cfg.dilate_px,reference_indices=references)
                    cut=slice(top-lo,bottom-lo)
                    excluded[:,top:bottom],motion[:,top:bottom]=result[0][:,cut],result[1][:,cut]
                    for dest,src in zip((plate,plate_z,support,rgb_support),result[2:]): dest[top:bottom]=src[cut]
                # Inpaint once over the full image, not independently per tile.
                if rgb_support.any() and (~rgb_support).any():
                    plate=cv2.inpaint(plate,(~rgb_support).astype(np.uint8)*255,5,cv2.INPAINT_TELEA)
                if restorer is not None and rgb_support.any() and (~rgb_support).any():
                    emit(stage="restore_background",camera=camera["id"],run_id=run.run_id)
                    restored = np.asarray(restorer(plate,~rgb_support))
                    if restored.shape != plate.shape or restored.dtype != np.uint8:
                        raise ValueError("restorer must return uint8 RGB with unchanged dimensions")
                    plate = np.where(rgb_support[...,None],plate,restored)
                summary = {"camera": camera["id"], "person_fraction": float(person.mean()),
                           "excluded_fraction": float(excluded.mean()), "temporal_depth_support": float(support.mean()),
                           "generated_rgb_fraction": float((~rgb_support).mean())}
                summaries.append(summary)
                for i, record in enumerate(records):
                    if i%10==0: emit(stage="write_clean_rgbd",camera=camera["id"],frame=len(entries),total=total,run_id=run.run_id)
                    with np.load(source.parent / record["path"], allow_pickle=False) as a:
                        value = {k:a[k] for k in a.files if k not in {"rgb","depth_m","depth_valid"}}
                    current = ~excluded[i]
                    observed = current & np.isfinite(z[i])
                    temporal = ~observed & support
                    target = np.where(current[...,None], rgb[i], plate)
                    target_z = np.where(observed, z[i], plate_z)
                    support_kind = np.where(observed, 1, np.where(temporal, 2, np.where(current,4,np.where(rgb_support,5,3)))).astype(np.uint8)
                    rgb_weight = np.where(current, 1., np.where(rgb_support, .7, cfg.generated_rgb_weight)).astype(np.float32)
                    depth_weight = np.where(observed, 1., np.where(temporal, .7, 0.)).astype(np.float32)
                    if not rgb_support.any():
                        rgb_weight[~current] = 0
                    stem = f"{record['camera']}-{record['frame']:06d}"
                    path = f"observations/{stem}.npz"
                    np.savez_compressed(run.directory / path, **{**value, "rgb":target, "depth_m":target_z,
                        "depth_valid":np.isfinite(target_z), "rgb_weight":rgb_weight,
                        "depth_weight":depth_weight, "support_kind":support_kind,"observed_rgb":current})
                    np.savez_compressed(run.directory / f"masks/{stem}.npz", person=person[i], objects=objects[i],
                                        motion=motion[i], excluded=excluded[i])
                    entries.append({**record, "path":path, "mask_path":f"masks/{stem}.npz"})
                    frame = RecordedRGBD(record["camera"],record["frame"],record["timestamp_us"],target,target_z,
                                        np.isfinite(target_z),value["K"],value["T_world_camera"],scene["coordinate_frame"],record["registration"])
                    if (record["camera"],record["frame"]) in training_keys and i % cfg.seed_every == 0:
                        points, pixel_colors = _points(frame, 2)
                        xyz, colors = _voxel(np.concatenate([xyz,points]),np.concatenate([colors,pixel_colors]),.005,cfg.seed_max_points)
                    if i == 0:
                        cv2.imwrite(str(run.directory / f"previews/{camera['id']}.jpg"), cv2.cvtColor(target,cv2.COLOR_RGB2BGR))
                        overlay = rgb[i].copy(); overlay[excluded[i]] = (overlay[excluded[i]]*.3 + np.array([180,0,0])*.7).astype(np.uint8)
                        cv2.imwrite(str(run.directory / f"previews/{camera['id']}-masks.jpg"), cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
                del rgb, z, person, objects, excluded, motion
                working.cleanup()
            if not len(xyz):
                raise ValueError("foreground exclusion left no observed background geometry")
            _ply(run.directory / "seed.ply", xyz,colors)
            _gaussian_ply(run.directory / "gaussians_init.ply",xyz,colors,.005)
            np.savez_compressed(run.directory / "seed.npz", xyz=xyz, rgb=colors)
            metrics = {"asset_kind":"foreground_filtered_rgbd", "observations":len(entries), "seed_points":len(xyz),
                       "human_mask_applied":True, "trained_gaussians":False, "synthesis_ready":False,
                       "cameras":summaries, "restoration":f"observed_temporal_then_low_weight_{cfg.inpaint_backend}_rgb",
                       "metric_depth_completion":"observed_only"}
            metrics["temporal_holdout"] = [{"camera":r["camera"],"frame":r["frame"]} for r in validation_records]
            if object_motion is not None:
                metrics["excluded_object_id"]=object_motion.object_id
                metrics["object_mask_policy"]="projected_supplied_support_envelope"
            atomic_json(run.directory / "scene.json", {**scene, "run_id":run.run_id, "source_run_id":source_run_id,
                "object_run_id":cfg.object_run_id,
                "observations":entries, "metrics":metrics, "bounds":{"min":xyz.min(0).tolist(),"max":xyz.max(0).tolist()},
                "pending":["gaussian_training","object_assets","robot_plan_composition"]})
            run.complete([run.directory / n for n in ("scene.json","observations","masks","previews","seed.npz","seed.ply","gaussians_init.ply")],metrics=metrics)
            return {"run_id":run.run_id,"path":str(run.directory),"metrics":metrics}
        finally:
            if own_segmenter:
                segmenter.close()
            if own_restorer and restorer is not None:
                restorer.close()
