"""Bounded gsplat RGB-D baseline with holdout evaluation and real checkpoints.

The fixed Gaussian population is depth-initialized; mean, anisotropic scale,
rotation, opacity and SH radiance are optimized. No camera/scale normalization.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from viki.contracts import Episode, GaussianTrainingConfig
from viki.reconstruction.prepare import reconstruction_artifact
from viki.reconstruction.sampling import split_observations
from viki.reconstruction.resources import exclusive_scene_gpu, recover_compile_lock
from viki.runs import atomic_json, recording, freshness, manifest_path


def validate_training_config(cfg):
    if cfg.backend not in {"3dgs", "2dgs"}:
        raise ValueError("backend must be 3dgs or 2dgs")
    if cfg.backend == "2dgs" and not cfg.adaptive:
        raise ValueError("2dgs requires adaptive training")
    for key in ("distortion_weight", "surface_normal_weight"):
        if not np.isfinite(getattr(cfg, key)) or getattr(cfg, key) < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key, low, high in (("iterations",1,2**31-1),("max_gaussians",100,10000000),
                            ("sh_degree",0,3),("seed",0,2**31-1),("checkpoint_every",1,10000)):
        value = getattr(cfg,key)
        if not isinstance(value,int) or isinstance(value,bool) or not low <= value <= high:
            raise ValueError(f"{key} must be an integer in [{low},{high}]")
    if not np.isfinite(cfg.geometry_anchor_weight) or not 0 <= cfg.geometry_anchor_weight <= 10:
        raise ValueError("geometry_anchor_weight must be in [0,10]")
    if not np.isfinite(cfg.anchor_sigma_m) or not .0001 <= cfg.anchor_sigma_m <= 1:
        raise ValueError("anchor_sigma_m must be in [.0001,1]")
    if cfg.geometry_anchor_weight and not cfg.adaptive:
        raise ValueError("geometry anchors require adaptive training")
    if not .25 <= cfg.gpu_memory_fraction <= .95:
        raise ValueError("gpu_memory_fraction must be in [0.25,0.95]")
    if not np.isfinite(cfg.depth_weight) or not .001 <= cfg.depth_weight <= 10:
        raise ValueError("depth_weight must be positive, in [0.001,10]")
    if not np.isfinite(cfg.normal_weight) or not 0 <= cfg.normal_weight <= 10:
        raise ValueError("normal_weight must be in [0,10]")


def write_gaussians(path, params):
    """Standard Graphdeco-compatible PLY encoding, without its rasterizer."""
    means, sh = params["means"], params["sh"]
    rest = sh[:,1:,:].transpose(0,2,1).reshape(len(means),-1)
    names = ["x","y","z","nx","ny","nz"]+[f"f_dc_{i}" for i in range(3)]+[f"f_rest_{i}" for i in range(rest.shape[1])]+["opacity"]+[f"scale_{i}" for i in range(3)]+[f"rot_{i}" for i in range(4)]
    values = np.zeros(len(means),dtype=[(n,"<f4") for n in names])
    for i,key in enumerate(("x","y","z")):
        values[key] = means[:,i]
        values[f"f_dc_{i}"] = sh[:,0,i]
        values[f"scale_{i}"] = params["log_scales"][:,i]
    for i in range(rest.shape[1]):
        values[f"f_rest_{i}"] = rest[:,i]
    for i in range(4):
        values[f"rot_{i}"] = params["quats"][:,i]
    values["opacity"] = params["opacity_logits"]
    with Path(path).open("wb") as stream:
        stream.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(values)}\n"+
                     "".join(f"property float {n}\n" for n in names)+"end_header\n").encode("ascii"))
        stream.write(values.tobytes())


def _normal_loss(torch, predicted, measured, weight, K):
    """Surface-normal agreement at valid, non-discontinuous depth triplets."""
    if min(measured.shape) < 3:
        return predicted.sum()*0
    h,w = measured.shape
    yy,xx = torch.meshgrid(torch.arange(h,device=measured.device),torch.arange(w,device=measured.device),indexing="ij")
    rays = torch.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],torch.ones_like(xx)),dim=-1)
    def normals(z):
        p = rays*z[...,None]
        n = torch.linalg.cross(p[1:-1,2:]-p[1:-1,:-2],p[2:,1:-1]-p[:-2,1:-1],dim=-1)
        return torch.nn.functional.normalize(n,dim=-1,eps=1e-6)
    support = (weight[1:-1,1:-1]>0)&(weight[1:-1,2:]>0)&(weight[1:-1,:-2]>0)&(weight[2:,1:-1]>0)&(weight[:-2,1:-1]>0)
    support &= (measured[1:-1,2:]-measured[1:-1,:-2]).abs()<.04
    support &= (measured[2:,1:-1]-measured[:-2,1:-1]).abs()<.04
    if not support.any():
        return predicted.sum()*0
    cosine = (normals(predicted)*normals(measured)).sum(-1).clamp(-1,1)
    return (1-cosine[support]).mean()


@exclusive_scene_gpu
def train_gaussian_scene(ep: Episode, source_run_id: str, cfg: GaussianTrainingConfig | None=None,
                         *, report=None, resume_run_id=None):
    cfg = cfg or GaussianTrainingConfig()
    validate_training_config(cfg)
    if cfg.adaptive:
        from .adaptive_train import train_adaptive_scene
        return train_adaptive_scene(ep,source_run_id,cfg,report=report,resume_run_id=resume_run_id)
    emit = report or (lambda **_:None)
    source = reconstruction_artifact(ep,source_run_id,"scene.json")
    if source.parent.parent.name != "scene_clean":
        raise ValueError("Gaussian training requires a foreground-filtered scene-clean run")
    if freshness(ep,"scene_clean",source_run_id)["state"] != "current":
        raise ValueError("cleaned RGB-D inputs are stale")
    try:
        import torch
        recover_compile_lock()
        from gsplat import rasterization
    except ImportError as exc:
        raise RuntimeError("scene-train needs scene-gpu (torch + gsplat + CUDA toolkit)") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("gsplat training requires an available CUDA GPU")
    scene = json.loads(source.read_text())
    training, validation = split_observations(scene["observations"])
    if not training:
        raise ValueError("no training observations")
    resume_path = None
    if resume_run_id:
        previous_manifest = manifest_path(ep,"scene_train",resume_run_id)
        previous = json.loads(previous_manifest.read_text())
        if previous["state"] not in {"error","interrupted"}:
            raise ValueError("only an interrupted or failed training run can be resumed")
        if previous["config"].get("source_run_id") != source_run_id or asdict(GaussianTrainingConfig(**previous["config"].get("training", {}))) != asdict(cfg):
            raise ValueError("resume source/configuration do not match")
        resume_path = previous_manifest.parent / "checkpoint.pt"
        if not resume_path.is_file():
            raise FileNotFoundError("no training checkpoint to resume")
    inputs = [source,source.parent/"observations",source.parent/"seed.npz"]
    if resume_path:
        inputs += [resume_path,resume_path.parent/"manifest.json"]
    with recording(ep,"scene_train",config={"source_run_id":source_run_id,"training":asdict(cfg),
                                              "resume_run_id":resume_run_id},inputs=inputs) as run:
        run.add_dependency("scene_clean",source_run_id)
        emit(stage="initialize_gaussians",run_id=run.run_id,frame=0,total=cfg.iterations)
        device = "cuda"
        torch.manual_seed(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
        with np.load(source.parent/"seed.npz",allow_pickle=False) as seed:
            xyz, rgb = seed["xyz"],seed["rgb"]
        rng = np.random.default_rng(cfg.seed)
        if len(xyz)>cfg.max_gaussians:
            keep = np.sort(rng.choice(len(xyz),cfg.max_gaussians,replace=False))
            xyz,rgb = xyz[keep],rgb[keep]
        if len(xyz)<10:
            raise ValueError("not enough static depth seeds")
        initial = torch.tensor(xyz,device=device)
        n = len(xyz)
        sh = torch.zeros((n,(cfg.sh_degree+1)**2,3),device=device)
        sh[:,0,:] = (torch.tensor(rgb,device=device).float()/255.-.5)/.28209479177387814
        q = torch.zeros((n,4),device=device); q[:,0]=1
        params = torch.nn.ParameterDict({"means":torch.nn.Parameter(initial.clone()),
            "sh":torch.nn.Parameter(sh),"quats":torch.nn.Parameter(q),
            "log_scales":torch.nn.Parameter(torch.full((n,3),np.log(.003),device=device)),
            "opacity_logits":torch.nn.Parameter(torch.full((n,),np.log(.8/.2),device=device))})
        rates = {"means":.00016,"sh":.0025,"quats":.001,"log_scales":.005,"opacity_logits":.025}
        optimizer = torch.optim.Adam([{"params":[value],"lr":rates[name],"name":name} for name,value in params.items()],eps=1e-15)
        first_step = 0
        if resume_path:
            checkpoint = torch.load(resume_path,map_location=device,weights_only=True)
            for key in params:
                params[key].data.copy_(checkpoint["params"][key])
            optimizer.load_state_dict(checkpoint["optimizer"])
            first_step = int(checkpoint["step"])
        (run.directory/"previews").mkdir()
        order = rng.permutation(len(training)).tolist()
        history = []
        started = time.monotonic()

        def observation(record):
            with np.load(source.parent/record["path"],allow_pickle=False) as a:
                data = {k:a[k] for k in a.files}
            rgb_t = torch.tensor(data["rgb"],device=device).float()/255.
            z = torch.tensor(np.nan_to_num(data["depth_m"],nan=0.),device=device)
            rw = torch.tensor(data["rgb_weight"],device=device)
            zw = torch.tensor(data["depth_weight"],device=device)*torch.tensor(data["depth_valid"],device=device)
            K = torch.tensor(data["K"],dtype=torch.float32,device=device)
            V = torch.tensor(np.linalg.inv(data["T_world_camera"]),dtype=torch.float32,device=device)
            kind = torch.tensor(data["support_kind"],device=device)
            observed_rgb = torch.tensor(data.get("observed_rgb",(data["support_kind"]==1)|(data["support_kind"]==4)),device=device)
            return rgb_t,z,rw,zw,K,V,kind,observed_rgb

        def render(K,V,w,h):
            output,alpha,_ = rasterization(params["means"],params["quats"],params["log_scales"].exp(),
                params["opacity_logits"].sigmoid(),params["sh"],V[None],K[None],w,h,
                sh_degree=cfg.sh_degree,render_mode="RGB+ED",packed=True,near_plane=.01,far_plane=100.)
            return output[0],alpha[0,...,0]

        def checkpoint(step):
            tmp = run.directory/".checkpoint.tmp"
            torch.save({"params":{k:v.detach() for k,v in params.items()},
                        "optimizer":optimizer.state_dict(),"step":step},tmp)
            os.replace(tmp,run.directory/"checkpoint.pt")

        checkpoint(first_step)
        for step in range(first_step,cfg.iterations):
            record = training[order[step%len(order)]]
            target,z,rw,zw,K,V,_,_ = observation(record)
            optimizer.zero_grad(set_to_none=True)
            predicted,alpha = render(K,V,target.shape[1],target.shape[0])
            rgb_loss = ((predicted[...,:3]-target).abs()*rw[...,None]).sum()/(rw.sum()*3).clamp_min(1)
            depth_loss = (torch.nn.functional.smooth_l1_loss(predicted[...,3],z,reduction="none",beta=.02)*zw).sum()/zw.sum().clamp_min(1)
            normal_loss = _normal_loss(torch,predicted[...,3],z,zw,K) if cfg.normal_weight else rgb_loss*0
            anchor_loss = (params["means"]-initial).square().mean()
            loss = rgb_loss+cfg.depth_weight*depth_loss+cfg.normal_weight*normal_loss+anchor_loss*.1
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite Gaussian training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.parameters(),10.,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                params["log_scales"].clamp_(np.log(.0005),np.log(.08))
                params["opacity_logits"].clamp_(-8,8)
                params["quats"].copy_(torch.nn.functional.normalize(params["quats"],dim=-1))
            if step%10==0 or step+1==cfg.iterations:
                metrics = {"step":step+1,"loss":float(loss.detach()),"rgb_loss":float(rgb_loss.detach()),
                           "depth_loss_m":float(depth_loss.detach()),"normal_loss":float(normal_loss.detach())}
                history.append(metrics)
                emit(stage="train_gaussians",frame=step+1,total=cfg.iterations,run_id=run.run_id,**metrics)
            if (step+1)%cfg.checkpoint_every==0 or step+1==cfg.iterations:
                checkpoint(step+1)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-started
        evaluation = []
        with torch.no_grad():
            for split,records in (("train",training),("temporal_holdout",validation)):
                for record in records:
                    target,z,rw,zw,K,V,kind,observed_rgb = observation(record)
                    predicted,alpha = render(K,V,target.shape[1],target.shape[0])
                    # High-confidence observed pixels only; generated RGB is not GT.
                    valid = (rw>=.7)&observed_rgb
                    observed_depth = (zw>0)&(kind==1)
                    mse = ((predicted[...,:3]-target).square()[valid]).mean() if valid.any() else None
                    dz = (predicted[...,3]-z)[observed_depth]
                    item = {"split":split,"camera":record["camera"],"frame":record["frame"],
                            "psnr_observed_db":float(-10*torch.log10(mse.clamp_min(1e-12))) if mse is not None else None,
                            "rgb_coverage":float(valid.float().mean()),
                            "depth_rmse_observed_m":float(dz.square().mean().sqrt()) if len(dz) else None,
                            "depth_coverage":float(observed_depth.float().mean()),"alpha_mean":float(alpha.mean())}
                    evaluation.append(item)
                    stem = f"{split}-{record['camera']}-{record['frame']:06d}"
                    image = (predicted[...,:3].clamp(0,1).cpu().numpy()*255).astype(np.uint8)
                    cv2.imwrite(str(run.directory/f"previews/{stem}.jpg"),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        arrays = {k:v.detach().cpu().numpy() for k,v in params.items()}
        np.savez_compressed(run.directory/"model.npz",**arrays)
        write_gaussians(run.directory/"gaussians.ply",arrays)
        atomic_json(run.directory/"evaluation.json",{"protocol":"masked_observed_pixels_temporal_holdout_same_cameras",
                    "novel_camera_evaluated":False,"frames":evaluation,"training_history":history})
        metrics = {"asset_kind":"trained_gaussians","trained_gaussians":True,"synthesis_ready":False,
                   "human_mask_applied":True,"observations":len(training)+len(validation),"seed_points":n,
                   "iterations":cfg.iterations,"depth_weight":cfg.depth_weight,"normal_weight":cfg.normal_weight,
                   "resumed_from_step":first_step,"optimizer_restored":bool(resume_path),
                   "training_seconds":elapsed,"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
                   "gpu":torch.cuda.get_device_name(),"torch_cuda":torch.version.cuda,
                   "population":"fixed_depth_seed_optimized","temporal_holdout_frames":len(validation)}
        atomic_json(run.directory/"scene.json",{**scene,"run_id":run.run_id,"source_run_id":source_run_id,
            "gaussian_seed":"gaussians.ply","metrics":metrics,"observations":[],
            "bounds":{"min":arrays["means"].min(0).tolist(),"max":arrays["means"].max(0).tolist()},
            "pending":["object_assets","robot_plan_composition","lighting_validation"]})
        run.complete([run.directory/n for n in ("scene.json","model.npz","gaussians.ply","checkpoint.pt","evaluation.json","previews")],metrics=metrics)
        return {"run_id":run.run_id,"path":str(run.directory),"metrics":metrics}
