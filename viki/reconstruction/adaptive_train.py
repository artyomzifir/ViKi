"""Adaptive gsplat population with measured CUDA working-set budgeting."""
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
import cv2
import numpy as np
from viki.contracts import Episode, GaussianTrainingConfig
from .train import validate_training_config, write_gaussians, _normal_loss
from .prepare import reconstruction_artifact
from .sampling import split_observations
from .resources import recover_compile_lock
from .surfels import measured_surfel_quaternions, render_gaussian_model
from viki.runs import atomic_json, recording, freshness, manifest_path

def structural_loss(torch, predicted, target, weight):
    """Local SSIM only where every RGB reference in the window is measured."""
    a=predicted.permute(2,0,1)[None];b=target.permute(2,0,1)[None]
    pool=lambda x:torch.nn.functional.avg_pool2d(x,7,1,3)
    mu_a,mu_b=pool(a),pool(b)
    var_a=(pool(a*a)-mu_a*mu_a).clamp_min(0)
    var_b=(pool(b*b)-mu_b*mu_b).clamp_min(0)
    covariance=pool(a*b)-mu_a*mu_b
    score=((2*mu_a*mu_b+.01**2)*(2*covariance+.03**2))/((mu_a**2+mu_b**2+.01**2)*(var_a+var_b+.03**2))
    valid=-torch.nn.functional.max_pool2d(-(weight[None,None]>=.7).float(),7,1,3)
    return ((1-score)*valid).sum()/(valid.sum()*3).clamp_min(1)


def train_adaptive_scene(ep: Episode, source_run_id: str, cfg: GaussianTrainingConfig | None=None,
                         *, report=None, resume_run_id=None):
    cfg = cfg or GaussianTrainingConfig()
    validate_training_config(cfg)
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
        from .reprojection import project_support,complete_from_support
        (run.directory/"previews").mkdir(exist_ok=True)
        projected={}
        projection_metrics=[]
        for camera in scene["cameras"]:
            z,c=project_support(xyz,rgb,np.asarray(camera["K"]),np.asarray(camera["T_world_camera"]),camera["height"],camera["width"])
            projected[camera["id"]]=(z,c)
            sample=next(r for r in training if r["camera"]==camera["id"])
            with np.load(source.parent/sample["path"],allow_pickle=False) as a:
                data={k:a[k] for k in a.files}
            completed,counts=complete_from_support(data,z,c)
            cv2.imwrite(str(run.directory/f"previews/{camera['id']}-fit-target.jpg"),cv2.cvtColor(completed["rgb"],cv2.COLOR_RGB2BGR))
            projection_metrics.append({"camera":camera["id"],"sample_frame":sample["frame"],**counts,
                "generated_rgb_before":int((data["support_kind"]==3).sum()),"fit_support_fraction":float(np.isfinite(z).mean())})
        atomic_json(run.directory/"cross_view_support.json",{"policy":"fit-only measured static seed projection into unknown pixels before generated RGB", "cameras":projection_metrics})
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
        if cfg.backend == "2dgs":
            q = torch.tensor(measured_surfel_quaternions(xyz), device=device)
        params = torch.nn.ParameterDict({"means":torch.nn.Parameter(initial.clone()),
            "sh":torch.nn.Parameter(sh),"quats":torch.nn.Parameter(q),
            "scales":torch.nn.Parameter(torch.full((n,3),np.log(.003),device=device)),
            "opacities":torch.nn.Parameter(torch.full((n,),np.log(.8/.2),device=device))})
        if cfg.backend == "2dgs":
            with torch.no_grad():
                params["scales"][:, 2] = np.log(.000001)
        rates = {"means":.00016,"sh":.0025,"quats":.001,"scales":.005,"opacities":.025}
        from gsplat.strategy import DefaultStrategy
        from collections import OrderedDict
        optimizers={name:torch.optim.Adam([value],lr=rates[name],eps=1e-15) for name,value in params.items()}
        # Standard gsplat clone/split/prune rules. Growth is controlled by the
        # measured CUDA working set, rather than a fixed population ceiling.
        strategy=DefaultStrategy(refine_stop_iter=int(cfg.iterations*.8),verbose=False,
                                 key_for_gradient="gradient_2dgs" if cfg.backend == "2dgs" else "means2d")
        strategy.check_sanity(params,optimizers)
        extent=float(np.linalg.norm(np.ptp(xyz,axis=0))*.5)
        strategy_state=strategy.initialize_state(scene_scale=max(extent,.1))
        if cfg.geometry_anchor_weight:
            strategy_state["measured_anchors"]=initial.detach().clone()
        cache=OrderedDict()
        memory_budget=int(torch.cuda.get_device_properties(0).total_memory*cfg.gpu_memory_fraction)
        growth_events=[]
        first_step = 0
        if resume_path:
            checkpoint = torch.load(resume_path,map_location=device,weights_only=True)
            for key in params:
                params[key]=torch.nn.Parameter(checkpoint["params"][key])
            optimizers={name:torch.optim.Adam([value],lr=rates[name],eps=1e-15) for name,value in params.items()}
            for key in optimizers: optimizers[key].load_state_dict(checkpoint["optimizers"][key])
            strategy_state=checkpoint["strategy_state"]
            first_step = int(checkpoint["step"])
        (run.directory/"previews").mkdir(exist_ok=True)
        order = rng.permutation(len(training)).tolist()
        if resume_path:
            order=checkpoint["order"];rng.bit_generator.state=checkpoint["rng_state"]
            torch.cuda.set_rng_state(checkpoint["torch_rng_state"].cpu())
        history = []
        started = time.monotonic()

        pending={}
        def decode(record):
            with np.load(source.parent/record["path"],allow_pickle=False) as a:
                data={k:a[k] for k in a.files}
            return complete_from_support(data,*projected[record["camera"]])[0]

        def prefetch(records):
            for r in records:
                key=r["path"]
                if key not in cache and key not in pending:
                    pending[key]=reader_pool.submit(decode,r)

        def observation(record):
            key=record["path"]
            if key in cache:
                data=cache.pop(key)
            else:
                future=pending.pop(key,None)
                data=future.result() if future is not None else decode(record)
            cache[key]=data
            if len(cache)>96: cache.popitem(last=False)
            rgb_t = torch.tensor(data["rgb"],device=device).float()/255.
            z = torch.tensor(np.nan_to_num(data["depth_m"],nan=0.),device=device)
            rw = torch.tensor(data["rgb_weight"],device=device)
            zw = torch.tensor(data["depth_weight"],device=device)*torch.tensor(data["depth_valid"],device=device)
            K = torch.tensor(data["K"],dtype=torch.float32,device=device)
            V = torch.tensor(np.linalg.inv(data["T_world_camera"]),dtype=torch.float32,device=device)
            kind = torch.tensor(data["support_kind"],device=device)
            observed_rgb = torch.tensor(data.get("observed_rgb",(data["support_kind"]==1)|(data["support_kind"]==4)),device=device)
            return rgb_t,z,rw,zw,K,V,kind,observed_rgb

        render_degree=[0]
        def render(K,V,w,h):
            output,alpha,info = render_gaussian_model(params,K,V,w,h,backend=cfg.backend,
                sh_degree=render_degree[0],distortion=cfg.backend == "2dgs")
            return output[0],alpha[0,...,0],info

        def save_checkpoint(step):
            tmp = run.directory/".checkpoint.tmp"
            torch.save({"params":{k:v.detach() for k,v in params.items()},
                        "optimizers":{k:o.state_dict() for k,o in optimizers.items()},"strategy_state":strategy_state,"step":step,"rng_state":rng.bit_generator.state,"order":order,"torch_rng_state":torch.cuda.get_rng_state()},tmp)
            os.replace(tmp,run.directory/"checkpoint.pt")

        save_checkpoint(first_step)
        with ThreadPoolExecutor(max_workers=3) as reader_pool:
            for step in range(first_step,cfg.iterations):
                optimizers["means"].param_groups[0]["lr"]=rates["means"]*(.01**(step/max(1,cfg.iterations-1)))
                if step % len(order) == 0: order = rng.permutation(len(training)).tolist()
                index=step%len(order)
                prefetch([training[order[j]] for j in range(index,min(index+4,len(order)))])
                record = training[order[index]]
                render_degree[0]=min(cfg.sh_degree,step//1000)
                target,z,rw,zw,K,V,_,_ = observation(record)
                for o in optimizers.values(): o.zero_grad(set_to_none=True)
                predicted,alpha,info = render(K,V,target.shape[1],target.shape[0])
                rgb_loss = ((predicted[...,:3]-target).abs()*rw[...,None]).sum()/(rw.sum()*3).clamp_min(1)
                depth_loss = (torch.nn.functional.smooth_l1_loss(predicted[...,3],z,reduction="none",beta=.02)*zw).sum()/zw.sum().clamp_min(1)
                normal_loss = _normal_loss(torch,predicted[...,3],z,zw,K) if cfg.normal_weight else rgb_loss*0
                ssim_loss=structural_loss(torch,predicted[...,:3],target,rw)
                anchor_loss=((params["means"]-strategy_state["measured_anchors"])/cfg.anchor_sigma_m).square().mean() if cfg.geometry_anchor_weight else rgb_loss*0
                loss = .8*rgb_loss+.2*ssim_loss+cfg.depth_weight*depth_loss+cfg.normal_weight*normal_loss+cfg.geometry_anchor_weight*anchor_loss
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite Gaussian training loss")
                distortion_loss = loss * 0
                surface_loss = loss * 0
                if cfg.backend == "2dgs":
                    # Match the upstream schedule, with measured support as the mask.
                    support = (zw > 0) & (alpha.detach() > .5)
                    if step >= 3000:
                        spread = info["depth_distortion"][0, ..., 0]
                        distortion_loss = (spread * zw).sum() / zw.sum().clamp_min(1)
                    if step >= 7000 and support.any():
                        normals = torch.nn.functional.normalize(info["rendered_normals"][0], dim=-1)
                        surface = info["surface_normals"]
                        if surface.ndim == 4:
                            surface = surface[0]
                        cosine = (normals * surface).sum(-1).clamp(-1, 1)
                        surface_loss = (1 - cosine[support]).mean()
                    loss = loss + cfg.distortion_weight * distortion_loss + cfg.surface_normal_weight * surface_loss
                strategy.step_pre_backward(params,optimizers,strategy_state,step,info)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.parameters(),10.,error_if_nonfinite=True)
                for o in optimizers.values(): o.step()
                with torch.no_grad():
                    # The last rendered peak estimates rasterizer + backward cost.
                    # Reserve room for temporary split tensors and Adam states.
                    peak=torch.cuda.max_memory_allocated()
                    current=torch.cuda.memory_allocated()
                    allow_growth=max(peak,current)*1.8 < memory_budget
                    saved_threshold=strategy.grow_grad2d
                    if not allow_growth: strategy.grow_grad2d=float("inf")
                    before=len(params["means"])
                    strategy.step_post_backward(params,optimizers,strategy_state,step,info,packed=cfg.backend == "3dgs")
                    strategy.grow_grad2d=saved_threshold
                    if len(params["means"])!=before:
                        growth_events.append({"step":step+1,"before":before,"after":len(params["means"]),"allocated":current,"peak":peak})
                with torch.no_grad():
                    params["scales"].clamp_(np.log(.00005),np.log(max(extent,.1)))
                    if cfg.backend == "2dgs":
                        params["scales"][:, 2] = np.log(.000001)
                    params["opacities"].clamp_(-8,8)
                    params["quats"].copy_(torch.nn.functional.normalize(params["quats"],dim=-1))
                if step%10==0 or step+1==cfg.iterations:
                    metrics = {"step":step+1,"loss":float(loss.detach()),"rgb_loss":float(rgb_loss.detach()),
                               "gaussians":len(params["means"]),"cuda_allocated_bytes":torch.cuda.memory_allocated(),"depth_loss_m":float(depth_loss.detach()),"normal_loss":float(normal_loss.detach()),"ssim_loss":float(ssim_loss.detach()),"anchor_loss":float(anchor_loss.detach()),"distortion_loss":float(distortion_loss.detach()),"surface_normal_loss":float(surface_loss.detach())}
                    history.append(metrics)
                    emit(stage="train_gaussians",frame=step+1,total=cfg.iterations,run_id=run.run_id,**metrics)
                if (step+1)%cfg.checkpoint_every==0 or step+1==cfg.iterations:
                    save_checkpoint(step+1)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-started
        render_degree[0]=cfg.sh_degree
        evaluation = []
        with torch.no_grad():
            for split,records in (("train",training[::max(1,len(training)//70)]),("temporal_holdout",validation)):
                for record in records:
                    target,z,rw,zw,K,V,kind,observed_rgb = observation(record)
                    predicted,alpha,info = render(K,V,target.shape[1],target.shape[0])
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
        preview_scales = arrays["scales"].copy()
        if cfg.backend == "2dgs":
            preview_scales[:, 2] = np.log(.00005)
        write_gaussians(run.directory/"gaussians.ply",{**arrays,"log_scales":preview_scales,"opacity_logits":arrays["opacities"]})
        atomic_json(run.directory/"evaluation.json",{"protocol":"masked_observed_pixels_temporal_holdout_same_cameras",
                    "novel_camera_evaluated":False,"frames":evaluation,"training_history":history,"growth_events":growth_events})
        metrics = {"backend":cfg.backend,"web_preview":"thin_3d_approximation" if cfg.backend == "2dgs" else "native_3dgs",
                   "asset_kind":"trained_gaussians","trained_gaussians":True,"synthesis_ready":False,
                   "human_mask_applied":True,"observations":len(training)+len(validation),"seed_points":n,
                   "geometry_anchor_weight":cfg.geometry_anchor_weight,"anchor_sigma_m":cfg.anchor_sigma_m,"sh_degree":cfg.sh_degree,
                   "iterations":cfg.iterations,"depth_weight":cfg.depth_weight,"normal_weight":cfg.normal_weight,
                   "resumed_from_step":first_step,"optimizer_restored":bool(resume_path),
                   "training_seconds":elapsed,"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
                   "gpu":torch.cuda.get_device_name(),"torch_cuda":torch.version.cuda,
                   "cross_view_completion":"fit-only measured static support before generated RGB","population":"adaptive_depth_seed_clone_split_prune","final_gaussians":len(arrays["means"]),"cuda_budget_bytes":memory_budget,"temporal_holdout_frames":len(validation)}
        atomic_json(run.directory/"scene.json",{**scene,"run_id":run.run_id,"source_run_id":source_run_id,
            "gaussian_seed":"gaussians.ply","metrics":metrics,"observations":[],
            "bounds":{"min":arrays["means"].min(0).tolist(),"max":arrays["means"].max(0).tolist()},
            "pending":["object_assets","robot_plan_composition","lighting_validation"]})
        run.complete([run.directory/n for n in ("scene.json","model.npz","gaussians.ply","checkpoint.pt","evaluation.json","cross_view_support.json","previews")],metrics=metrics)
        return {"run_id":run.run_id,"path":str(run.directory),"metrics":metrics}
