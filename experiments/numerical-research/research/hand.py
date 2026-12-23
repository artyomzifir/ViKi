"""RQ1 adapters around the existing detector, triangulator and hand fitter.

Internal ViKi imports are intentional and authorised for numerical RQs only.
No function writes to the source episode.
"""
from dataclasses import replace
import json
import resource
import time
from pathlib import Path
import numpy as np

from viki.perception.triangulate import _Cam, TriConfig, triangulate_joint
from viki.perception import get_profile, HOCAP_MEDIAPIPE_TRI_V1
from viki.dsp import smooth_landmark_sequence
from viki.prepare.interpolate import fill_fused_gaps
from .smoke import check_clock, metric_mm


def load(ep, start, frames):
    times = check_clock(ep, start, frames)
    raw = ep / 'raw'
    with np.load(raw / 'observations.npz') as data:
        obs = {k: data[k] for k in data.files}
    metadata = json.loads((raw / 'observations_meta.json').read_text())
    cams = {c: _Cam(c, m) for c, m in metadata['cameras'].items()}
    with np.load(ep / 'rec.npz') as rec:
        if not np.array_equal(rec['landmark_ids'], np.arange(21)):
            raise ValueError('unsupported REC landmark order')
        rgbd = {(str(c), int(t)): (p, w) for c,t,p,w in zip(
            rec['device_ids'], rec['timestamps'], rec['points'], rec['confidence'])}
    rows = {}
    for i, (c, f) in enumerate(zip(obs['camera_id'].astype(str), obs['frame_index'])):
        key = (c, int(f))
        if key in rows:
            raise ValueError('duplicate camera/frame observation')
        rows[key] = i
    with np.load(ep / 'gt/joints3d_world.npz') as gt:
        span = slice(start, start + frames)
        if str(gt['world_frame']) != 'hocap_tag_1' or not np.array_equal(gt['frame_index'][span], np.arange(start,start+frames)):
            raise ValueError('HO-Cap reference mapping mismatch')
        reference, valid = gt['joints_world'][span], gt['valid'][span]
    return dict(times=times, start=start, obs=obs, cams=cams, rows=rows,
                rgbd=rgbd, reference=reference, reference_valid=valid)


def reconstruct(data, cameras, method='F5', shift_camera=None, shift_frames=0):
    """Retain full clock even when no selected camera detects a hand."""
    obs, cams, rows = data['obs'], data['cams'], data['rows']
    cfg = TriConfig(dict(get_profile(HOCAP_MEDIAPIPE_TRI_V1).triangulation,
                         time_align=False, depth_lambda=0.0 if method=='F4' else .1))
    out = np.full((len(data['times']),21,3), np.nan)
    confidence = np.zeros(out.shape[:2])
    for t in range(len(out)):
        frame = data['start'] + t
        for lm in range(21):
            views, lifted, weights = [], [], []
            for camera in cameras:
                i = rows.get((camera, frame + (shift_frames if camera==shift_camera else 0)))
                if i is None or camera not in cams:
                    continue
                if obs['lm_score'][i,lm] < cfg.min_score or not np.isfinite(obs['uv'][i,lm]).all():
                    continue
                views.append(dict(camera_id=camera,uv=obs['uv'][i,lm].copy(),score=float(obs['lm_score'][i,lm]),
                    depth_m=float(obs['depth_m'][i,lm]),depth_valid=bool(obs['depth_valid'][i,lm]),depth_spread_m=float(obs['depth_spread_m'][i,lm])))
                row = data['rgbd'].get((camera,int(obs['host_timestamp_us'][i])))
                if row is not None and np.isfinite(row[0][lm]).all():
                    lifted.append(row[0][lm]); weights.append(float(np.asarray(row[1])[lm]) if np.ndim(row[1]) else float(row[1]))
            if method in ('RGBD','F1','F2'):
                w = np.asarray(weights) if method=='F2' else np.ones(len(lifted))
                good = np.isfinite(w) & (w>0)
                if good.any():
                    out[t,lm] = np.average(np.asarray(lifted)[good],axis=0,weights=w[good])
                    confidence[t,lm] = min(1.,float(w[good].mean()))
            elif method=='F3':
                if len(views)<2:
                    continue
                equations=[]
                for v in views:
                    cam=cams[v['camera_id']]; u=cam.undistort(v['uv'])
                    equations.extend([u[0]*cam.P[2]-cam.P[0],u[1]*cam.P[2]-cam.P[1]])
                _,_,vh=np.linalg.svd(equations)
                if abs(vh[-1,3])<1e-12:
                    continue
                xyz=vh[-1,:3]/vh[-1,3]
                if all(cams[v['camera_id']].project(xyz)[1]>0 for v in views):
                    out[t,lm]=xyz;confidence[t,lm]=np.mean([v['score'] for v in views])
            elif method in ('F4','F5'):
                result=triangulate_joint(views,cams,lm,cfg)
                if result is not None:
                    out[t,lm]=result['xyz']; confidence[t,lm]=result['quality']
            else:
                raise ValueError(f'unknown reconstruction method {method}')
    return out,confidence


def fit_fixed_hand(points, confidence, hand, cfg, initial_points=None):
    """Use the production lower-level fitter with one shared calibrated model."""
    from viki.perception.articulated import (_frames, geometry_anchor_confidence,
        _points_from_q, _preserve_wrist, _fill_unreliable_finger_angles)
    from viki.perception.hand_fit import (FitConfig, fit_trajectory_windowed,
        _fill_invalid_initialization, _sanitize_warm_start)
    from viki.perception import hand_model as hm
    gated,_=geometry_anchor_confidence(points,confidence,cfg)
    frames=_frames(points)
    support=(gated>0).sum(axis=1)>=cfg.min_supported_joints
    support &= (gated[:,[0,5,9,17]]>0).sum(axis=1)>=cfg.min_supported_palm_joints
    initial_points=points if initial_points is None else initial_points
    initial_conf,_=geometry_anchor_confidence(initial_points,confidence,cfg)
    initial_support=(initial_conf>0).sum(axis=1)>=cfg.min_supported_joints
    initial_support &= (initial_conf[:,[0,5,9,17]]>0).sum(axis=1)>=cfg.min_supported_palm_joints
    warm=np.asarray([hm.q_from_landmarks(hand,frame) for frame in _frames(initial_points)])
    initial_support=_sanitize_warm_start(hand,warm,initial_support)
    if not support.any() or not initial_support.any():
        raise ValueError('no supported frames for shared-model fit')
    warm=_fill_invalid_initialization(hand,warm,initial_support)
    warm=_fill_unreliable_finger_angles(hand,warm,initial_conf)
    warm=_preserve_wrist(hand,warm,initial_points[:,0])
    rest=warm[np.flatnonzero(initial_support)[0]].copy()
    rest[7:]=np.median(warm[initial_support,7:],axis=0)
    keys=('w_landmark','w_vel_translation','w_vel_rotation','w_vel_joints',
          'w_acc_translation','w_acc_rotation','w_acc_joints','w_posture',
          'max_nfev','outer_iterations','window','window_overlap','workers','deadline_s')
    fit=FitConfig(w_data=0.,landmark_decay=1.,min_points=1,**{k:getattr(cfg,k) for k in keys})
    fitted, info=fit_trajectory_windowed(hand,[np.empty((0,3)) for _ in frames],
        [np.empty(0) for _ in frames],warm,fit,landmark_frames=frames,
        landmark_confidence=gated,q_rest=rest)
    fitted=_preserve_wrist(hand,fitted,points[:,0])
    return _points_from_q(hand,fitted),info


def temporal(points, confidence, *, quick=False):
    from viki.perception import hand_model as hm
    from viki.perception.articulated import ArticulatedConfig,_frames
    t2=fill_fused_gaps(points,method='cubic',max_gap=0,extrapolate_edges=True)
    t3=smooth_landmark_sequence(t2,window_length=7,polyorder=2)
    result={'T1':points,'T2':t2,'T3':t3}
    cfg=ArticulatedConfig()
    if quick:
        cfg=replace(cfg,max_nfev=2,outer_iterations=1,window=8,window_overlap=0,workers=1,deadline_s=20.)
    # Geometry is calibrated once from T2 and used unchanged for both T4 and T5.
    frames=_frames(t2)
    good=[f for f in frames if all(np.isfinite(v).all() for v in f.values())]
    if not good:
        raise ValueError('no finite hand calibration frames')
    hand=hm.build(hm.calibrate_from_frames(good[:cfg.calibration_frames]))
    infos={}
    for key,source in [('T4',t3),('T5',t2)]:
        result[key],infos[key]=fit_fixed_hand(source,confidence,hand,cfg,initial_points=t2)
    return result,dict(hand_params=hand.params.as_dict(),solver=infos,config=cfg.manifest())


def camera_geometry(data, cameras):
    """Calibration-only geometry of a selected camera set."""
    cams=data['cams']
    centers={c:cams[c].C for c in cameras if c in cams}
    all_centers=np.asarray([c.C for c in cams.values()],float)
    center=all_centers.mean(axis=0)  # fixed from all calibrated cameras
    pairs=[]; angles=[]
    names=sorted(centers)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            pairs.append(float(np.linalg.norm(centers[a]-centers[b])))
            ua=center-centers[a]; ub=center-centers[b]
            na=np.linalg.norm(ua); nb=np.linalg.norm(ub)
            if na>1e-12 and nb>1e-12:
                angles.append(float(np.degrees(np.arccos(np.clip(ua@ub/(na*nb),-1,1)))))
    def stats(xs,prefix):
        return {f'{prefix}_count':len(xs),
                f'{prefix}_min':float(min(xs)) if xs else None,
                f'{prefix}_median':float(np.median(xs)) if xs else None,
                f'{prefix}_max':float(max(xs)) if xs else None}
    out={'workspace_center_m':json.dumps([round(float(x),6) for x in center])}
    out.update(stats(pairs,'optical_center_distance_m'))
    out.update(stats(angles,'ray_angle_deg'))
    out['angular_coverage_deg']=float(max(angles)) if angles else None
    # Seeing-camera distribution over selected frames/joints, same acceptance rule as reconstruct.
    cfg=TriConfig(dict(get_profile(HOCAP_MEDIAPIPE_TRI_V1).triangulation,time_align=False))
    obs,rows=data['obs'],data['rows']
    counts=np.zeros((len(data['times']),21),np.int16)
    for t in range(len(data['times'])):
        frame=data['start']+t
        for c in cameras:
            if c not in cams:continue
            i=rows.get((c,frame))
            if i is None:continue
            ok=(obs['lm_score'][i]>=cfg.min_score)&np.isfinite(obs['uv'][i]).all(1)
            counts[t,ok]+=1
    hist=np.bincount(counts.ravel(),minlength=len(cameras)+1)
    out['joint_views_histogram']=json.dumps({str(k):int(v) for k,v in enumerate(hist)})
    out['joint_views_min']=int(counts.min()) if counts.size else None
    out['joint_views_median']=float(np.median(counts)) if counts.size else None
    out['joint_views_max']=int(counts.max()) if counts.size else None
    out['joint_views_ge2_fraction']=float((counts>=2).mean()) if counts.size else None
    return out


def view_losses(data, cameras):
    """Coverage losses from insufficient rays and missing RGB-D depth in the window."""
    cams=data['cams'];obs,rows=data['obs'],data['rows']
    cfg=TriConfig(dict(get_profile(HOCAP_MEDIAPIPE_TRI_V1).triangulation,time_align=False))
    ref=data['reference'];valid=np.asarray(data['reference_valid'],bool)&np.isfinite(ref).all(-1)
    views=np.zeros(valid.shape,np.int16);lifted=np.zeros(valid.shape,np.int16)
    for t in range(len(data['times'])):
        frame=data['start']+t
        for c in cameras:
            if c not in cams:continue
            i=rows.get((c,frame))
            if i is None:continue
            ok=(obs['lm_score'][i]>=cfg.min_score)&np.isfinite(obs['uv'][i]).all(1)
            views[t,ok]+=1
            row=data['rgbd'].get((c,int(obs['host_timestamp_us'][i])))
            if row is not None:
                good=ok&np.isfinite(row[0]).all(1)
                lifted[t,good]+=1
    total=int(valid.sum())
    return dict(reference_joints=total,
        reference_joints_no_views=int((valid&(views==0)).sum()),
        reference_joints_lt2_views=int((valid&(views<2)).sum()),
        reference_joints_no_rgbd_lift=int((valid&(views>=1)&(lifted==0)).sum()))


def speed_frame_masks(data, threshold_m_s):
    """Split reference-supported frames by HO-Cap wrist speed (m/s)."""
    times=np.asarray(data['times'],float)/1e6
    wrist=np.asarray(data['reference'][:,0],float)
    valid=np.isfinite(wrist).all(1)
    speed=np.full(len(times),np.nan)
    for i in range(len(times)):
        if not valid[i]:continue
        if i+1<len(times) and valid[i+1]:
            speed[i]=np.linalg.norm(wrist[i+1]-wrist[i])/(times[i+1]-times[i])
        elif i>0 and valid[i-1]:
            speed[i]=np.linalg.norm(wrist[i]-wrist[i-1])/(times[i]-times[i-1])
        elif i>0 and i+1<len(times) and valid[i-1] and valid[i+1]:
            speed[i]=np.linalg.norm(wrist[i+1]-wrist[i-1])/(times[i+1]-times[i-1])
    # Prefer central differences where both neighbours exist.
    for i in range(1,len(times)-1):
        if valid[i-1] and valid[i+1]:
            speed[i]=np.linalg.norm(wrist[i+1]-wrist[i-1])/(times[i+1]-times[i-1])
    ok=valid&np.isfinite(speed)
    return dict(threshold_m_s=float(threshold_m_s),speed_m_s=speed,
        slow=ok&(speed<=float(threshold_m_s)),fast=ok&(speed>float(threshold_m_s)),valid=ok)


def profile_check(ep):
    """Reproduce hocap-mediapipe-triangulated-v1 on H28 and compare with archive."""
    started=time.monotonic()
    ticks=json.loads((ep/'raw/timestamps.json').read_text())
    frames=len(ticks)
    data=load(ep,0,frames)
    cameras=tuple(sorted(data['cams']))
    points,_=reconstruct(data,cameras,'F5')
    measured=metrics(points,data)
    with np.load(ep/'cln.npz') as cln:
        saved=np.asarray(cln['observed_points'],float)
    pairs=np.isfinite(points).all(-1)&np.isfinite(saved).all(-1)
    diff=np.linalg.norm(points-saved,axis=-1)[pairs]*1000
    archive=json.loads((ep/'gt/evaluation.json').read_text())['prepare']['fused_observed']
    keys=('mpjpe_mm','median_mm','p95_mm','coverage')
    parts=ep.name.split('_')
    episode=f'{parts[0]}_{parts[1]}-{parts[2]}_{parts[3]}'
    row=dict(episode=episode,
        frames=frames,cameras=list(cameras),paired_joints=int(pairs.sum()),
        max_abs_coordinate_mm=float(np.abs(points[pairs]-saved[pairs]).max()*1000) if pairs.any() else None,
        max_point_distance_mm=float(diff.max()) if diff.size else None,
        reconstructed_matched_count=int(measured['matched_count']),
        reconstructed_reference_count=int(measured['reference_count']),
        archive_matched_count=int(archive['matched_joints']),
        archive_reference_count=int(archive['gt_joints']))
    for key in keys:
        value=measured.get(key); baseline=archive.get(key)
        row[f'reconstructed_{key}']=value
        row[f'archive_{key}']=baseline
        row[f'delta_{key}']=(float(value)-float(baseline)
            if value is not None and baseline is not None else None)
    row.update(seconds=time.monotonic()-started,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0)
    return row


def shift_ms(ep, start, frames, shift_frames):
    ticks=json.loads((ep/'raw/timestamps.json').read_text())
    times=np.asarray([t['sync_us'] for t in ticks],np.int64)
    shifts=[]
    for t in range(start,start+frames):
        other=t+int(shift_frames)
        if 0<=other<len(times):shifts.append((times[other]-times[t])/1000.0)
    return float(np.median(shifts)) if shifts else None


def metrics(points, data, observed_mask=None, frame_mask=None):
    ref,valid=data['reference'],data['reference_valid']
    if frame_mask is not None:
        valid=valid & np.asarray(frame_mask,bool)[:,None]
    m=metric_mm(points,ref,valid)
    pairs=valid & np.isfinite(points).all(-1) & np.isfinite(ref).all(-1)
    distances=np.linalg.norm(points-ref,axis=-1)[pairs]*1000
    for threshold in (10,20,30,50):
        m[f'pck_{threshold}mm']=float(np.mean(distances<=threshold)) if distances.size else None
    for label,idx in [('wrist',[0]),('fingertips',[4,8,12,16,20])]:
        sub=metric_mm(points[:,idx],ref[:,idx],valid[:,idx])
        m[label+'_mpjpe_mm']=sub['mpjpe_mm']
        m[label+'_median_mm']=sub['median_mm']
        m[label+'_p95_mm']=sub['p95_mm']
    if observed_mask is not None:
        for label,mask in [('observed',observed_mask),('filled',~observed_mask),
                           ('all',np.ones_like(valid))]:
            sub=metric_mm(points,ref,valid&mask)
            m[label+'_mpjpe_mm']=sub['mpjpe_mm']
            m[label+'_median_mm']=sub['median_mm']
            m[label+'_p95_mm']=sub['p95_mm']
            m[label+'_coverage']=sub['coverage']
            m[label+'_matched_count']=sub['matched_count']
            m[label+'_reference_count']=sub['reference_count']
    from .arm import poses
    _,pred_rot,pred_valid=poses(points)
    _,ref_rot,ref_valid=poses(ref)
    good=pred_valid&ref_valid&valid[:,[0,5,9,17]].all(1)
    if good.any():
        from scipy.spatial.transform import Rotation
        angles=Rotation.from_matrix(np.swapaxes(ref_rot[good],1,2)@pred_rot[good]).magnitude()*180/np.pi
        m['palm_angle_mean_deg']=float(angles.mean())
    else:m['palm_angle_mean_deg']=None
    m['palm_angle_frames']=int(good.sum())
    chains=[(0,1,2,3,4),(0,5,6,7,8),(0,9,10,11,12),(0,13,14,15,16),(0,17,18,19,20)]
    cv=[]; per_bone={}
    for chain in chains:
        for a,b in zip(chain,chain[1:]):
            length=np.linalg.norm(points[:,a]-points[:,b],axis=1)
            length=length[np.isfinite(length)]
            if len(length)>1 and length.mean()>0:
                value=float(length.std()/length.mean());cv.append(value)
                per_bone[f'{a}-{b}']=value
    m['bone_length_cv_mean']=float(np.mean(cv)) if cv else None
    m['bone_length_cv_json']=json.dumps(per_bone,sort_keys=True)
    times=np.asarray(data['times'],float)/1e6
    if len(points)>1:
        supported=pairs[1:]&pairs[:-1]
        displacement=(points[1:]-points[:-1])-(ref[1:]-ref[:-1])
        errors=np.linalg.norm(displacement,axis=-1)[supported]*1000
        m['displacement_mean_mm']=float(errors.mean()) if errors.size else None
    if len(points)>=4:
        dt=np.diff(times)
        velocity=np.diff(points,axis=0)/dt[:,None,None]
        acceleration=np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])/2)[:,None,None]
        jerk=np.diff(acceleration,axis=0)/((dt[2:]+2*dt[1:-1]+dt[:-2])/4)[:,None,None]
        finite=np.isfinite(jerk).all(-1)
        m['jerk_rms_m_s3']=float(np.sqrt(np.mean(np.sum(jerk[finite]**2,axis=-1)))) if finite.any() else None
    return m
