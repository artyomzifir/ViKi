"""One explicitly requested condition. No implicit batch execution."""
import json
import resource
import time
from pathlib import Path
import numpy as np

from . import hand
from .algorithm_check import clean_json
from .storage import write_json


class MissingInput(ValueError):
    """A protocol prerequisite is absent; the condition cannot be computed."""


def selected_cameras(settings,count):
    cameras=settings.get('camera_sets',{}).get(str(count))
    if cameras is None or len(cameras)!=count or len(set(cameras))!=count:
        raise MissingInput(f'protocol needs a frozen {count}-camera set')
    return tuple(cameras)


def validate_camera_sets(settings):
    sets={count:set(selected_cameras(settings,count)) for count in (2,4,8)}
    if not sets[2] <= sets[4] <= sets[8]:
        raise MissingInput('frozen camera sets must be nested: 2 subset of 4 subset of 8')
    shift=settings.get('shift_camera')
    if shift is not None and shift not in sets[2]:
        raise MissingInput('shift_camera must belong to every frozen camera set')
    return {count:tuple(sorted(values)) for count,values in sets.items()}


def _finish(rows, started):
    elapsed=time.monotonic()-started
    peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0
    for row in rows:
        row['seconds']=elapsed
        row['peak_rss_mb']=peak_mb
    return rows


def run(condition,ep,settings,work,archives=None):
    started=time.monotonic()
    frames=int(settings['frames']);start=int(settings.get('start_frame',0))
    if frames<2 or start<0:raise ValueError('invalid protocol frame window')
    work.mkdir(parents=True,exist_ok=True)
    factors=dict(condition.factors)
    if condition.rq==1:
        data=hand.load(ep,start,frames)
        if condition.series=='1.1':
            cameras=tuple(factors['cameras'])
            points,confidence=hand.reconstruct(data,cameras,factors['method'])
            extra={**hand.camera_geometry(data,cameras),**hand.view_losses(data,cameras)}
        elif condition.series=='1.2':
            validate_camera_sets(settings)
            cameras=selected_cameras(settings,factors['camera_count'])
            points,confidence=hand.reconstruct(data,cameras,factors['method'])
            extra={**hand.camera_geometry(data,cameras),**hand.view_losses(data,cameras)}
        elif condition.series=='1.3':
            validate_camera_sets(settings)
            cameras=selected_cameras(settings,8)
            observed,confidence=hand.reconstruct(data,cameras,'F5')
            from viki.prepare.interpolate import fill_fused_gaps
            from viki.dsp import smooth_landmark_sequence
            filled=fill_fused_gaps(observed,method='cubic',max_gap=0,extrapolate_edges=True)
            if factors['method']=='T1':points=observed
            elif factors['method']=='T2':points=filled
            elif factors['method']=='T3':points=smooth_landmark_sequence(filled,window_length=7,polyorder=2)
            else:
                variants,info=hand.temporal(observed,confidence)
                points=variants[factors['method']]
                write_json(work/'hand_fit.json',clean_json(info))
            extra={}
        else:
            if start<5:raise MissingInput('1.4 must start at frame 5 or later for common shift support')
            source_frames=len(json.loads((ep/'raw/timestamps.json').read_text()))
            if start+frames>source_frames-5:raise MissingInput('1.4 must end before last 5 frames')
            sets=validate_camera_sets(settings)
            cameras=selected_cameras(settings,factors['camera_count'])
            shifted=factors['shift_camera']
            if shifted not in sets[2]:raise MissingInput('shift_camera must belong to every frozen set')
            threshold=settings.get('wrist_speed_threshold_m_s')
            if threshold is None or not np.isfinite(float(threshold)) or float(threshold)<0:
                raise MissingInput('1.4 requires a frozen non-negative wrist_speed_threshold_m_s')
            points,confidence=hand.reconstruct(data,cameras,'F5',shifted,factors['shift_frames'])
            extra={'shift_ms':hand.shift_ms(ep,start,frames,factors['shift_frames']),
                   'wrist_speed_threshold_m_s':float(threshold)}
            speeds=hand.speed_frame_masks(data,float(threshold))
            for label in ('slow','fast'):
                sub=hand.metrics(points,data,frame_mask=speeds[label])
                extra.update({f'{label}_{k}':v for k,v in sub.items()})
                extra[f'{label}_frame_count']=int(speeds[label].sum())
        np.savez_compressed(work/'hand.npz',xyz=points,confidence=confidence,timestamps=data['times'])
        row=hand.metrics(points,data,confidence>0 if condition.series=='1.3' else None)
        row.update(extra)
        return _finish([row],started)
    if condition.rq==2:
        from .objects import run_m0,run_lifted
        if archives is None:raise MissingInput('HO-Cap archives are required')
        if start:raise MissingInput('object/mask paths currently start at source frame 0')
        source=factors.get('masks','M0')
        if condition.series=='2.1':
            from .masks import reference_masks,score,sam_m2,sam_oracle
            camera=factors['camera']
            archive=archives/f'{condition.episode}.tar'
            if source=='M1':
                # Oracle-box control: boxes come from M0 at frame 0, never manual RGB.
                ids,masks,_prompt_path,unavailable=sam_oracle(archive,camera,frames,work)
                reference=np.asarray(list(reference_masks(archive,camera,frames)))
                rows=[row for row in score(ids,masks,reference,automatic=False)
                      if row['object_slot']==factors['object_slot']]
                extra=dict(mask_source='M1_oracle_box',prompt_policy='oracle_m0_boxes',
                           seed_frame=0,initialized_slots=sorted(ids),
                           unavailable_slots=[u['object_slot'] for u in unavailable])
            elif source=='M2':
                ids,masks,_prompt_path,manifest=sam_m2(ep,archive,camera,frames,work)
                reference=np.asarray(list(reference_masks(archive,camera,frames)))
                rows=[row for row in score(ids,masks,reference,automatic=True)
                      if row['object_slot']==factors['object_slot']]
                annotation=manifest['auto_annotation']
                extra=dict(mask_source='M2_table_plane',prompt_policy='auto_table_plane',
                           seed_frame=annotation['seed_frame'],initialized_slots=sorted(ids),
                           plane_fit=annotation['plane_fits'].get(camera),
                           unavailable_slots=[u for u in annotation['unavailable_camera_objects']
                                              if u['camera']==camera])
            else:
                raise MissingInput(f'unsupported 2.1 mask source {source}')
            for row in rows:row.update(extra)
            return _finish(rows,started)
        if source=='M0':
            result=run_m0(ep,archives/f'{condition.episode}.tar',work,frames)
        else:
            # Reuse the production lift for an existing pinned M1/M2 cloud run.
            source_dir=settings.get('segmentation_runs',{}).get(source)
            if source_dir is None:raise MissingInput(f'provide a pinned {source} semantic-cloud run for 2.3')
            source_dir=Path(source_dir)
            result=run_lifted(ep,source_dir,work,frames,masks=source)
        meta=json.loads((ep/'intermediates/segmentation/hocap-oracle-v1/meta.json').read_text())
        name=meta['object_name_by_id'][str(factors['object_slot'])]
        rows=[row for row in result if row['method']==factors['method'] and row['object_id']==name]
        return _finish(rows,started)
    if settings.get('rq3_schema') == 'viki_rq3_v1':
        from .rq3 import execute
        return _finish(execute(condition,ep,settings,work),started)
    from .arm import run as solve
    from .smoke import check_clock
    times=check_clock(ep,start,frames)
    with np.load(ep/'cln.npz') as cln:
        points=cln['smoothed_points'][start:start+frames]
        confidence=cln['omega'][start:start+frames]
    if factors['source']=='P1':
        with np.load(ep/'gt/joints3d_world.npz') as gt:
            points=gt['joints_world'][start:start+frames].copy()
            points[~gt['valid'][start:start+frames]]=np.nan
        confidence=None
    arm=factors['arm'];method=factors['method'];ablation=factors.get('ablation','C0')
    if method=='selected':
        selection=settings.get('selection')
        if selection is None:raise MissingInput('D9 selection must specify method and ablation')
        method,ablation=selection['method'],selection['ablation']
    base=settings.get('bases',{}).get(arm)
    if base is None:raise MissingInput(f'frozen base required for {arm}')
    arrays,info,assets=solve(ep,points,times,arm,method,ablation,base,confidence=confidence)
    np.savez_compressed(work/'arm.npz',**arrays)
    # Evaluate against the same reference target for P1 and P2.
    from .arm import poses
    from viki.retarget.frames import base_rotation,calibration_to_robot
    from viki.benchmark.hocap_retarget_batch import _hand_to_ee_rpy_deg
    from scipy.spatial.transform import Rotation
    with np.load(ep/'gt/joints3d_world.npz') as gt:
        reference=gt['joints_world'][start:start+frames].copy()
        reference[~gt['valid'][start:start+frames]]=np.nan
    gp,gr,valid=poses(reference)
    gp=calibration_to_robot(gp,base['position_m'],base.get('rpy_deg',[0,0,0]))
    rot=base_rotation(base.get('rpy_deg',[0,0,0]))
    align=Rotation.from_euler('xyz',_hand_to_ee_rpy_deg(ep),degrees=True).as_matrix()
    gr=np.einsum('ij,tjk,kl->til',rot.T,gr,align)
    pairs=valid & arrays['valid']
    error=np.linalg.norm(arrays['achieved_position'][pairs]-gp[pairs],axis=1)*1000
    info['reference_position_rmse_mm']=float(np.sqrt(np.mean(error**2))) if error.size else None
    target_error=np.linalg.norm(arrays['target_position'][pairs]-gp[pairs],axis=1)*1000
    info['source_position_rmse_mm']=float(np.sqrt(np.mean(target_error**2))) if error.size else None
    orientation=Rotation.from_matrix(np.swapaxes(gr[pairs],1,2)@arrays['achieved_rotation'][pairs]).magnitude()*180/np.pi if pairs.any() else np.empty(0)
    info['reference_orientation_rmse_deg']=float(np.sqrt(np.mean(orientation**2))) if orientation.size else None
    info['reference_pairs']=int(pairs.sum())
    info['mesh_inputs']=assets
    return _finish([info],started)
