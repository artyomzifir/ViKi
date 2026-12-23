"""One explicitly requested condition. No implicit batch execution."""
import json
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


def run(condition,ep,settings,work,archives=None):
    frames=int(settings['frames']);start=int(settings.get('start_frame',0))
    if frames<2 or start<0:raise ValueError('invalid protocol frame window')
    work.mkdir(parents=True,exist_ok=True)
    factors=dict(condition.factors)
    if condition.rq==1:
        data=hand.load(ep,start,frames)
        if condition.series=='1.1':
            points,confidence=hand.reconstruct(data,factors['cameras'],factors['method'])
        elif condition.series=='1.2':
            cameras=selected_cameras(settings,factors['camera_count'])
            points,confidence=hand.reconstruct(data,cameras,factors['method'])
        elif condition.series=='1.3':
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
        else:
            if start<5:raise MissingInput('1.4 must start at frame 5 or later for common shift support')
            source_frames=len(json.loads((ep/'raw/timestamps.json').read_text()))
            if start+frames>source_frames-5:raise MissingInput('1.4 must end before last 5 frames')
            cameras=selected_cameras(settings,factors['camera_count'])
            shifted=settings.get('shift_camera')
            if shifted not in cameras:raise MissingInput('shift_camera must belong to every frozen set')
            points,confidence=hand.reconstruct(data,cameras,'F5',shifted,factors['shift_frames'])
        np.savez_compressed(work/'hand.npz',xyz=points,confidence=confidence,timestamps=data['times'])
        return [hand.metrics(points,data,confidence>0 if condition.series=='1.3' else None)]
    if condition.rq==2:
        from .objects import run_m0,run_lifted
        if archives is None:raise MissingInput('HO-Cap archives are required')
        if start:raise MissingInput('object/mask paths currently start at source frame 0')
        source=factors.get('masks','M0')
        if condition.series=='2.1':
            from .masks import sam_manual,reference_masks,score
            camera=factors['camera']
            if source=='M2':
                raise MissingInput('M2 cannot use existing automatic prompts without an empty-scene preset')
            prompts=settings.get('manual_prompts')
            if prompts is None:raise MissingInput('manual_prompts with RGB-only first-frame boxes required')
            ids,masks=sam_manual(archives/f'{condition.episode}.tar',camera,frames,Path(prompts),work)
            reference=np.asarray(list(reference_masks(archives/f'{condition.episode}.tar',camera,frames)))
            # IDs are assigned once for scoring only, after SAM has completed.
            return [row for row in score(ids,masks,reference,automatic=True) if row['object_slot']==factors['object_slot']]
        if source=='M0':
            result=run_m0(ep,archives/f'{condition.episode}.tar',work,frames)
        else:
            # Reuse the production lift for an existing pinned M1/M2 cloud run.
            source_dir=settings.get('segmentation_runs',{}).get(source)
            if source_dir is None:raise MissingInput(f'provide a pinned {source} segmentation run with semantic clouds')
            source_dir=Path(source_dir)
            result=run_lifted(ep,source_dir,work,frames,masks=source)
        meta=json.loads((ep/'intermediates/segmentation/hocap-oracle-v1/meta.json').read_text())
        name=meta['object_name_by_id'][str(factors['object_slot'])]
        return [row for row in result if row['method']==factors['method'] and row['object_id']==name]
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
    return [info]
