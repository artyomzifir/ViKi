"""Bounded real computations for RQ1–3, never a full numerical study."""
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np

from . import hand
from .storage import write_json, write_csv


def clean_json(value):
    if isinstance(value,dict):return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean_json(v) for v in value]
    if isinstance(value,np.ndarray):return clean_json(value.tolist())
    if isinstance(value,np.generic):return clean_json(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def camera_sets(cams):
    """Provisional nested smoke sets selected only by camera-centre geometry."""
    from itertools import combinations
    pair=max(combinations(sorted(cams),2),key=lambda ids:np.linalg.norm(cams[ids[0]].C-cams[ids[1]].C))
    chosen=list(pair)
    while len(chosen)<min(4,len(cams)):
        remaining=sorted(set(cams)-set(chosen))
        chosen.append(max(remaining,key=lambda c:min(np.linalg.norm(cams[c].C-cams[s].C) for s in chosen)))
    return {2:tuple(pair),4:tuple(chosen),8:tuple(sorted(cams))}


def run(rq,ep,episode,start,frames,out,archives=None):
    if not 4<=frames<=16:raise ValueError('algorithm check requires 4–16 frames')
    work=out/'artifacts';work.mkdir(exist_ok=True)
    rows=[];failures=[];notes=[]
    def record(series,factors,fn):
        began=time.monotonic()
        try:
            metrics=fn()
            rows.append(dict(series=series) | factors | metrics |
                        dict(status=metrics.get('status','complete'),seconds=time.monotonic()-began))
        except (ValueError,RuntimeError,FileNotFoundError) as exc:
            entry=dict(series=series,**factors,status='failed',reason=f'{type(exc).__name__}: {exc}')
            rows.append(entry);failures.append(entry)
    if rq==1:
        data=hand.load(ep,start,frames)
        sets=camera_sets(data['cams'])
        write_json(out/'camera_sets.json',{str(k):list(v) for k,v in sets.items()})
        full,confidence=hand.reconstruct(data,sets[8],'F5')
        np.savez_compressed(work/'F5.npz',xyz=full,confidence=confidence,timestamps=data['times'])
        for k in (2,4,8):
            for method in ('F1','F2','F3','F4','F5'):
                def calculate(k=k,method=method):
                    xyz,conf=hand.reconstruct(data,sets[k],method)
                    np.savez_compressed(work/f'{k}-{method}.npz',xyz=xyz,confidence=conf,timestamps=data['times'])
                    return hand.metrics(xyz,data)
                record('1.2',dict(cameras=sets[k],method=method),calculate)
        for camera in sets[2]:
            record('1.1',dict(cameras=[camera],method='RGBD'),lambda c=camera:hand.metrics(hand.reconstruct(data,[c],'RGBD')[0],data))
        try:
            variants,info=hand.temporal(full,confidence,quick=True)
            write_json(out/'hand_fit.json',clean_json(info))
            for key,xyz in variants.items():
                np.savez_compressed(work/f'{key}.npz',xyz=xyz,timestamps=data['times'])
                record('1.3',dict(method=key),lambda xyz=xyz:hand.metrics(xyz,data,confidence>0))
        except (ValueError,RuntimeError) as exc:
            for key in ('T4','T5'):
                entry=dict(series='1.3',method=key,status='failed',reason=str(exc))
                rows.append(entry);failures.append(entry)
        for shift in (-1,0,1):
            record('1.4',dict(shift_frames=shift,cameras=sets[2]),lambda shift=shift:hand.metrics(
                hand.reconstruct(data,sets[2],'F5',sets[2][0],shift)[0],data))
        notes=['camera sets provisional, selected from calibration only',
               'T4/T5 share calibrated geometry; quick fit budget differs from final protocol',
               'shift check uses this window; full 1.4 requires shared trimmed support']
    elif rq==2:
        from .objects import run_m0
        if start:raise ValueError('M0 lift currently supports only windows starting at frame 0')
        if archives is None:raise ValueError('--archives is required for RQ2 algorithm check')
        rows=run_m0(ep,archives/f'{episode}.tar',work,frames)
        failures=[row for row in rows if row['status']!='complete']
        notes=['O1–O5 computed on newly lifted M0 RGB-D clouds',
               'M1 is an oracle-box control derived from M0 frame 0; M2 uses table-plane depth prompts',
               'M2 does not read reference HO-Cap masks or object poses']
    elif rq==3:
        from .arm import run as solve
        from .smoke import check_clock
        times=check_clock(ep,start,frames)
        with np.load(ep/'cln.npz') as cln:
            points=cln['smoothed_points'][start:start+frames]
            conf=cln['omega'][start:start+frames]
        # Shared D9 diagnostic placement: +x faces the workspace centre.
        bases={'ur10':dict(position_m=[0.,-.65,0.],rpy_deg=[0.,0.,90.]),
               'iiwa14':dict(position_m=[0.,-.65,0.],rpy_deg=[0.,0.,90.])}
        frames={'ur10':'tool0','iiwa14':'iiwa_link_ee_kuka'}
        write_json(out/'bases.json',dict(scope='diagnostic_only',bases=bases,
            tracking_frames=frames))
        for arm in bases:
            checks=[(m,'C0') for m in ('B1','B2','B3','B4')]
            checks.extend(('B4',f'C{i}') for i in range(1,8))
            for method,ablation in checks:
                def calculate(arm=arm,method=method,ablation=ablation):
                    arrays,info,assets=solve(ep,points,times,arm,method,ablation,
                        bases[arm],quick=True,confidence=conf,
                        tracking_frame=frames[arm])
                    np.savez_compressed(work/f'{arm}-{method}-{ablation}.npz',**arrays)
                    return info
                record('3.1-3.3',dict(arm=arm,method=method,ablation=ablation),calculate)
        notes=['shared D9 diagnostic bases; not yet confirmed on the full D9 run',
               'flange frames: UR10 tool0 and iiwa14 iiwa_link_ee_kuka (z outward normal)',
               'B1 has causal speed bounds, B2 uses SG on its raw command sequence',
               'IK budget is 3 iterations, geometry violations remain in results']
    for row in rows:row.update(episode=episode,rq=rq,mode='algorithm_check',frames=frames)
    write_csv(out/'results.csv',clean_json(rows));write_csv(out/'failures.csv',clean_json(failures))
    write_json(out/'summary.json',dict(mode='algorithm_check',frames=frames,rows=len(rows),
        failures=len(failures),notes=notes))
    return not failures
