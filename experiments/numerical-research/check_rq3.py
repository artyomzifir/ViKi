"""Bounded RQ3 functional check on two D9 episodes. Never runs full episodes.

Exercises all B/C0 on 8–16 frames, native P1/P2 and matched-confidence controls,
resume, independent re-scoring and reports. The method override is diagnostic.
"""
import argparse
import csv
import json
from pathlib import Path

from research.rq3_config import ROOT
from research.rq3_protocols import generate
from research.rq3_report import collect, report
from research.storage import write_csv, write_json
import run_rq3
import rescore_rq3


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--frames', type=int, default=8, choices=range(8,17))
    args = p.parse_args(argv)
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to((ROOT/'data').resolve()):
        p.error('--out must be a fresh directory under data/')
    episodes = ['subject_1-20231025_165502','subject_2-20231022_201316']
    dataset = ROOT/'data/datasets/hocap_eightview'
    indexes=[]
    for phase, common, label in [('matrix',False,'matrix'),('perception',False,'native'),('perception',True,'common')]:
        directory = out/label
        generate(dataset,directory,phase=phase,common=common,subset='D9',episodes=episodes,
                 frames=args.frames,diagnostic_method='B4' if phase=='perception' else None)
        index=directory/'index.csv'
        if phase=='matrix':
            with index.open() as stream:
                rows=[r for r in csv.DictReader(stream) if r['ablation']=='C0']
            index=directory/'checks-index.csv'
            write_csv(index,rows)
        indexes.append(index)
        if run_rq3.main(['--index',str(index),'--execute'])!=0:
            raise RuntimeError(f'bounded RQ3 check failed in {label}')
    # Resume one B2 without invoking a new solve.
    if run_rq3.main(['--index',str(indexes[0]),'--method','B2','--limit','1','--execute'])!=0:
        raise RuntimeError('resume failed')
    requests=[]
    for index in indexes:
        with index.open() as stream:
            requests.extend(csv.DictReader(stream))
    records=collect(requests)
    if any(r['status']!='complete' for r in records):
        raise RuntimeError('a requested short calculation is incomplete')
    for ep in episodes:
        for robot in ('ur10','iiwa14'):
            rows=[r for r in records if r['request']['episode']==ep and r['arm']==robot and r['request']['series']=='3.1-3.3']
            b1,b2=[next(r for r in rows if r['method']==m) for m in ('B1','B2')]
            if b1['solver']['cache_key']!=b2['solver']['cache_key'] or b1['solver']['q_raw_sha256']!=b2['solver']['q_raw_sha256']:
                raise RuntimeError('B1/B2 raw commands differ')
            matrix=next(r for r in rows if r['method']=='B4')
            reused=next(r for r in records if r['request']['episode']==ep and r['arm']==robot and r['request']['series']=='3.4' and r['source']=='P2' and r['confidence_policy']=='native')
            if matrix['solver']['cache_key']!=reused['solver']['cache_key'] or not reused['solver']['cache_reused']:
                raise RuntimeError('identical native P2 was recomputed in 3.4')
    result=report(indexes,out/'report')
    rescore_rq3.main(['--condition-dir',str(ROOT/requests[0]['output']),'--out',str(out/'rescore')])
    original=records[0]
    rescored=json.loads((out/'rescore/metrics.json').read_text())
    for key in ('position_mm','orientation_deg','kinematic_valid','episode_accepted','smoothness'):
        if rescored[key]!=original[key]:
            raise RuntimeError(f'independent re-score differs: {key}')
    write_json(out/'validation.json',dict(**result,scope='bounded functionality, not research results',
        frames_per_condition=args.frames,episodes=episodes,full_episodes_executed=0,
        B1_B2_raw_identical=True,native_P2_reused=True,resume_verified=True,rescore_identical=True))
    print(result)


if __name__=='__main__':
    main()
