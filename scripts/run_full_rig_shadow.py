"""Continue from the independently archived UR10 seed with articulated IK."""
from pathlib import Path
import json,argparse
from viki.contracts import Episode
from viki.retarget import retarget_shadow_episode
parser=argparse.ArgumentParser(__doc__);parser.add_argument('--resume-run');parser.add_argument('--coarse-stride',type=int,default=1);args=parser.parse_args()
root=Path('data/datasets/hocap_full_rig_shadow_20261123')
ep=Episode(Path(json.loads((root/'split.json').read_text())['episode']))
def report(**values):
    print(json.dumps(values),flush=True)
    with (root/'shadow_progress.jsonl').open('a') as f:f.write(json.dumps(values)+'\n')
result=retarget_shadow_episode(ep,report=report,resume_run_id=args.resume_run,coarse_stride=args.coarse_stride)
(root/'shadow_result.json').write_text(json.dumps({'path':result},indent=2))
print('SHADOW_COMPLETE',result,flush=True)
