"""Re-solve the fitted hand with the full vendor Shadow mount and full checks."""
import json
import argparse
from pathlib import Path
from viki.contracts import Episode
from viki.retarget import retarget_shadow_episode

root=Path('data/fixed_camera_removal_20261202/view108')
p=argparse.ArgumentParser(__doc__)
p.add_argument('--resume-run')
a=p.parse_args()
split=json.loads(Path('data/datasets/hocap_full_rig_shadow_20261123/split.json').read_text())
path=retarget_shadow_episode(Episode(Path(split['episode'])),seed_plan='ur10-shadow',
    plan_id='ur10-shadow-vendor-mount',coarse_stride=12,resume_run_id=a.resume_run,start_from_home=True,
    report=lambda **v:print(json.dumps(v),flush=True))
(root/'vendor_plan.json').write_text(json.dumps({'plan_id':'ur10-shadow-vendor-mount','path':path},indent=2)+'\n')
print(path,flush=True)
