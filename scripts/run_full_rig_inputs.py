"""Prepare every RGB-D frame or infer hands using only the frozen fit recording."""
from pathlib import Path
import argparse
import json
import time
from viki.contracts import Episode, ScenePreparationConfig
from viki.reconstruction import prepare_scene_inputs


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['prepare','hands']);a=p.parse_args()
    root=Path('data/datasets/hocap_full_rig_shadow_20261123')
    split=json.loads((root/'split.json').read_text());ep=Episode(Path(split['episode']))
    last=[0.]
    def progress(**values):
        if time.monotonic()-last[0]>10:
            print(json.dumps(values),flush=True);last[0]=time.monotonic()
    if a.stage=='prepare':
        result=prepare_scene_inputs(ep,ScenePreparationConfig(max_frames=0,max_width=640,point_stride=8,max_points=500000,cameras=tuple(split['fit_cameras']),seed_every=30),report=progress)
        (root/'prepared_result.json').write_text(json.dumps(result,indent=2))
    else:
        from viki.perception import extract_episode
        from viki.prepare import prepare_episode
        profile='hocap-stable-fused-hand-v4'
        extract_episode(ep,model='mediapipe',hand='right',profile=profile,report=progress)
        prepare_episode(ep,profile=profile,report=progress)
        print('HANDS_READY',flush=True)

if __name__=='__main__':main()
