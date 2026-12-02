"""Development follow-up to the failed SH3 camera-holdout experiment.

Uses the same seven fit cameras/cleaned observations. The previously inspected
reserved camera is now explicitly development validation, never an optimizer
input. The first test result remains unchanged in its original run.
"""
from pathlib import Path
import json,time
from viki.contracts import Episode,GaussianTrainingConfig
from viki.synthesis import SceneJobStore
from viki.config import load
root=Path('data/datasets/hocap_full_rig_shadow_20261123')
split=json.loads((root/'split.json').read_text());ep=Episode(Path(split['episode']))
clean=json.loads((root/'clean_result.json').read_text());store=SceneJobStore(load().SCENE_JOBS_DIR)
def finish(job,name):
    (root/(name+'_job.json')).write_text(json.dumps(job,indent=2));last=0
    while True:
        value=store.get(job['id'])
        if time.monotonic()-last>30 or value['state'] in {'done','error','cancelled','interrupted'}:
            print(json.dumps({'kind':value['kind'],'state':value['state'],'progress':value.get('progress'),'error':value.get('error')}),flush=True);last=time.monotonic()
        if value['state']=='done':
            (root/(name+'.json')).write_text(json.dumps(value['result'],indent=2));return value['result']
        if value['state'] in {'error','cancelled','interrupted'}:raise RuntimeError(value)
        time.sleep(2)
cfg=GaussianTrainingConfig(iterations=30000,max_gaussians=1000000,sh_degree=1,adaptive=True,
    geometry_anchor_weight=.01,anchor_sigma_m=.01,checkpoint_every=500)
trained=finish(store.submit_train(ep,clean['run_id'],cfg),'anchored_train_result')
evaluated=finish(store.submit_evaluate(ep,trained['run_id'],Episode(Path(split['evaluation_episode'])),evaluation_role='development'),'anchored_eval_result')
print('ANCHORED_EXPERIMENT_COMPLETE',json.dumps(evaluated),flush=True)
