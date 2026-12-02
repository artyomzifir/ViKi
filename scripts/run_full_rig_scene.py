"""Queue the full fit/clean/train/test experiment and wait for every result."""
from pathlib import Path
import json
import time
from viki.contracts import Episode, SceneCleaningConfig, GaussianTrainingConfig
from viki.synthesis import SceneJobStore
from viki.config import load

root=Path('data/datasets/hocap_full_rig_shadow_20261123')
split=json.loads((root/'split.json').read_text());ep=Episode(Path(split['episode']))
store=SceneJobStore(load().SCENE_JOBS_DIR)

def finish(job,filename):
    (root/(filename+'_job.json')).write_text(json.dumps(job,indent=2))
    last=0
    while True:
        current=store.get(job['id'])
        if time.monotonic()-last>20 or current['state'] in {'done','error','cancelled','interrupted'}:
            value={'job':job['id'],'kind':current['kind'],'state':current['state'],'progress':current.get('progress'),
                   'error':current.get('error')}
            print(json.dumps(value),flush=True)
            with (root/'progress.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
            last=time.monotonic()
        if current['state']=='done':
            (root/(filename+'.json')).write_text(json.dumps(current['result'],indent=2))
            return current['result']
        if current['state'] in {'error','cancelled','interrupted'}:raise RuntimeError(current)
        time.sleep(2)

deadline=time.monotonic()+900
while not (root/'prepared_result.json').is_file():
    if time.monotonic()>deadline: raise TimeoutError('full RGB-D preparation has not completed')
    time.sleep(2)
prepared=json.loads((root/'prepared_result.json').read_text())
clean=finish(store.submit_clean(ep,prepared['run_id'],SceneCleaningConfig(person_backend='sam2',person_threshold=.3,
    dilate_px=5,semantic_objects=False,seed_max_points=1000000,seed_every=30)),'clean_result')
trained=finish(store.submit_train(ep,clean['run_id'],GaussianTrainingConfig(iterations=30000,max_gaussians=1000000,
    sh_degree=3,adaptive=True,gpu_memory_fraction=.85,checkpoint_every=500)),'trained_result')
evaluated=finish(store.submit_evaluate(ep,trained['run_id'],Episode(Path(split['evaluation_episode']))),'evaluation_result')
print('FULL_SCENE_COMPLETE',json.dumps(evaluated),flush=True)
