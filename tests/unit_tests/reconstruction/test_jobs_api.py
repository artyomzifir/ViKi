import fcntl

from fastapi import FastAPI
import asyncio
import json
from types import SimpleNamespace
from urllib.parse import urlencode
import pytest

from viki.contracts import ScenePreparationConfig
from viki.server.routes.scene_studio import router
from viki.server.deps import get_scene_jobs
from viki.synthesis import SceneJobStore


class ASGIClient:
    """Exercise real HTTP routes without adding a client runtime dependency."""
    def __init__(self, app):
        self.app = app

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def get(self, path, params=None):
        return self.request('GET', path, params=params)

    def post(self, path, json=None):
        return self.request('POST', path, body=json)

    def request(self, method, path, params=None, body=None):
        messages = []
        async def execute():
            sent = False
            async def receive():
                nonlocal sent
                if sent:
                    await asyncio.Future()
                sent = True
                return {'type': 'http.request', 'body': json.dumps(body).encode() if body is not None else b'', 'more_body': False}
            async def send(message):
                messages.append(message)
            scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
                     'http_version': '1.1', 'method': method, 'scheme': 'http', 'path': path,
                     'raw_path': path.encode(), 'query_string': urlencode(params or {}).encode(),
                     'headers': [(b'content-type', b'application/json')], 'root_path': '',
                     'server': ('test', 80), 'client': ('test', 1)}
            await self.app(scope, receive, send)
        asyncio.run(execute())
        start = messages[0]
        payload = b''.join(m.get('body', b'') for m in messages[1:])
        return SimpleNamespace(status_code=start['status'],
                  headers={k.decode(): v.decode() for k,v in start['headers']},
                  json=lambda: json.loads(payload))


def test_queue_survives_new_client_cancel_and_worker_restart(recorded_episode, tmp_path):
    root = tmp_path/'queue'
    first = SceneJobStore(root)
    a = first.submit_prepare(recorded_episode, ScenePreparationConfig(max_frames=1, max_width=48, max_points=1000))
    first.cancel(a['id'])
    b = first.submit_prepare(recorded_episode, ScenePreparationConfig(max_frames=1, max_width=48, max_points=1000))
    second = SceneJobStore(root)
    second.work(once=True)
    assert second.get(a['id'])['state'] == 'cancelled'
    assert first.get(b['id'])['state'] == 'done'
    c = first.submit_prepare(recorded_episode, ScenePreparationConfig())
    first._change(c['id'], state='running')
    second.work(once=True)
    assert second.get(c['id'])['state'] == 'interrupted'


def test_exclusive_worker_and_job_id_validation(tmp_path):
    store = SceneJobStore(tmp_path)
    with (tmp_path/'.worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='already running'):
            store.work(once=True)
    with pytest.raises(ValueError):
        store.get('../outside')


def test_api_uses_same_stage_and_guards_episode_paths(recorded_episode, tmp_path, monkeypatch):
    from viki import datasets
    monkeypatch.setattr(datasets, 'datasets_root', lambda: tmp_path)
    monkeypatch.setattr(datasets, 'episodes_root', lambda: tmp_path/'other')
    store = SceneJobStore(tmp_path/'queue')
    app = FastAPI()
    app.include_router(router, prefix='/api')
    app.dependency_overrides[get_scene_jobs] = lambda: store
    with ASGIClient(app) as client:
        path = '/api/scene-studio'
        ep = str(recorded_episode.root)
        assert client.get(path+'/inspect', params={'episode':ep}).json()['ready']
        preview = client.get(path+'/preview', params={'episode':ep,'camera':'a','channel':'depth'})
        assert preview.status_code == 200
        assert preview.headers['content-type'] == 'image/jpeg'
        assert client.get(path+'/inspect', params={'episode':'/etc'}).status_code == 422
        assert client.post(path+'/prepare', json={'episode':ep,'max_frames':-1}).status_code == 422
        result = client.post(path+'/prepare', json={'episode':ep,'max_frames':1,'max_width':48,'max_points':1000})
        assert result.status_code == 202
        job_id = result.json()['id']
        store.work(once=True)
        done = client.get(path+'/jobs/'+job_id).json()
        assert done['state'] == 'done'
        run = done['result']['run_id']
        assert client.get(path+f'/artifacts/{run}/scene.json', params={'episode':ep}).status_code == 200
        assert client.get(path+f'/artifacts/{run}/manifest.json', params={'episode':ep}).status_code == 404


def test_clean_train_routes_queue_only_valid_stage_inputs(recorded_episode,tmp_path,monkeypatch):
    import numpy as np
    from viki import datasets
    from viki.reconstruction import prepare_scene_inputs
    import viki.reconstruction.masking as masking
    class Model:
        metadata={'backend':'api_fixture'}
        def __init__(self,*_): pass
        def __call__(self,rgb):
            mask=np.zeros(rgb.shape[:2],bool)
            return {'person':mask,'objects':mask.copy()}
        def close(self): pass
    monkeypatch.setattr(masking,'BackgroundSegmenter',Model)
    monkeypatch.setattr(datasets,'datasets_root',lambda:tmp_path)
    monkeypatch.setattr(datasets,'episodes_root',lambda:tmp_path/'other')
    inputs=prepare_scene_inputs(recorded_episode,ScenePreparationConfig(max_frames=3,max_width=48,max_points=1000))
    store=SceneJobStore(tmp_path/'jobs')
    app=FastAPI();app.include_router(router,prefix='/api')
    app.dependency_overrides[get_scene_jobs]=lambda:store
    with ASGIClient(app) as client:
        body={'episode':str(recorded_episode.root),'source_run_id':inputs['run_id']}
        assert client.post('/api/scene-studio/train',json=body).status_code==422
        request=client.post('/api/scene-studio/clean',json={**body,'inpaint_backend':'telea'})
        assert request.status_code==202
        store.work(once=True)
        job=store.get(request.json()['id'])
        assert job['state']=='done',job.get('error')
        body['source_run_id']=job['result']['run_id']
        assert client.post('/api/scene-studio/train',json={**body,'depth_weight':0}).status_code==422
        training=client.post('/api/scene-studio/train',json={**body,'iterations':20})
        assert training.status_code==202
        assert client.post('/api/scene-studio/jobs/'+training.json()['id']+'/cancel').json()['state']=='cancelled'


def test_worker_reconciles_interrupted_training_manifest(recorded_episode,tmp_path):
    from viki.runs import Run
    from viki.contracts import GaussianTrainingConfig
    store=SceneJobStore(tmp_path/'jobs')
    job=store.submit_prepare(recorded_episode,ScenePreparationConfig())
    run=Run(recorded_episode,'scene_train',config={})
    checkpoint=run.directory/'checkpoint.pt'
    checkpoint.write_bytes(b'checkpoint is retained')
    store._change(job['id'],kind='scene_train',state='running',progress={'run_id':run.run_id})
    store.work(once=True)
    assert json.loads(run.path.read_text())['state']=='interrupted'
    assert checkpoint.read_bytes()==b'checkpoint is retained'
