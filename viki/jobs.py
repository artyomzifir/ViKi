"""Neutral disk-backed offline jobs, executed by a separate CLI/Compose worker.

Requests contain data, never Python callbacks or shell commands. One advisory
worker lock serializes consumers. Web-server restarts do not own this worker.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import json
import importlib.util
from pathlib import Path
import re
import threading
import time
import traceback
from uuid import uuid4

from viki.contracts import Episode, ScenePreparationConfig, SceneCleaningConfig, GaussianTrainingConfig, ObjectAssetConfig
from viki.runs import atomic_json, manifest_path, freshness, Run


class OfflineJobStore:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("invalid offline job ID")
        return self.directory / f"{job_id}.json"

    @contextmanager
    def _lock(self):
        with (self.directory / ".state.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def get(self, job_id):
        path = self._path(job_id)
        if not path.is_file():
            raise FileNotFoundError(f"no offline job {job_id}")
        return json.loads(path.read_text())

    def list(self, episode=None):
        values = [json.loads(p.read_text()) for p in self.directory.glob("*.json") if re.fullmatch(r"[0-9a-f]{32}", p.stem)]
        if episode is not None:
            values = [v for v in values if v["episode"] == str(Path(episode).resolve())]
        return sorted(values, key=lambda v: v["created_at"], reverse=True)

    def submit_prepare(self, ep: Episode, cfg: ScenePreparationConfig, *, force=False):
        from viki.reconstruction import validate_preparation_config
        # Options are validated at enqueue time and again by the stage.
        validate_preparation_config(cfg)
        job_id = uuid4().hex
        request = {"schema": "viki_scene_job_v1", "id": job_id, "kind": "scene_prepare",
                   "episode": str(ep.root.resolve()), "config": asdict(cfg), "state": "queued",
                   "created_at": time.time(), "progress": {}, "cancel_requested": False, "force": bool(force)}
        atomic_json(self._path(job_id), request)
        return request

    def cancel(self, job_id):
        with self._lock():
            value = self.get(job_id)
            if value["state"] == "queued":
                value.update(state="cancelled", finished_at=time.time())
            elif value["state"] == "running":
                value["cancel_requested"] = True
            atomic_json(self._path(job_id), value)
            return value

    def submit_clean(self, ep: Episode, source_run_id: str, cfg: SceneCleaningConfig):
        from viki.reconstruction import validate_cleaning_config
        validate_cleaning_config(cfg)
        return self._submit_stage("scene_clean",ep,source_run_id,asdict(cfg))

    def submit_train(self, ep: Episode, source_run_id: str, cfg: GaussianTrainingConfig, *, resume_run_id=None):
        from viki.reconstruction import validate_training_config
        validate_training_config(cfg)
        value = self._submit_stage("scene_train",ep,source_run_id,asdict(cfg),resume_run_id=resume_run_id)
        return value

    def submit_evaluate(self,ep: Episode,source_run_id: str,evaluation_ep: Episode,*,evaluation_role="test"):
        if evaluation_role not in {"test","development"}:raise ValueError("invalid evaluation role")
        from viki.reconstruction import reconstruction_artifact
        from viki.perception import inspect_recording
        from viki.reconstruction.evaluate import assert_disjoint_cameras
        source=reconstruction_artifact(ep,source_run_id,"scene.json")
        scene=json.loads(source.read_text())
        test=inspect_recording(evaluation_ep)
        assert_disjoint_cameras([c["id"] for c in scene["cameras"]],[c["id"] for c in test["cameras"]])
        if not test["ready"]: raise ValueError("held-out recording is incomplete")
        return self._submit_stage("scene_eval",ep,source_run_id,{"evaluation_episode":str(evaluation_ep.root.resolve()),"evaluation_role":evaluation_role})

    def submit_objects(self,ep: Episode,source_run_id: str,cfg: ObjectAssetConfig):
        from viki.reconstruction import validate_object_asset_config
        validate_object_asset_config(cfg)
        return self._submit_stage("scene_objects",ep,source_run_id,asdict(cfg))

    def _submit_stage(self,kind,ep,source_run_id,config,**options):
        from viki.reconstruction import reconstruction_artifact
        source = reconstruction_artifact(ep,source_run_id,"scene.json")
        expected = ("scene_train",) if kind=="scene_eval" else ("reconstruction",) if kind=="scene_clean" else (("scene_clean","scene_train") if kind=="scene_objects" else ("scene_clean",))
        if source.parent.parent.name not in expected:
            raise ValueError(f"{kind} needs a completed {expected} run")
        check = freshness(ep,source.parent.parent.name,source_run_id)
        if check["state"] != "current":
            raise ValueError(f"source inputs are stale: {check['reasons']}")
        job_id = uuid4().hex
        value = {"schema":"viki_scene_job_v1","id":job_id,"kind":kind,"episode":str(ep.root.resolve()),
                 "source_run_id":source_run_id,"config":config,"state":"queued","created_at":time.time(),
                 "progress":{},"cancel_requested":False,**options}
        atomic_json(self._path(job_id),value)
        return value

    def health(self):
        path = self.directory / "worker.json"
        value = json.loads(path.read_text()) if path.is_file() else {}
        return {**value, "online": time.time() - value.get("updated_at", 0) < 10}

    def _change(self, job_id, **updates):
        with self._lock():
            value = self.get(job_id)
            value.update(updates)
            atomic_json(self._path(job_id), value)
            return value

    def _execute(self, job):
        job_id = job["id"]
        with self._lock():
            job = self.get(job_id)
            if job["state"] != "queued":
                return
            job.update(state="running", started_at=time.time())
            atomic_json(self._path(job_id), job)

        def progress(**fields):
            with self._lock():
                value = self.get(job_id)
                if value["cancel_requested"]:
                    raise KeyboardInterrupt("offline job cancelled")
                value["progress"] = {**value.get("progress", {}), **fields}
                atomic_json(self._path(job_id), value)

        try:
            from viki.reconstruction import prepare_scene_inputs, clean_scene_inputs, train_gaussian_scene, build_scene_objects
            config = dict(job["config"])
            ep = Episode(Path(job["episode"]))
            if job["kind"] == "scene_prepare":
                config["cameras"] = tuple(config.get("cameras", ()))
                result = prepare_scene_inputs(ep,ScenePreparationConfig(**config),report=progress,force=job.get("force",False))
            elif job["kind"] == "scene_clean":
                result = clean_scene_inputs(ep,job["source_run_id"],SceneCleaningConfig(**config),report=progress)
            elif job["kind"] == "scene_train":
                result = train_gaussian_scene(ep,job["source_run_id"],GaussianTrainingConfig(**config),report=progress,resume_run_id=job.get("resume_run_id"))
            elif job["kind"] == "scene_eval":
                from viki.reconstruction import evaluate_gaussian_scene
                result=evaluate_gaussian_scene(ep,job["source_run_id"],Episode(Path(config["evaluation_episode"])),report=progress,evaluation_role=config.get("evaluation_role","test"))
            elif job["kind"] == "scene_objects":
                result = build_scene_objects(ep,job["source_run_id"],ObjectAssetConfig(**config),report=progress)
            else:
                raise ValueError(f"unsupported offline operation: {job['kind']}")
            # Honour a cancellation arriving during the final artifact write.
            progress(stage="done")
            self._change(job_id, state="done", result=result, finished_at=time.time())
        except KeyboardInterrupt as exc:
            self._change(job_id, state="cancelled", error=str(exc), finished_at=time.time())
        except Exception as exc:
            self._change(job_id, state="error", error=str(exc), traceback=traceback.format_exc(), finished_at=time.time())
        finally:
            # A persistent worker must release model allocations between jobs.
            import gc, sys
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def work(self, *, once=False, stop=None):
        """Run a single worker; a crashed running job is marked interrupted.

        Taking the exclusive worker lock proves no previous worker is alive.
        No timeout guesses whether an expensive stage has crashed.
        """
        stop = stop or threading.Event()
        with (self.directory / ".worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("offline worker already running for this queue") from exc
            for job in self.list():
                if job["state"] == "running":
                    run_id = job.get("progress",{}).get("run_id")
                    stage = {"scene_prepare":"reconstruction","scene_clean":"scene_clean","scene_train":"scene_train","scene_objects":"scene_objects","scene_eval":"scene_eval"}.get(job["kind"])
                    if run_id and stage:
                        path = manifest_path(Episode(Path(job["episode"])),stage,run_id)
                        if path.is_file():
                            run = json.loads(path.read_text())
                            if run["state"] == "running":
                                run.update(state="interrupted",error="scene worker exited",finished_at=Run.now())
                                atomic_json(path,run)
                    self._change(job["id"], state="interrupted", error="previous worker exited", finished_at=time.time())
            heartbeat_stop = threading.Event()

            def heartbeat():
                while not heartbeat_stop.is_set():
                    atomic_json(self.directory / "worker.json", {"updated_at": time.time(), "worker_id": worker_id,
                        "capabilities":capabilities})
                    heartbeat_stop.wait(2)

            worker_id = uuid4().hex
            capabilities = {"sam2_refinement":bool(importlib.util.find_spec("sam2")),"neural_masks":bool(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision")),
                            "gaussian_training":bool(importlib.util.find_spec("torch") and importlib.util.find_spec("gsplat"))}
            if importlib.util.find_spec("torch"):
                import torch
                capabilities["cuda_available"] = torch.cuda.is_available()
                capabilities["gaussian_training"] &= capabilities["cuda_available"]
            thread = threading.Thread(target=heartbeat, daemon=True)
            thread.start()
            try:
                while not stop.is_set():
                    pending = [v for v in reversed(self.list()) if v["state"] == "queued"]
                    if pending:
                        self._execute(pending[0])
                    if once:
                        break
                    if not pending:
                        stop.wait(0.5)
            finally:
                heartbeat_stop.set()
                thread.join()
                atomic_json(self.directory / "worker.json", {"updated_at": 0, "worker_id": worker_id})
