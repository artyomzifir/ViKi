"""Neutral disk-backed offline jobs, executed by separate CLI/Compose workers.

Requests contain data, never Python callbacks or shell commands. One advisory
worker lock per lane serializes consumers; a job carries a canonical request
(see :mod:`viki.workflows`) or a legacy scene-job payload. Web-server restarts
do not own these workers.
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

_TERMINAL_STATES = frozenset({"interrupted", "error", "cancelled"})
_GPU_KINDS = frozenset({"scene_train", "scene_eval", "mask_track",
                        "background_restore", "photographic_render"})
_STAGE_OF_KIND = {"scene_prepare": "reconstruction", "scene_clean": "scene_clean",
                  "scene_train": "scene_train", "scene_objects": "scene_objects",
                  "scene_eval": "scene_eval", "extract": "extract", "prepare": "prepare",
                  "segment": "segment", "object_relative": "object_relative",
                  "hand_fit": "hand_fit", "label": "label", "cloud": "cloud",
                  "retarget": "retarget", "default_retarget": "retarget",
                  "articulated_retarget": "retarget", "replay": "replay",
                  "trajectory_export": "export", "photographic_render": "scene_render",
                  "mask_import": "camera_masks", "mask_track": "camera_masks",
                  "camera_plate": "camera_plate", "background_import": "scene_background",
                  "background_restore": "scene_background",
                  "photographic_recipe": "scene_prepare"}
_LANES: dict[str, str] | None = None


def _registry_lanes() -> dict[str, str]:
    global _LANES
    if _LANES is None:
        try:
            from viki.workflows import list_capabilities
            _LANES = {cap.kind: cap.lane for cap in list_capabilities()}
        except Exception:  # registry unavailable: fall back to the known set
            _LANES = {}
    return _LANES


def _job_lane(job) -> str:
    """Lane of a job from its canonical request, explicit field or registry."""
    lane = job.get("lane")
    if lane in ("cpu", "gpu"):
        return lane
    request = job.get("request") or {}
    if request.get("lane") in ("cpu", "gpu"):
        return request["lane"]
    kind = job.get("kind")
    registry = _registry_lanes()
    if kind in registry:
        return registry[kind]
    return "gpu" if kind in _GPU_KINDS else "cpu"


job_lane = _job_lane  # public alias for CLI/UI listing filters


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

    def submit_operation(self, ep: Episode, kind: str, config, **options):
        """Normalize a canonical request (pinned inputs/deps) and enqueue it."""
        from viki.workflows import normalize_operation
        request = normalize_operation(ep, kind, config, **options)
        job_id = uuid4().hex
        job = {"schema": "viki_offline_job_v1", "id": job_id, "kind": request["kind"],
               "lane": request["lane"], "episode": request["episode"],
               "request": request, "state": "queued", "created_at": time.time(),
               "progress": {}, "cancel_requested": False}
        atomic_json(self._path(job_id), job)
        return job

    def submit_request(self, request):
        """Enqueue an already normalized request without changing its identity."""
        from viki.workflows import request_from_json
        request = request_from_json(json.dumps(request))
        job_id = uuid4().hex
        job = {"schema": "viki_offline_job_v1", "id": job_id, "kind": request["kind"],
               "lane": request["lane"], "episode": request["episode"],
               "request": request, "state": "queued", "created_at": time.time(),
               "progress": {}, "cancel_requested": False}
        atomic_json(self._path(job_id), job)
        return job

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
                if value.get("finalizing"):
                    # The accepted run is already registering outputs; a
                    # "cancelled" label here would falsely deny its result.
                    raise ValueError("cannot cancel: completion in progress")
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

    def retry(self, job_id):
        """Requeue a terminal job as a new attempt; the original is untouched."""
        with self._lock():
            original = self.get(job_id)
            if original["state"] not in _TERMINAL_STATES:
                raise ValueError(f"cannot retry a {original['state']} job")
            fresh = json.loads(json.dumps(original))
            for key in ("id", "state", "created_at", "started_at", "finished_at",
                        "result", "error", "traceback", "progress", "run_id",
                        "runs", "cancel_requested", "finalizing"):
                fresh.pop(key, None)
            fresh.update(id=uuid4().hex, state="queued", created_at=time.time(),
                         progress={}, cancel_requested=False, attempt_from=job_id)
            atomic_json(self._path(fresh["id"]), fresh)
            return fresh

    @staticmethod
    def _budgets(value, snapshot):
        """Budgets a worker reported in its heartbeat beat the web process' view.

        ``ResourceAdmission.snapshot()`` measures *this* process, so the web
        container's cgroup ceiling says nothing about a separate worker
        container. A worker writes the budgets it actually sees every two
        seconds; prefer those. Queue-level reservations stay live from the
        snapshot, since they change with every job.
        """
        reported = value.get("budgets")
        if isinstance(reported, dict) and reported:
            return {**reported, "source": "worker",
                    "reservations": snapshot.get("reservations", []),
                    "promised_ram_mb": snapshot.get("promised_ram_mb"),
                    "promised_threads": snapshot.get("promised_threads")}
        # Legacy worker without heartbeat budgets: host/reservation figures are
        # still useful, but the observer's cgroup limit is not the worker's.
        return {**snapshot, "cgroup_limit_mb": None, "source": "observer"}

    def health(self):
        from viki.job_resources import ResourceAdmission
        path = self.directory / "worker.json"
        value = json.loads(path.read_text()) if path.is_file() else {}
        waiting = [{"id": job["id"], "kind": job.get("kind"), "lane": _job_lane(job),
                    "reason": job["waiting"]["reason"]}
                   for job in self.list()
                   if job.get("state") == "queued" and job.get("waiting")]
        return {**value, "online": time.time() - value.get("updated_at", 0) < 10,
                "budgets": self._budgets(value, ResourceAdmission(self.directory).snapshot()),
                "waiting": waiting}

    def health_by_lane(self):
        """CPU and GPU worker health, reported separately.

        Each lane has its own worker lock and health file; a two-lane setup
        must not make an idle GPU look like a dead CPU worker.
        """
        from viki.job_resources import ResourceAdmission
        waiting = [{"id": job["id"], "kind": job.get("kind"), "lane": _job_lane(job),
                    "reason": job["waiting"]["reason"]}
                   for job in self.list()
                   if job.get("state") == "queued" and job.get("waiting")]
        budgets = ResourceAdmission(self.directory).snapshot()

        def lane_health(lane, name):
            path = self.directory / name
            value = json.loads(path.read_text()) if path.is_file() else {}
            return {**value, "online": time.time() - value.get("updated_at", 0) < 10,
                    "budgets": self._budgets(value, budgets),
                    "waiting": [entry for entry in waiting if entry["lane"] == lane]}

        return {"cpu": lane_health("cpu", "cpu-worker.json"),
                "gpu": lane_health("gpu", "worker.json")}

    # ── accepted result artifacts ────────────────────────────────────────

    def _output_roots(self) -> list[Path]:
        """Configured roots outside an episode that may hold accepted outputs."""
        from viki.config import load
        from viki.contracts import WORKSPACE_ROOT
        roots = [WORKSPACE_ROOT, Path(load().SCENE_JOBS_DIR)]
        try:
            from viki.datasets import datasets_root, episodes_root
            roots += [datasets_root(), episodes_root()]
        except Exception:  # noqa: BLE001 - absent data roots simply add nothing
            pass
        return [root.expanduser().resolve() for root in roots]

    def _artifact_allowed(self, ep, path: Path) -> bool:
        root = ep.root.resolve()
        resolved = path.resolve()
        if resolved == root or root in resolved.parents:
            return True
        return any(resolved == allowed or allowed in resolved.parents
                   for allowed in self._output_roots())

    def results(self, job_id):
        """Completed-run manifests and downloadable manifest outputs only.

        Nothing is inferred from a job's free-form result: a file is offered
        for download only when a completed, matching run manifest lists it and
        it resolves inside the episode or a configured output root.
        """
        job = self.get(job_id)
        if job.get("state") != "done":
            raise ValueError(f"job {job_id} is {job.get('state')}, not done")
        ep = Episode(Path(job["episode"]))
        stage_of = _STAGE_OF_KIND.get(job.get("kind"))
        refs = dict(job.get("runs") or {})
        run_id = job.get("run_id") or (job.get("progress") or {}).get("run_id")
        if stage_of and run_id:
            refs.setdefault(stage_of, run_id)
        runs = []
        artifacts = []
        seen: set[str] = set()
        for stage, run_id in refs.items():
            path = manifest_path(ep, stage, run_id)
            if not path.is_file():
                continue
            try:
                manifest = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if manifest.get("state") != "done" or manifest.get("run_id") != run_id:
                continue
            if manifest.get("job_id") is not None:
                bound = manifest["job_id"] == job_id
            else:
                # Mirrors ``_confirmed_run``: only a legacy manifest without
                # its own owner binding may fall back to the job's stored run.
                bound = (job.get("schema") != "viki_offline_job_v1"
                         and job.get("run_id") == run_id)
            check = freshness(ep, stage, run_id)
            runs.append({"stage": stage, "run_id": run_id, "bound": bound,
                         "freshness": check,
                         "metrics": manifest.get("metrics"),
                         "outputs": [entry.get("path") for entry in manifest.get("outputs", [])]})
            if not bound or check["state"] != "current":
                continue
            for entry in manifest.get("outputs", []):
                if entry.get("kind") != "file":
                    continue
                name = str(entry.get("path", ""))
                candidate = Path(name)
                if not candidate.is_absolute():
                    candidate = ep.root / candidate
                if not candidate.is_file() or not self._artifact_allowed(ep, candidate):
                    continue
                resolved = str(candidate.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                artifacts.append({
                    "index": len(artifacts), "name": candidate.name,
                    "path": str(candidate.resolve()),
                    "sha256": entry.get("sha256"),
                    "bytes": candidate.stat().st_size,
                    "stage": stage, "run_id": run_id,
                    "download": f"/api/offline/jobs/{job_id}/artifacts/{len(artifacts)}",
                })
        return {"job_id": job_id, "state": job["state"], "runs": runs,
                "artifacts": artifacts}

    def artifact_file(self, job_id, index: int) -> Path:
        if type(index) is not int or index < 0:
            raise ValueError("artifact index must be a non-negative integer")
        result = self.results(job_id)
        artifacts = result["artifacts"]
        if index >= len(artifacts):
            stale = [f"{run['stage']}/{run['run_id']}: {'; '.join(run['freshness']['reasons'])}"
                     for run in result["runs"]
                     if not run.get("bound") or run["freshness"]["state"] != "current"]
            if stale:
                raise RuntimeError("artifact is not downloadable; run output changed "
                                   "or is not bound to this job: " + " | ".join(stale))
            raise FileNotFoundError(f"job {job_id} has no artifact {index}")
        path = Path(artifacts[index]["path"])
        ep = Episode(Path(self.get(job_id)["episode"]))
        if not path.is_file() or not self._artifact_allowed(ep, path):
            raise FileNotFoundError(f"artifact {index} is no longer available")
        return path

    def _waiting(self, job_id, reason, admission):
        with self._lock():
            value = self.get(job_id)
            if value["state"] != "queued":
                return
            value["waiting"] = {"reason": reason, "since": time.time(),
                                "budget": admission.snapshot()}
            atomic_json(self._path(job_id), value)

    def _clear_waiting(self, job_id):
        with self._lock():
            value = self.get(job_id)
            if "waiting" in value:
                value.pop("waiting")
                atomic_json(self._path(job_id), value)

    def _admit_and_execute(self, job, admission, worker_id):
        """GPU lease first, then a resource claim, then execution."""
        from contextlib import ExitStack
        lane = _job_lane(job)
        with ExitStack() as stack:
            if lane == "gpu":
                # A direct CLI render may hold the shared lease; the job then
                # simply stays queued with a waiting reason, never an error.
                from viki.resources import scene_gpu_lease
                try:
                    stack.enter_context(scene_gpu_lease())
                except RuntimeError as exc:
                    self._waiting(job["id"], f"GPU lease busy: {exc}", admission)
                    return False
            admitted, reason = admission.claim(lane, worker_id, job)
            if not admitted:
                self._waiting(job["id"], reason, admission)
                return False
            try:
                self._clear_waiting(job["id"])
                self._execute(job)
            finally:
                admission.release(lane, worker_id)
        return True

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
            job.pop("waiting", None)
            job.update(state="running", started_at=time.time())
            atomic_json(self._path(job_id), job)

        def progress(**fields):
            with self._lock():
                value = self.get(job_id)
                if value["cancel_requested"] and not value.get("finalizing"):
                    raise KeyboardInterrupt("offline job cancelled")
                value["progress"] = {**value.get("progress", {}), **fields}
                atomic_json(self._path(job_id), value)

        from viki.runs import execution_hooks

        expected_stage = _STAGE_OF_KIND.get(job["kind"])

        def on_run_created(run):
            # Store stage/run references even for stages that never call
            # report(); only the job's expected primary stage owns run_id.
            metadata = {"job_id": job_id}
            with self._lock():
                value = self.get(job_id)
                value.setdefault("runs", {})[run.stage] = run.run_id
                if "run_id" not in value and (expected_stage is None
                                              or run.stage == expected_stage):
                    value["run_id"] = run.run_id
                atomic_json(self._path(job_id), value)
            return metadata

        def before_complete(run):
            # Atomic gate just before an accepted run is marked done. Only the
            # expected primary stage opens finalizing; intermediate runs may
            # still be cancelled while remaining work continues.
            primary = expected_stage is None or run.stage == expected_stage
            with self._lock():
                value = self.get(job_id)
                if value["state"] != "running":
                    raise KeyboardInterrupt("offline job is no longer runnable")
                if value["cancel_requested"] and not value.get("finalizing"):
                    raise KeyboardInterrupt("offline job cancelled before completion")
                if primary:
                    value["finalizing"] = True
                    atomic_json(self._path(job_id), value)

        try:
            with execution_hooks(on_run_created=on_run_created,
                                 before_complete=before_complete):
                result = self._dispatch(job, progress)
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

    def _dispatch(self, job, report):
        """One dispatcher: canonical requests and legacy payloads alike."""
        if job.get("request"):
            from viki.workflows import execute_operation
            return execute_operation(job["request"], report=report)
        return self._dispatch_legacy(job, report)

    def _dispatch_legacy(self, job, progress):
        from viki.reconstruction import prepare_scene_inputs, clean_scene_inputs, train_gaussian_scene, build_scene_objects
        config = dict(job["config"])
        ep = Episode(Path(job["episode"]))
        if job["kind"] == "scene_prepare":
            config["cameras"] = tuple(config.get("cameras", ()))
            return prepare_scene_inputs(ep,ScenePreparationConfig(**config),report=progress,force=job.get("force",False))
        if job["kind"] == "scene_clean":
            return clean_scene_inputs(ep,job["source_run_id"],SceneCleaningConfig(**config),report=progress)
        if job["kind"] == "scene_train":
            return train_gaussian_scene(ep,job["source_run_id"],GaussianTrainingConfig(**config),report=progress,resume_run_id=job.get("resume_run_id"))
        if job["kind"] == "scene_eval":
            from viki.reconstruction import evaluate_gaussian_scene
            return evaluate_gaussian_scene(ep,job["source_run_id"],Episode(Path(config["evaluation_episode"])),report=progress,evaluation_role=config.get("evaluation_role","test"))
        if job["kind"] == "scene_objects":
            return build_scene_objects(ep,job["source_run_id"],ObjectAssetConfig(**config),report=progress)
        raise ValueError(f"unsupported offline operation: {job['kind']}")

    def _retarget_plan_matches(self, ep, job, run_id):
        """Expected named output plan must resolve to this exact retarget run."""
        plan = (job.get("request") or {}).get("plan") or {}
        name = plan.get("requested")
        if not name:
            return True
        try:
            from viki.retarget import plan_episode
            selected = plan_episode(ep, name, require_current=True)
        except Exception:
            return False
        directory = getattr(selected, "plan_run_dir", None)
        return directory is not None and Path(directory).name == run_id

    def _confirmed_run(self, job):
        """Return ``(manifest, run_id)`` only for a verified, job-bound result."""
        stage = _STAGE_OF_KIND.get(job.get("kind"))
        if not stage:
            return None
        ep = Episode(Path(job["episode"]))
        job_id = job.get("id")
        stored = job.get("run_id") or (job.get("progress") or {}).get("run_id")
        candidates = [stored] if stored else []
        if not candidates:
            # Crash before the run ID reached the job file: find the manifest
            # that carries this job's identity. No other run is considered.
            root = manifest_path(ep, stage, "x").parent.parent
            for path in sorted(root.glob("*/manifest.json")):
                try:
                    value = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                if value.get("job_id") == job_id and value.get("stage") == stage:
                    candidates.append(value.get("run_id"))
        for run_id in candidates:
            if not isinstance(run_id, str) or not run_id:
                continue
            path = manifest_path(ep, stage, run_id)
            if not path.is_file():
                continue
            run = json.loads(path.read_text())
            if run.get("stage") != stage or run.get("run_id") != run_id:
                continue
            if run.get("job_id") is not None:
                # Canonical jobs are strictly bound to their manifest identity.
                if run["job_id"] != job_id:
                    continue
            else:
                # Legacy manifest without a binding: accept only a legacy job
                # whose proven progress identity names this exact run.
                if job.get("schema") != "viki_scene_job_v1" or stored != run_id:
                    continue
            if stage == "retarget" and not self._retarget_plan_matches(ep, job, run_id):
                continue
            if freshness(ep, stage, run_id)["state"] != "current":
                continue
            return run, run_id
        return None

    def work(self, *, lane=None, once=False, stop=None):
        """Run one worker for a lane; lane=None keeps the legacy all-lane mode.

        Taking the exclusive lane lock proves no previous worker for that lane is
        alive. No timeout guesses whether an expensive stage has crashed.
        """
        stop = stop or threading.Event()
        if lane not in (None, "cpu", "gpu"):
            raise ValueError("lane must be 'cpu', 'gpu' or None")
        lock_name = f".cpu-worker.lock" if lane == "cpu" else ".worker.lock"
        health_name = "cpu-worker.json" if lane == "cpu" else "worker.json"
        with (self.directory / lock_name).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"{lane or 'scene'} worker already running for this queue") from exc
            jobs = [job for job in self.list()
                    if lane is None or _job_lane(job) == lane]
            for job in jobs:
                if job["state"] == "running":
                    confirmed = self._confirmed_run(job)
                    if confirmed is not None:
                        _, run_id = confirmed
                        self._change(job["id"], state="done", result={"run_id": run_id},
                                     finished_at=time.time())
                        continue
                    run_id = job.get("run_id") or job.get("progress",{}).get("run_id")
                    stage = _STAGE_OF_KIND.get(job["kind"])
                    if run_id and stage:
                        path = manifest_path(Episode(Path(job["episode"])),stage,run_id)
                        if path.is_file():
                            run = json.loads(path.read_text())
                            if run["state"] == "running":
                                run.update(state="interrupted",error="scene worker exited",finished_at=Run.now())
                                atomic_json(path,run)
                    self._change(job["id"], state="interrupted", error="previous worker exited", finished_at=time.time())
            from viki.job_resources import ResourceAdmission
            admission = ResourceAdmission(self.directory)
            heartbeat_stop = threading.Event()
            worker_id = uuid4().hex
            capabilities = {"lane": lane or "all"}

            def heartbeat():
                while not heartbeat_stop.is_set():
                    atomic_json(self.directory / health_name, {"updated_at": time.time(), "worker_id": worker_id,
                        "capabilities":capabilities,
                        "budgets": admission.snapshot()})
                    heartbeat_stop.wait(2)

            if lane != "cpu":
                capabilities["sam2_refinement"]=bool(importlib.util.find_spec("sam2"))
                capabilities["neural_masks"]=bool(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"))
                capabilities["gaussian_training"]=bool(importlib.util.find_spec("torch") and importlib.util.find_spec("gsplat"))
                if importlib.util.find_spec("torch"):
                    import torch
                    capabilities["cuda_available"] = torch.cuda.is_available()
                    capabilities["gaussian_training"] &= capabilities["cuda_available"]
            thread = threading.Thread(target=heartbeat, daemon=True)
            thread.start()
            try:
                while not stop.is_set():
                    pending = [v for v in reversed(self.list())
                               if v["state"] == "queued"
                               and (lane is None or _job_lane(v) == lane)]
                    if pending:
                        ran = self._admit_and_execute(pending[0], admission, worker_id)
                        if once:
                            break
                        if not ran:
                            stop.wait(0.5)
                    elif once:
                        break
                    else:
                        stop.wait(0.5)
            finally:
                heartbeat_stop.set()
                thread.join()
                atomic_json(self.directory / health_name, {"updated_at": 0, "worker_id": worker_id})
