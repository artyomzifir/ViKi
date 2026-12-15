"""Neutral two-lane resource admission for offline workers.

Each lane may hold one reservation at a time (one worker process per lane is
proven by its OS worker lock). A reservation promises a conservative per-job
footprint; admission sums both lanes' promises and checks them against the
host's available memory (keeping a fixed headroom) and, separately, against the
container's total memory limit. An oversized or blocked job is left queued with
a clear waiting reason; it is never started blindly.

Stale reservations are not guessed away with timeouts. The current lane drops
any foreign worker ID because it holds that lane's OS lock; the other lane is
dropped only when this process can take its OS worker lock (proving no owner).
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import time

from viki.runs import atomic_json

# Conservative hints, not measurements. RAM is the expected working set of the
# process, threads are the CPU parallelism it will actually consume.
RAM_MB: dict[str, int] = {
    "scene_prepare": 4096, "scene_clean": 3072, "scene_train": 20480,
    "scene_eval": 16384, "scene_objects": 3072, "extract": 4096,
    "prepare": 2048, "segment": 16384, "cloud": 2048, "hand_fit": 1024,
    "label": 256, "retarget": 2048, "default_retarget": 2048,
    "articulated_retarget": 2048, "object_relative": 1024, "replay": 512,
    "trajectory_export": 512, "export": 512, "mask_import": 512,
    "mask_track": 16384, "camera_plate": 3072, "background_import": 1024,
    "background_restore": 16384, "photographic_recipe": 512,
    "photographic_render": 1024,
}
THREADS: dict[str, int] = {
    "scene_prepare": 4, "scene_clean": 4, "scene_train": 8, "scene_eval": 8,
    "scene_objects": 4, "extract": 6, "prepare": 4, "segment": 8, "cloud": 2,
    "hand_fit": 2, "label": 1, "retarget": 4, "default_retarget": 4,
    "articulated_retarget": 4, "object_relative": 2, "replay": 1,
    "trajectory_export": 1, "export": 1, "mask_import": 1, "mask_track": 8,
    "camera_plate": 4, "background_import": 2, "background_restore": 8,
    "photographic_recipe": 1, "photographic_render": 4,
}
DEFAULT_RAM_MB = 4096
DEFAULT_THREADS = 4
_BACKGROUND_RESTORE_RAM_MB = {"lama": 3072, "migan": 3072, "flux_klein": 16384}
_SCENE_BASE_MB = 2048
_SCENE_OBS_MB = 8
_MASK_BASE_MB = 3072
_MASK_FRAME_MB = 16

_LOCK = ".resource.lock"
_STATE = ".resource-reservations.json"
_LANE_LOCKS = {"cpu": ".cpu-worker.lock", "gpu": ".worker.lock"}
_MIB = 1024 * 1024


def _config_int(name: str, default: int) -> int:
    from viki import config
    value = getattr(config, name, default)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _overrides() -> dict[str, int]:
    from viki import config
    raw = getattr(config, "OFFLINE_JOB_RAM_OVERRIDES_MB", {}) or {}
    if not isinstance(raw, dict):
        raise ValueError("OFFLINE_JOB_RAM_OVERRIDES_MB must be a mapping")
    result = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("OFFLINE_JOB_RAM_OVERRIDES_MB keys must be kinds")
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"OFFLINE_JOB_RAM_OVERRIDES_MB[{key!r}] must be a positive integer")
        result[key.strip()] = value
    return result


def _pinned_json(job, basename: str):
    inputs = ((job or {}).get("request") or {}).get("inputs") or []
    for entry in inputs:
        path = entry.get("path")
        if isinstance(path, str) and Path(path).name == basename:
            try:
                return json.loads(Path(path).read_text())
            except (OSError, ValueError):
                return None
    return None


def _timestamps_frames(job) -> int | None:
    inputs = ((job or {}).get("request") or {}).get("inputs") or []
    for entry in inputs:
        if entry.get("name") != "source:timestamps":
            continue
        try:
            data = json.loads(Path(entry["path"]).read_text())
        except (KeyError, OSError, ValueError):
            return None
        if isinstance(data, list):
            return len(data)
        if isinstance(data, dict):
            for key in ("timestamps", "frames", "times"):
                if isinstance(data.get(key), list):
                    return len(data[key])
            return len(data)
    return None


def _request_footprint_mb(kind: str, job) -> int | None:
    """Conservative footprint from the pinned request; None means fallback."""
    request = (job or {}).get("request") or {}
    config = request.get("config") or (job or {}).get("config") or {}
    if kind == "background_restore":
        return _BACKGROUND_RESTORE_RAM_MB.get(config.get("backend"))
    if kind == "mask_track":
        frames = _timestamps_frames(job)
        if frames is None:
            return None
        return _MASK_BASE_MB + _MASK_FRAME_MB * max(0, frames - 4)
    if kind in {"scene_train", "scene_eval"}:
        scene = _pinned_json(job, "scene.json")
        if not isinstance(scene, dict):
            return None
        observations = scene.get("observations")
        if isinstance(observations, list):
            count = len(observations)
        else:
            metrics = scene.get("metrics") or {}
            count = metrics.get("observations")
        if not isinstance(count, int) or count < 0:
            return None
        return _SCENE_BASE_MB + _SCENE_OBS_MB * count
    return None


def job_hint(kind: str, job=None) -> tuple[int, int]:
    """``(ram_mb, threads)``; ``job`` adds request-scaled footprint and overrides."""
    override = _overrides().get(kind)
    if override is not None:
        return override, THREADS.get(kind, DEFAULT_THREADS)
    ram = _request_footprint_mb(kind, job) if job is not None else None
    if ram is None:
        ram = RAM_MB.get(kind, DEFAULT_RAM_MB)
    return ram, THREADS.get(kind, DEFAULT_THREADS)


def _proc_mem_available_mb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cgroup_limit_mb() -> int | None:
    """Total (not remaining) container memory limit, when one is set."""
    for path in (Path("/sys/fs/cgroup/memory.max"),
                 Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            text = path.read_text().strip()
            if text == "max":
                continue
            limit = int(text)
        except (OSError, ValueError):
            continue
        if limit <= 0 or limit > 1 << 50:
            continue
        return limit // _MIB
    return None


def memory_available_mb() -> int | None:
    """Host MemAvailable in MiB (the headroom is applied by admission)."""
    return _proc_mem_available_mb()


class ResourceAdmission:
    """Atomic reservations for the CPU and GPU lanes of one queue directory."""

    def __init__(self, directory, *, headroom_mb=None, cpu_threads=None,
                 gpu_threads=None, total_threads=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.headroom_mb = (headroom_mb if headroom_mb is not None else
                            _config_int("OFFLINE_BUDGET_HEADROOM_MB", 4096))
        self.cpu_threads = (cpu_threads if cpu_threads is not None else
                            _config_int("OFFLINE_BUDGET_CPU_THREADS", 12))
        self.gpu_threads = (gpu_threads if gpu_threads is not None else
                            _config_int("OFFLINE_BUDGET_GPU_THREADS", 8))
        self.total_threads = (total_threads if total_threads is not None else
                              _config_int("OFFLINE_BUDGET_TOTAL_THREADS", 12))

    @contextmanager
    def _lock(self):
        with (self.directory / _LOCK).open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def _load(self) -> dict:
        path = self.directory / _STATE
        if not path.is_file():
            return {}
        try:
            value = json.loads(path.read_text())
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}

    def _save(self, reservations: dict):
        atomic_json(self.directory / _STATE, reservations)

    def _lane_alive(self, lane: str, *, hold_own: str | None = None) -> bool:
        """True when another OS worker lock proves a live owner for ``lane``."""
        if lane == hold_own:
            return True
        path = self.directory / _LANE_LOCKS[lane]
        try:
            with path.open("a") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                fcntl.flock(stream, fcntl.LOCK_UN)
                return False
        except OSError:
            return False

    def _reconcile(self, reservations: dict, lane: str) -> dict:
        """Drop stale lane entries whose OS worker no longer exists."""
        for other in ("cpu", "gpu"):
            owners = reservations.get(other)
            if not isinstance(owners, dict):
                reservations.pop(other, None)
                continue
            if other == lane:
                # One worker per lane: every other worker ID is a crash left.
                reservations[other] = {k: v for k, v in owners.items()
                                       if k == self._worker_id}
            elif not self._lane_alive(other, hold_own=lane):
                reservations.pop(other, None)
        return reservations

    def _promised(self, reservations: dict) -> tuple[int, int]:
        ram = sum(int(entry.get("ram_mb", 0))
                  for owners in reservations.values()
                  for entry in owners.values())
        threads = sum(int(entry.get("threads", 0))
                      for owners in reservations.values()
                      for entry in owners.values())
        return ram, threads

    def _lane_threads(self, reservations: dict, lane: str) -> int:
        return sum(int(entry.get("threads", 0))
                   for entry in (reservations.get(lane) or {}).values())

    def snapshot(self) -> dict:
        with self._lock():
            reservations = self._load()
            ram, threads = self._promised(reservations)
        host = memory_available_mb()
        cgroup = _cgroup_limit_mb()
        return {"host_available_mb": host, "host_headroom_mb": self.headroom_mb,
                "cgroup_limit_mb": cgroup, "promised_ram_mb": ram,
                "promised_threads": threads, "cpu_threads": self.cpu_threads,
                "gpu_threads": self.gpu_threads, "total_threads": self.total_threads,
                "reservations": reservations}

    def claim(self, lane: str, worker_id: str, job_or_kind) -> tuple[bool, str | None]:
        """Reserve a job footprint or return a clear waiting reason."""
        if lane not in _LANE_LOCKS:
            raise ValueError(f"unknown lane {lane!r}")
        job = job_or_kind if isinstance(job_or_kind, dict) else None
        kind = (job or {}).get("kind") if job else str(job_or_kind)
        ram_mb, threads = job_hint(kind, job)
        self._worker_id = worker_id
        with self._lock():
            reservations = self._reconcile(self._load(), lane)
            promised_ram, promised_threads = self._promised(reservations)
            lane_threads = self._lane_threads(reservations, lane)
            lane_cap = self.gpu_threads if lane == "gpu" else self.cpu_threads
            host = memory_available_mb()
            cgroup = _cgroup_limit_mb()
            host_free = None if host is None else host - self.headroom_mb - promised_ram
            total_expected = promised_ram + ram_mb
            if host is None:
                reason = "host memory availability is unknown; not starting blind"
            elif ram_mb > host_free:
                reason = (f"job needs {ram_mb} MB but only {max(0, host_free)} MB "
                          f"are unclaimed on the host after "
                          f"{self.headroom_mb} MB headroom")
            elif cgroup is not None and total_expected > cgroup:
                reason = (f"job needs {total_expected} MB total, more than the "
                          f"{cgroup} MB container limit")
            elif lane_threads + threads > lane_cap:
                reason = (f"job needs {threads} threads but the {lane} lane "
                          f"already promises {lane_threads} of {lane_cap}")
            elif promised_threads + threads > self.total_threads:
                reason = (f"job needs {threads} threads but both lanes already "
                          f"promise {promised_threads} of {self.total_threads}")
            else:
                reason = None
            if reason is not None:
                return False, reason
            reservations.setdefault(lane, {})[worker_id] = {
                "job_kind": kind, "ram_mb": ram_mb, "threads": threads,
                "claimed_at": time.time(),
            }
            self._save(reservations)
            return True, None

    def release(self, lane: str, worker_id: str):
        if lane not in _LANE_LOCKS:
            raise ValueError(f"unknown lane {lane!r}")
        with self._lock():
            reservations = self._load()
            owners = reservations.get(lane) or {}
            if owners.pop(worker_id, None) is not None:
                if owners:
                    reservations[lane] = owners
                else:
                    reservations.pop(lane, None)
                self._save(reservations)


__all__ = ["RAM_MB", "THREADS", "job_hint", "memory_available_mb",
           "ResourceAdmission"]
