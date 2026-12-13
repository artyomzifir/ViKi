"""Neutral two-lane resource admission for offline workers.

Each lane may hold one reservation at a time (one worker process per lane is
proven by its OS worker lock). A reservation promises conservative per-kind
hints; admission sums both lanes' promises and subtracts them from the memory
the host/container actually has left, keeping a fixed headroom. An oversized or
blocked job is left queued with a clear waiting reason; it is never started
blindly.

Stale reservations are not guessed away with timeouts. The current lane drops
any foreign worker ID because it holds that lane's OS lock; the other lane is
dropped only when this process can take its OS worker lock (proving no owner).
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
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

_LOCK = ".resource.lock"
_STATE = ".resource-reservations.json"
_LANE_LOCKS = {"cpu": ".cpu-worker.lock", "gpu": ".worker.lock"}
_MIB = 1024 * 1024


def job_hint(kind: str) -> tuple[int, int]:
    return RAM_MB.get(kind, DEFAULT_RAM_MB), THREADS.get(kind, DEFAULT_THREADS)


def _proc_mem_available_mb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cgroup_available_mb() -> int | None:
    candidates = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
         Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    )
    for limit_path, used_path in candidates:
        try:
            limit_text = limit_path.read_text().strip()
            if limit_text == "max":
                continue
            limit = int(limit_text)
            used = int(used_path.read_text().strip())
        except (OSError, ValueError):
            continue
        if limit <= 0 or limit > 1 << 50:  # unlimited / nonsense
            continue
        return max(0, (limit - used) // _MIB)
    return None


def memory_available_mb() -> int | None:
    """The smaller of host MemAvailable and the cgroup's remaining limit."""
    values = [value for value in (_proc_mem_available_mb(), _cgroup_available_mb())
              if value is not None]
    return min(values) if values else None


def _config_int(name: str, default: int) -> int:
    from viki import config
    value = getattr(config, name, default)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


class ResourceAdmission:
    """Atomic reservations for the CPU and GPU lanes of one queue directory."""

    def __init__(self, directory, *, headroom_mb=None, cpu_threads=None,
                 gpu_threads=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.headroom_mb = (headroom_mb if headroom_mb is not None else
                            _config_int("OFFLINE_BUDGET_HEADROOM_MB", 4096))
        self.cpu_threads = (cpu_threads if cpu_threads is not None else
                            _config_int("OFFLINE_BUDGET_CPU_THREADS", 12))
        self.gpu_threads = (gpu_threads if gpu_threads is not None else
                            _config_int("OFFLINE_BUDGET_GPU_THREADS", 8))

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
            alive = self._lane_alive(other, hold_own=lane)
            if other == lane:
                # One worker per lane: every other worker ID is a crash left.
                reservations[other] = {k: v for k, v in owners.items()
                                       if k == self._worker_id}
            elif not alive:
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

    def snapshot(self) -> dict:
        with self._lock():
            reservations = self._load()
            ram, threads = self._promised(reservations)
        available = memory_available_mb()
        return {"memory_available_mb": available, "headroom_mb": self.headroom_mb,
                "promised_ram_mb": ram, "promised_threads": threads,
                "cpu_threads": self.cpu_threads, "gpu_threads": self.gpu_threads,
                "reservations": reservations}

    def claim(self, lane: str, worker_id: str, kind: str) -> tuple[bool, str | None]:
        """Reserve hints for one job or return a clear waiting reason."""
        if lane not in _LANE_LOCKS:
            raise ValueError(f"unknown lane {lane!r}")
        ram_mb, threads = job_hint(kind)
        self._worker_id = worker_id
        with self._lock():
            reservations = self._reconcile(self._load(), lane)
            promised_ram, promised_threads = self._promised(reservations)
            thread_cap = self.gpu_threads if lane == "gpu" else self.cpu_threads
            available = memory_available_mb()
            if available is None:
                reason = "memory availability is unknown; not starting blind"
            elif ram_mb > max(0, available - self.headroom_mb) \
                    and not reservations:
                reason = (f"job needs {ram_mb} MB, more than the "
                          f"{max(0, available - self.headroom_mb)} MB available "
                          f"after {self.headroom_mb} MB headroom")
            elif ram_mb > max(0, available - self.headroom_mb - promised_ram):
                reason = (f"job needs {ram_mb} MB but only "
                          f"{max(0, available - self.headroom_mb - promised_ram)} MB "
                          f"are unclaimed; wait for the other lane")
            elif promised_threads + threads > thread_cap:
                reason = (f"job needs {threads} threads but the {lane} lane "
                          f"already promises {promised_threads} of {thread_cap}")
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
