"""Neutral GPU lease shared by scene stages, scripts and direct SAM 2 calls.

The lease is **reentrant on the same thread** (a GPU stage may dispatch another
GPU stage, e.g. mask tracking inside segmentation) and **exclusive across
different threads and processes**. Cross-process exclusion is an OS ``flock``
on ``SCENE_JOBS_DIR/.gpu-task.lock``; the thread-local depth counter is only
used to make same-thread nesting cheap. Every exit path, including
``BaseException``, drops the depth and releases the OS lock.

The neutral module imports no server code and no reconstruction code.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from functools import wraps
from pathlib import Path
import threading


class GPULease:
    """Thread-reentrant, process-exclusive lease over one lock file.

    One instance must be shared by all callers of a given directory (see
    :func:`gpu_lease`); the thread-local depth lives on the instance.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self._local = threading.local()

    def _depth(self) -> int:
        return getattr(self._local, "depth", 0)

    @contextmanager
    def acquire(self):
        depth = self._depth()
        if depth:
            # Same thread: nested dispatch reuses the already-held OS lock.
            self._local.depth = depth + 1
            try:
                yield self
            finally:
                self._local.depth = depth
            return

        self.directory.mkdir(parents=True, exist_ok=True)
        stream = (self.directory / ".gpu-task.lock").open("a")
        try:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    "another scene GPU task is running; wait for it before starting a CLI job"
                ) from exc
            self._local.depth = 1
            try:
                yield self
            finally:
                self._local.depth = 0
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            stream.close()


_leases: dict[str, GPULease] = {}
_leases_lock = threading.Lock()


def gpu_lease(directory: str | Path) -> GPULease:
    """Return the shared lease instance for ``directory``."""
    key = str(Path(directory).resolve())
    with _leases_lock:
        lease = _leases.get(key)
        if lease is None:
            lease = _leases[key] = GPULease(key)
        return lease


def scene_gpu_lease():
    """The default scene GPU lease at ``SCENE_JOBS_DIR/.gpu-task.lock``."""
    from viki.config import load
    return gpu_lease(load().SCENE_JOBS_DIR).acquire()


def exclusive_scene_gpu(fn):
    """Decorator: run ``fn`` while holding the default scene GPU lease."""
    @wraps(fn)
    def run(*args, **kwargs):
        with scene_gpu_lease():
            return fn(*args, **kwargs)
    return run


__all__ = ["GPULease", "gpu_lease", "scene_gpu_lease", "exclusive_scene_gpu"]
