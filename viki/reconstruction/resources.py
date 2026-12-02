"""Serialize scene GPU work across CLI and persistent worker processes."""
from contextlib import contextmanager
import fcntl
from functools import wraps
from pathlib import Path


def _lock_directory():
    from viki.config import load
    return Path(load().SCENE_JOBS_DIR)


@contextmanager
def scene_gpu_lease():
    root = _lock_directory()
    root.mkdir(parents=True,exist_ok=True)
    with (root/".gpu-task.lock").open("a") as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another scene GPU task is running; wait for it before starting a CLI job") from exc
        yield


def exclusive_scene_gpu(fn):
    @wraps(fn)
    def run(*args,**kwargs):
        with scene_gpu_lease():
            return fn(*args,**kwargs)
    return run


def recover_compile_lock():
    """Caller holds the scene GPU lease. No other managed scene job can compile.

    PyTorch's FileBaton leaves an ownerless file after SIGKILL. Our OS lease
    proves the previous managed task exited before discarding that file.
    """
    from torch.utils.cpp_extension import _get_build_directory
    # gsplat 1.5.3 uses this exact named Torch extension directory.
    directory = Path(_get_build_directory("gsplat_cuda",verbose=False))
    (directory/"lock").unlink(missing_ok=True)
