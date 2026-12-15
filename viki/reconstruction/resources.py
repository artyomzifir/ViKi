"""Public compatibility surface for the neutral GPU lease.

The implementation moved unchanged to :mod:`viki.resources` so direct SAM 2
call sites and scripts share one reentrant, process-exclusive lease. Old
imports ``viki.reconstruction.resources.{scene_gpu_lease, exclusive_scene_gpu,
recover_compile_lock}`` keep working.
"""
from pathlib import Path

from viki.resources import GPULease, exclusive_scene_gpu, gpu_lease, scene_gpu_lease


def recover_compile_lock():
    """Caller holds the scene GPU lease. No other managed scene job can compile.

    PyTorch's FileBaton leaves an ownerless file after SIGKILL. Our OS lease
    proves the previous managed task exited before discarding that file.
    """
    from torch.utils.cpp_extension import _get_build_directory
    # gsplat 1.5.3 uses this exact named Torch extension directory.
    directory = Path(_get_build_directory("gsplat_cuda",verbose=False))
    (directory/"lock").unlink(missing_ok=True)


__all__ = ["GPULease", "gpu_lease", "scene_gpu_lease", "exclusive_scene_gpu",
           "recover_compile_lock"]
