"""Opt-in exact collision sweeps for CPU-only offline trajectory solving."""
from multiprocessing import get_context,get_all_start_methods
import os
import numpy as np
from .solver import _set_frame,_collision_linearization,_parallel_constraint_margins

_worker=None

def _initialize(base):
    global _worker
    _worker=base


def _linearize_chunk(chunk):
    indices,values=chunk
    output=[]
    for i,q in zip(indices,values):
        _set_frame(_worker,int(i));output.append(_collision_linearization(_worker,q))
    return output


class ParallelCollisionKinematics:
    """Keep identical meshes/pairs/Jacobians, with private Pinocchio state per CPU.

    Opt-in for offline Unix callers without CUDA objects in the solver process.
    The parent owns no persistent pool, so interruption releases every child.
    """
    def __init__(self,base,workers=8):
        if isinstance(workers,bool) or not isinstance(workers,int) or workers<1:raise ValueError('workers must be positive')
        if 'fork' not in get_all_start_methods():raise RuntimeError('parallel collision sweeps require Unix fork')
        self.base=base;self.workers=min(workers,os.cpu_count() or 1)

    def __getattr__(self,name):return getattr(self.base,name)

    def trajectory_collision_linearization(self,trajectory):
        values=np.asarray(trajectory)
        pieces=[part for part in np.array_split(np.arange(len(values)),min(len(values),self.workers*4)) if len(part)]
        with get_context('fork').Pool(processes=min(self.workers,len(values)),initializer=_initialize,initargs=(self.base,)) as pool:
            chunks=pool.map(_linearize_chunk,[(part,values[part]) for part in pieces])
        return [item for chunk in chunks for item in chunk]

    def minimum_trajectory_collision_margin(self,trajectory,frame_indices=None):
        indices=np.arange(len(trajectory)) if frame_indices is None else np.asarray(frame_indices)
        return _parallel_constraint_margins(self.base,np.asarray(trajectory),indices,self.workers)[1]
