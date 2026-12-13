"""
viki.prepare
------------
Pipeline stage 3: rec.npz -> cln.npz.

Fuse per-camera landmark trajectories onto a common time grid
(:mod:`viki.prepare.fuse`), fill gaps (:mod:`viki.prepare.interpolate`), smooth
(:mod:`viki.dsp`), derive the end-effector pose and gripper state, and — when an
object-pose track is available — the object-relative form
(:mod:`viki.prepare.represent`).
"""

from viki.prepare.run import (  # noqa: F401
    PreparationPipeline, estimate_fps, prepare_episode, prepare_input_preflight,
)
from viki.prepare.represent import object_relative  # noqa: F401

__all__ = ["prepare_episode", "prepare_input_preflight", "PreparationPipeline",
           "estimate_fps", "object_relative"]
