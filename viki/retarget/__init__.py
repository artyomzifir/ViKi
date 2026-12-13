"""
viki.retarget
-------------
Pipeline stage 4: cln.npz -> plan.h5 via whole-trajectory robust IK.
"""

from viki.retarget.adapters import (  # noqa: F401
    CylinderGripperAdapter,
    GripperAdapter,
)
from viki.retarget.grippers import (  # noqa: F401
    DEFAULT_GRIPPER,
    ToolGripperConfig,
    normalize_gripper,
)
from viki.retarget.robots import RobotConfig, normalize_robot  # noqa: F401
from viki.retarget.plans import list_plans, plan_episode, select_plan, validate_plan_id
from viki.retarget.archive import load_archive, write_hdf5_archive
from viki.retarget.run import (  # noqa: F401
    RetargetConfig, config_from_options, retarget_episode, retarget_prerequisite_errors,
)
from viki.retarget.timing import command_velocity_margin, retime_commands  # noqa: F401

__all__ = [
    "list_plans", "plan_episode", "select_plan", "validate_plan_id",
    "load_archive", "write_hdf5_archive",
    "CylinderGripperAdapter",
    "GripperAdapter",
    "DEFAULT_GRIPPER",
    "ToolGripperConfig",
    "normalize_gripper",
    "RobotConfig",
    "normalize_robot",
    "RetargetConfig",
    "config_from_options",
    "retarget_episode", "retarget_shadow_episode",
    "retarget_prerequisite_errors",
    "retime_commands",
    "command_velocity_margin",
]

from viki.retarget.shadow import retarget_shadow_episode
