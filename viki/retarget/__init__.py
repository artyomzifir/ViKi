"""
viki.retarget
-------------
Pipeline stage 4: cln.npz -> plan.h5 via whole-trajectory robust IK.
"""

from viki.retarget.adapters import (  # noqa: F401
    CylinderGripperAdapter,
    GripperAdapter,
)
from viki.contracts import ArticulatedRetargetConfig  # noqa: F401
from viki.retarget.articulated_config import (  # noqa: F401
    RetargetMethodInfo,
    config_from_articulated_options,
    list_retarget_methods,
    retarget_method_info,
)
from viki.retarget.grippers import (  # noqa: F401
    DEFAULT_GRIPPER,
    ToolGripperConfig,
    normalize_gripper,
)
from viki.retarget.robots import RobotConfig, normalize_robot  # noqa: F401
from viki.retarget.plans import list_plans, plan_episode, select_plan, validate_plan_id
from viki.retarget.archive import load_archive, write_hdf5_archive
from viki.retarget.articulated import (  # noqa: F401
    articulated_input_preflight,
    retarget_articulated_episode,
)
from viki.retarget.control_archive import (  # noqa: F401
    SHADOW_HAND_WRIST_JOINTS,
    control_plan_archive,
    validate_imported_control,
)
from viki.retarget.import_control import import_control_episode  # noqa: F401
from viki.retarget.run import (  # noqa: F401
    RetargetConfig, config_from_options, retarget_episode, retarget_prerequisite_errors,
)
from viki.retarget.timing import command_velocity_margin, retime_commands  # noqa: F401
from viki.retarget.hand_fit import fit_hand_geometry  # noqa: F401
from viki.retarget.framewise import (  # noqa: F401
    FRAMEWISE_PROFILES,
    SHADOW_FRAMEWISE_V1,
    FramewiseProfile,
    get_framewise_profile,
    solve_framewise_targets,
)
from viki.retarget.refinement import (  # noqa: F401
    CLEARANCE_REFINEMENT_PROFILES,
    SHADOW_CLEARANCE_REFINEMENT_V1,
    ClearanceRefinementProfile,
    get_clearance_refinement_profile,
    refine_clearance_frames,
)
from viki.retarget.validation import (  # noqa: F401
    KINEMATIC_VALIDATION_PROFILES,
    SHADOW_KINEMATIC_VALIDATION_V1,
    KinematicValidationProfile,
    control_fingerprint,
    get_kinematic_validation_profile,
    validate_articulated_commands,
)
from viki.retarget.object_targets import (  # noqa: F401
    OBJECT_LIFT_RELATIVE_V1,
    OBJECT_TARGET_PROFILES,
    ObjectTargetProfile,
    get_object_target_profile,
    object_relative_palm_targets,
)
from viki.retarget.hand_profiles import (  # noqa: F401
    HUMAN_FROM_SHADOW,
    HAND_FIT_PROFILES,
    HandFitProfile,
    SHADOW_SEGMENT_DIRECTIONS_V1,
    get_hand_fit_profile,
)

__all__ = [
    "ArticulatedRetargetConfig",
    "RetargetMethodInfo",
    "config_from_articulated_options",
    "list_retarget_methods",
    "retarget_method_info",
    "list_plans", "plan_episode", "select_plan", "validate_plan_id",
    "load_archive", "write_hdf5_archive",
    "control_plan_archive",
    "validate_imported_control",
    "import_control_episode",
    "SHADOW_HAND_WRIST_JOINTS",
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
    "retarget_articulated_episode",
    "articulated_input_preflight",
    "retarget_prerequisite_errors",
    "retime_commands",
    "command_velocity_margin",
    "fit_hand_geometry",
    "FRAMEWISE_PROFILES",
    "SHADOW_FRAMEWISE_V1",
    "FramewiseProfile",
    "get_framewise_profile",
    "solve_framewise_targets",
    "CLEARANCE_REFINEMENT_PROFILES",
    "SHADOW_CLEARANCE_REFINEMENT_V1",
    "ClearanceRefinementProfile",
    "get_clearance_refinement_profile",
    "refine_clearance_frames",
    "KINEMATIC_VALIDATION_PROFILES",
    "SHADOW_KINEMATIC_VALIDATION_V1",
    "KinematicValidationProfile",
    "control_fingerprint",
    "get_kinematic_validation_profile",
    "validate_articulated_commands",
    "HUMAN_FROM_SHADOW",
    "HAND_FIT_PROFILES",
    "HandFitProfile",
    "SHADOW_SEGMENT_DIRECTIONS_V1",
    "get_hand_fit_profile",
    "ObjectTargetProfile",
    "OBJECT_TARGET_PROFILES",
    "OBJECT_LIFT_RELATIVE_V1",
    "get_object_target_profile",
    "object_relative_palm_targets",
]

from viki.retarget.shadow import retarget_shadow_episode
