"""
viki.perception
---------------
Video → per-camera 3-D hand skeleton + end-effector pose.

Pipeline stage 2. Consumes recorded RGB-D frames, runs a pluggable hand-pose
backend (:mod:`viki.perception.backends`), lifts detections to 3-D with measured
depth (:mod:`viki.perception.lift`), and derives the wrist pose
(:mod:`viki.perception.end_effector`). Cross-camera fusion happens later, in
:mod:`viki.prepare`.
"""

from viki.contracts import (  # noqa: F401
    EndEffectorPose,
    HandDetection,
    HandGeometryTrack,
    Landmarks3D,
    LM,
    ObjectPoseBatch,
    PreparedFrame,
    SkeletonFrame,
)
from viki.perception.backends import HandPoseBackend, load_backend  # noqa: F401
from viki.perception.profiles import (  # noqa: F401
    HOCAP_MEDIAPIPE_TRI_V1,
    HOCAP_STABLE_FUSED_HAND_V4,
)
from viki.perception.segmentation import LABEL_CODES, SEMANTIC_CLOUD_SCHEMA  # noqa: F401
from viki.perception.profiles import get_profile
from viki.perception.recorded import RecordedSceneReader, inspect_recording
from viki.perception.masks import camera_mask_revision, import_camera_masks  # noqa: F401
from viki.perception.mask_tracking import (  # noqa: F401
    CameraMaskTrackingConfig,
    parse_camera_mask_tracking_config,
    track_camera_masks,
)
from viki.perception.prompts import (  # noqa: F401
    CAMERA_PROMPTS_SCHEMA,
    camera_prompts_revision,
    prompt_frame_metadata,
    prompt_frame_preview,
    read_camera_prompts_seed,
    save_camera_mask_prompts,
    validate_camera_prompts_seed,
)
from viki.perception.object_tracks import (
    inspect_object_tracks,
    load_object_pose_batch,
    load_recorded_object_track,
)
from viki.perception.auto_prompts import (  # noqa: F401
    AutoPromptConfig,
    generate_auto_prompts,
)
from viki.perception.object_model import (  # noqa: F401
    OBJECT_MODEL_SCHEMA,
    ObjectModelConfig,
    build_object_models,
)
from viki.perception.scene import (  # noqa: F401
    ScenePerceptionOpts,
    build_object_models_episode,
    lift_segmented_episode,
    scene_perception_episode,
    segment_episode,
)

__all__ = ["load_fitted_hand_joints",
    "load_hand_geometry", "hand_geometry_from_clean",
    "HandGeometryTrack",
    "load_recorded_object_track", "inspect_object_tracks",
    "load_object_pose_batch", "ObjectPoseBatch",
    "RecordedSceneReader", "extract_episode", "extraction_input_preflight",
    "build_cloud", "cloud_input_preflight", "refine_cln",
    "fit_hand_episode", "fit_hand_input_preflight", "HandFitNoFitError",
    "inspect_recording",
    "import_camera_masks",
    "camera_mask_revision",
    "CameraMaskTrackingConfig",
    "parse_camera_mask_tracking_config",
    "track_camera_masks",
    "CAMERA_PROMPTS_SCHEMA",
    "save_camera_mask_prompts",
    "camera_prompts_revision",
    "read_camera_prompts_seed",
    "validate_camera_prompts_seed",
    "prompt_frame_preview",
    "prompt_frame_metadata",
    "get_profile",
    "LM",
    "PreparedFrame",
    "HandDetection",
    "Landmarks3D",
    "SkeletonFrame",
    "EndEffectorPose",
    "HandPoseBackend",
    "AutoPromptConfig",
    "generate_auto_prompts",
    "ObjectModelConfig",
    "OBJECT_MODEL_SCHEMA",
    "build_object_models",
    "ScenePerceptionOpts",
    "segment_episode",
    "lift_segmented_episode",
    "build_object_models_episode",
    "scene_perception_episode",
    "load_backend",
    "calib_id",
    "voxel_downsample_indices",
    "LABEL_CODES",
    "SEMANTIC_CLOUD_SCHEMA",
    "HOCAP_MEDIAPIPE_TRI_V1",
    "HOCAP_STABLE_FUSED_HAND_V4",
]

from viki.perception.extract import extract_episode, extraction_input_preflight
from viki.perception.cloud import build_cloud, cloud_input_preflight, voxel_downsample_indices
from viki.perception.observations import calib_id
from viki.perception.hand_fit import (
    HandFitNoFitError, fit_hand_episode, fit_hand_input_preflight, refine_cln,
)

from viki.perception.named_hand import load_fitted_hand_joints
from viki.perception.hand_geometry import hand_geometry_from_clean, load_hand_geometry
