"""Recorded RGB-D → durable reconstruction inputs and visual assets."""
from viki.reconstruction.prepare import prepare_scene_inputs, list_reconstructions, reconstruction_artifact, validate_preparation_config
from viki.reconstruction.preview import recorded_preview
from viki.reconstruction.clean import clean_scene_inputs, validate_cleaning_config
from viki.reconstruction.train import train_gaussian_scene, validate_training_config
from viki.reconstruction.objects import (build_scene_objects,validate_object_asset_config,list_object_assets,
                                         object_asset_artifact,load_object_asset_motion)
from viki.reconstruction.background import restore_camera_background, import_camera_background
from viki.reconstruction.photographic import (temporal_medoid_plate, measured_background_depth,
                                              default_plate_config, PlateResult, DepthResult)
from viki.reconstruction.camera_plate import (CameraPlateConfig, CameraPlateResult,
                                             PersonMaskRevision, prepare_camera_plate,
                                             projected_object_silhouette,
                                             validate_camera_plate_config)

__all__ = ["evaluate_gaussian_scene", "list_scene_evaluations", "prepare_scene_inputs", "list_reconstructions", "reconstruction_artifact", "recorded_preview",
           "validate_preparation_config", "clean_scene_inputs", "validate_cleaning_config",
           "train_gaussian_scene", "validate_training_config", "build_scene_objects", "validate_object_asset_config",
           "list_object_assets", "object_asset_artifact", "load_object_asset_motion", "create_restorer", "exclusive_scene_gpu", "scene_gpu_lease",
           "restore_camera_background", "import_camera_background",
           "temporal_medoid_plate", "measured_background_depth", "default_plate_config",
           "PlateResult", "DepthResult",
           "CameraPlateConfig", "CameraPlateResult", "PersonMaskRevision",
           "prepare_camera_plate", "validate_camera_plate_config",
           "recover_compile_lock", "render_gaussian_model",
           "projected_object_silhouette"]

from viki.reconstruction.evaluate import evaluate_gaussian_scene, list_scene_evaluations
from viki.reconstruction.inpainting import create_restorer
from viki.reconstruction.resources import exclusive_scene_gpu, recover_compile_lock, scene_gpu_lease
from viki.reconstruction.surfels import render_gaussian_model
