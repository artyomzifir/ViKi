"""Scene preparation jobs and versioned composition recipes."""
from viki.synthesis.jobs import SceneJobStore
from viki.synthesis.recipes import save_scene_recipe, list_scene_recipes
from viki.synthesis.motion import scene_plan_motion
from viki.synthesis.photographic import (save_photographic_recipe,
                                          load_photographic_recipe,
                                          list_photographic_recipes,
                                          photographic_recipe_inputs)
from viki.synthesis.photographic_render import (render_photographic_recipe,
                                                photographic_render_inputs,
                                                photographic_render_artifact)

__all__ = ["SceneJobStore", "save_scene_recipe", "list_scene_recipes",
           "save_photographic_recipe", "load_photographic_recipe",
           "list_photographic_recipes",
           "scene_plan_motion", "load_plan_motion", "restore_camera_background",
           "render_camera_robot", "render_camera_objects", "compose_camera_video",
           "encode_action_video", "validate_action_video", "load_visual_geometry",
           "render_photographic_recipe", "photographic_recipe_inputs",
           "photographic_render_inputs", "photographic_render_artifact",
           "collect_visual_inputs"]

from viki.synthesis.meshes import load_visual_geometry, collect_visual_inputs

from viki.synthesis.background import restore_camera_background

from viki.synthesis.motion import load_plan_motion
from viki.synthesis.meshes import load_visual_geometry
from viki.synthesis.robot_layers import render_camera_robot

from viki.synthesis.composite import compose_camera_video
from viki.synthesis.object_layers import render_camera_objects

from viki.synthesis.video import encode_action_video, validate_action_video
