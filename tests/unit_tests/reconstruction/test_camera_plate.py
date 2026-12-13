"""Pure-policy tests for the camera plate stage (not executed in this change)."""
import numpy as np
import pytest

from viki.reconstruction import (CameraPlateConfig, PersonMaskRevision,
                                 projected_object_silhouette)


def test_config_requires_explicit_revision_and_rejects_hardcoded_shape():
    with pytest.raises(ValueError):
        CameraPlateConfig(camera_id="", camera_masks_run="run")
    with pytest.raises(ValueError):
        CameraPlateConfig(camera_id="cam", camera_masks_run="")
    with pytest.raises(ValueError):
        CameraPlateConfig(camera_id="cam", camera_masks_run="run", person_mask_dilation_px=4)


def test_supplied_objects_need_meshes_tracks_and_provenance():
    with pytest.raises(ValueError):
        CameraPlateConfig(camera_id="cam", camera_masks_run="run", object_ids=("0",))


def test_additional_revisions_are_unique():
    with pytest.raises(ValueError):
        CameraPlateConfig(camera_id="cam", camera_masks_run="run",
                          additional_person_masks=(PersonMaskRevision("run"),))


def test_projected_silhouette_only_covers_the_projected_object():
    K = np.array([[100., 0, 64], [0, 100., 48], [0, 0, 1]])
    T = np.eye(4)
    vertices = np.array([[-.1, -.1, 1.], [.1, -.1, 1.], [.1, .1, 1.], [-.1, .1, 1.]])
    mask = projected_object_silhouette([vertices], np.eye(4)[None], K, T, (96, 128),
                                       hull_dilation_px=25)
    assert mask.dtype == np.bool_ and mask.shape == (96, 128)
    assert mask[48, 64] and not mask[0, 0]


def test_projected_silhouette_rejects_geometry_behind_the_camera():
    K = np.eye(3)
    behind = np.array([[0., 0., -1.], [.1, 0., -1.], [0., .1, -1.]])
    mask = projected_object_silhouette([behind], np.eye(4)[None], K, np.eye(4), (8, 8))
    assert not mask.any()
