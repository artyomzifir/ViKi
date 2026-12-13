"""Focused checks for the shared CAD/material loader (not executed here)."""
import numpy as np
import pytest


def test_box_primitive_geometry_and_empty_inputs():
    pytest.importorskip('open3d')
    from viki.synthesis.meshes import load_visual_geometry
    visuals = [{'parent_joint': 3, 'primitive': {'type': 'box', 'size': [2., 4., 6.]},
        'placement': np.eye(4).tolist()}]
    geometry, inputs = load_visual_geometry(visuals)
    assert inputs == []
    parent, vertices, normals, triangles, colour, uv, texture = geometry[0]
    assert parent == 3 and uv is None and texture is None
    assert vertices.dtype == np.float32 and normals.dtype == np.float32
    assert triangles.dtype == np.uint32 and colour.dtype == np.float32
    assert np.allclose(vertices.min(0), [-1., -2., -3.]) and np.allclose(vertices.max(0), [1., 2., 3.])


def test_mesh_root_traversal_and_missing_file_are_rejected(tmp_path):
    pytest.importorskip('open3d')
    from viki.synthesis.meshes import load_visual_geometry
    root = tmp_path / 'root'
    root.mkdir()
    with pytest.raises(ValueError, match='escapes model root'):
        load_visual_geometry([{'parent_joint': 0, 'mesh_path': '../outside.obj',
            'placement': np.eye(4).tolist()}], mesh_root=root)
    with pytest.raises(ValueError, match='missing robot mesh'):
        load_visual_geometry([{'parent_joint': 0, 'mesh_path': 'absent.obj',
            'placement': np.eye(4).tolist()}], mesh_root=root)


def test_unsupported_primitive_kind_is_rejected():
    pytest.importorskip('open3d')
    from viki.synthesis.meshes import load_visual_geometry
    with pytest.raises(ValueError, match='unsupported robot primitive'):
        load_visual_geometry([{'parent_joint': 0, 'primitive': {'type': 'cone'},
            'placement': np.eye(4).tolist()}])
