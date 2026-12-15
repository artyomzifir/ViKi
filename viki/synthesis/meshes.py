"""Shared CAD, material and primitive loading for robot/object mesh layers.

The parsing here is the exact code that used to live in
:class:`viki.synthesis.robot_layers.MeshLayerRenderer.__init__`. It is shared
because the CUDA (Warp) batch parses the same CAD and must not allocate the
CPU renderer's ray grids just to reach it. Nothing about the resulting
geometry, dtypes, UVs, materials, normal transforms, ordering or mesh-input
list changed in the extraction.
"""
from pathlib import Path

import numpy as np


def collect_visual_inputs(visuals, *, models_dir='models', mesh_root=None):
    """Resolve the mesh files a visual list depends on, without parsing them.

    Same root containment, existence and companion-file rules as
    :func:`load_visual_geometry`, but no Open3D import and no geometry
    allocation.  Used by preflight/recipe pinning on machines without Open3D.
    """
    inputs = set()
    for visual in visuals:
        if not visual.get('mesh_path'):
            continue
        root = Path(mesh_root).resolve() if mesh_root else (Path(models_dir) / 'robot_descriptions').resolve()
        path = (root / visual['mesh_path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('robot mesh escapes model root')
        if not path.is_file():
            raise ValueError(f'missing robot mesh: {path}')
        inputs.add(path)
        inputs.update(path.parent.glob('*.mtl'))
        inputs.update(item for item in path.parent.iterdir()
                      if item.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    return tuple(sorted(inputs))


def load_visual_geometry(visuals, *, models_dir='models', mesh_root=None, material_overrides=()):
    """Parse visuals into renderer geometry tuples plus the exact mesh inputs.

    Returns ``(geometry, mesh_inputs)``. Each geometry entry is
    ``(parent_joint, vertices_f32, normals_f32, triangles_u32, colour_f32,
    triangle_uv_f64_or_None, texture_uint8_or_None)`` with vertices/normals
    already in the layer frame (scale, normal transform and placement applied
    at load time, exactly as before).

    ``mesh_root`` overrides the default ``<models_dir>/robot_descriptions``
    root. Paths resolve under that root and a path escaping it is rejected;
    a missing mesh file is rejected too. ``material_overrides`` holds visual
    names whose URDF material is replaced by ``visual['color']``.
    """
    import open3d as o3d

    geometry = []
    mesh_inputs = []
    for visual in visuals:
        if visual.get('mesh_path'):
            root = Path(mesh_root).resolve() if mesh_root else (Path(models_dir) / 'robot_descriptions').resolve()
            path = (root / visual['mesh_path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('robot mesh escapes model root')
            if not path.is_file():
                raise ValueError(f'missing robot mesh: {path}')
            model = o3d.io.read_triangle_model(str(path))
            if not model.meshes:
                raise ValueError(f'empty or unsupported robot mesh: {path}')
            mesh_inputs.append(path)
            mesh_inputs.extend(path.parent.glob('*.mtl'))
            mesh_inputs.extend(p for p in path.parent.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})
            pieces = []
            for part in model.meshes:
                material = model.materials[part.material_idx]
                texture = np.asarray(material.albedo_img) if material.albedo_img is not None else None
                colour=material.base_color[:3]
                if visual.get('override_material') or visual.get('name') in material_overrides:
                    colour=visual['color'][:3]
                    texture=None
                pieces.append((part.mesh, colour, texture))
        else:
            primitive = visual['primitive']
            kind = primitive['type']
            if kind == 'box':
                mesh = o3d.geometry.TriangleMesh.create_box(*primitive['size'])
                mesh.translate(-np.asarray(primitive['size']) / 2)
            elif kind == 'cylinder':
                mesh = o3d.geometry.TriangleMesh.create_cylinder(primitive['radius'], primitive['length'])
            elif kind == 'sphere':
                mesh = o3d.geometry.TriangleMesh.create_sphere(primitive['radius'])
            else:
                raise ValueError(f'unsupported robot primitive: {kind}')
            pieces = [(mesh, visual.get('color', [.7, .7, .7, 1])[:3], None)]
        placement = np.asarray(visual['placement'], float)
        scale = np.asarray(visual.get('scale', [1, 1, 1]), float)
        for mesh, colour, texture in pieces:
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
            vertices = (np.asarray(mesh.vertices) * scale) @ placement[:3, :3].T + placement[:3, 3]
            normals = (np.asarray(mesh.vertex_normals) / scale) @ placement[:3, :3].T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
            geometry.append((visual['parent_joint'], vertices.astype(np.float32),
                normals.astype(np.float32), np.asarray(mesh.triangles, np.uint32), np.asarray(colour, np.float32),
                np.asarray(mesh.triangle_uvs).reshape(-1,3,2) if mesh.has_triangle_uvs() else None, texture))
    return geometry, mesh_inputs
