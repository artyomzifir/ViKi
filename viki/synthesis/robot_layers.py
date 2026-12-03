"""Calibrated CPU mesh rendering of the exact archived robot assembly."""
from pathlib import Path

import cv2
import numpy as np

from viki.retarget import plan_episode, load_archive
from viki.runs import recording, atomic_json
from viki.render import sample_uv_texture
from .motion import load_plan_motion


def camera_rays(camera, scale=1):
    height, width = camera['height'] * scale, camera['width'] * scale
    K = np.asarray(camera['K'], float).copy()
    K[:2] *= scale
    K[:2, 2] += (scale - 1) / 2
    pose = np.asarray(camera['T_world_camera'], float)
    yy, xx = np.indices((height, width))
    directions = np.stack((xx, yy, np.ones_like(xx)), -1) @ np.linalg.inv(K).T
    directions = directions @ pose[:3, :3].T
    origins = np.broadcast_to(pose[:3, 3], directions.shape)
    return np.concatenate((origins, directions), -1).astype(np.float32)


class MeshLayerRenderer:
    """Rigid textured meshes, calibrated camera depth and optional lighting."""

    def __init__(self, motion, camera, *, models_dir='models', table_bounds=None, mesh_root=None, unlit=False, material_overrides=()):
        import open3d as o3d
        self.o3d = o3d
        self.motion = motion
        self.camera = camera
        self.geometry = []
        self.mesh_inputs = []
        self.light = np.array([-.35, -.25, 1.], np.float32)
        self.light /= np.linalg.norm(self.light)
        self.rays = camera_rays(camera, 2)
        self.shadow_rays = camera_rays(camera)
        self.table_bounds = table_bounds
        self.unlit = unlit
        for visual in motion.robot_visuals:
            if visual.get('mesh_path'):
                root = Path(mesh_root).resolve() if mesh_root else (Path(models_dir) / 'robot_descriptions').resolve()
                path = (root / visual['mesh_path']).resolve()
                if not path.is_relative_to(root):
                    raise ValueError('robot mesh escapes model root')
                model = o3d.io.read_triangle_model(str(path))
                if not model.meshes:
                    raise ValueError(f'empty or unsupported robot mesh: {path}')
                self.mesh_inputs.append(path)
                self.mesh_inputs.extend(path.parent.glob('*.mtl'))
                self.mesh_inputs.extend(p for p in path.parent.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})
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
                self.geometry.append((visual['parent_joint'], vertices.astype(np.float32),
                    normals.astype(np.float32), np.asarray(mesh.triangles, np.uint32), np.asarray(colour, np.float32),
                    np.asarray(mesh.triangle_uvs).reshape(-1,3,2) if mesh.has_triangle_uvs() else None, texture))

    def render(self, index):
        o3d = self.o3d
        poses = np.asarray(self.motion.robot_joint_placements[index])
        vertices, normals, triangles, colours, uv_rows, materials = [], [], [], [], [], []
        offset = 0
        textures = []
        for parent, local, normal, faces, colour, tex_uv, texture in self.geometry:
            if hasattr(self.motion, 'valid') and not self.motion.valid[index, parent]:
                continue
            pose = poses[parent]
            vertices.append(local @ pose[:3, :3].T + pose[:3, 3])
            normals.append(normal @ pose[:3, :3].T)
            triangles.append(faces + offset)
            colours.append(np.broadcast_to(colour, (len(local), 3)))
            uv_rows.append(tex_uv if tex_uv is not None else np.zeros((len(faces),3,2)))
            materials.append(np.full(len(faces),len(textures),np.int32))
            textures.append(texture if tex_uv is not None else None)
            offset += len(local)
        vertices = np.concatenate(vertices).astype(np.float32)
        normals = np.concatenate(normals).astype(np.float32)
        faces = np.concatenate(triangles).astype(np.uint32)
        colours = np.concatenate(colours).astype(np.float32)
        texture_uv = np.concatenate(uv_rows)
        material_ids = np.concatenate(materials)
        scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces))
        hit = scene.cast_rays(o3d.core.Tensor(self.rays))
        z = hit['t_hit'].numpy()
        valid = np.isfinite(z)
        rgb = np.zeros((*z.shape, 3), np.float32)
        ids = hit['primitive_ids'].numpy()[valid]
        uv = hit['primitive_uvs'].numpy()[valid]
        barycentric = np.column_stack((1 - uv.sum(-1), uv))
        triangle = faces[ids]
        normal = (normals[triangle] * barycentric[..., None]).sum(1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        albedo = (colours[triangle] * barycentric[..., None]).sum(1)
        texcoords = (texture_uv[ids] * barycentric[..., None]).sum(1)
        for material_id, texture in enumerate(textures):
            selected = material_ids[ids] == material_id
            if texture is not None and selected.any():
                albedo[selected] *= sample_uv_texture(texture, texcoords[selected])
        direction = -self.rays[..., 3:][valid]
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
        normal *= np.where((normal * direction).sum(-1, keepdims=True) < 0, -1, 1)
        diffuse = np.maximum(normal @ self.light, 0)
        half = direction + self.light
        half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1e-8)
        specular = np.maximum((normal * half).sum(-1), 0) ** 48
        rgb[valid] = albedo ** 2.2 if self.unlit else np.clip(albedo ** 2.2 * (.45 + .55 * diffuse[:, None]) + .12 * specular[:, None], 0, 1)
        height, width = self.camera['height'], self.camera['width']
        alpha = cv2.resize(valid.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
        premultiplied = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        depth = z.reshape(height, 2, width, 2).min(axis=(1, 3))
        shadow = np.zeros((height, width), np.float32)
        if self.table_bounds is not None:
            rays = self.shadow_rays
            t = -rays[..., 2] / np.where(np.abs(rays[..., 5]) > 1e-8, rays[..., 5], np.nan)
            points = rays[..., :3] + rays[..., 3:] * t[..., None]
            low, high = self.table_bounds
            table = (t > 0) & (points[..., :2] >= low).all(-1) & (points[..., :2] <= high).all(-1)
            starts = points[table].copy()
            starts[:, 2] += .002
            sun = np.broadcast_to(self.light, starts.shape)
            cast = scene.cast_rays(o3d.core.Tensor(np.concatenate((starts, sun), -1).astype(np.float32)))
            shadow[table] = np.isfinite(cast['t_hit'].numpy()).astype(np.float32)
            shadow = cv2.GaussianBlur(shadow, (0, 0), 2)
        return {'rgb_premultiplied_linear': premultiplied.astype(np.float16),
                'alpha': alpha.astype(np.float16), 'depth_m': depth.astype(np.float32),
                'shadow': shadow.astype(np.float16)}


RobotLayerRenderer = MeshLayerRenderer


def render_camera_robot(ep, layers_dir, plan_id, *, frames=None, table_bounds=None, report=None):
    import json
    layers_dir = Path(layers_dir)
    source = layers_dir / 'layers.json'
    layers = json.loads(source.read_text())
    motion = load_plan_motion(ep, plan_id, layers['coordinate_frame'])
    selected = plan_episode(ep, motion.plan_run_id, require_current=True)
    material_overrides=set()
    if motion.gripper_model == 'shadow_hand_right':
        with load_archive(selected.plan_h5) as archive:
            config = json.loads(str(archive['config_json']))
            urdf=Path(str(archive['gripper_description']))
        if config.get('assembly_profile') != 'shadow_vendor_ur10_full_wrist_v1':
            raise ValueError('legacy Shadow plan uses the invalid palm-only mount; rerun retarget with the full vendor assembly')
        # Older archives predate the overrideMaterial descriptor. Recover the
        # explicit URDF materials without changing any archived FK placements.
        import xml.etree.ElementTree as ET
        for link in ET.parse(urdf).getroot().findall('link'):
            for index,visual in enumerate(link.findall('visual')):
                if visual.find('material') is not None:
                    material_overrides.add(f'{link.get("name")}_{index}')
    if motion.timestamps_us != layers['timestamps_us']:
        raise ValueError('robot and photographic layers have different clocks')
    indices = list(range(len(motion.q))) if frames is None else list(frames)
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(motion.q) for i in indices):
        raise ValueError('invalid render frame indices')
    renderer = RobotLayerRenderer(motion, layers['camera_calibration'], table_bounds=table_bounds,
                                 material_overrides=material_overrides)
    emit = report or (lambda **_: None)
    with recording(ep, 'synthesis', config={'kind': 'calibrated_robot_layers',
        'plan_run_id': motion.plan_run_id, 'frames': indices,
        'table_bounds': table_bounds, 'supersampling': 2,
        'lighting': 'fixed ambient + directional Lambert/Blinn, screen-softened tabletop shadow'},
        inputs=[source, selected.plan_h5, *renderer.mesh_inputs]) as run:
        run.add_dependency('retarget', motion.plan_run_id)
        (run.directory / 'robot').mkdir()
        for i in indices:
            data = renderer.render(i)
            np.savez_compressed(run.directory / f'robot/{i:06d}.npz', **data)
            if i % 20 == 0 or i == indices[-1]:
                emit(stage='render_robot_layers', frame=i, total=len(motion.q), run_id=run.run_id)
        metadata = {'plan_run_id': motion.plan_run_id, 'camera': layers['camera_calibration'],
            'coordinate_frame': layers['coordinate_frame'], 'source_frames': len(motion.q),
            'frames': indices, 'fps': motion.fps, 'timestamps_us': motion.timestamps_us,
            'tracking_metrics': motion.tracking_metrics, 'solver_status': motion.solver_status,
            'robot_key': motion.robot_key, 'gripper_model': motion.gripper_model,
            'table_proxy': {'z_m': 0., 'bounds': table_bounds},
            'grasp_success': 'unverified', 'synthesis_ready': False}
        np.savez_compressed(run.directory / 'commands.npz', q=np.asarray(motion.q),
            gripper_command=np.asarray(motion.gripper_command), timestamps_us=motion.timestamps_us)
        atomic_json(run.directory / 'robot.json', metadata)
        run.complete([run.directory / 'robot', run.directory / 'robot.json', run.directory / 'commands.npz'],
            metrics={'frames': len(indices), 'source_frames': len(motion.q), 'synthesis_ready': False})
        return {'run_id': run.run_id, 'path': str(run.directory)}
