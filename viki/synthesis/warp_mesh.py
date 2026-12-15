"""Optional CUDA-only multi-camera ray tracing of rigid textured meshes."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def _transforms(matrices):
    matrices = np.asarray(matrices)
    return np.concatenate((matrices[..., :3, 3],
        Rotation.from_matrix(matrices[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(*matrices.shape[:-2], 4)), -1).astype(np.float32)


class CudaRigRenderer:
    """One shared CUDA BVH for robot and objects; no CPU rendering fallback.

    Geometry entries are (parent, vertices, normals, triangles, colour, UV,
    texture, unlit). CPU mesh parsing and final image I/O remain ordinary host
    work; transforms, visibility, texture sampling and shading execute on CUDA.
    """

    def __init__(self, geometry, cameras, backgrounds, background_depth):
        import warp as wp
        from . import warp_kernels as kernels
        wp.init()
        device = wp.get_device('cuda:0')
        if not device.is_cuda:
            raise RuntimeError('CUDA is required; CPU rendering fallback is disabled')
        self.wp, self.kernels, self.device = wp, kernels, device
        sizes = {(c['width'], c['height']) for c in cameras}
        if len(sizes) != 1:
            raise ValueError('rig batch cameras must share image dimensions')
        self.width, self.height = sizes.pop()
        self.count = len(cameras)
        self.backgrounds = (np.asarray(backgrounds, np.float32)/255)**2.2
        if self.backgrounds.shape != (self.count, self.height, self.width, 3):
            raise ValueError('background shapes differ from camera dimensions')
        if np.asarray(background_depth).shape != self.backgrounds.shape[:-1]:
            raise ValueError('background depth dimensions differ')
        local, normal, parent, faces, uv, material = [], [], [], [], [], []
        colours, kinds, texels, info = [], [], [], []
        offset, tex_offset = 0, 0
        for m, (joint, vertices, normals, triangles, colour, tex_uv, texture, unlit) in enumerate(geometry):
            local.append(vertices); normal.append(normals)
            parent.append(np.full(len(vertices), joint, np.int32))
            faces.append(triangles.astype(np.int32)+offset)
            uv.append(tex_uv if tex_uv is not None else np.zeros((len(triangles), 3, 2)))
            material.append(np.full(len(triangles), m, np.int32))
            colours.append(colour); kinds.append(int(unlit))
            texture = np.ones((1, 1, 3), np.float32) if texture is None or tex_uv is None else np.asarray(texture, np.float32)[..., :3]/255
            h, w = texture.shape[:2]
            texels.append(texture.reshape(-1, 3)); info.append([tex_offset, w, h])
            tex_offset += h*w; offset += len(vertices)
        if not local:
            raise ValueError('no mesh geometry supplied')
        def array(value, dtype):
            return wp.array(np.asarray(value), dtype=dtype, device=device)
        self.local = array(np.concatenate(local), wp.vec3)
        self.normals = array(np.concatenate(normal), wp.vec3)
        self.parents = array(np.concatenate(parent), int)
        self.indices = array(np.concatenate(faces).ravel(), int)
        self.uv = array(np.concatenate(uv).reshape(-1, 2), wp.vec2)
        self.material = array(np.concatenate(material), int)
        self.colours = array(colours, wp.vec3)
        self.kinds = array(kinds, int)
        self.tex_info = array(info, wp.vec3i)
        self.texels = array(np.concatenate(texels), wp.vec3)
        self.points = wp.zeros(offset, dtype=wp.vec3, device=device)
        self.world_normals = wp.zeros_like(self.points)
        self.poses = wp.zeros(int(np.concatenate(parent).max())+1, dtype=wp.transform, device=device)
        self.cameras = array(_transforms([c['T_world_camera'] for c in cameras]), wp.transform)
        self.intrinsics = array([[c['K'][0][0], c['K'][1][1], c['K'][0][2], c['K'][1][2]] for c in cameras], wp.vec4)
        self.depth = array(np.nan_to_num(background_depth, nan=-1).ravel().astype(np.float32), float)
        # Build the BVH only after the first real placement. Building it on
        # zero-filled vertices produces a degenerate hierarchy even after refit.
        self.mesh = None
        pixels = self.count*self.width*self.height
        self.rgba = wp.empty(pixels, dtype=wp.vec4, device=device)
        self.shadows = wp.empty(pixels, dtype=float, device=device)
        self.clipped = wp.empty(pixels, dtype=int, device=device)
        self.metadata = {'backend': 'nvidia_warp_cuda_ray_tracing', 'version': wp.__version__,
            'device': str(device), 'gpu_name': device.name, 'cpu_render_fallback': False,
            'triangles': self.indices.size//3, 'supersampling': 2,
            'table_shadow_proxy': {'z_m': 0, 'bounds': [[-.6, -.35], [.6, .35]]},
            'background_depth_occlusion_tolerance_m': .02}

    def render(self, poses):
        wp, k = self.wp, self.kernels
        poses = np.asarray(poses)
        if len(poses) != self.poses.size or not np.isfinite(poses).all():
            raise ValueError('invalid rigid mesh placements')
        self.poses.assign(_transforms(poses))
        wp.launch(k.place_vertices, self.local.size,
            inputs=[self.local, self.normals, self.parents, self.poses, self.points, self.world_normals], device=self.device)
        if self.mesh is None:
            self.mesh = wp.Mesh(points=self.points, indices=self.indices, support_winding_number=False)
        else:
            self.mesh.refit()
        wp.launch(k.calibrated_rays, self.rgba.size,
            inputs=[self.mesh.id, self.width, self.height, self.cameras, self.intrinsics,
                self.indices, self.world_normals, self.uv, self.material, self.colours, self.kinds,
                self.tex_info, self.texels, self.depth, self.rgba, self.shadows, self.clipped], device=self.device)
        shape = (self.count, self.height, self.width)
        rgba = self.rgba.numpy().reshape(*shape, 4)
        shadows = self.shadows.numpy().reshape(shape)
        for i in range(self.count):
            shadows[i] = cv2.GaussianBlur(shadows[i], (0, 0), 2)
        linear = rgba[..., :3] + self.backgrounds*(1-rgba[..., 3:])*(1-.22*shadows[..., None])
        rgb = np.rint(np.clip(linear, 0, 1)**(1/2.2)*255).astype(np.uint8)
        clipped = self.clipped.numpy().reshape(shape).sum((1, 2))
        visible = rgba[..., 3].sum((1, 2))
        return rgb, {'clipped_supersamples': clipped.tolist(), 'visible_pixel_area': visible.tolist()}
