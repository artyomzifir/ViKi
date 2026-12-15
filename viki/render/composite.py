"""Pure RGB-D alpha composition in a fixed calibrated camera."""
import numpy as np


def sample_uv_texture(texture, uv):
    """Bilinear RGB sampling: OBJ v=0 is the bottom edge of an image."""
    texture = np.asarray(texture, np.float32)[..., :3] / 255.
    height, width = texture.shape[:2]
    uv = np.clip(np.asarray(uv, np.float32), 0, 1)
    x, y = uv[:, 0] * (width - 1), (1 - uv[:, 1]) * (height - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    a, b = (x - x0)[:, None], (y - y0)[:, None]
    return ((1-a)*(1-b)*texture[y0,x0] + a*(1-b)*texture[y0,x1]
            + (1-a)*b*texture[y1,x0] + a*b*texture[y1,x1])


def composite_mesh_layers(background, robot, objects):
    """Compose two rendered premultiplied-linear layers in camera-depth order."""
    base=(np.asarray(background,np.float32)/255.)**2.2
    shadow=np.maximum(robot['shadow'],objects['shadow'])
    base*=1-.22*np.asarray(shadow,np.float32)[...,None]
    ra=np.clip(np.asarray(robot['alpha'],np.float32),0,1)[...,None]
    oa=np.clip(np.asarray(objects['alpha'],np.float32),0,1)[...,None]
    rp=np.asarray(robot['rgb_premultiplied_linear'],np.float32)
    op=np.asarray(objects['rgb_premultiplied_linear'],np.float32)
    uncovered=base*(1-ra)*(1-oa)
    front=op+rp*(1-oa)+uncovered
    back=rp+op*(1-ra)+uncovered
    depth=np.asarray(objects['depth_m'])
    nearer=np.isfinite(depth)&(depth>0)&(depth<robot['depth_m']-.002)
    linear=np.where(nearer[...,None],front,back)
    return np.rint(np.clip(linear,0,1)**(1/2.2)*255).astype(np.uint8)


def composite_camera_layers(background, robot, object_rgb, object_alpha, object_depth):
    base = (np.asarray(background, np.float32) / 255.) ** 2.2
    base *= 1 - .22 * np.asarray(robot['shadow'], np.float32)[..., None]
    colour = (np.asarray(object_rgb, np.float32) / 255.) ** 2.2
    oa = np.clip(np.asarray(object_alpha, np.float32), 0, 1)[..., None]
    ra = np.clip(np.asarray(robot['alpha'], np.float32), 0, 1)[..., None]
    premultiplied = np.asarray(robot['rgb_premultiplied_linear'], np.float32)
    over_background = premultiplied + base * (1 - ra)
    object_front = colour * oa + over_background * (1 - oa)
    robot_front = premultiplied + (colour * oa + base * (1 - oa)) * (1 - ra)
    depth = np.asarray(object_depth)
    nearer = np.isfinite(depth) & (depth > 0) & (depth < robot['depth_m'] - .002)
    linear = np.where(nearer[..., None], object_front, robot_front)
    return np.rint(np.clip(linear, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
