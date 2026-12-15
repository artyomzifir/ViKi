"""CUDA kernels for the optional calibrated mesh renderer (imported lazily)."""
import warp as wp


@wp.kernel
def place_vertices(local: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
                   parents: wp.array(dtype=int), poses: wp.array(dtype=wp.transform),
                   points: wp.array(dtype=wp.vec3), world_normals: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    pose = poses[parents[i]]
    points[i] = wp.transform_point(pose, local[i])
    world_normals[i] = wp.transform_vector(pose, normals[i])


@wp.func
def texture_rgb(texels: wp.array(dtype=wp.vec3), info: wp.vec3i, uv: wp.vec2):
    x = wp.clamp(uv[0], 0.0, 1.0) * float(info[1] - 1)
    y = (1.0 - wp.clamp(uv[1], 0.0, 1.0)) * float(info[2] - 1)
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    x1 = wp.min(x0 + 1, info[1] - 1)
    y1 = wp.min(y0 + 1, info[2] - 1)
    a = x - float(x0)
    b = y - float(y0)
    return ((1.0-a)*(1.0-b)*texels[info[0]+y0*info[1]+x0]
            + a*(1.0-b)*texels[info[0]+y0*info[1]+x1]
            + (1.0-a)*b*texels[info[0]+y1*info[1]+x0]
            + a*b*texels[info[0]+y1*info[1]+x1])


@wp.kernel
def calibrated_rays(mesh: wp.uint64, width: int, height: int,
                    camera_poses: wp.array(dtype=wp.transform), intrinsics: wp.array(dtype=wp.vec4),
                    indices: wp.array(dtype=int), normals: wp.array(dtype=wp.vec3),
                    uv: wp.array(dtype=wp.vec2), materials: wp.array(dtype=int),
                    colours: wp.array(dtype=wp.vec3), unlit: wp.array(dtype=int),
                    tex_info: wp.array(dtype=wp.vec3i), texels: wp.array(dtype=wp.vec3),
                    background_depth: wp.array(dtype=float),
                    rgba: wp.array(dtype=wp.vec4), shadows: wp.array(dtype=float),
                    clipped: wp.array(dtype=int)):
    i = wp.tid()
    camera = i // (width * height)
    pixel = i % (width * height)
    x = pixel % width
    y = pixel // width
    pose = camera_poses[camera]
    k = intrinsics[camera]
    origin = wp.transform_get_translation(pose)
    light = wp.normalize(wp.vec3(-0.35, -0.25, 1.0))
    colour_sum = wp.vec3(0.0)
    alpha = float(0.0)
    clip_count = int(0)
    for sample in range(4):
        sx = float(x) + (float(sample % 2) - 0.5) * 0.5
        sy = float(y) + (float(sample // 2) - 0.5) * 0.5
        local_ray = wp.vec3((sx-k[2])/k[0], (sy-k[3])/k[1], 1.0)
        direction = wp.normalize(wp.transform_vector(pose, local_ray))
        hit = wp.mesh_query_ray(mesh, origin, direction, 100.0)
        if hit.result:
            depth = hit.t / wp.length(local_ray)
            measured = background_depth[i]
            if measured > 0.0 and depth > measured + 0.02:
                clip_count += 1
            else:
                f = hit.face
                # Warp uses weights (u, v, 1-u-v) for vertices (0, 1, 2).
                u = hit.u
                v = hit.v
                w = 1.0-u-v
                n = wp.normalize(u*normals[indices[f*3]] + v*normals[indices[f*3+1]] + w*normals[indices[f*3+2]])
                tex_uv = u*uv[f*3] + v*uv[f*3+1] + w*uv[f*3+2]
                m = materials[f]
                albedo = wp.cw_mul(colours[m], texture_rgb(texels, tex_info[m], tex_uv))
                linear = wp.vec3(wp.pow(albedo[0], 2.2), wp.pow(albedo[1], 2.2), wp.pow(albedo[2], 2.2))
                if unlit[m] == 0:
                    view = -direction
                    if wp.dot(n, view) < 0.0:
                        n = -n
                    diffuse = wp.max(wp.dot(n, light), 0.0)
                    spec = 0.12 * wp.pow(wp.max(wp.dot(n, wp.normalize(view+light)), 0.0), 48.0)
                    linear = linear * (0.45+0.55*diffuse) + wp.vec3(spec)
                colour_sum += wp.vec3(wp.min(linear[0], 1.0), wp.min(linear[1], 1.0), wp.min(linear[2], 1.0))
                alpha += 1.0
    rgba[i] = wp.vec4(colour_sum[0]*0.25, colour_sum[1]*0.25, colour_sum[2]*0.25, alpha*0.25)
    clipped[i] = clip_count
    shadow = float(0.0)
    ray = wp.transform_vector(pose, wp.vec3((float(x)-k[2])/k[0], (float(y)-k[3])/k[1], 1.0))
    if wp.abs(ray[2]) > 1.0e-8:
        t = -origin[2]/ray[2]
        p = origin + ray*t
        if t > 0.0 and wp.abs(p[0]) <= 0.6 and wp.abs(p[1]) <= 0.35:
            measured = background_depth[i]
            if measured <= 0.0 or t <= measured+0.02:
                q = wp.mesh_query_ray(mesh, p+wp.vec3(0.0, 0.0, 0.002), light, 100.0)
                if q.result:
                    shadow = 1.0
    shadows[i] = shadow
