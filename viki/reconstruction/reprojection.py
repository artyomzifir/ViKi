"""Project measured fit-only static support into unknown training pixels."""
import numpy as np


def project_support(xyz,rgb,K,T_world_camera,height,width):
    points=(np.asarray(xyz)-T_world_camera[:3,3])@T_world_camera[:3,:3]
    valid=np.isfinite(points).all(1)&(points[:,2]>.01)
    indices=np.flatnonzero(valid);p=points[valid]
    uv=np.rint(p[:,:2]/p[:,2:]*np.diag(K)[:2]+K[:2,2]).astype(np.int64)
    inside=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    uv,p,indices=uv[inside],p[inside],indices[inside]
    flat=uv[:,1]*width+uv[:,0]
    # Deterministic nearest-surface winner for every projected pixel.
    order=np.lexsort((indices,p[:,2],flat))
    flat,p,indices=flat[order],p[order],indices[order]
    _,first=np.unique(flat,return_index=True)
    depth=np.full(height*width,np.nan,np.float32);colour=np.zeros((height*width,3),np.uint8)
    depth[flat[first]]=p[first,2];colour[flat[first]]=rgb[indices[first]]
    return depth.reshape(height,width),colour.reshape(height,width,3)


def complete_from_support(data,projected_depth,projected_rgb):
    """Preserve measured RGB/depth; never turn a projection into a GT reference."""
    result=dict(data)
    support=np.isfinite(projected_depth)
    generated=(data['support_kind']==3)&support
    missing=~data['depth_valid']&support
    for name in ('rgb','rgb_weight','depth_m','depth_valid','depth_weight','support_kind'):
        result[name]=data[name].copy()
    result['rgb'][generated]=projected_rgb[generated]
    result['rgb_weight'][generated]=.7
    result['depth_m'][missing]=projected_depth[missing]
    result['depth_valid'][missing]=True;result['depth_weight'][missing]=.7
    result['support_kind'][missing]=6
    # observed_rgb deliberately retains ORIGINAL capture-time colour provenance.
    return result,{'generated_rgb_replaced':int(generated.sum()),'depth_projected':int(missing.sum())}
