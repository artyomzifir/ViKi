import numpy as np
from viki.reconstruction.reprojection import project_support,complete_from_support


def test_projection_uses_nearest_measured_surface_and_ignores_behind_camera():
    xyz=np.array([[0,0,2],[0,0,1],[0,0,-1],[100,100,1]],float)
    colours=np.array([[255,0,0],[0,255,0],[0,0,255],[255,255,255]],np.uint8)
    K=np.array([[10,0,2],[0,10,2],[0,0,1]],float)
    z,rgb=project_support(xyz,colours,K,np.eye(4),5,5)
    assert np.isfinite(z).sum()==1 and z[2,2]==1
    np.testing.assert_array_equal(rgb[2,2],[0,255,0])


def test_projection_replaces_generated_rgb_but_never_claims_capture_time_depth():
    data={'rgb':np.full((2,2,3),20,np.uint8),'rgb_weight':np.ones((2,2),np.float32),
          'depth_m':np.array([[1,np.nan],[np.nan,np.nan]],np.float32),
          'depth_valid':np.array([[True,False],[False,False]]),'depth_weight':np.array([[1,0],[0,0]],np.float32),
          'support_kind':np.array([[1,3],[4,3]],np.uint8),'observed_rgb':np.array([[True,False],[True,False]])}
    z=np.array([[2,2],[2,np.nan]],np.float32);rgb=np.full((2,2,3),200,np.uint8)
    result,counts=complete_from_support(data,z,rgb)
    assert result['depth_m'][0,0]==1 and result['depth_m'][1,0]==2
    np.testing.assert_array_equal(result['rgb'][0,0],[20]*3)
    np.testing.assert_array_equal(result['rgb'][0,1],[200]*3)
    np.testing.assert_array_equal(result['rgb'][1,0],[20]*3)
    assert result['support_kind'][0,1]==6 and result['support_kind'][1,0]==6
    assert result['observed_rgb'][1,0] and not result['observed_rgb'][0,1]
    assert np.isnan(data['depth_m'][0,1]) and data['rgb'][0,1,0]==20
    assert counts=={'generated_rgb_replaced':1,'depth_projected':2}
