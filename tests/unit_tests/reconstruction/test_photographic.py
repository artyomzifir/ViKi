import numpy as np
import pytest

from viki.contracts import PhotographicPlateConfig
from viki.reconstruction import measured_background_depth, temporal_medoid_plate


def legacy_plate(rgb, excluded, hole_dilation=9, object_union=None):
    """The pre-refactor inline block, kept verbatim as the reference."""
    count, h, w, _ = rgb.shape
    plate = np.zeros((h, w, 3), np.uint8)
    support = np.zeros((h, w), bool)
    import warnings

    for top in range(0, h, 8):
        bottom = min(h, top + 8)
        valid = ~excluded[:, top:bottom]
        colours = rgb[:, top:bottom]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(np.where(valid[..., None], colours, np.nan), axis=0)
        delta = np.where(valid, np.abs(colours.astype(float) - med).sum(-1), np.inf)
        index = delta.argmin(0)
        yy, xx = np.indices(index.shape)
        plate[top:bottom] = colours[index, yy, xx]
        support[top:bottom] = valid.any(0)
    holes = ~support
    if object_union is not None:
        holes |= np.asarray(__import__('cv2').dilate(object_union.astype(np.uint8), np.ones((25, 25), np.uint8))) > 0
    holes = np.asarray(__import__('cv2').dilate(holes.astype(np.uint8), np.ones((hole_dilation, hole_dilation), np.uint8))) > 0
    plate[holes] = rgb[0][holes]
    return plate, holes, support


def legacy_depth(depth, foreground_union, camera):
    """The pre-refactor depth block, kept verbatim as the reference."""
    import warnings

    import cv2

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(depth, axis=0)
        spread = np.nanmax(depth, axis=0) - np.nanmin(depth, axis=0)
    valid = (np.isfinite(depth).sum(0) >= 2) & (spread < .02) & ~foreground_union
    local = cv2.medianBlur(np.nan_to_num(median).astype(np.float32), 3)
    valid &= np.isfinite(median) & (np.abs(median - local) < .01)
    K = np.asarray(camera['K']); T = np.asarray(camera['T_world_camera'])
    h, w = depth.shape[1:]
    yy, xx = np.indices((h, w))
    rays = np.stack((xx, yy, np.ones_like(xx)), -1) @ np.linalg.inv(K).T @ T[:3, :3].T
    plane = -T[2, 3] / np.where(np.abs(rays[..., 2]) > 1e-8, rays[..., 2], np.nan)
    points = T[:3, 3] + rays * plane[..., None]
    table = (plane > 0) & (np.abs(points[..., 0]) < .6) & (np.abs(points[..., 1]) < .35)
    valid[table] &= np.abs(median[table] - plane[table]) < .02
    return np.where(valid, median, np.nan).astype(np.float32), valid


@pytest.fixture
def camera():
    return {'K': [[30., 0., 16.], [0., 30., 12.], [0., 0., 1.]],
            'T_world_camera': [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., -1.5], [0., 0., 0., 1.]]}


def random_stack(seed=0, frames=7, h=23, w=19, masked=.35):
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, (frames, h, w, 3), np.uint8)
    excluded = rng.random((frames, h, w)) < masked
    return rgb, excluded


def test_matches_legacy_block_exactly():
    rgb, excluded = random_stack()
    plate, holes, support = temporal_medoid_plate(rgb, excluded)
    ref_plate, ref_holes, ref_support = legacy_plate(rgb, excluded)
    assert np.array_equal(plate, ref_plate)
    assert np.array_equal(holes, ref_holes)
    assert np.array_equal(support, ref_support)
    assert plate.dtype == np.uint8 and holes.dtype == np.bool_ and support.dtype == np.bool_


def test_matches_legacy_with_object_shadow_union():
    rgb, excluded = random_stack(seed=3)
    union = np.zeros(rgb.shape[1:3], bool)
    union[5:9, 4:11] = True
    plate, holes, _ = temporal_medoid_plate(rgb, excluded, object_union=union)
    ref_plate, ref_holes, _ = legacy_plate(rgb, excluded, object_union=union)
    assert np.array_equal(plate, ref_plate) and np.array_equal(holes, ref_holes)
    assert holes[union].all()  # silhouette and its 25px shadow halo are holes


def test_hole_expansion_is_applied_once_on_an_unsaturated_canvas(tmp_path):
    # The default 23x19 stack is saturated by the 25px shadow halo + 9px
    # expansion, so once and twice coincide trivially. A 61x57 canvas leaves
    # >30px of margin around a centred 3x3 silhouette, keeping both dilations
    # fully inside the frame, where a second expansion is observable.
    import cv2

    h, w = 61, 57
    rows, cols = np.indices((h, w))
    rgb = np.stack([np.stack([rows * 4, cols * 4, rows + cols], -1).astype(np.uint8)] * 3)
    shadow = np.ones((25, 25), np.uint8)
    expansion = np.ones((9, 9), np.uint8)
    union = np.zeros((h, w), bool)
    union[29:32, 27:30] = True

    def once_and_twice(raw):
        once = cv2.dilate(raw.astype(np.uint8), expansion) > 0
        twice = cv2.dilate(once.astype(np.uint8), expansion) > 0
        assert twice.sum() > once.sum(), "canvas must not saturate"
        return once, twice

    # Mode 1: object_union, no excluded pixels -> holes come from the shadow halo.
    excluded = np.zeros((3, h, w), bool)
    _, holes, support_union = temporal_medoid_plate(rgb, excluded, object_union=union)
    assert support_union.all()
    raw = cv2.dilate(union.astype(np.uint8), shadow) > 0
    once, _ = once_and_twice(raw)
    assert np.array_equal(holes, once)

    # Mode 2: same silhouette carved by exclusion, no object_union.
    excluded = np.zeros((3, h, w), bool)
    excluded[:, 29:32, 27:30] = True
    _, holes_excluded, support = temporal_medoid_plate(rgb, excluded)
    assert (~support).sum() == 9 and not support[29:32, 27:30].any()
    once, _ = once_and_twice(~support)
    assert np.array_equal(holes_excluded, once)

    # The same holds when the stack and mask arrive as memmaps.
    rgb_map = np.memmap(tmp_path / "rgb", mode="w+", dtype=np.uint8, shape=rgb.shape)
    rgb_map[:] = rgb
    excluded_map = np.memmap(tmp_path / "excluded", mode="w+", dtype=bool,
                             shape=(3, h, w))
    excluded_map[:] = False
    _, holes_map, support_map = temporal_medoid_plate(rgb_map, excluded_map,
                                                      object_union=union)
    assert np.array_equal(holes_map, holes)
    assert np.array_equal(support_map, support_union)


def test_tie_breaks_on_lowest_observed_frame():
    rgb = np.zeros((4, 1, 1, 3), np.uint8)
    rgb[:, 0, 0] = [[0, 0, 0], [10, 10, 10], [10, 10, 10], [250, 250, 250]]
    excluded = np.zeros((4, 1, 1), bool)
    plate, holes, support = temporal_medoid_plate(rgb, excluded)
    assert support.all() and not holes.any()
    # nanmedian is 10; frames 1 and 2 tie at L1=0 and the lower index wins.
    assert np.array_equal(plate[0, 0], [10, 10, 10])


def test_all_masked_pixel_is_a_hole_seeded_from_frame_zero():
    rgb = np.zeros((3, 5, 5, 3), np.uint8)
    rgb[0] = [7, 8, 9]
    rgb[1:] = [200, 100, 50]
    excluded = np.ones((3, 5, 5), bool)
    plate, holes, support = temporal_medoid_plate(rgb, excluded)
    assert not support.any() and holes.all()
    # Only frame 0's colour was used, and it is not claimed as support.
    assert np.array_equal(plate, np.broadcast_to(rgb[0], plate.shape))


def test_hole_dilation_and_tile_rows_are_honoured():
    rgb, excluded = random_stack(seed=5, frames=3, h=17, w=13)
    plate_a, holes_a, _ = temporal_medoid_plate(rgb, excluded, hole_dilation=1)
    plate_b, holes_b, _ = temporal_medoid_plate(rgb, excluded, hole_dilation=1, tile_rows=3)
    assert np.array_equal(plate_a, plate_b) and np.array_equal(holes_a, holes_b)
    _, holes_c, support = temporal_medoid_plate(rgb, excluded, hole_dilation=7)
    assert holes_c.sum() >= (~support).sum()
    assert (~support <= holes_c).all()


def test_inputs_are_not_mutated_and_memmap_works(tmp_path):
    rgb, excluded = random_stack(seed=7)
    rgb_copy, excluded_copy = rgb.copy(), excluded.copy()
    rgb_map = np.memmap(tmp_path / 'rgb', mode='w+', dtype=np.uint8, shape=rgb.shape)
    rgb_map[:] = rgb
    excluded_map = np.memmap(tmp_path / 'excluded', mode='w+', dtype=bool, shape=excluded.shape)
    excluded_map[:] = excluded
    plate, holes, support = temporal_medoid_plate(rgb_map, excluded_map)
    assert np.array_equal(rgb_map, rgb_copy) and np.array_equal(excluded_map, excluded_copy)
    ref_plate, ref_holes, _ = legacy_plate(rgb_copy, excluded_copy)
    assert np.array_equal(plate, ref_plate) and np.array_equal(holes, ref_holes)
    assert not isinstance(plate, np.memmap) and not isinstance(holes, np.memmap)


def test_plate_rejects_bad_shapes_and_types():
    rgb, excluded = random_stack(frames=2, h=4, w=4)
    with pytest.raises(ValueError):
        temporal_medoid_plate(rgb.astype(np.float32), excluded)
    with pytest.raises(ValueError):
        temporal_medoid_plate(rgb, excluded.astype(np.uint8))
    with pytest.raises(ValueError):
        temporal_medoid_plate(rgb[..., 0], excluded)
    with pytest.raises(ValueError):
        temporal_medoid_plate(rgb, excluded[:-1])
    with pytest.raises(ValueError):
        temporal_medoid_plate(rgb, excluded, hole_dilation=8)
    with pytest.raises(ValueError):
        temporal_medoid_plate(rgb, excluded, object_union=np.zeros((4, 4), np.uint8))


def test_depth_matches_legacy_block_exactly(camera):
    rng = np.random.default_rng(11)
    depth = np.full((3, 24, 32), 1.5, np.float32)
    depth += rng.normal(0, .002, depth.shape).astype(np.float32)
    depth[0, 10:14, 10:14] = np.nan
    depth[1, 2:6, 2:6] += .05  # temporal outlier
    depth[2, 20:24, 26:32] = np.nan
    foreground = np.zeros((24, 32), bool)
    foreground[16:20, 14:18] = True
    measured, valid = measured_background_depth(depth, foreground, camera)
    ref_depth, ref_valid = legacy_depth(depth, foreground, camera)
    assert np.array_equal(measured, ref_depth, equal_nan=True)
    assert np.array_equal(valid, ref_valid)
    assert measured.dtype == np.float32 and valid.dtype == np.bool_
    assert not valid[foreground].any()
    assert np.isnan(measured[~valid]).all()  # unknown stays unknown


def test_depth_never_invents_metric_depth(camera):
    depth = np.full((2, 8, 8), np.nan, np.float32)
    measured, valid = measured_background_depth(depth, np.zeros((8, 8), bool), camera)
    assert not valid.any() and np.isnan(measured).all()
    # A single sample is below min_samples=2 and must not be promoted.
    depth[0] = 1.2
    measured, valid = measured_background_depth(depth, np.zeros((8, 8), bool), camera)
    assert not valid.any() and np.isnan(measured).all()


def test_depth_temporal_spread_and_min_samples(camera):
    depth = np.zeros((4, 10, 10), np.float32)
    depth[:] = 1.5
    depth[3, :, :] = 1.6
    measured, valid = measured_background_depth(depth, np.zeros((10, 10), bool), camera,
                                                temporal_spread_m=.2)
    # Four samples [1.5, 1.5, 1.5, 1.6] have median 1.5, not 1.525 or 1.55.
    assert valid.all() and np.allclose(measured, 1.5, atol=1e-6)
    measured, valid = measured_background_depth(depth, np.zeros((10, 10), bool), camera)
    assert not valid.any()  # spread .1 exceeds the default .02


def test_depth_rejects_invalid_samples(camera):
    depth = np.full((2, 4, 4), 1.0, np.float32)
    for bad in (0.0, -0.5, np.inf, -np.inf):
        broken = depth.copy()
        broken[0, 0, 0] = bad
        with pytest.raises(ValueError):
            measured_background_depth(broken, np.zeros((4, 4), bool), camera)
    with pytest.raises(ValueError):
        measured_background_depth(depth.astype(np.int32), np.zeros((4, 4), bool), camera)
    with pytest.raises(ValueError):
        measured_background_depth(depth, np.zeros((4, 4), np.uint8), camera)
    with pytest.raises(ValueError):
        measured_background_depth(depth, np.zeros((5, 4), bool), camera)
    with pytest.raises(ValueError):
        measured_background_depth(depth, np.zeros((4, 4), bool), {'K': np.eye(3)})


def test_table_check_only_removes_pixels(camera):
    # Camera at z=+1.5 looking at -z with identity rotation: the z=0 plane is
    # visible, so a wrong measured depth inside the table box is rejected.
    h, w = 24, 32
    depth = np.full((2, h, w), 1.5, np.float32)
    _, valid = measured_background_depth(depth, np.zeros((h, w), bool), camera)
    assert valid.any()
    # Raising the assumed table plane by 0.2 m must only reject pixels, never
    # add any: the plane may remove evidence but never supply depth.
    _, valid_lifted = measured_background_depth(
        depth, np.zeros((h, w), bool), camera, table_z_m=.2)
    assert (valid_lifted <= valid).all() and valid_lifted.sum() < valid.sum()


def test_config_is_frozen_and_strict():
    config = PhotographicPlateConfig()
    assert (config.hole_dilation, config.tile_rows, config.object_shadow_dilation) == (9, 8, 25)
    assert config.min_samples == 2 and config.temporal_spread_m == .02
    assert config.table_bounds == ((-0.6, -0.35), (0.6, 0.35))
    with pytest.raises(Exception):
        config.tile_rows = 4
    for kwargs in ({'hole_dilation': 0}, {'hole_dilation': 4}, {'tile_rows': 0},
                   {'object_shadow_dilation': -1}, {'min_samples': 0},
                   {'temporal_spread_m': 0}, {'local_spread_m': float('nan')},
                   {'table_tolerance_m': -1}, {'table_bounds': ((0, 0), (0, 1))},
                   {'table_z_m': float('inf')}, {'tile_rows': True}):
        with pytest.raises(ValueError):
            PhotographicPlateConfig(**kwargs)
