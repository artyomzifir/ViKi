"""Pure array policies for photographic plates and measured background depth.

Two policies were previously inlined in ``scripts/prepare_rig_stack.py`` and
``scripts/prepare_fixed_camera_layers.py``. They now live here as pure
functions over in-memory arrays, with the numeric values in
:class:`viki.contracts.PhotographicPlateConfig`. Nothing here touches the
filesystem, reads camera IDs or writes depth: the caller decides where the
artifacts go.

Both policies are deliberately conservative about evidence:

* the plate is a *photographic* background sampled only where a pixel was
  observed unobstructed in at least one frame; pixels with no such frame are
  holes. Hole pixels are seeded from frame 0 as a legacy fill, not as a
  measurement, and stay marked in the ``holes`` mask.
* measured background depth exists only where several depth samples agree
  temporally and locally. Unknown depth stays ``NaN``; this code never fills,
  inpaints or otherwise invents metric depth.

The public functions are bit-compatible with the previous inline blocks,
including the nan-median L1 medoid (first-minimum ``argmin`` tie-break) and the
3x3 median self-consistency test used for depth.
"""

from __future__ import annotations

import warnings
from typing import Mapping, NamedTuple

import cv2
import numpy as np

from viki.contracts import PhotographicPlateConfig

__all__ = [
    "PlateResult",
    "DepthResult",
    "default_plate_config",
    "temporal_medoid_plate",
    "measured_background_depth",
]

# Frame-rate independent defaults, mirrored in PhotographicPlateConfig. They are
# the values the archived rig/fixed-camera runs used.
DEFAULT_PLATE_CONFIG = PhotographicPlateConfig()


class PlateResult(NamedTuple):
    """``plate`` RGB (H,W,3 uint8), ``holes`` fill mask, ``support`` observed."""

    plate: np.ndarray
    holes: np.ndarray
    support: np.ndarray


class DepthResult(NamedTuple):
    """``depth_m`` float32 (NaN where unknown) and ``valid`` bool mask."""

    depth_m: np.ndarray
    valid: np.ndarray


def default_plate_config() -> PhotographicPlateConfig:
    """Return the frozen default configuration (identical to the old presets)."""
    return DEFAULT_PLATE_CONFIG


def _validate_plate_inputs(rgb, excluded, object_union, config):
    rgb = np.asarray(rgb)
    if rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError("rgb must have shape (T, H, W, 3)")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be uint8, got {rgb.dtype}")
    if min(rgb.shape) == 0:
        raise ValueError("rgb dimensions must be non-zero")
    excluded = np.asarray(excluded)
    if excluded.dtype != np.bool_:
        raise ValueError(f"excluded must be bool, got {excluded.dtype}")
    if excluded.shape != rgb.shape[:3]:
        raise ValueError(
            f"excluded shape {excluded.shape} must match rgb {(rgb.shape[:3])}"
        )
    if object_union is not None:
        object_union = np.asarray(object_union)
        if object_union.dtype != np.bool_:
            raise ValueError(f"object_union must be bool, got {object_union.dtype}")
        if object_union.shape != rgb.shape[1:3]:
            raise ValueError(
                f"object_union shape {object_union.shape} must be {(rgb.shape[1:3])}"
            )
    return rgb, excluded, object_union


def _kernel(size: int, *, name: str) -> np.ndarray:
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
        raise ValueError(f"{name} must be a positive odd integer")
    size = int(size)
    if size <= 0 or size % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {size}")
    return np.ones((size, size), np.uint8)


def temporal_medoid_plate(
    rgb_uint8_T_H_W_3,
    excluded_bool_T_H_W,
    *,
    hole_dilation: int = 9,
    tile_rows: int = 8,
    object_union=None,
    object_shadow_dilation: int = 25,
):
    """Build a photographic background plate from a temporal RGB stack.

    Reconstructed per pixel, in row tiles so a memmapped ``(T, H, W, 3)`` stack
    never has to be copied to float in full:

    1. the temporal nan-median over the *observed* frames of that pixel;
    2. the frame minimising the L1 distance to that median
       (``argmin`` -> lowest frame index wins ties);
    3. ``support`` = the pixel was observed in at least one frame.

    ``holes`` starts as ``~support``. Supplying ``object_union`` additionally
    removes object silhouettes widened by ``object_shadow_dilation`` (contact
    shadows). The combined mask is then dilated by ``hole_dilation`` exactly
    once, in both modes, matching the archived fixed-camera policy. Hole pixels
    take frame 0's colour: a legacy seed, never a measurement.

    Inputs are read-only; the returned arrays are fresh and owned by the caller.

    Returns:
        ``(plate, holes, support)`` with shapes ``(H, W, 3) uint8``,
        ``(H, W) bool`` and ``(H, W) bool``.
    """
    config = PhotographicPlateConfig(
        hole_dilation=hole_dilation,
        tile_rows=tile_rows,
        object_shadow_dilation=object_shadow_dilation,
    )
    return _temporal_medoid_plate(rgb_uint8_T_H_W_3, excluded_bool_T_H_W, object_union, config)


def _temporal_medoid_plate(rgb, excluded, object_union, config: PhotographicPlateConfig):
    rgb, excluded, object_union = _validate_plate_inputs(rgb, excluded, object_union, config)
    height, width = rgb.shape[1:3]
    plate = np.zeros((height, width, 3), np.uint8)
    support = np.zeros((height, width), bool)
    for top in range(0, height, config.tile_rows):
        bottom = min(height, top + config.tile_rows)
        colours = rgb[:, top:bottom]
        valid = ~excluded[:, top:bottom]
        # One tile-wide float promotion, as before; never the whole stack.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sample = np.where(valid[..., None], colours, np.nan)
            median = np.nanmedian(sample, axis=0)
        delta = np.where(valid, np.abs(colours.astype(np.float64) - median).sum(-1), np.inf)
        index = delta.argmin(0)  # first minimum => lowest frame index on ties
        rows, columns = np.indices(index.shape)
        plate[top:bottom] = colours[index, rows, columns]
        support[top:bottom] = valid.any(0)
        del sample, median, delta, index

    holes = ~support
    if object_union is not None:
        shadow = _kernel(config.object_shadow_dilation, name="object_shadow_dilation")
        holes |= cv2.dilate(object_union.astype(np.uint8), shadow) > 0
    holes = cv2.dilate(holes.astype(np.uint8), _kernel(config.hole_dilation, name="hole_dilation")) > 0
    holes = np.asarray(holes, bool)
    plate[holes] = rgb[0][holes]  # legacy seed only; support is unchanged
    return PlateResult(plate, holes, support)


def _validate_depth_inputs(depth, foreground_union, min_samples, config):
    depth = np.asarray(depth)
    if depth.ndim != 3:
        raise ValueError("depth must have shape (T, H, W)")
    if depth.dtype.kind != "f":
        raise ValueError(
            f"depth must be a floating-point metre array, got {depth.dtype}"
        )
    if min(depth.shape) == 0:
        raise ValueError("depth dimensions must be non-zero")
    foreground_union = np.asarray(foreground_union)
    if foreground_union.dtype != np.bool_:
        raise ValueError(f"foreground_union must be bool, got {foreground_union.dtype}")
    if foreground_union.shape != depth.shape[1:]:
        raise ValueError(
            f"foreground_union shape {foreground_union.shape} must be {depth.shape[1:]}"
        )
    finite = np.isfinite(depth)
    if np.any(finite & (depth <= 0)):
        raise ValueError("depth must be positive or NaN; non-positive samples are invalid")
    if np.any(np.isinf(depth)):
        raise ValueError("depth must not contain infinities; use NaN for unknown")
    if isinstance(min_samples, (bool, np.bool_)) or not isinstance(
        min_samples, (int, np.integer)
    ):
        raise ValueError("min_samples must be an integer >= 1")
    if int(min_samples) < 1:
        raise ValueError("min_samples must be an integer >= 1")
    return depth, foreground_union, int(min_samples)


def _camera_pose(camera):
    """Accept a mapping (camera.json row) or an object with ``K``/``T_world_camera``."""
    try:
        if isinstance(camera, Mapping):
            intrinsic, pose = camera["K"], camera["T_world_camera"]
        else:
            intrinsic, pose = camera.K, camera.T_world_camera
    except (KeyError, AttributeError, TypeError) as error:
        raise ValueError("camera must provide 'K' and 'T_world_camera'") from error
    intrinsic = np.asarray(intrinsic, np.float64)
    pose = np.asarray(pose, np.float64)
    if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
        raise ValueError("camera 'K' must be a finite 3x3 matrix")
    if pose.shape != (4, 4) and pose.shape != (3, 4):
        raise ValueError("camera 'T_world_camera' must be 4x4 or 3x4")
    if not np.all(np.isfinite(pose)):
        raise ValueError("camera 'T_world_camera' must be finite")
    return intrinsic, pose


def measured_background_depth(
    depth_T_H_W,
    foreground_union,
    camera,
    *,
    min_samples: int = 2,
    temporal_spread_m: float = .02,
    local_spread_m: float = .01,
    table_bounds=((-0.6, -0.35), (0.6, 0.35)),
    table_z_m: float = 0.,
    table_tolerance_m: float = .02,
):
    """Return only locally/temporally consistent measured background depth.

    A pixel keeps its depth only when all of the following hold:

    * at least ``min_samples`` finite samples, with ``nanmax - nanmin``
      below ``temporal_spread_m``;
    * not in ``foreground_union``;
    * the temporal median is finite and differs from a 3x3 median of the same
      map (with NaNs zeroed for the filter, as before) by less than
      ``local_spread_m``;
    * it projects onto the ``table_z_m`` plane inside ``table_bounds`` and lies
      within ``table_tolerance_m`` of the projection. This last check only
      *removes* pixels: the plane never supplies a depth value.

    Unknown depth stays ``NaN``. The function never fills or completes gaps and
    never invents metric depth, so ``depth_m`` is finite exactly where ``valid``
    is true.

    Args:
        depth_T_H_W: floating-point metre depth samples, positive where known.
        foreground_union: ``(H, W)`` bool, moving people/objects.
        camera: mapping or object holding ``K`` and ``T_world_camera``.

    Returns:
        ``(depth_m, valid)``: float32 ``(H, W)`` and bool ``(H, W)``.
    """
    config = PhotographicPlateConfig(
        min_samples=min_samples,
        temporal_spread_m=temporal_spread_m,
        local_spread_m=local_spread_m,
        table_bounds=table_bounds,
        table_z_m=table_z_m,
        table_tolerance_m=table_tolerance_m,
    )
    return _measured_background_depth(depth_T_H_W, foreground_union, camera, config)


def _measured_background_depth(depth, foreground_union, camera, config: PhotographicPlateConfig):
    depth, foreground_union, min_samples = _validate_depth_inputs(
        depth, foreground_union, config.min_samples, config
    )
    intrinsic, pose = _camera_pose(camera)
    height, width = depth.shape[1:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(depth, axis=0)
        spread = np.nanmax(depth, axis=0) - np.nanmin(depth, axis=0)
    valid = (
        (np.isfinite(depth).sum(0) >= min_samples)
        & (spread < config.temporal_spread_m)
        & ~foreground_union
    )
    local = cv2.medianBlur(np.nan_to_num(median).astype(np.float32), 3)
    valid &= np.isfinite(median) & (np.abs(median - local) < config.local_spread_m)

    rows, columns = np.indices((height, width))
    rays = (
        np.stack((columns, rows, np.ones_like(columns)), -1)
        @ np.linalg.inv(intrinsic).T
        @ pose[:3, :3].T
    )
    # Ray scale that lands on the world-z = table_z_m plane; NaN when the ray
    # has no usable z component. Previously table_z_m was fixed at 0.
    plane = (config.table_z_m - pose[2, 3]) / np.where(
        np.abs(rays[..., 2]) > 1e-8, rays[..., 2], np.nan
    )
    points = pose[:3, 3] + rays * plane[..., None]
    (lower, upper) = config.table_bounds
    table = (
        (plane > 0)
        & (points[..., 0] > lower[0])
        & (points[..., 0] < upper[0])
        & (points[..., 1] > lower[1])
        & (points[..., 1] < upper[1])
    )
    valid[table] = valid[table] & (
        np.abs(median[table] - plane[table]) < config.table_tolerance_m
    )
    measured = np.where(valid, median, np.nan).astype(np.float32)
    return DepthResult(measured, np.asarray(valid, bool))
