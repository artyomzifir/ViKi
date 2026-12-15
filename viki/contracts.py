"""
viki.contracts
--------------
The single shared module between pipeline stages: every DTO, enum, Protocol,
and file-artifact schema constant lives here.

Rule of the refactor: a stage imports from ``viki.contracts`` and from the
public ``__init__`` of a neighbouring stage — never from another stage's
internal modules. This module depends only on numpy/cv2; nothing from
``viki.*`` may be imported here.

Artifact chain (see ``Episode``)::

    episodes/<id>/raw/      raw synced RGB-D  (cameras.record)
        -> rec.npz          per-camera hand landmark trajectories  (perception.extract)
        -> cln.npz          fused + smoothed wrist trajectory + EE pose  (prepare.run)
        -> plan.h5          synthesised robot joint trajectory  (retarget.run)
        -> replay.h5        optional dry-run plan copies       (replay.run)
    datasets/<name>/        LeRobot dataset  (export.run)  [stub]
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Optional, Protocol, Tuple, runtime_checkable

import numpy as np

# ─────────────────────────────── aliases ────────────────────────────────

Hand = Literal["left", "right"]
Outcome = Literal["good", "bad", "unrated"]
Verdict = Literal["pass", "reject", "dry-run", "unverified"]

_INT64_MAX = int(np.iinfo(np.int64).max)

# Repository/workspace root derived from this module, not from the process CWD.
# In the Docker image the tracked tree is mounted at /app, so this is /app.
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def normalize_workspace_path(value, *, name: str = "path") -> str:
    """Return a workspace-relative path as an absolute normalised string.

    Relative paths resolve against :data:`WORKSPACE_ROOT` so CLI and HTTP see
    the same location regardless of the caller's working directory. This is a
    lexical operation: it neither reads nor writes the filesystem.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    path = Path(value)
    if not path.is_absolute():
        path = WORKSPACE_ROOT / path
    return os.path.normpath(str(path))


def _finite_float(value, *, name: str) -> float:
    """Coerce a real scalar to a finite float, rejecting bools and strings."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number, not {type(value).__name__}")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _finite_tuple(value, *, name: str, length: int) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
        raise ValueError(f"{name} must be a sequence of {length} finite numbers")
    items = tuple(value)
    if len(items) != length:
        raise ValueError(f"{name} must contain exactly {length} numbers")
    return tuple(
        _finite_float(item, name=f"{name}[{index}]") for index, item in enumerate(items)
    )


def _nonempty_str(value, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def strict_int64_vector(values, *, name: str = "values") -> np.ndarray:
    """Return an immutable int64 copy, rejecting bools and fractional input.

    Integer dtypes are converted without loss; unsigned values above
    ``int64`` are rejected. Booleans, floats, complex values, strings and
    object arrays are rejected rather than silently truncated.
    """
    if not isinstance(values, np.ndarray):
        # Inspect Python sequences before coercion: ``np.asarray([False, 1])``
        # promotes the boolean to an integer, hiding the contract violation.
        try:
            items = list(values)
        except TypeError:
            items = None
        if items is not None:
            if any(isinstance(item, (bool, np.bool_)) for item in items):
                raise ValueError(f"{name} must contain integers, not booleans")
            values = items
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    kind = arr.dtype.kind
    if kind == "b":
        raise ValueError(f"{name} must contain integers, not booleans")
    if kind in "fc":
        raise ValueError(f"{name} must contain integers, not floating point")
    if kind not in "iu":
        raise ValueError(f"{name} must contain integers, not {arr.dtype}")
    if kind == "u" and int(arr.max()) > _INT64_MAX:
        raise ValueError(f"{name} does not fit int64")
    out = np.array(arr, dtype=np.int64, copy=True)
    out.setflags(write=False)
    return out


def validate_command_timeline(
    source_timestamps_us,
    action_timestamps_us,
    source_frame_indices,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate source→action timing correspondence for multi-joint commands.

    The three vectors must be non-empty, aligned, strictly increasing and
    exactly integral. Frame indices are additionally non-negative. Returned
    arrays are immutable copies, so callers cannot mutate the DTO inputs.
    """
    source = strict_int64_vector(source_timestamps_us, name="source_timestamps_us")
    action = strict_int64_vector(action_timestamps_us, name="action_timestamps_us")
    frames = strict_int64_vector(source_frame_indices, name="source_frame_indices")
    if not (source.shape == action.shape == frames.shape):
        raise ValueError("timeline arrays must be aligned and non-empty")
    # Compare adjacent values directly. ``np.diff`` overflows on a descending
    # pair such as [int64.max, int64.min] and would then report it as
    # increasing; the comparison below is exact for the full int64 range.
    if np.any(source[1:] <= source[:-1]):
        raise ValueError("source timestamps must be strictly increasing")
    if np.any(action[1:] <= action[:-1]):
        raise ValueError("action timestamps must be strictly increasing")
    if np.any(frames < 0):
        raise ValueError("source frame indices must be non-negative")
    if np.any(frames[1:] <= frames[:-1]):
        raise ValueError("source frame indices must be strictly increasing")
    return source, action, frames


@dataclass(frozen=True)
class CommandTimeline:
    """Explicit source recording clock and the action clock used by commands.

    ``source_timestamps_us`` is the recording clock; ``action_timestamps_us``
    is the (possibly retimed) command execution clock. ``source_frame_indices``
    maps every command row back to its recording frame. Retiming changes the
    action times only: source timestamps and frame indices are preserved. All
    arrays are int64 microseconds or integer frame indices, strictly increasing
    and immutable after construction.
    """

    source_timestamps_us: np.ndarray
    action_timestamps_us: np.ndarray
    source_frame_indices: np.ndarray

    def __post_init__(self) -> None:
        source, action, frames = validate_command_timeline(
            self.source_timestamps_us,
            self.action_timestamps_us,
            self.source_frame_indices,
        )
        object.__setattr__(self, "source_timestamps_us", source)
        object.__setattr__(self, "action_timestamps_us", action)
        object.__setattr__(self, "source_frame_indices", frames)


@dataclass(frozen=True)
class RecordedRGBD:
    """Rectified OpenCV camera observation; depth is optical-axis z in metres.

    Missing measurements stay NaN, never zero-distance surfaces. T_world_camera
    places this colour camera in the recording's named world frame.
    """

    camera_id: str
    frame_index: int
    timestamp_us: int
    rgb: np.ndarray
    depth_m: np.ndarray
    depth_valid: np.ndarray
    K: np.ndarray
    T_world_camera: np.ndarray
    coordinate_frame: str
    registration: str


@dataclass(frozen=True)
class FittedHandJointTrack:
    """Named scalar human joints; array columns follow joint_names explicitly."""
    timestamps_us: np.ndarray
    joint_names: tuple[str, ...]
    joint_angles: np.ndarray
    provenance: dict


@dataclass(frozen=True)
class HandGeometryTrack:
    """Fitted articulated-hand landmarks in the neutral wrist palm frame.

    ``joints_palm_m`` holds the 21 :class:`LM` landmarks in MediaPipe index
    order. Each row is forward kinematics of the stored fitted configuration
    with the free-flyer wrist translated to the origin (``q[:3] = 0``) and its
    quaternion set to identity (``q[3:7] = [0, 0, 0, 1]``), so the arrays are
    the exact neutralised geometry used by the articulated experiments, not a
    re-derived inverse-world transform. ``palm_positions_world`` and
    ``palm_rotations_world`` are the fitted wrist pose in the recording's named
    ``coordinate_frame``. Numeric rows flagged ``valid`` must be finite;
    invalid rows may contain NaN padding.
    """

    timestamps_us: np.ndarray
    joint_names: tuple[str, ...]
    joints_palm_m: np.ndarray
    palm_positions_world: np.ndarray
    palm_rotations_world: np.ndarray
    valid: np.ndarray
    coordinate_frame: str
    provenance: dict

    def __post_init__(self) -> None:
        times = strict_int64_vector(self.timestamps_us, name="timestamps_us")
        times.setflags(write=False)
        count = int(times.shape[0])
        if count > 1:
            # Adjacent comparison, never np.diff: subtraction can overflow int64
            # for a strictly increasing pair such as (int64.min, int64.max).
            if np.any(times[1:] <= times[:-1]):
                raise ValueError("timestamps_us must be strictly increasing integers")
            if int(times[-1]) - int(times[0]) > _INT64_MAX:
                raise ValueError("timestamps_us span overflows int64 microseconds")

        names = tuple(self.joint_names)
        expected = tuple(lm.name for lm in LM)
        if names != expected:
            raise ValueError(
                "joint_names must follow LM index order and name all 21 landmarks"
            )

        valid = np.asarray(self.valid)
        if valid.shape != (count,):
            raise ValueError("valid must be one-dimensional and aligned with timestamps_us")
        if valid.dtype.kind not in "biu":
            raise ValueError("valid must be boolean")
        if valid.dtype.kind in "iu" and not np.isin(valid, (0, 1)).all():
            raise ValueError("valid integers must be 0 or 1")
        valid = np.array(valid, dtype=bool, copy=True)
        valid.setflags(write=False)

        def numeric(values, shape, name: str) -> np.ndarray:
            arr = np.array(values, dtype=float, copy=True)
            if arr.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
            if valid.any() and not np.isfinite(arr[valid]).all():
                raise ValueError(f"{name} must be finite on valid rows")
            arr.setflags(write=False)
            return arr

        joints = numeric(self.joints_palm_m, (count, HAND_LM_COUNT, 3), "joints_palm_m")
        positions = numeric(self.palm_positions_world, (count, 3), "palm_positions_world")
        rotations = numeric(
            self.palm_rotations_world, (count, 3, 3), "palm_rotations_world",
        )
        if valid.any():
            matrices = rotations[valid]
            gram = matrices @ np.transpose(matrices, (0, 2, 1))
            if not np.allclose(gram, np.eye(3), atol=1e-5, rtol=0):
                raise ValueError(
                    "palm_rotations_world must be proper rotations on valid rows"
                )
            determinants = np.linalg.det(matrices)
            if not np.all(np.abs(determinants - 1.0) <= 1e-5):
                raise ValueError(
                    "palm_rotations_world must be proper rotations on valid rows"
                )

        frame = self.coordinate_frame
        if not isinstance(frame, str) or not frame.strip():
            raise ValueError("coordinate_frame must be a non-empty string")
        if not isinstance(self.provenance, dict):
            raise ValueError("provenance must be a dict")

        object.__setattr__(self, "timestamps_us", times)
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "joints_palm_m", joints)
        object.__setattr__(self, "palm_positions_world", positions)
        object.__setattr__(self, "palm_rotations_world", rotations)
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "provenance", dict(self.provenance))


@dataclass(frozen=True)
class ScenePreparationConfig:
    """Bounded sampling for reconstruction inputs, independent of live SDKs."""

    max_frames: int = 24  # 0 means every recorded frame
    max_width: int = 640
    point_stride: int = 4
    voxel_m: float = 0.01
    max_points: int = 150000
    cameras: tuple[str, ...] = ()
    seed_every: int = 1


@dataclass(frozen=True)
class SceneCleaningConfig:
    person_threshold: float = 0.35
    motion_depth_m: float = 0.03
    dilate_px: int = 3
    generated_rgb_weight: float = 0.05
    model_dir: str = "models/reconstruction"
    inpaint_backend: str = "lama"
    object_run_id: str | None = None
    person_backend: str = "deeplab"
    semantic_objects: bool = True
    seed_max_points: int = 150000
    seed_every: int = 1


@dataclass(frozen=True)
class PhotographicPlateConfig:
    """Frozen numeric policy for photographic plates and measured depth.

    Values are the ones the archived rig / fixed-camera runs used, so a
    default-constructed config reproduces those artifacts exactly. Validation
    is strict: kernels must be positive odd sizes, thresholds finite and
    positive, and the table box must be a non-empty lower/upper pair. No
    camera identifiers are stored here — camera intrinsics/extrinsics are an
    argument of the consuming function.
    """

    hole_dilation: int = 9
    tile_rows: int = 8
    object_shadow_dilation: int = 25
    min_samples: int = 2
    temporal_spread_m: float = .02
    local_spread_m: float = .01
    table_bounds: tuple[tuple[float, float], tuple[float, float]] = (
        (-0.6, -0.35),
        (0.6, 0.35),
    )
    table_z_m: float = 0.
    table_tolerance_m: float = .02

    def __post_init__(self) -> None:
        for name in ("hole_dilation", "object_shadow_dilation"):
            size = getattr(self, name)
            if isinstance(size, (bool, np.bool_)) or not isinstance(
                size, (int, np.integer)
            ):
                raise ValueError(f"{name} must be a positive odd integer")
            size = int(size)
            if size <= 0 or size % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer")
            object.__setattr__(self, name, size)

        rows = self.tile_rows
        if isinstance(rows, (bool, np.bool_)) or not isinstance(rows, (int, np.integer)):
            raise ValueError("tile_rows must be a positive integer")
        if int(rows) < 1:
            raise ValueError("tile_rows must be a positive integer")
        object.__setattr__(self, "tile_rows", int(rows))

        samples = self.min_samples
        if isinstance(samples, (bool, np.bool_)) or not isinstance(
            samples, (int, np.integer)
        ):
            raise ValueError("min_samples must be an integer >= 1")
        if int(samples) < 1:
            raise ValueError("min_samples must be an integer >= 1")
        object.__setattr__(self, "min_samples", int(samples))

        for name in ("temporal_spread_m", "local_spread_m", "table_tolerance_m"):
            value = _finite_float(getattr(self, name), name=name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "table_z_m", _finite_float(self.table_z_m, name="table_z_m"))

        bounds = self.table_bounds
        if isinstance(bounds, (str, bytes)) or not hasattr(bounds, "__len__") or len(bounds) != 2:
            raise ValueError("table_bounds must be ((x_min, y_min), (x_max, y_max))")
        corners = tuple(
            _finite_tuple(corner, name=f"table_bounds[{index}]", length=2)
            for index, corner in enumerate(bounds)
        )
        if not (corners[0][0] < corners[1][0] and corners[0][1] < corners[1][1]):
            raise ValueError("table_bounds lower corner must be below the upper corner")
        object.__setattr__(self, "table_bounds", corners)


@dataclass(frozen=True)
class ObjectAssetConfig:
    object_id: int | None = None
    support_distance_m: float = .008
    voxel_m: float = .0015
    min_confidence: float = .5
    min_frame_support: int = 2
    max_points: int = 100000
    max_edge_m: float = .012


ARTICULATED_RETARGET_METHODS = (
    "shadow-verified-continuation-v1",
    "shadow-anatomical-object-v1",
)
ARTICULATED_PREFIX_METHOD = ARTICULATED_RETARGET_METHODS[0]
ARTICULATED_PREFIX_FREE_METHOD = ARTICULATED_RETARGET_METHODS[1]


@dataclass(frozen=True)
class ArticulatedRetargetConfig:
    """Immutable, pre-solve configuration for an articulated retarget method.

    The DTO validates names, shapes, finite numbers and the method/prefix
    invariants in ``__post_init__``. Relative file paths are normalised against
    :data:`WORKSPACE_ROOT`; construction performs no filesystem writes and
    imports no SDK or GPU library. Numerical weights and clearance thresholds
    are deliberately absent: they stay code-owned by the selected method.
    """

    method: str
    assembly_urdf: str
    fitting_urdf: str
    base_position: tuple[float, float, float]
    base_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    object_tracks_path: str | None = None
    object_ids: tuple[str, ...] = ()
    object_pose_provenance: str | None = None
    min_object_confidence: float = .5
    prefix_control: str | None = None
    prefix_report: str | None = None
    prefix_sha256: str | None = None
    prefix_source_sha256: str | None = None
    initial_q: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        method = _nonempty_str(self.method, name="method").strip()
        if method not in ARTICULATED_RETARGET_METHODS:
            raise ValueError(
                f"method must be one of {ARTICULATED_RETARGET_METHODS}, got {method!r}"
            )
        object.__setattr__(self, "method", method)

        object.__setattr__(
            self,
            "assembly_urdf",
            normalize_workspace_path(self.assembly_urdf, name="assembly_urdf"),
        )
        object.__setattr__(
            self,
            "fitting_urdf",
            normalize_workspace_path(self.fitting_urdf, name="fitting_urdf"),
        )
        object.__setattr__(
            self,
            "base_position",
            _finite_tuple(self.base_position, name="base_position", length=3),
        )
        object.__setattr__(
            self,
            "base_rpy_deg",
            _finite_tuple(self.base_rpy_deg, name="base_rpy_deg", length=3),
        )

        tracks = self.object_tracks_path
        if tracks is not None:
            tracks = normalize_workspace_path(tracks, name="object_tracks_path")
            object.__setattr__(self, "object_tracks_path", tracks)
        provenance = self.object_pose_provenance
        if provenance is not None:
            provenance = _nonempty_str(
                provenance, name="object_pose_provenance"
            ).strip()
            object.__setattr__(self, "object_pose_provenance", provenance)
        if tracks is not None and provenance is None:
            raise ValueError("object_pose_provenance is required for supplied object tracks")

        if isinstance(self.object_ids, (str, bytes)) or not hasattr(self.object_ids, "__len__"):
            raise ValueError("object_ids must be a tuple of non-empty strings")
        ids = tuple(
            _nonempty_str(object_id, name=f"object_ids[{index}]").strip()
            for index, object_id in enumerate(self.object_ids)
        )
        if len(set(ids)) != len(ids):
            raise ValueError("object_ids must be unique")
        object.__setattr__(self, "object_ids", ids)

        confidence = _finite_float(
            self.min_object_confidence, name="min_object_confidence"
        )
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("min_object_confidence must be within [0, 1]")
        object.__setattr__(self, "min_object_confidence", confidence)

        prefix_control = self.prefix_control
        prefix_report = self.prefix_report
        prefix_sha256 = self.prefix_sha256
        if prefix_control is not None:
            prefix_control = normalize_workspace_path(
                prefix_control, name="prefix_control"
            )
            object.__setattr__(self, "prefix_control", prefix_control)
        if prefix_report is not None:
            prefix_report = normalize_workspace_path(
                prefix_report, name="prefix_report"
            )
            object.__setattr__(self, "prefix_report", prefix_report)
        if prefix_sha256 is not None:
            prefix_sha256 = _nonempty_str(prefix_sha256, name="prefix_sha256").strip()
            if len(prefix_sha256) != 64 or any(
                character not in "0123456789abcdefABCDEF" for character in prefix_sha256
            ):
                raise ValueError("prefix_sha256 must be a 64-character hexadecimal digest")
            object.__setattr__(self, "prefix_sha256", prefix_sha256.lower())

        prefix_source_sha256 = self.prefix_source_sha256
        if prefix_source_sha256 is not None:
            prefix_source_sha256 = _nonempty_str(
                prefix_source_sha256, name="prefix_source_sha256"
            ).strip()
            if len(prefix_source_sha256) != 64 or any(
                character not in "0123456789abcdefABCDEF"
                for character in prefix_source_sha256
            ):
                raise ValueError(
                    "prefix_source_sha256 must be a 64-character hexadecimal digest"
                )
            object.__setattr__(
                self, "prefix_source_sha256", prefix_source_sha256.lower()
            )

        supplied_prefix = (
            prefix_control, prefix_report, prefix_sha256, prefix_source_sha256,
        )
        if method == ARTICULATED_PREFIX_METHOD:
            if any(value is None for value in supplied_prefix):
                raise ValueError(
                    "shadow-verified-continuation-v1 requires prefix_control, "
                    "prefix_report, prefix_sha256 and prefix_source_sha256"
                )
        elif any(value is not None for value in supplied_prefix):
            raise ValueError(
                "shadow-anatomical-object-v1 is prefix-free; prefix fields are forbidden"
            )

        initial_q = self.initial_q
        if initial_q is not None:
            if method == ARTICULATED_PREFIX_METHOD:
                raise ValueError(
                    "initial_q is only meaningful for the prefix-free method"
                )
            initial_q = _finite_tuple(initial_q, name="initial_q", length=8)
            object.__setattr__(self, "initial_q", initial_q)


PHOTOGRAPHIC_RENDERER_PROFILE = "warp-photographic-v1"
PHOTOGRAPHIC_RENDERER_VERSION = "1"
PHOTOGRAPHIC_RECIPE_SCHEMA = "viki_photographic_recipe_v1"

_PHOTO_PLAN_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_PHOTO_CAMERA_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
_PHOTO_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,120}")


@dataclass(frozen=True)
class PhotographicRecipeConfig:
    """Strict, preflight-only configuration for a photographic scene recipe.

    ``backgrounds`` maps each recorded camera ID to one current
    ``scene_background`` run. ``object_assets_path`` names an existing
    ``viki_supplied_mesh_tracks_v1`` manifest; its ``mesh_root`` stays
    workspace-relative and its ``tracks`` stays relative to the manifest
    directory. The renderer profile is fixed: changing kernels or the profile
    name requires a new DTO version, not an override here.
    """

    plan_id: str
    backgrounds: Mapping[str, str]
    object_assets_path: str
    renderer_profile: str = PHOTOGRAPHIC_RENDERER_PROFILE
    comparison_camera: str | None = None
    diagnostics: bool = False

    def __post_init__(self) -> None:
        plan_id = _nonempty_str(self.plan_id, name="plan_id").strip()
        if not _PHOTO_PLAN_ID.fullmatch(plan_id):
            raise ValueError("plan_id must match [A-Za-z0-9_-]{1,80}")
        object.__setattr__(self, "plan_id", plan_id)

        if not isinstance(self.backgrounds, Mapping):
            raise ValueError("backgrounds must map camera IDs to background run IDs")
        entries = {}
        for camera_id, run_id in self.backgrounds.items():
            camera_id = _nonempty_str(camera_id, name="background camera ID").strip()
            run_id = _nonempty_str(run_id, name=f"background run for {camera_id}").strip()
            if not _PHOTO_CAMERA_ID.fullmatch(camera_id):
                raise ValueError(f"invalid background camera ID {camera_id!r}")
            if not _PHOTO_RUN_ID.fullmatch(run_id):
                raise ValueError(f"invalid background run ID {run_id!r}")
            if camera_id in entries:
                raise ValueError(f"duplicate background camera ID {camera_id!r}")
            entries[camera_id] = run_id
        if not entries:
            raise ValueError("backgrounds must select at least one recorded camera")
        object.__setattr__(self, "backgrounds", MappingProxyType(entries))

        object.__setattr__(
            self,
            "object_assets_path",
            normalize_workspace_path(self.object_assets_path, name="object_assets_path"),
        )
        profile = _nonempty_str(self.renderer_profile, name="renderer_profile").strip()
        if profile != PHOTOGRAPHIC_RENDERER_PROFILE:
            raise ValueError(
                f"renderer_profile is fixed to {PHOTOGRAPHIC_RENDERER_PROFILE!r}"
            )
        object.__setattr__(self, "renderer_profile", profile)

        comparison = self.comparison_camera
        if comparison is not None:
            comparison = _nonempty_str(comparison, name="comparison_camera").strip()
            if comparison not in entries:
                raise ValueError("comparison_camera must select a configured background")
            object.__setattr__(self, "comparison_camera", comparison)
        if type(self.diagnostics) is not bool:
            raise ValueError("diagnostics must be a boolean")


@dataclass(frozen=True)
class RecordedObjectTrack:
    object_id: int
    label: str
    coordinate_frame: str
    timestamps_us: np.ndarray
    T_world_object: np.ndarray
    confidence: np.ndarray
    contact: np.ndarray
    support_xyz_object: np.ndarray
    provenance: dict


@dataclass(frozen=True)
class ObjectPoseBatch:
    """Object poses on one declared clock and world frame, whatever their source.

    ``poses_world`` is ``(T, M, 4, 4)`` object-to-world rigid transforms in
    column order ``object_ids``; ``valid`` is the aligned ``(T, M)`` mask.
    Invalid rows may carry NaN padding and are never interpreted. The arrays are
    immutable copies. ``provenance`` distinguishes a caller-supplied archive
    (``source_kind == "supplied"``) from the native ``object_models.npz``
    artifact (``source_kind == "native_object_models"``). The native schema alone
    does not show that its poses were estimated — a benchmark may supply models
    in the same schema — so the pose source is reported as unknown unless the
    upstream provenance documents it. Nothing here re-estimates, interpolates or
    invents confidence.
    """

    timestamps_us: np.ndarray
    object_ids: tuple[str, ...]
    poses_world: np.ndarray
    valid: np.ndarray
    coordinate_frame: str
    provenance: dict

    def __post_init__(self) -> None:
        times = strict_int64_vector(self.timestamps_us, name="timestamps_us")
        count = int(times.shape[0])
        if count > 1:
            if np.any(times[1:] <= times[:-1]):
                raise ValueError("timestamps_us must be strictly increasing integers")
            if int(times[-1]) - int(times[0]) > _INT64_MAX:
                raise ValueError("timestamps_us span overflows int64 microseconds")

        if isinstance(self.object_ids, str):
            raise ValueError("object_ids must be a sequence of IDs, not one string")
        names = tuple(self.object_ids)
        if not names:
            raise ValueError("object_ids must select at least one object")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("object_ids must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("object_ids must be unique")
        columns = len(names)

        valid = np.asarray(self.valid)
        if valid.shape != (count, columns):
            raise ValueError(
                f"valid must have shape {(count, columns)}, got {valid.shape}"
            )
        if valid.dtype.kind not in "biu":
            raise ValueError("valid must be boolean or 0/1 integers")
        if valid.dtype.kind in "iu" and not np.isin(valid, (0, 1)).all():
            raise ValueError("valid integers must be 0 or 1")
        valid = np.array(valid, dtype=bool, copy=True)

        poses = np.array(self.poses_world, dtype=float, copy=True)
        if poses.shape != (count, columns, 4, 4):
            raise ValueError(
                f"poses_world must have shape {(count, columns, 4, 4)}, "
                f"got {poses.shape}"
            )
        if valid.any():
            matrices = poses[valid]
            if not np.isfinite(matrices).all():
                raise ValueError("poses_world must be finite on valid rows")
            if not np.allclose(matrices[:, 3], (0., 0., 0., 1.), atol=1e-6):
                raise ValueError("poses_world valid rows must have last row 0, 0, 0, 1")
            rotations = matrices[:, :3, :3]
            gram = rotations @ np.transpose(rotations, (0, 2, 1))
            if not np.allclose(gram, np.eye(3), atol=1e-5, rtol=0):
                raise ValueError(
                    "poses_world rotations must be orthonormal on valid rows"
                )
            determinants = np.linalg.det(rotations)
            if not np.all(np.abs(determinants - 1.) <= 1e-5):
                raise ValueError(
                    "poses_world rotations must be proper on valid rows"
                )

        frame = self.coordinate_frame
        if not isinstance(frame, str) or not frame.strip():
            raise ValueError("coordinate_frame must be a non-empty string")
        if not isinstance(self.provenance, dict):
            raise ValueError("provenance must be a dict")

        times.setflags(write=False)
        valid.setflags(write=False)
        poses.setflags(write=False)
        object.__setattr__(self, "timestamps_us", times)
        object.__setattr__(self, "object_ids", names)
        object.__setattr__(self, "poses_world", poses)
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "provenance", dict(self.provenance))


@dataclass(frozen=True)
class SceneObjectMotion:
    object_run_id: str
    object_id: int
    coordinate_frame: str
    timestamps_us: list[int]
    T_world_object: list
    confidence: list[float]
    valid: list[bool]


@dataclass(frozen=True)
class GaussianTrainingConfig:
    iterations: int = 1500
    max_gaussians: int = 150000
    depth_weight: float = 0.3
    normal_weight: float = 0.02
    sh_degree: int = 1
    seed: int = 17
    checkpoint_every: int = 100
    adaptive: bool = False
    gpu_memory_fraction: float = .85
    geometry_anchor_weight: float = 0.
    anchor_sigma_m: float = .01
    backend: str = "3dgs"
    distortion_weight: float = .01
    surface_normal_weight: float = .05


@dataclass(frozen=True)
class VirtualCamera:
    """Saved recording camera in the reconstruction frame (OpenCV, metres)."""

    id: str
    width: int
    height: int
    K: list[list[float]]
    T_world_camera: list[list[float]]


@dataclass(frozen=True)
class ScenePlanMotion:
    """Saved demonstration motion, already placed in the scene world.

    Approach configurations are excluded: the archived visual placements and
    timestamps describe the demonstration interval only. No IK is rerun.
    """

    plan_run_id: str
    coordinate_frame: str
    robot_key: str
    gripper_model: str
    fps: float
    timestamps_us: list[int]
    q: list[list[float]]
    gripper_command: list[list[float]]
    robot_joint_placements: list
    robot_visuals: list[dict]
    source_coordinate_frame: str
    T_scene_plan: list[list[float]]
    tracking_metrics: dict = field(default_factory=dict)
    solver_status: str = "unknown"
    # Additive v10 fields. Legacy v9 plans carry no channel names and no
    # source recording clock, so the defaults stay empty and
    # ``timeline_provenance`` says so explicitly. Nothing is reconstructed
    # from the action clock or from command column order.
    arm_joint_names: tuple[str, ...] = ()
    hand_joint_names: tuple[str, ...] = ()
    source_timestamps_us: tuple[int, ...] = ()
    source_frame_indices: tuple[int, ...] = ()
    timeline_provenance: str = "unknown"


# ──────────────────────────── hand landmarks ────────────────────────────


class LM(IntEnum):
    """
    MediaPipe Hands landmark indices, 0..20.

    ViKi tracks a single hand only; the arm landmarks that older revisions
    reserved (ELBOW/SHOULDER) are gone. Use ``HAND_LM_COUNT`` for the count —
    it is deliberately *not* an enum member so ``list(LM)`` stays clean.
    """

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


HAND_LM_COUNT = 21


# ──────────────────────────── camera / capture ──────────────────────────


@dataclass
class CameraIntrinsics:
    """SDK-reported pinhole intrinsics for one colour or depth stream."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    # Distortion coefficients (k1,k2,p1,p2[,k3]) — optional.
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @property
    def matrix(self) -> np.ndarray:
        """3x3 pinhole camera matrix K."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass
class Frame:
    """
    A single frame from one camera.

    Fields
    ------
    color             : HxWx3 uint8 BGR (OpenCV convention)
    depth             : HxW   uint16 millimetres
    timestamp_us      : device monotonic clock, microseconds
    device_id         : serial or ``kinect_<n>``
    aligned_depth     : HxW uint16 SDK-aligned depth (optional)
    host_timestamp_us : host **monotonic** clock (µs, arbitrary epoch) stamped by
                        the worker on arrival; used for cross-camera sync — only
                        ever compared as a difference, never as wall time
    color_intrinsics / depth_intrinsics : CameraIntrinsics | None
    """

    color: np.ndarray
    depth: np.ndarray
    timestamp_us: int
    device_id: str
    aligned_depth: Optional[np.ndarray] = None
    host_timestamp_us: int = 0
    color_intrinsics: Optional[CameraIntrinsics] = None
    depth_intrinsics: Optional[CameraIntrinsics] = None

    def has_depth(self) -> bool:
        return self.depth is not None and self.depth.size > 0


@dataclass
class SyncedFrameGroup:
    """
    One frame per camera, aligned to a common host monotonic-clock tick.

    ``sync_timestamp_us`` is ``time.monotonic_ns() // 1000`` at the tick;
    ``offsets_us[device_id] = frame.host_timestamp_us - sync_timestamp_us``
    (negative = frame arrived before the tick).
    """

    frames: dict
    sync_timestamp_us: int
    offsets_us: dict

    @property
    def device_ids(self) -> list:
        return list(self.frames.keys())

    def has_depth(self) -> bool:
        return all(f.has_depth() for f in self.frames.values())


@runtime_checkable
class DepthProjector(Protocol):
    """
    Minimal slice of a camera backend that ``perception`` needs for lifting:
    map a colour pixel to the depth image plane at range ``z``.
    """

    def project_color_to_depth(
        self, u: float, v: float, z: float
    ) -> tuple[float, float] | None: ...


# ──────────────────────────── calibration ───────────────────────────────


@dataclass
class BoardParameters:
    """Physical parameters of a plain chessboard."""

    board_size: Tuple[int, int]  # internal corners (cols, rows)
    square_size: float  # metres


@dataclass
class ArucoBoardParameters(BoardParameters):
    """Physical parameters of a ChArUco board."""

    marker_size: float
    aruco_dict: int  # cv2.aruco predefined dictionary id


@dataclass
class CalibrationSample:
    """One accepted board observation for one camera."""

    frame: "Frame"
    corners: np.ndarray
    resolution: Tuple[int, int]  # (width, height)
    board_params: BoardParameters


@dataclass
class ArucoCalibrationSample(CalibrationSample):
    """ChArUco sample: also carries detected chessboard-corner ids."""

    c_ids: np.ndarray


@dataclass
class CalibrationIntrinsics:
    """Solved intrinsics for one camera (calibration result / stored form)."""

    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )


@dataclass
class CalibrationExtrinsics:
    """
    Pose of a ChArUco board relative to one camera (Rodrigues ``rvec`` +
    ``tvec``). ``transform_matrix`` is the 4x4 camera→world (board) transform
    consumed by ``perception.lift``.
    """

    rvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tvec: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def rotation_matrix(self) -> np.ndarray:
        import cv2

        R, _ = cv2.Rodrigues(self.rvec)
        return np.array(R)

    @property
    def transform_matrix(self) -> np.ndarray:
        """4x4 homogeneous transform from the camera frame to the board frame."""
        R = self.rotation_matrix
        R_inv = R.T
        t = self.tvec.flatten()
        T = np.eye(4)
        T[:3, :3] = R_inv
        T[:3, 3] = -R_inv @ t
        return np.array(T)


# ──────────────────────────── perception DTOs ───────────────────────────


@dataclass
class PreparedFrame:
    """
    A camera frame ready for a pose backend.

    rgb          : (H, W, 3) uint8, RGB
    depth_m      : (H, W) float32, metres (0 → NaN)
    depth_K      : (3, 3) depth intrinsic matrix, or None
    base_depth_m : optional static-background depth (metres) for scene subtraction
    """

    rgb: np.ndarray
    depth_m: np.ndarray
    depth_K: Optional[np.ndarray]
    device_id: str
    timestamp_us: int
    base_depth_m: Optional[np.ndarray] = None


@dataclass
class HandDetection:
    """
    Pixel-space output of a pose backend for one camera, one hand.

    points   : {LM: (u, v)} subpixel pixel coordinates (NaN where missing)
    lm_z_rel : (21,) float32 backend-relative z (NOT metric); wrist-relative
    confidence : overall detection score in [0, 1]
    lm_score : (21,) float32 per-landmark detector score in [0, 1], or None when
               the backend only reports one score for the whole hand (callers
               then fall back to broadcasting ``confidence``).
    """

    points: dict
    lm_z_rel: np.ndarray
    confidence: float
    device_id: str
    timestamp_us: int
    lm_score: np.ndarray | None = None


@dataclass
class Landmarks3D:
    """Per-landmark 3-D positions in one camera's frame (metres)."""

    points: dict  # {LM: (3,) float32}
    device_id: str
    timestamp_us: int
    # Per-landmark fusion weight (paper §3.5, eq. 2). Stub: detector visibility
    # only — the range and incidence factors are not computed yet.
    weights: Optional[dict] = None

    def as_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "points": {int(k): v.tolist() for k, v in self.points.items()},
            "timestamp_us": self.timestamp_us,
        }


@dataclass
class EndEffectorPose:
    """
    World-frame wrist pose.

    position     : (3,) float32 — WRIST world XYZ (m)
    R_world_palm : (3, 3) float32 — palm frame → world. Built from the MCP
                   knuckle spread (INDEX→PINKY), not the thumb.
    rpy_deg      : (3,) float32 — roll/pitch/yaw, extrinsic XYZ
    valid        : all required landmarks present and the palm frame resolved
    """

    position: np.ndarray
    R_world_palm: np.ndarray
    rpy_deg: np.ndarray
    valid: bool
    timestamp_us: int

    def as_dict(self) -> dict:
        return {
            "position": self.position.tolist(),
            "R_world_palm": self.R_world_palm.tolist(),
            "rpy_deg": self.rpy_deg.tolist(),
            "valid": self.valid,
            "timestamp_us": self.timestamp_us,
        }


@dataclass
class SkeletonFrame:
    """Per-camera 3-D hand skeleton in world coordinates."""

    device_id: str
    points: dict  # {LM: (3,) world XYZ, metres}
    timestamp_us: int
    end_effector: Optional[EndEffectorPose] = None

    def as_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "points": {int(k): v.tolist() for k, v in self.points.items()},
            "timestamp_us": self.timestamp_us,
            "end_effector": (
                self.end_effector.as_dict() if self.end_effector is not None else None
            ),
        }


@dataclass
class DepthDebug:
    """Per-camera, per-frame depth diagnostics kept alongside a recording."""

    device_id: str
    depth_valid_fraction: float
    depth_median_m: float
    depth_mean_m: float
    hand_detected: bool
    wrist_depth_m: float


@dataclass
class PipelineResult:
    """Result of one ``perception.extract`` step over a synced frame group."""

    frames: list  # list[SkeletonFrame], one per camera that saw a hand
    detections: dict  # {device_id: HandDetection | None}
    debug_depth_marks: Optional[dict] = None
    depth_debug: Optional[dict] = None


# ──────────────────────────── gripper ───────────────────────────────────


@dataclass(frozen=True)
class GripperState:
    """
    Estimated gripper state for one frame.

    closed     : True = closed / grasping
    width      : 0..1 normalised opening (for continuous grippers; binary sets 0/1)
    confidence : 0..1
    """

    closed: bool
    width: float
    confidence: float


# ──────────────────────────── labelling ─────────────────────────────────


@dataclass
class Segment:
    """A frame range within an episode tagged with a phase label."""

    start: int
    end: int
    label: str  # approach / grasp / transport / release / ...


@dataclass
class EpisodeLabels:
    """
    Human annotation for one episode, persisted under ``meta.json["labels"]``.
    ``task`` must be non-empty before the episode can be exported.
    """

    task: str = ""
    hand: Hand = "right"
    segments: list = field(default_factory=list)  # list[Segment]
    outcome: Outcome = "unrated"
    notes: str = ""


# ──────────────────────────── episode paths ─────────────────────────────


@dataclass(frozen=True)
class Episode:
    """
    Filesystem view of one demonstration. Every stage reads this directory and
    writes durable artifacts into it. ``plan_run_dir`` scopes a selected robot
    plan and its derived sidecars while sharing the source demonstration.
    """

    root: Path
    plan_run_dir: Path | None = None

    @property
    def id(self) -> str:
        return self.root.name

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"

    @property
    def status_path(self) -> Path:
        return self.root / "status.json"

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def rec_npz(self) -> Path:
        return self.root / "rec.npz"

    @property
    def cln_npz(self) -> Path:
        return self.root / "cln.npz"

    @property
    def intermediates_dir(self) -> Path:
        """Lossless stage checkpoints used for A/B inspection and diagnostics."""
        return self.root / "intermediates"

    @property
    def plan_h5(self) -> Path:
        return (self.plan_run_dir or self.root) / "plan.h5"

    @property
    def replay_h5(self) -> Path:
        return (self.plan_run_dir or self.root) / "replay.h5"

    @property
    def cloud_dir(self) -> Path:
        """Per-frame coloured point cloud (``<i:06d>.bin`` + ``meta.json``)."""
        return self.root / "cloud"

    @property
    def segmentation_dir(self) -> Path:
        """Versioned scene-segmentation artifact used by the object stage."""
        return self.intermediates_dir / "segmentation" / "sam2.1_hiera_small"

    @property
    def scene_prompts_path(self) -> Path:
        """Auditable automatic/manual prompt manifest for scene segmentation."""
        return self.intermediates_dir / "segmentation" / "auto_prompts.json"

    @property
    def object_models_npz(self) -> Path:
        """Compact rigid-object models and tracks derived from semantic RGB-D."""
        return self.segmentation_dir / "object_models.npz"

    @property
    def object_relative_npz(self) -> Path:
        """Post-IK object-relative hand and TCP trajectories."""
        return (self.plan_run_dir / "object_relative.npz" if self.plan_run_dir
                else self.intermediates_dir / "object_relative.npz")


# ──────────────────────── artifact schema keys ─────────────────────────
# The exact array keys each stage writes. Writers and readers assert against
# these so a schema drift fails loudly instead of silently.

REC_KEYS: tuple[str, ...] = (
    "device_ids",
    "timestamps",
    "points",  # (N, 21, 3)
    "landmark_ids",  # (21,)
    "confidence",  # (N, 21)  — per-landmark fusion weight w (paper §3.5 eq. 2)
)

CLN_KEYS: tuple[str, ...] = (
    "timestamps",  # (T,)
    "positions",  # (T, 3)
    "rotations",  # (T, 3, 3)
    "valid",  # (T,)
    "omega",  # (T,)  — per-frame confidence weight ω_t (paper §3.5 eq. 5)
    "gripper",  # (T,) float32 — normalised opening: 0 closed, 1 fully open
    "coordinate_frame",
    "raw_points",
    "smoothed_points",
    "landmark_ids",
)
CLN_OPTIONAL_KEYS: tuple[str, ...] = (
    "landmark_confidence",  # (T, L) — fused confidence retained for hand-fit anchors
    "observed_points",  # (T, L, 3) — fusion output before any gap filling
    "filled_points",  # (T, L, 3) — after gap fill, before temporal smoothing
    "observed_mask",  # (T, L) — joints directly present at the fusion boundary
    "interpolated_mask",  # (T, L) — joints fabricated by the gap-fill stage
    "perception_fuse_mode",  # scalar string — xyz_mean | triangulate
    "fused_interpolation",  # scalar string — cubic | linear
    "fused_extrapolate_edges",  # scalar bool — fill outside observed support
    "checkpoint_stage",  # scalar string — observed | filled | smoothed | hand_fit
    "checkpoint_params_json",  # scalar JSON — exact knobs used for this artifact
    "T_world_obj",  # (T, 4, 4)  — object pose track  (stub: absent)
    "T_obj_hand",  # (T, 4, 4)  — object-relative form  (stub: absent)
    "hand_fit_positions",  # (T, 3) — fitted pose; landmark positions remain untouched
    "hand_fit_rotations",  # (T, 3, 3)
    "hand_fit_joint_angles",  # (T, nq) — complete articulated trajectory
    "hand_fit_model_nq",  # scalar int — nq of the fitted hand model
    "hand_fit_capsules",  # (T, C, 2, 3) — world capsule endpoints per frame
    "hand_fit_capsule_radii",  # (C,) — capsule radii (m)
    "hand_fit_metrics_json",  # scalar JSON — episode-level diagnostics
)

# Canonical retarget output.  Scene geometry is intentionally part of the plan:
# the browser never needs Pinocchio or a second interpretation of the URDF.
PLAN_KEYS: tuple[str, ...] = (
    "schema_version",
    "coordinate_frame",
    "timestamps",
    "fps",
    "dt",
    "robot",
    "robot_key",
    "ee_frame",
    "joint_names_json",
    "link_edges",
    "link_groups_json",
    "point_groups_json",
    "T_calibration_rig",
    "base_position_calibration",
    "base_rpy_deg_calibration",
    "target_position_anchor",
    "q",
    "q_approach",
    "joint_velocity",
    "joint_acceleration",
    "gripper_model",
    "gripper_description",
    "gripper_tcp_frame",
    "gripper_drive_joint",
    "adapter_kind",
    "adapter_translation_m",
    "adapter_rpy_deg",
    "adapter_radius_m",
    "gripper_command_names_json",
    "gripper_command",
    "gripper_closed",
    "gripper_opening",
    "gripper_joint_position",
    "gripper_opening_m",
    "omega",
    "target_position_calibration",
    "target_rotation_calibration",
    "target_position_robot",
    "achieved_position_calibration",
    "achieved_rotation_calibration",
    "position_error_m",
    "orientation_error_rad",
    "sequential_baseline_q",
    "sequential_baseline_achieved_position_calibration",
    "sequential_baseline_achieved_rotation_calibration",
    "sequential_baseline_position_error_m",
    "sequential_baseline_orientation_error_rad",
    "sequential_baseline_metrics_json",
    "link_positions_calibration",
    "robot_joint_placements_calibration",
    "robot_visuals_json",
    "solver_status",
    "config_json",
    "metrics_json",
    "source_pose",
)

# Plan v10 adds the recording clock and its frame mapping next to the action
# clock kept in ``timestamps``.  The constant is additive: v9 writers keep
# emitting ``PLAN_KEYS`` unchanged and remain valid archives.
PLAN_V10_KEYS: tuple[str, ...] = (*PLAN_KEYS, "source_timestamps_us", "source_frame_indices")


def cln_pose_keys(files, source: str) -> tuple[str, str]:
    """Resolve the configured wrist-pose source without mutating the artifact.

    ``hand_fit`` gracefully falls back for old/unfitted episodes so changing the
    global source does not make historical datasets unreadable.
    """
    available = set(files)
    if str(source).strip().lower() == "hand_fit" and {
        "hand_fit_positions", "hand_fit_rotations"
    }.issubset(available):
        return "hand_fit_positions", "hand_fit_rotations"
    return "positions", "rotations"

REPLAY_KEYS: tuple[str, ...] = (
    "q_attained",  # (T, nq) — legacy name; dry-run copy of q
    "gripper_attained",  # (T,) — legacy name; dry-run copy of opening
    "controller_residual",  # (T,)  NaN under dry-run
    "verdict",
    "rejection_cause",
    "resolve_attempts",
    "robot",
    "dt",
)

# Replay archive schema 2 is written only for schema-10 (articulated) plans; the
# constant is additive and REPLAY_KEYS above stays the exact v9 archive.  A v10
# dry-run preserves the complete (T, D) command matrix (arm columns first, then
# the named hand columns) with its original dtype and order, plus the exact
# clocks that produced it.  Everything is an offline copy: the residual is NaN,
# no controller ran, and physical/task success stays unverified.
REPLAY_SCHEMA_VERSION = 2
REPLAY_V10_KEYS: tuple[str, ...] = (
    "archive_schema_version",  # 2
    "command_matrix",  # (T, D) exact plan copies: arm then hand, plan dtype
    "command_names_json",  # D names in command_matrix column order
    "arm_command",  # (T, nq) arm columns copied from q
    "hand_command",  # (T, C) hand columns copied from gripper_command
    "joint_names_json",  # (nq,) arm joint names in plan order
    "hand_command_names_json",  # (C,) hand channel names in plan order
    "command_dtype",  # scalar string, dtype of command_matrix
    "timestamps",  # (T,) int64 action clock, authoritative
    "source_timestamps_us",  # (T,) int64 recording clock
    "source_frame_indices",  # (T,) int64 frame map
    "dt",  # float — legacy advisory nominal rate, never the clock
    "dt_semantics",  # scalar string describing that advisory role
    "controller_residual",  # (T,) NaN under dry-run
    "resolve_attempts",  # 0 — no re-solve is attempted
    "verdict",
    "rejection_cause",
    "robot",
    "robot_key",
    "gripper_model",
    "urdf_path",
    "copies_of_plan",  # True: offline echoes, no controller execution
    "physical_unverified",  # True: no physics/task claim is made
    "kinematic_report_json",  # accepted report copied from plan provenance
    "kinematic_report_source",  # scalar string, where that copy came from
    "joint_limit_check",  # checked | partial | unknown
    "joint_limit_source",
    "speed_limit_check",  # checked | partial | unknown
    "speed_limit_source",
)


# Pinned fixture descriptors are versioned; unknown schemas are rejected.
FIXTURE_SCHEMA = "viki_fixture_v1"


# ──────────────────────── fixture integrity reports ─────────────────────


@dataclass(frozen=True)
class FixtureError:
    """One problem found while checking a pinned fixture descriptor."""

    code: str
    path: str
    message: str

    def as_dict(self) -> dict:
        return {"code": self.code, "path": self.path, "message": self.message}


@dataclass(frozen=True)
class FixtureFileResult:
    """Outcome for a single manifest entry; ``status`` is a short verdict word."""

    path: str
    expected_sha256: str | None
    actual_sha256: str | None
    status: str

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "status": self.status,
        }


@dataclass(frozen=True)
class FixtureVerifyReport:
    """Complete read-only result of ``verify_fixture``; never partially raised."""

    manifest: str
    root: str
    ok: bool
    files: tuple[FixtureFileResult, ...] = ()
    errors: tuple[FixtureError, ...] = ()
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "manifest": self.manifest,
            "root": self.root,
            "ok": self.ok,
            "schema": FIXTURE_SCHEMA,
            "files": [f.as_dict() for f in self.files],
            "errors": [e.as_dict() for e in self.errors],
            "metadata": self.metadata,
        }
