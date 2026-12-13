"""Orchestrate one photographic camera plate from pinned mask revisions.

This stage turns one recorded camera plus explicitly selected, current
``camera_masks`` revisions into an immutable ``camera_plate`` run:

    plate.png      temporal-medoid photograph (holes filled with frame 0 only)
    holes.png      removal/hole mask (255 = not observed / object removal)
    depth.npz      measured background depth (``depth_m``, ``valid``); unknown NaN
    camera.json    camera calibration, registration and both clocks
    preview.png    plate with holes tinted, for review
    layers.json    provenance, pins, policy and clock declarations

Nothing here is camera-specific: the camera ID, mask run IDs, mesh and track
paths all come from :class:`CameraPlateConfig`. No camera count, world name or
frame count is hardcoded — the source-derived frame count is the only count.

Evidence policy is inherited from :mod:`viki.reconstruction.photographic`: the
plate is photographic only where a pixel was observed unobstructed in at least
one frame, and measured depth exists only where three source frames agree
temporally and locally. Unknown depth stays ``NaN``. Provided object meshes and
tracks only *remove* pixels from the plate mask (projected convex hull, the
archived 25 px policy); they never estimate an object pose or contact geometry.

A separately reviewed plate/hole pair (for example an older archived camera) is
supplied by importing it with :func:`import_camera_background`; this stage has
no special camera branch.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import cv2
import numpy as np

from viki.contracts import Episode, PhotographicPlateConfig
from viki.perception import RecordedSceneReader, camera_mask_revision, load_object_pose_batch
from viki.runs import atomic_json, digest

__all__ = [
    "CameraPlateConfig",
    "CameraPlateResult",
    "prepare_camera_plate",
    "validate_camera_plate_config",
]

_MASK_FILE = "{index:06d}.npz"


# ─────────────────────────── configuration ────────────────────────────────


def _positive_int(value, name, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}")
    return value


def _odd_int(value, name):
    value = _positive_int(value, name)
    if value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer")
    return value


@dataclass(frozen=True)
class PersonMaskRevision:
    """An additional ``camera_masks`` revision unioned into the person mask.

    ``person_ids`` selects the person-role IDs of that revision; ``None`` means
    every person role it declares. Object roles are never taken from here —
    supplied object geometry is separate and explicit.
    """

    run_id: str
    person_ids: tuple[int, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("PersonMaskRevision.run_id must be a non-empty string")
        if self.person_ids is not None:
            ids = tuple(self.person_ids)
            if not ids or any(_positive_int(i, "person_ids") != int(i) for i in ids):
                raise ValueError("person_ids must be a non-empty tuple of positive integers")
            object.__setattr__(self, "person_ids", ids)


def _episode(value, name):
    if value is None:
        return None
    if isinstance(value, Episode):
        return value
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{name} must be an absolute episode path")
        return Episode(path.resolve())
    raise ValueError(f"{name} must be an Episode or an absolute path")


@dataclass(frozen=True)
class CameraPlateConfig:
    """Explicit, frozen inputs of one camera plate run.

    Every dependency is an ID or a path; none is inferred from the rig. The
    camera's own episode may differ from the episode that receives the run
    (``camera_episode``), while mask revisions are read from ``ep``.
    """

    camera_id: str
    camera_masks_run: str
    camera_episode: Episode | None = None
    person_ids: tuple[int, ...] | None = None
    additional_person_masks: tuple[PersonMaskRevision, ...] = ()
    object_meshes: tuple[tuple[str, Path], ...] = ()
    object_tracks: Path | None = None
    object_ids: tuple[str, ...] = ()
    object_track_provenance: Mapping[str, Any] | None = None
    object_hull_dilation_px: int = 25
    person_mask_dilation_px: int = 13
    max_width: int = 0
    depth_sample_frames: tuple[int, ...] = ()
    plate: PhotographicPlateConfig = field(default_factory=PhotographicPlateConfig)

    def __post_init__(self):
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        if not isinstance(self.camera_masks_run, str) or not self.camera_masks_run.strip():
            raise ValueError("camera_masks_run must be an explicit revision ID")
        object.__setattr__(self, "camera_episode", _episode(self.camera_episode, "camera_episode"))
        if self.person_ids is not None:
            ids = tuple(self.person_ids)
            if not ids:
                raise ValueError("person_ids must be None (all person roles) or non-empty")
            for value in ids:
                _positive_int(value, "person_ids")
            object.__setattr__(self, "person_ids", tuple(int(v) for v in ids))
        revisions = tuple(self.additional_person_masks)
        if any(not isinstance(item, PersonMaskRevision) for item in revisions):
            raise ValueError("additional_person_masks must hold PersonMaskRevision entries")
        run_ids = [self.camera_masks_run] + [item.run_id for item in revisions]
        if len(set(run_ids)) != len(run_ids):
            raise ValueError("camera_masks revisions must be unique")
        object.__setattr__(self, "additional_person_masks", revisions)
        object.__setattr__(self, "object_hull_dilation_px",
                           _odd_int(self.object_hull_dilation_px, "object_hull_dilation_px"))
        object.__setattr__(self, "person_mask_dilation_px",
                           _odd_int(self.person_mask_dilation_px, "person_mask_dilation_px"))
        object.__setattr__(self, "max_width", _positive_int(self.max_width, "max_width", allow_zero=True))
        frames = tuple(int(v) for v in self.depth_sample_frames)
        object.__setattr__(self, "depth_sample_frames", frames)

        meshes = tuple((str(object_id), Path(path)) for object_id, path in self.object_meshes)
        object.__setattr__(self, "object_meshes", meshes)
        tracks = None if self.object_tracks is None else Path(self.object_tracks)
        object.__setattr__(self, "object_tracks", tracks)
        object.__setattr__(self, "object_ids", tuple(str(v) for v in self.object_ids))
        supplied = bool(meshes or tracks or self.object_ids)
        if supplied:
            if not meshes:
                raise ValueError("supplied object removal needs an explicit mesh per object")
            if tracks is None:
                raise ValueError("supplied object removal needs an explicit tracks file")
            if not self.object_ids:
                raise ValueError("supplied object removal needs explicit object_ids")
            if len({name for name, _ in meshes}) != len(meshes):
                raise ValueError("object_meshes must be unique per object ID")
            failures = {
                "object_meshes": sorted(name for name, _ in meshes) != sorted(self.object_ids),
            }
            if any(failures.values()):
                raise ValueError("object_meshes must cover exactly object_ids")
            if not isinstance(self.object_track_provenance, (Mapping, str)) \
                    or not self.object_track_provenance:
                raise ValueError("supplied object tracks need declared provenance")
        elif self.object_track_provenance is not None:
            raise ValueError("object_track_provenance without supplied object tracks")
        if not isinstance(self.plate, PhotographicPlateConfig):
            raise ValueError("plate must be a PhotographicPlateConfig")

    def describe(self) -> dict:
        """JSON-safe description stored in the run configuration."""
        plate = {item.name: getattr(self.plate, item.name) for item in fields(self.plate)}
        if isinstance(plate.get("table_bounds"), tuple):
            plate["table_bounds"] = [list(pair) for pair in plate["table_bounds"]]
        return {
            "camera_id": self.camera_id,
            "camera_masks_run": self.camera_masks_run,
            "camera_episode": None if self.camera_episode is None else str(self.camera_episode.root),
            "person_ids": None if self.person_ids is None else list(self.person_ids),
            "additional_person_masks": [
                {"run_id": item.run_id,
                 "person_ids": None if item.person_ids is None else list(item.person_ids)}
                for item in self.additional_person_masks],
            "object_meshes": [[name, str(path)] for name, path in self.object_meshes],
            "object_tracks": None if self.object_tracks is None else str(self.object_tracks),
            "object_ids": list(self.object_ids),
            "object_track_provenance": self.object_track_provenance,
            "object_hull_dilation_px": self.object_hull_dilation_px,
            "person_mask_dilation_px": self.person_mask_dilation_px,
            "max_width": self.max_width,
            "depth_sample_frames": list(self.depth_sample_frames),
            "plate": plate,
        }


def validate_camera_plate_config(config) -> CameraPlateConfig:
    """Public validator: the config must already be a validated instance."""
    if not isinstance(config, CameraPlateConfig):
        raise ValueError("config must be a CameraPlateConfig")
    return config


# ─────────────────────────── pure projection ──────────────────────────────


def _mesh_vertices(path: Path) -> np.ndarray:
    """Load XYZ vertices from a supplied ``.npz`` (``vertices``) or ``.ply``."""
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "vertices" not in data.files:
                raise ValueError(f"mesh archive lacks 'vertices': {path}")
            vertices = np.array(data["vertices"], dtype=np.float64, copy=True)
    elif path.suffix.lower() == ".ply":
        vertices = _ply_vertices(path)
    else:
        raise ValueError(f"unsupported mesh format (use .npz or .ply): {path}")
    if vertices.ndim != 2 or vertices.shape[1] < 3 or len(vertices) < 3:
        raise ValueError(f"mesh vertices must be (N,3) with N>=3: {path}")
    vertices = vertices[:, :3]
    if not np.all(np.isfinite(vertices)):
        raise ValueError(f"mesh vertices must be finite: {path}")
    return vertices


def _ply_vertices(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"not a PLY file: {path}")
        fmt, vertex_count, properties, element = None, None, [], None
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"truncated PLY header: {path}")
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == b"format":
                fmt = parts[1].decode()
            elif parts[0] == b"element":
                element = parts[1].decode()
                if element == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == b"property" and element == "vertex":
                if parts[1] == b"list":
                    raise ValueError(f"vertex list property is unsupported: {path}")
                properties.append((parts[-1].decode(), parts[1].decode()))
            elif parts[0] == b"end_header":
                break
        if fmt not in {"ascii", "binary_little_endian"} or not vertex_count:
            raise ValueError(f"unsupported PLY format/count: {path} ({fmt}, {vertex_count})")
        names = [name for name, _ in properties]
        columns = [names.index(axis) for axis in ("x", "y", "z") if axis in names]
        if len(columns) != 3:
            raise ValueError(f"PLY vertices need x/y/z properties: {path}")
        if fmt == "ascii":
            rows = np.loadtxt(stream, max_rows=vertex_count, ndmin=2)
            return np.asarray(rows[:, columns], np.float64)
        types = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
        if any(dtype not in types for _, dtype in properties):
            raise ValueError(f"PLY vertex properties must be float: {path}")
        dtype = np.dtype([(name, types[kind]) for name, kind in properties])
        raw = np.frombuffer(stream.read(dtype.itemsize * vertex_count), dtype=dtype,
                            count=vertex_count)
        return np.column_stack([np.asarray(raw[axis], np.float64)
                                for axis in ("x", "y", "z")])


def projected_object_silhouette(vertices, poses_world, K, T_world_camera, shape, *,
                                hull_dilation_px=25):
    """Pure union of projected mesh convex hulls, dilated once.

    This reproduces the archived rig projection: object vertices transformed by
    each world pose, brought into camera coordinates, clipped at the near plane,
    projected with ``K``, filled as a convex hull and the combined mask dilated
    by ``hull_dilation_px``. It is used only to *remove* object pixels; no pose
    is estimated and no depth is invented.
    """
    K = np.asarray(K, np.float64)
    T = np.asarray(T_world_camera, np.float64)
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros((height, width), np.uint8)
    for vertices_i, pose in zip(vertices, np.asarray(poses_world, np.float64)):
        vertices_i = np.asarray(vertices_i, np.float64)
        xyz = ((vertices_i @ pose[:3, :3].T + pose[:3, 3]) - T[:3, 3]) @ T[:3, :3]
        xyz = xyz[xyz[:, 2] > .01]
        if len(xyz) < 3:
            continue
        uv = xyz[:, :2] / xyz[:, 2:] @ K[:2, :2].T + K[:2, 2]
        hull = cv2.convexHull(np.clip(np.rint(uv), -10000, 10000).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
    if hull_dilation_px > 1:
        mask = cv2.dilate(mask, np.ones((hull_dilation_px,) * 2, np.uint8))
    return mask.astype(bool)


# ─────────────────────────── preflight helpers ────────────────────────────


def _mask_files(revision, selection, count, height, width):
    """Load the selected person columns of one revision, frame by frame.

    ``selection`` is the revision's own person IDs, else the configuration's,
    else every person role. A selected ID that the revision does not declare as
    a person is an error, never silently empty.
    """
    metadata = revision["metadata"]
    directory = Path(revision["masks"])
    prefix = metadata.get("filename_prefix") or ""
    roles = metadata.get("roles", {})
    files, declared = [], set()
    for index in range(count):
        path = directory / (prefix + _MASK_FILE.format(index=index))
        if not path.is_file():
            raise FileNotFoundError(f"missing mask frame {index}: {path}")
        with np.load(path, allow_pickle=False) as data:
            ids = np.asarray(data["ids"], dtype=np.int64)
            masks = np.asarray(data["masks"], dtype=bool)
        if masks.ndim != 3 or masks.shape[1:] != (height, width):
            raise ValueError(f"mask {path} must be (N,{height},{width}), got {masks.shape}")
        if ids.shape != (masks.shape[0],):
            raise ValueError(f"mask {path} IDs do not match its mask columns")
        persons = [int(object_id) for object_id in ids.tolist()
                   if roles.get(str(object_id)) == "person"]
        if selection is None:
            wanted = persons
        else:
            missing = sorted(set(selection) - set(persons))
            if missing:
                raise ValueError(f"{path}: person IDs {missing} are not person roles")
            wanted = list(selection)
        person = np.zeros((height, width), bool)
        for column, object_id in enumerate(ids.tolist()):
            if int(object_id) in wanted:
                person |= masks[column]
        declared |= set(wanted)
        files.append({"path": path, "person_ids": wanted, "person": person})
    return files, sorted(declared)


def _revision(ep: Episode, run_id: str, camera: str):
    revision = camera_mask_revision(ep, run_id)
    metadata = revision["metadata"]
    if metadata.get("camera_id") != camera:
        raise ValueError(f"mask revision {run_id} is for camera {metadata.get('camera_id')!r}, "
                         f"not {camera!r}")
    return revision


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stamps(clock):
    clock = np.asarray(clock, np.int64)
    return {"count": int(clock.shape[0]), "first_us": int(clock[0]),
            "last_us": int(clock[-1]), "values": clock.tolist()}


# ─────────────────────────── stage ────────────────────────────────────────


class CameraPlateResult(NamedTuple):
    run_id: str
    path: str
    metadata: dict


def _readback_image(path, name, shape):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"{name} is not decodable: {path}")
    if image.shape[:2] != tuple(shape):
        raise RuntimeError(f"{name} readback changed dimensions: {image.shape}")
    return image


def prepare_camera_plate(ep: Episode, config: CameraPlateConfig, report=None):
    """Build one immutable ``camera_plate`` run from pinned inputs.

    The recording is read-only. Mask revisions and the source calibration,
    world and clock must agree exactly; a missing mask frame or calibration
    fails before a run directory is allocated. Progress is reported once per
    source frame; an interrupt leaves the run interrupted, never accepted.
    """
    config = validate_camera_plate_config(config)
    emit = report or (lambda **_: None)
    camera = config.camera_id
    source_ep = config.camera_episode or ep
    from .photographic import _measured_background_depth, _temporal_medoid_plate
    from viki.runs import recording

    revisions = [_revision(ep, config.camera_masks_run, camera)]
    revision_configs = [None]
    revisions += [_revision(ep, item.run_id, camera) for item in config.additional_person_masks]
    revision_configs += list(config.additional_person_masks)

    with ExitStack() as stack:
        reader = stack.enter_context(RecordedSceneReader(source_ep, (camera,)))
        if reader.coordinate_frame is None or not str(reader.coordinate_frame).strip():
            raise ValueError("source coordinate frame must be declared")
        world = str(reader.coordinate_frame).strip()
        count = int(reader.frame_count(camera))
        if count <= 0:
            raise ValueError(f"camera {camera} has no recorded frames")
        if not reader.timestamps:
            raise ValueError("source timestamps must be recorded explicitly")
        stamps = [int(reader.timestamps[index]["sync_us"]) for index in range(count)]
        primary = revisions[0]["metadata"]
        declared_width, declared_height = primary.get("width"), primary.get("height")
        if declared_width is None or declared_height is None:
            raise ValueError("mask revision does not declare its resolution")
        width = config.max_width or int(declared_width)
        probe = reader.read(camera, 0, max_width=width)
        height, actual_width = probe.rgb.shape[:2]
        if actual_width != int(declared_width) or height != int(declared_height):
            raise ValueError(
                f"camera_plate resolution {actual_width}x{height} differs from mask revision "
                f"{declared_width}x{declared_height}; masks are never resampled")
        width = actual_width
        shape = (height, width)
        K = np.asarray(probe.K, dtype=np.float64)
        T = np.asarray(probe.T_world_camera, dtype=np.float64)
        registration = probe.registration

        for revision in revisions:
            metadata = revision["metadata"]
            if metadata.get("coordinate_frame") != world:
                raise ValueError(f"mask revision {revision['run_id']} world differs from recording")
            if int(metadata.get("frames", -1)) != count:
                raise ValueError(f"mask revision {revision['run_id']} frame count != recording")
            source = metadata.get("source") or {}
            clock = source.get("source_clock") or {}
            if [int(value) for value in clock.get("values", [])] != stamps:
                raise ValueError(f"mask revision {revision['run_id']} source clock differs")
            calibration = source.get("calibration") or {}
            try:
                mask_K = np.asarray(calibration["K"], np.float64)
                mask_T = np.asarray(calibration["T_world_camera"], np.float64)
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    f"mask revision {revision['run_id']} calibration is missing") from exc
            if not np.array_equal(mask_K, K) or not np.array_equal(mask_T, T):
                raise ValueError(f"mask revision {revision['run_id']} calibration differs")

        indices = tuple(config.depth_sample_frames) or (0, count // 2, count - 1)
        if any(index < 0 or index >= count for index in indices):
            raise ValueError("depth_sample_frames must lie inside the recording")

        frames_by_revision = []
        for revision, own in zip(revisions, revision_configs):
            selection = (own.person_ids if own is not None and own.person_ids is not None
                         else config.person_ids)
            frames, _declared = _mask_files(revision, selection, count, height, width)
            frames_by_revision.append(frames)

        vertices, poses, pose_valid = None, None, None
        mesh_paths = {}
        if config.object_ids:
            mesh_paths = {name: Path(path).expanduser().resolve()
                          for name, path in config.object_meshes}
            vertices = [_mesh_vertices(mesh_paths[name]) for name in config.object_ids]
            tracks = Path(config.object_tracks).expanduser().resolve()
            batch = load_object_pose_batch(
                ep, tracks_path=tracks, object_ids=list(config.object_ids),
                pose_provenance=config.object_track_provenance)
            if batch.coordinate_frame != world:
                raise ValueError("supplied object tracks declare a different world frame")
            if [int(value) for value in batch.timestamps_us] != stamps:
                raise ValueError("supplied object tracks clock differs from the recording")
            poses = np.asarray(batch.poses_world, np.float64)
            pose_valid = np.asarray(batch.valid, bool)

        mask_inputs = [frame["path"] for frames in frames_by_revision
                       for frame in frames]
        source_inputs = [
            source_ep.raw_dir / f"{camera}.mp4",
            source_ep.raw_dir / "timestamps.json",
            source_ep.raw_dir / "intrinsics.json",
            source_ep.raw_dir / "extrinsics.json",
            {"path": str(source_ep.meta_path),
             "json_fields": ["cameras", "source", "coordinate_frame",
                             "calibration_preset", "hocap_world_frame"]},
        ]
        object_inputs = list(mesh_paths.values())
        if config.object_ids:
            object_inputs.append(Path(config.object_tracks).expanduser().resolve())

        run = stack.enter_context(recording(
            ep, "camera_plate", config=config.describe(),
            inputs=source_inputs + mask_inputs + object_inputs))
        for revision in revisions:
            run.add_dependency("camera_masks", revision["run_id"])

        work = Path(tempfile.mkdtemp(dir=run.directory, prefix="plate-work-"))
        try:
            rgb = np.memmap(work / "rgb.mm", mode="w+", dtype=np.uint8,
                            shape=(count, height, width, 3))
            excluded = np.memmap(work / "excluded.mm", mode="w+", dtype=np.bool_,
                                 shape=(count, height, width))
            foreground = np.zeros((height, width), bool)
            person_kernel = np.ones((config.person_mask_dilation_px,) * 2, np.uint8)
            rgb_hashes = []
            for index in range(count):
                frame = reader.read(camera, index, max_width=width)
                if frame.rgb.shape[:2] != shape:
                    raise ValueError(f"source RGB shape changed at frame {index}")
                person = np.zeros((height, width), bool)
                for frames in frames_by_revision:
                    entry = frames[index]
                    person |= entry["person"]
                removal = cv2.dilate(person.astype(np.uint8), person_kernel).astype(bool)
                if config.object_ids:
                    usable = [column for column in range(len(config.object_ids))
                              if pose_valid[index, column]]
                    if usable:
                        removal |= projected_object_silhouette(
                            [vertices[column] for column in usable],
                            poses[index, usable], K, T, shape,
                            hull_dilation_px=config.object_hull_dilation_px)
                rgb[index] = frame.rgb
                excluded[index] = removal
                foreground |= removal
                rgb_hashes.append(
                    hashlib.sha256(np.ascontiguousarray(frame.rgb).tobytes()).hexdigest())
                emit(stage="camera_plate", camera=camera, frame=index, total=count)

            plate_config = config.plate
            plate, holes, support = _temporal_medoid_plate(
                np.asarray(rgb), np.asarray(excluded), None, plate_config)

            depth_stack = np.asarray(
                [reader.read(camera, index, max_width=width).depth_m for index in indices],
                np.float32)
            measured, valid = _measured_background_depth(
                depth_stack, foreground, {"K": K, "T_world_camera": T}, plate_config)
        finally:
            del rgb, excluded
            for path in sorted(work.rglob("*"), reverse=True):
                path.rmdir() if path.is_dir() else path.unlink()
            work.rmdir()

        plate_path = run.directory / "plate.png"
        holes_path = run.directory / "holes.png"
        if not cv2.imwrite(str(plate_path), cv2.cvtColor(plate, cv2.COLOR_RGB2BGR)):
            raise OSError("plate write failed")
        if not cv2.imwrite(str(holes_path), holes.astype(np.uint8) * 255):
            raise OSError("holes write failed")
        depth_path = run.directory / "depth.npz"
        np.savez_compressed(depth_path, depth_m=measured, valid=valid)

        camera_meta = {
            "schema": "viki_camera_plate_camera_v1",
            "id": camera,
            "width": int(width),
            "height": int(height),
            "K": K.tolist(),
            "T_world_camera": T.tolist(),
            "coordinate_frame": world,
            "depth_units": "metres",
            "registration": registration,
            "frames": count,
            "source": {"episode": str(source_ep.root), "raw": str(source_ep.raw_dir)},
        }
        atomic_json(run.directory / "camera.json", camera_meta)

        preview = plate.copy()
        preview[support] = (preview[support] * .7
                            + np.array([0, 60, 0])).clip(0, 255).astype(np.uint8)
        preview[holes] = (preview[holes] * .5
                          + np.array([90, 0, 0])).clip(0, 255).astype(np.uint8)
        if not cv2.imwrite(str(run.directory / "preview.png"),
                           cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
            raise OSError("preview write failed")

        mask_pins = [{"revision": revision["run_id"],
                      "directory": revision["masks"],
                      "files": [{"frame": index, "path": str(entry["path"]),
                                 "sha256": _file_sha256(entry["path"])}
                                for index, entry in enumerate(frames)]}
                     for revision, frames in zip(revisions, frames_by_revision)]
        layers = {
            "schema": "viki_camera_plate_layers_v2",
            "camera": camera,
            "camera_calibration": {key: camera_meta[key]
                                   for key in ("id", "width", "height", "K", "T_world_camera")},
            "coordinate_frame": world,
            "frames": count,
            "source_timestamps_us": stamps,
            "timestamps_us": stamps,
            "source_clock": _stamps(stamps),
            "action_clock": _stamps(stamps),
            "clock_policy": "action clock initialised to the captured source clock; "
                            "no plan is a prerequisite",
            "background_support_frames": count,
            "hole_fraction": float(holes.mean()),
            "support_fraction": float(support.mean()),
            "source_rgb": {"episode": str(source_ep.root), "camera": camera,
                           "sha256": rgb_hashes},
            "source_rgb_sha256": digest(rgb_hashes),
            "masks": mask_pins,
            "mask_source_hash": digest([entry["sha256"] for pin in mask_pins
                                        for entry in pin["files"]]),
            "object_mask": ("projected supplied-mesh convex hull + "
                            f"{config.object_hull_dilation_px}px padding, removal only"
                            if config.object_ids else "none"),
            "object_meshes": [[name, str(path)] for name, path in mesh_paths.items()],
            "object_tracks": (None if not config.object_ids
                              else str(Path(config.object_tracks).expanduser().resolve())),
            "object_tracks_sha256": (None if not config.object_ids else _file_sha256(
                Path(config.object_tracks).expanduser().resolve())),
            "object_track_provenance": config.object_track_provenance,
            "depth_policy": "source sample indices 0, middle, last; temporal and local "
                            "consistency; workspace-plane check removes only; no filling",
            "depth_sample_frames": list(indices),
            "depth_archive": "depth.npz",
            "depth_unknown": "NaN",
            "background_depth_valid_fraction": float(valid.mean()),
            "reviewed_overrides": None,
            "reviewed_input": "not_used",
            "pose_estimation": "not_performed",
            "contact_geometry": "not_inferred",
            "synthesis_ready": False,
        }
        atomic_json(run.directory / "layers.json", layers)

        # Readback before completion: every published artifact must decode to
        # exactly the values that were computed.
        readback_plate = cv2.cvtColor(
            _readback_image(plate_path, "plate", shape), cv2.COLOR_BGR2RGB)
        readback_holes = _readback_image(holes_path, "holes", shape) > 0
        if not np.array_equal(readback_plate, plate):
            raise RuntimeError("plate readback differs")
        if not np.array_equal(readback_holes, holes):
            raise RuntimeError("holes readback differs")
        with np.load(depth_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["depth_m"], measured, equal_nan=True):
                raise RuntimeError("depth readback differs")
            if not np.array_equal(saved["valid"], valid):
                raise RuntimeError("depth valid readback differs")
            if saved["depth_m"].dtype != np.float32:
                raise RuntimeError("depth readback dtype differs")
        if json.loads((run.directory / "layers.json").read_text()) != layers:
            raise RuntimeError("layers readback differs")
        if json.loads((run.directory / "camera.json").read_text()) != camera_meta:
            raise RuntimeError("camera readback differs")

        run.complete([plate_path, holes_path, depth_path, run.directory / "camera.json",
                      run.directory / "layers.json", run.directory / "preview.png"],
                     metrics={"camera": camera, "frames": count,
                              "hole_fraction": float(holes.mean()),
                              "depth_valid_fraction": float(valid.mean()),
                              "person_removal_dilation_px": config.person_mask_dilation_px,
                              "object_hull_dilation_px": (config.object_hull_dilation_px
                                                          if config.object_ids else None),
                              "regeneration": "from_recording",
                              "synthesis_ready": False})
        return CameraPlateResult(run.run_id, str(run.directory), layers)
