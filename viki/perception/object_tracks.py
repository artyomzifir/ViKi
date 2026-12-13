"""Validated recorded object poses; supplied priors retain their provenance."""
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np

from viki.contracts import Episode, ObjectPoseBatch, RecordedObjectTrack
from viki.perception.object_model import OBJECT_MODEL_SCHEMA
from viki.perception.recorded import RecordedSceneReader
from viki.runs import stage_provenance


def inspect_object_tracks(ep: Episode):
    if not ep.object_models_npz.is_file():
        return {"objects":[],"available":False,"reason":"Run scene/object-model perception or supply object_models.npz first."}
    with np.load(ep.object_models_npz,allow_pickle=False) as data:
        if str(data["schema"]) != OBJECT_MODEL_SCHEMA:
            raise ValueError("unsupported object-model schema")
        ids,labels = data["object_ids"],data["object_labels"]
        confidence = data["track_confidence"]
        return {"available":True,"objects":[{"object_id":int(i),"label":str(label),
                    "frames":len(confidence),"median_confidence":float(np.median(confidence[:,j]))}
                    for j,(i,label) in enumerate(zip(ids,labels))],
                "provenance":stage_provenance(ep,"object_model")}


def load_recorded_object_track(ep: Episode, object_id=None) -> RecordedObjectTrack:
    check = stage_provenance(ep,"object_model")
    if check["state"] not in {"current","unknown"}:
        raise ValueError("object-model inputs are stale or incomplete")
    with np.load(ep.object_models_npz,allow_pickle=False) as data:
        if str(data["schema"]) != OBJECT_MODEL_SCHEMA:
            raise ValueError("unsupported object-model schema")
        ids = np.asarray(data["object_ids"])
        labels = np.asarray(data["object_labels"]).astype(str)
        if object_id is None:
            candidates = ids[labels=="manipulated_object"]
            if len(candidates)!=1:
                candidates = ids
            if len(candidates)!=1:
                raise ValueError("select one object ID explicitly")
            object_id = int(candidates[0])
        columns = np.flatnonzero(ids==object_id)
        if len(columns)!=1:
            raise ValueError(f"unknown or duplicate object ID {object_id}")
        j=int(columns[0])
        R=np.asarray(data["rotation_world_object"][:,j],float)
        t=np.asarray(data["translation_world"][:,j],float)
        confidence=np.asarray(data["track_confidence"][:,j],np.float32)
        contact=np.asarray(data["contact"][:,j],bool)
        offsets=np.asarray(data["model_offsets"],int)
        support=np.asarray(data["model_xyz_object"][offsets[j]:offsets[j+1]],np.float32)
        upstream=json.loads(str(data["metrics_json"])) if "metrics_json" in data else {}
        explicit_world=str(data["coordinate_frame"]) if "coordinate_frame" in data else None
    with RecordedSceneReader(ep) as reader:
        world=reader.coordinate_frame
        stamps=np.asarray([int(row["sync_us"]) for row in reader.timestamps],np.int64)
    n=len(stamps)
    if (n<1 or np.any(np.diff(stamps)<=0) or R.shape!=(n,3,3) or t.shape!=(n,3)
            or confidence.shape!=(n,) or contact.shape!=(n,)):
        raise ValueError("object track must share the recorded integer microsecond clock")
    if (not np.isfinite(R).all() or not np.isfinite(t).all() or not np.isfinite(confidence).all()
            or np.any((confidence<0)|(confidence>1)) or not np.allclose(R.swapaxes(-1,-2)@R,np.eye(3),atol=1e-4)
            or not np.allclose(np.linalg.det(R),1,atol=1e-4)):
        raise ValueError("object poses must be finite rigid transforms with valid confidence")
    if explicit_world and explicit_world!=world:
        raise ValueError("object track and recording world frames differ")
    if support.ndim!=2 or support.shape[1]!=3 or len(support)<4 or not np.isfinite(support).all():
        raise ValueError("object model needs a finite canonical surface prior")
    T=np.tile(np.eye(4),(n,1,1));T[:,:3,:3]=R;T[:,:3,3]=t
    metadata=json.loads(ep.meta_path.read_text()) if ep.meta_path.is_file() else {}
    provenance={"stage":check,"model_metrics":upstream,
                "recording_prior":{k:metadata[k] for k in ("probe_source","demo_crop") if k in metadata},
                "world_policy":"declared" if explicit_world else "inherited_recording_world",
                "pose_estimated_by_asset_stage":False}
    return RecordedObjectTrack(int(object_id),str(labels[j]),world,stamps,T,confidence,contact,support,provenance)


_SUPPLIED_TRACK_KEYS = ("poses_world", "object_ids", "valid", "timestamps_us", "world_frame")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _check_min_confidence(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("min_confidence must be a number in [0, 1]")
    threshold = float(value)
    if not np.isfinite(threshold) or not 0. <= threshold <= 1.:
        raise ValueError("min_confidence must be a number in [0, 1]")
    return threshold


def _require_pose_provenance(value):
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("explicit pose_provenance must be a non-empty string")
        return value
    if isinstance(value, Mapping):
        declaration = dict(value)
        if not declaration:
            raise ValueError("explicit pose_provenance must not be empty")
        return declaration
    raise ValueError("explicit pose_provenance must be a string or a non-empty mapping")


def _select_columns(available, selection) -> list[int]:
    """Column indices for ``selection`` names, in the caller's order."""
    if isinstance(selection, str):
        raise ValueError("object_ids must be a sequence of IDs, not a single string")
    names = tuple(str(name) for name in selection)
    if not names:
        raise ValueError("object_ids must select at least one object")
    if len(set(names)) != len(names):
        raise ValueError(f"object_ids must be unique, got {names}")
    positions = {}
    for column, name in enumerate(available):
        positions.setdefault(name, []).append(column)
    columns = []
    for name in names:
        found = positions.get(name, [])
        if not found:
            raise ValueError(f"unknown object ID {name!r}")
        if len(found) != 1:
            raise ValueError(f"duplicate object ID {name!r} in the source archive")
        if not name.strip():
            raise ValueError("object_ids must be non-empty names")
        columns.append(found[0])
    return columns


def _supplied_batch(path: Path, selection, declaration) -> ObjectPoseBatch:
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in _SUPPLIED_TRACK_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"supplied object track lacks keys {missing}")
        ids = tuple(str(value) for value in np.asarray(data["object_ids"]).ravel())
        poses = np.asarray(data["poses_world"], dtype=float)
        valid = np.asarray(data["valid"])
        times = np.asarray(data["timestamps_us"])
        world = str(np.asarray(data["world_frame"]).item())
    count = int(times.shape[0]) if times.ndim else 0
    if len(ids) == 0 or poses.shape != (count, len(ids), 4, 4) or \
            valid.shape != (count, len(ids)):
        raise ValueError(
            "supplied object track shapes are not aligned: expected "
            f"({count}, {len(ids)}, 4, 4) poses and ({count}, {len(ids)}) valid"
        )
    columns = list(range(len(ids))) if selection is None else _select_columns(ids, selection)
    selected_ids = tuple(ids[column] for column in columns)
    provenance = {
        "source_kind": "supplied",
        "pose_provenance": declaration,
        "input": {"path": str(path), "sha256": _sha256_file(path)},
        "world_frame": world,
        "clock": "supplied timestamps_us, unchanged",
        "selected_object_ids": list(selected_ids),
        "confidence_policy": (
            "no confidence is supplied or inferred; the archive's own valid mask "
            "is used unchanged"
        ),
        "pose_estimated_by_this_call": False,
    }
    return ObjectPoseBatch(
        times, selected_ids, poses[:, columns], valid[:, columns], world, provenance
    )


_POSE_SOURCE_KEYS = ("pose_source", "object_pose_source", "poses_provenance")


def _documented_pose_source(tracks):
    """Upstream-documented pose source, or ``None`` when nothing documents it."""
    documented = set()
    for track in tracks:
        provenance = track.provenance if isinstance(track.provenance, Mapping) else {}
        value = None
        for key in _POSE_SOURCE_KEYS:
            if key in provenance:
                value = provenance[key]
                break
        documented.add(value if isinstance(value, str) and value.strip() else None)
    if len(documented) == 1:
        return documented.pop()
    return None


def _native_batch(ep: Episode, selection, min_confidence: float) -> ObjectPoseBatch:
    """Selected native ``object_models.npz`` tracks, provenance preserved.

    The schema of this artifact does not establish that its poses were estimated
    here or anywhere: benchmark importers can write the same schema. The batch
    therefore reports ``source_kind == "native_object_models"`` and keeps every
    input ``RecordedObjectTrack.provenance`` verbatim; the pose source is
    ``"unknown"`` unless all selected tracks name one upstream.
    """
    check = inspect_object_tracks(ep)
    if not check.get("available"):
        raise ValueError(check.get("reason") or "no object models are available")
    available = [str(int(entry["object_id"])) for entry in check["objects"]]
    columns = list(range(len(available))) if selection is None else _select_columns(
        available, selection
    )
    selected_ids = tuple(available[column] for column in columns)
    tracks = [load_recorded_object_track(ep, int(name)) for name in selected_ids]

    first = tracks[0]
    times = np.asarray(first.timestamps_us)
    frame = first.coordinate_frame
    for track in tracks[1:]:
        if not np.array_equal(np.asarray(track.timestamps_us), times):
            raise ValueError(
                "selected object tracks are on different clocks; no interpolation "
                "is performed"
            )
        if track.coordinate_frame != frame:
            raise ValueError(
                "selected object tracks are expressed in different world frames"
            )

    poses = np.stack([track.T_world_object for track in tracks], axis=1)
    confidence = np.stack([track.confidence for track in tracks], axis=1)
    valid = confidence >= min_confidence
    documented_source = _documented_pose_source(tracks)
    provenance = {
        "source_kind": "native_object_models",
        "pose_source": documented_source if documented_source else "unknown",
        "pose_source_documented_upstream": documented_source is not None,
        "min_confidence": min_confidence,
        "valid_rule": "upstream confidence >= min_confidence; confidence is not recomputed",
        "clock": "recording timestamps_us",
        "world_frame": frame,
        "inputs": [
            {
                "object_id": track.object_id,
                "label": track.label,
                "provenance": track.provenance,
            }
            for track in tracks
        ],
        "pose_estimated_by_this_call": False,
    }
    return ObjectPoseBatch(times, selected_ids, poses, valid, frame, provenance)


def load_object_pose_batch(
    ep: Episode,
    *,
    tracks_path=None,
    object_ids=None,
    pose_provenance=None,
    min_confidence=.5,
) -> ObjectPoseBatch:
    """Normalize one declared object-pose input into an :class:`ObjectPoseBatch`.

    ``tracks_path`` reads an existing supplied archive with keys
    ``poses_world``, ``object_ids``, ``valid``, ``timestamps_us`` and
    ``world_frame``; ``pose_provenance`` must then explicitly declare where the
    poses came from, and the batch is always ``source_kind == "supplied"`` with
    the archive's poses, timestamps and valid mask kept unchanged — no confidence
    is supplied or inferred. Without ``tracks_path`` the native
    ``object_models.npz`` tracks are read through the public
    :func:`inspect_object_tracks` / :func:`load_recorded_object_track` APIs; the
    batch is ``source_kind == "native_object_models"``, validity means
    ``confidence >= min_confidence`` (upstream confidence, not recomputed), and
    the pose source is ``"unknown"`` unless the upstream provenance documents it,
    because the artifact schema alone does not prove the poses were estimated.
    Selected objects share one clock and world frame exactly; columns keep the
    caller's ID order; nothing is interpolated and no pose is estimated here.
    """
    threshold = _check_min_confidence(min_confidence)
    if tracks_path is not None:
        if pose_provenance is None:
            raise ValueError(
                "explicit pose_provenance is required for a supplied object track"
            )
        declaration = _require_pose_provenance(pose_provenance)
        path = Path(tracks_path)
        if not path.is_file():
            raise ValueError(f"supplied object track does not exist: {path}")
        return _supplied_batch(path, object_ids, declaration)
    if pose_provenance is not None:
        raise ValueError(
            "pose_provenance applies only to a supplied tracks_path; native "
            "object-model provenance is preserved from its inputs"
        )
    return _native_batch(ep, object_ids, threshold)
