"""Bounded archive diagnostics, with no reconstruction or IK claims."""
import json
from pathlib import Path
import numpy as np


def episode_path(dataset, episode):
    matches = list(Path(dataset).glob(episode.replace('-', '_') + '_*'))
    if len(matches) != 1:
        raise ValueError(f'expected one compact episode for {episode}, found {len(matches)}')
    return matches[0]


def input_paths(ep, rq):
    common = [ep / 'meta.json', ep / 'raw/timestamps.json']
    if rq == 1:
        return common + [ep / p for p in ('raw/observations.npz', 'raw/observations_meta.json', 'raw/joints3d.npz', 'cln.npz', 'gt/joints3d_world.npz')]
    if rq == 2:
        return common + [ep / 'gt/object_poses_world.npz', ep / 'intermediates/segmentation/hocap-oracle-v1/object_models.npz', ep / 'intermediates/segmentation/hocap-oracle-v1/meta.json']
    return common + [ep / 'cln.npz', ep / 'gt/joints3d_world.npz']


def metric_mm(prediction, reference, eligible):
    prediction, reference = np.asarray(prediction, float), np.asarray(reference, float)
    if prediction.shape != reference.shape or prediction.shape[-1] != 3 or np.shape(eligible) != reference.shape[:-1]:
        raise ValueError('coordinate/validity shapes differ')
    valid = np.asarray(eligible, bool) & np.isfinite(reference).all(-1)
    pairs = valid & np.isfinite(prediction).all(-1)
    err = np.linalg.norm(prediction - reference, axis=-1)[pairs] * 1000
    return dict(reference_count=int(valid.sum()), matched_count=int(pairs.sum()),
                coverage=float(pairs.sum() / valid.sum()) if valid.any() else None,
                mpjpe_mm=float(err.mean()) if err.size else None,
                median_mm=float(np.median(err)) if err.size else None,
                p95_mm=float(np.percentile(err, 95)) if err.size else None)


def check_clock(ep, start, frames):
    ticks = json.loads((ep / 'raw/timestamps.json').read_text())
    times = np.asarray([t['sync_us'] for t in ticks], np.int64)
    if len(times) < start + frames or np.any(np.diff(times) <= 0):
        raise ValueError('short or non-monotone source clock')
    return times[start:start + frames]


def run(ep, rq, start, frames):
    times = check_clock(ep, start, frames)
    span = slice(start, start + frames)
    meta = json.loads((ep / 'meta.json').read_text())
    if meta.get('source') != 'hocap':
        raise ValueError('expected HO-Cap source')
    if rq in (1, 3):
        from viki.contracts import LM
        with np.load(ep / 'gt/joints3d_world.npz', allow_pickle=False) as gt, np.load(ep / 'cln.npz', allow_pickle=False) as cln:
            if list(gt['joint_order']) != [lm.name for lm in LM] or not np.array_equal(cln['landmark_ids'], np.arange(21)):
                raise ValueError('landmark order mismatch')
            if str(gt['world_frame']) != 'hocap_tag_1' or str(cln['coordinate_frame']) != 'hocap_tag_1':
                raise ValueError('world-frame mismatch')
            if not np.array_equal(gt['frame_index'][span], np.arange(start, start + frames)) or not np.array_equal(cln['timestamps'][span], times):
                raise ValueError('frame mapping mismatch')
            rows = []
            for k in ('observed_points', 'filled_points', 'smoothed_points'):
                rows.append(dict(mode='archive_diagnostic', variant=k, frames=frames,
                    **metric_mm(cln[k][span], gt['joints_world'][span], gt['valid'][span])))
            if rq == 3:
                return rows, ['IK not executed: approval P4 required; values above measure hand inputs only']
        with np.load(ep / 'raw/observations.npz', allow_pickle=False) as obs:
            selected = (obs['frame_index'] >= start) & (obs['frame_index'] < start + frames)
            cameras = sorted(set(obs['camera_id'][selected].astype(str)))
        return rows, [f'no observations in window for {c}' for c in sorted(set(meta['cameras']) - set(cameras))]
    with np.load(ep / 'gt/object_poses_world.npz', allow_pickle=False) as gt, np.load(ep / 'intermediates/segmentation/hocap-oracle-v1/object_models.npz', allow_pickle=False) as model:
        mapping = json.loads((ep / 'intermediates/segmentation/hocap-oracle-v1/meta.json').read_text())['object_name_by_id']
        if str(gt['world_frame']) != 'hocap_tag_1':
            raise ValueError('world-frame mismatch')
        if not np.array_equal(gt['frame_index'][span], np.arange(start, start + frames)):
            raise ValueError('object frame mapping mismatch')
        names = list(gt['object_ids'].astype(str))
        rows = []
        for column, object_id in enumerate(model['object_ids']):
            name = mapping[str(int(object_id))]
            index = names.index(name)
            reference = gt['poses_world'][span, index]
            valid = gt['valid'][span, index]
            predicted = np.tile(np.eye(4), (frames, 1, 1))
            predicted[:, :3, :3] = model['rotation_world_object'][span, column]
            predicted[:, :3, 3] = model['translation_world'][span, column]
            valid_pred = (model['track_confidence'][span, column] >= .35) & np.isfinite(predicted).all((1, 2))
            pairs = np.flatnonzero(valid & valid_pred & np.isfinite(reference).all((1, 2)))
            # Local diagnostic anchor, excluded from error. Never a replacement for full-track evaluation.
            if len(pairs):
                anchor = int(pairs[0])
                predicted = predicted @ np.linalg.solve(predicted[anchor], reference[anchor])
                eligible = valid.copy()
                eligible[anchor] = False
                predicted[~valid_pred] = np.nan
                metrics = metric_mm(predicted[:, :3, 3], reference[:, :3, 3], eligible)
                sel = eligible & valid_pred
                relative = np.swapaxes(predicted[sel, :3, :3], 1, 2) @ reference[sel, :3, :3]
                angles = np.rad2deg(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2)-1)/2, -1, 1)))
                angle = float(angles.mean()) if angles.size else None
            else:
                anchor, angle = None, None
                metrics = metric_mm(np.full((frames, 3), np.nan), reference[:, :3, 3], valid)
            metrics['translation_mean_mm'] = metrics.pop('mpjpe_mm')
            metrics['translation_p95_mm'] = metrics.pop('p95_mm')
            rows.append(dict(mode='archive_diagnostic', object_id=name, frames=frames,
                             anchor_frame=start+anchor if anchor is not None else None,
                             rotation_mean_deg=angle, **metrics))
        return rows, ['archive tracks only; O1–O5 and SAM not executed']
