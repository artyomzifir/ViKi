"""Deterministic per-condition protocol JSON generation for RQ1."""
import csv
import json
from collections import Counter
from pathlib import Path

from .design import conditions
from .smoke import episode_path


def rq1_protocol(series, total_frames, camera_sets, wrist_speed_threshold):
    """Return the frozen settings consumed by RQ-1.py --condition --protocol."""
    total_frames = int(total_frames)
    if series == '1.1':
        return dict(frames=total_frames, start_frame=0)
    if series in ('1.2', '1.3'):
        if not camera_sets:
            raise ValueError('camera_sets required for 1.2 and 1.3')
        return dict(frames=total_frames, start_frame=0,
                    camera_sets=camera_sets)
    if series == '1.4':
        if not camera_sets:
            raise ValueError('camera_sets required for 1.4')
        if total_frames <= 10:
            raise ValueError('1.4 needs more than 10 source frames')
        if wrist_speed_threshold is None:
            raise ValueError('wrist_speed_threshold_m_s required for 1.4')
        return dict(frames=total_frames - 10, start_frame=5,
                    camera_sets=camera_sets,
                    wrist_speed_threshold_m_s=float(wrist_speed_threshold))
    raise ValueError(f'unsupported RQ1 series {series!r}')


def write_rq1_protocols(dataset, plan, camera_sets_path, out, *,
                        root=None, wrist_speed_threshold=None):
    """Write one protocol JSON per RQ1 condition key plus an index CSV."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    out = Path(out)
    if not out.is_absolute():
        out = root / out
    camera_data = json.loads(Path(camera_sets_path).read_text())
    camera_sets = camera_data.get('camera_sets')
    if not camera_sets:
        raise ValueError('camera_sets missing from camera selection file')
    threshold = (wrist_speed_threshold if wrist_speed_threshold is not None
                 else camera_data.get('wrist_speed_threshold_m_s'))
    rows = conditions(1, Path(plan))
    cache = {}
    out.mkdir(parents=True, exist_ok=True)
    index = []
    counts = Counter()
    for row in rows:
        if row.episode not in cache:
            ep = episode_path(Path(dataset), row.episode)
            cache[row.episode] = (ep, len(json.loads((ep / 'raw/timestamps.json').read_text())))
        ep, total = cache[row.episode]
        protocol = rq1_protocol(row.series, total, camera_sets, threshold)
        path = out / f'{row.key}.json'
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n')
        try:
            protocol_path = str(path.relative_to(root))
        except ValueError:
            protocol_path = str(path)
        index.append(dict(key=row.key, series=row.series, episode=row.episode,
                          factors=json.dumps(dict(row.factors), sort_keys=True),
                          protocol=protocol_path))
        counts[row.series] += 1
    with (out / 'index.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['key','series','episode','factors','protocol'])
        writer.writeheader()
        writer.writerows(index)
    summary = dict(conditions=len(index), series=dict(sorted(counts.items())),
                   output=str(out), wrist_speed_threshold_m_s=threshold)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    return summary
