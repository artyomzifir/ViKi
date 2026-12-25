"""Deterministic condition manifests for the agreed RQ1–3 protocols."""
from dataclasses import dataclass
from itertools import combinations
import hashlib
import json
from pathlib import Path

C5 = (
    'subject_1-20231025_165502', 'subject_2-20231022_201316',
    'subject_3-20231024_154531', 'subject_4-20231026_163223',
    'subject_7-20231023_162803',
)
S6 = (*C5, 'subject_9-20231027_123403')
CAMERAS = tuple(sorted((
    '105322251564', '043422252387', '037522251142', '105322251225',
    '108222250342', '117222250549', '046122250168', '115422250549',
)))
# Internal imports are authorised for RQs. Remaining prerequisites are data/configuration.
PENDING = {
    'hand': 'frozen camera sets and frame window required',
    'object': 'source archive or pinned semantic-cloud run required',
    'masks': 'M2 table-plane prompts and M1 oracle-box control are automatic; SAM/pinned clouds required at execution',
    'ik': 'frozen bases and source window required; existing arm-only IK is reused',
    'selection': 'selection.json must be frozen on D9 before evaluation',
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class Condition:
    rq: int
    series: str
    episode: str
    factors: tuple
    requires: tuple

    @property
    def key(self):
        return hashlib.sha256(canonical(self.as_dict()).encode()).hexdigest()

    def as_dict(self):
        return dict(rq=self.rq, series=self.series, episode=self.episode,
                    factors=dict(self.factors), requires=list(self.requires))


def conditions(rq: int, plan: Path):
    """Requested conditions, including blocked ones. No computation is performed."""
    episodes = [s['id'] for s in json.loads(plan.read_text())['sequences']]
    if len(episodes) != 28 or len(set(episodes)) != 28:
        raise ValueError('expected 28 distinct pinned HO-Cap episodes')
    if not set(S6).issubset(episodes):
        raise ValueError('C5/S6 absent from HO-Cap plan')
    rows = []

    def add(series, ep, requires, **factors):
        rows.append(Condition(rq, series, ep, tuple(sorted(factors.items())), tuple(requires)))

    if rq == 1:
        for ep in C5:
            for k in range(1, 9):
                for cams in combinations(CAMERAS, k):
                    add('1.1', ep, ['hand'], cameras=cams, method='RGBD' if k == 1 else 'F5')
            for k in (2, 4, 8):
                for camera in ('046122250168', '105322251225'):
                    for shift in (0, -1, 1, -2, 2, -3, 3, -5, 5):
                        add('1.4', ep, ['hand'], camera_count=k,
                            shift_camera=camera, shift_frames=shift)
        for ep in episodes:
            for k in (2, 4, 8):
                for method in ('F1', 'F2', 'F3', 'F4', 'F5'):
                    add('1.2', ep, ['hand'], camera_count=k, method=method)
            for method in ('T1', 'T2', 'T3', 'T4', 'T5'):
                add('1.3', ep, ['hand'], camera_count=8, method=method)
    elif rq == 2:
        for ep in S6:
            for slot in range(1, 5):
                for cam in CAMERAS:
                    for source in ('M1', 'M2'):
                        add('2.1', ep, ['masks'], object_slot=slot, camera=cam, masks=source)
                for source in ('M0', 'M1', 'M2'):
                    add('2.3', ep, ['object'] + ([] if source == 'M0' else ['masks']),
                        object_slot=slot, masks=source, method='O5')
        for ep in episodes:
            for slot in range(1, 5):
                for method in ('O1', 'O2', 'O3', 'O4', 'O5'):
                    add('2.2', ep, ['object'], object_slot=slot, masks='M0', method=method)
    elif rq == 3:
        for ep in episodes:
            for arm in ('ur10', 'iiwa14'):
                for method in ('B1', 'B2', 'B3', 'B4'):
                    variants = ('C0', 'C3', 'C4', 'C5', 'C6') if method in ('B1', 'B2') else tuple(f'C{i}' for i in range(8))
                    for variant in variants:
                        add('3.1-3.3', ep, ['ik'], arm=arm, method=method, ablation=variant, source='P2')
                for source in ('P1', 'P2'):
                    add('3.4', ep, ['ik', 'selection'], arm=arm, source=source, method='selected')
    else:
        raise ValueError('supported RQs are 1, 2 and 3')
    return rows
