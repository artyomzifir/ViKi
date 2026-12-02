"""Materialize a full HO-Cap clip with a physically isolated held-out camera.

Run in Docker with the source archive directory mounted read-only. This command
only imports recording media and reference GT; it never promotes GT to training.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
from scripts.run_hocap_batch import stage_sequence, ALL_CAMERAS
from viki.benchmark import import_sequence


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--archives', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sequence', default='subject_1-20231025_170105')
    p.add_argument('--heldout', default='046122250168', choices=ALL_CAMERAS)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    split = a.out / 'split.json'
    if split.exists():
        raise FileExistsError('refusing to alter an existing frozen split')
    hashes = {}
    for name in (a.sequence+'.tar','calibration.tar','sequence_labels.tar'):
        h = hashlib.sha256()
        with (a.archives/name).open('rb') as f:
            for b in iter(lambda:f.read(8*1024**2), b''): h.update(b)
        hashes[name] = h.hexdigest()
    protocol = {'schema':'viki_camera_holdout_v1','sequence':a.sequence,
                'fit_cameras':[c for c in ALL_CAMERAS if c != a.heldout],
                'heldout_camera':a.heldout,'selection':'fixed serial before decoding',
                'source_archive_sha256':hashes,'status':'materializing',
                'forbidden_fit_inputs':['heldout RGB-D','reference masks','GT joints','old eight-camera object models']}
    split.write_text(json.dumps(protocol,indent=2)+'\n')
    staging = a.out / '_source'
    subject, sequence = stage_sequence(a.archives,a.sequence,staging,ALL_CAMERAS)
    r = import_sequence(staging,subject,sequence,out_root=a.out/'episodes',cameras=ALL_CAMERAS,depth_frame='color')
    if r.skipped: raise ValueError(r.skipped)
    ep = r.episode_dir
    # Reserve a separate episode-shaped recording, outside all fit raw globbing.
    evaluation = ep/'evaluation'/'heldout'
    (evaluation/'raw').mkdir(parents=True)
    for name in (a.heldout+'.mp4',a.heldout+'_depth'):
        shutil.move(str(ep/'raw'/name),str(evaluation/'raw'/name))
    for name in ('intrinsics.json','extrinsics.json','timestamps.json'):
        value = json.loads((ep/'raw'/name).read_text())
        # timestamps is a per-camera dict in the capture contract.
        if isinstance(value,dict) and a.heldout in value:
            (evaluation/'raw'/name).write_text(json.dumps({a.heldout:value[a.heldout]},indent=2))
            value.pop(a.heldout)
            (ep/'raw'/name).write_text(json.dumps(value,indent=2))
        else: shutil.copy2(ep/'raw'/name,evaluation/'raw'/name)
    meta = json.loads((ep/'meta.json').read_text())
    fit_meta = dict(meta)
    if isinstance(meta.get('cameras'),dict):
        fit_meta['cameras']={c:v for c,v in meta['cameras'].items() if c!=a.heldout}
        meta['cameras']={a.heldout:meta['cameras'][a.heldout]}
    elif isinstance(meta.get('cameras'),list):
        fit_meta['cameras']=[c for c in meta['cameras'] if c!=a.heldout]
        meta['cameras']=[a.heldout]
    fit_meta['camera_role']='fit'; meta['camera_role']='evaluation_only'
    (ep/'meta.json').write_text(json.dumps(fit_meta,indent=2))
    (evaluation/'meta.json').write_text(json.dumps(meta,indent=2))
    protocol.update(status='ready',frames=r.n_frames,episode=str(ep),evaluation_episode=str(evaluation))
    split.write_text(json.dumps(protocol,indent=2)+'\n')
    shutil.copy2(split,ep/'raw'/'camera_split.json')
    print(json.dumps(protocol,indent=2),flush=True)
    shutil.rmtree(staging)

if __name__ == '__main__': main()
