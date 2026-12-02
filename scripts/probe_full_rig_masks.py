from pathlib import Path
import json
import cv2
import numpy as np
from viki.contracts import Episode
from viki.perception import RecordedSceneReader
from viki.reconstruction.masking import SAMRefinedSegmenter
root=Path('data/datasets/hocap_full_rig_shadow_20261123')
split=json.loads((root/'split.json').read_text());ep=Episode(Path(split['episode']))
s=SAMRefinedSegmenter('models/reconstruction',.3)
rows=[];metrics=[]
with RecordedSceneReader(ep,split['fit_cameras']) as r:
    for camera in r.camera_ids:
        panels=[]
        for index in (0,415):
            frame=r.read(camera,index,max_width=640);m=s(frame.rgb)
            overlay=frame.rgb.copy();overlay[m['person']]=[255,50,50]
            overlay[m['objects']]=[50,50,255]
            panels.extend([frame.rgb,overlay])
            metrics.append({'camera':camera,'frame':index,'person_fraction':float(m['person'].mean()),'object_fraction':float(m['objects'].mean())})
        row=cv2.resize(np.concatenate(panels,axis=1),(1280,240))
        cv2.putText(row,camera,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
        rows.append(row)
cv2.imwrite(str(root/'mask_probe.jpg'),cv2.cvtColor(np.concatenate(rows),cv2.COLOR_RGB2BGR))
(root/'mask_probe.json').write_text(json.dumps(metrics,indent=2));print(metrics,flush=True)
s.close()
