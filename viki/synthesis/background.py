"""Versioned photographic camera backgrounds with local restoration backends."""
import json
from pathlib import Path
import time

import cv2
import numpy as np

from viki.reconstruction import create_restorer, exclusive_scene_gpu
from viki.runs import recording, atomic_json, freshness, manifest_path


@exclusive_scene_gpu
def restore_camera_background(ep, layers_dir, backend, *, model_dir='models/reconstruction',
                              initial_background_run=None, edit_mask=None, report=None):
    layers_dir = Path(layers_dir)
    source = layers_dir / 'layers.json'
    metadata = json.loads(source.read_text())
    plate = layers_dir / 'plate.png'
    mask = layers_dir / 'holes.png'
    rgb = cv2.cvtColor(cv2.imread(str(plate)), cv2.COLOR_BGR2RGB)
    holes = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE) > 0
    if rgb.shape[:2] != holes.shape:
        raise ValueError('background and removal mask dimensions differ')
    if backend not in {'lama', 'migan', 'flux_klein'}:
        raise ValueError('unsupported local restoration backend')
    inputs = [source, plate, mask]
    starting_rgb = rgb
    active_mask = holes
    if initial_background_run:
        if freshness(ep, 'scene_background', initial_background_run)['state'] != 'current':
            raise ValueError('initial background is stale or incomplete')
        directory = manifest_path(ep, 'scene_background', initial_background_run).parent
        initial = json.loads((directory / 'background.json').read_text())
        if initial['camera'] != metadata['camera_calibration']:
            raise ValueError('initial background camera differs')
        starting_rgb = cv2.cvtColor(cv2.imread(str(directory / 'background.png')), cv2.COLOR_BGR2RGB)
        if starting_rgb.shape != rgb.shape or not np.array_equal(starting_rgb[~holes], rgb[~holes]):
            raise ValueError('initial background changed protected observed pixels')
        inputs += [directory / 'background.png', directory / 'background.json']
    if edit_mask:
        active_mask = cv2.imread(str(edit_mask), cv2.IMREAD_GRAYSCALE) > 0
        if active_mask.shape != holes.shape or np.any(active_mask & ~holes):
            raise ValueError('refinement mask must stay inside the original edit region')
        inputs.append(Path(edit_mask))
    emit = report or (lambda **_: None)
    with recording(ep, 'scene_background', config={'backend': backend,
                   'camera': metadata['camera'], 'layers_dir': str(layers_dir),
                   'initial_background_run': initial_background_run, 'edit_mask': edit_mask},
                   inputs=inputs) as run:
        if initial_background_run:
            run.add_dependency('scene_background', initial_background_run)
        restorer = create_restorer(backend, model_dir, report=emit)
        try:
            weights = getattr(restorer, 'weights_paths', [restorer.weights_path])
            run.add_inputs(weights)
            run.save()
            emit(stage='restore_camera_background', run_id=run.run_id, backend=backend)
            started = time.monotonic()
            restored = np.asarray(restorer(starting_rgb, active_mask))
            elapsed = time.monotonic() - started
            if restored.shape != rgb.shape or restored.dtype != np.uint8:
                raise ValueError('restoration changed image dimensions or dtype')
            if not np.array_equal(restored[~holes], rgb[~holes]):
                raise ValueError('restoration altered protected observed pixels')
            if not np.array_equal(restored[~active_mask], starting_rgb[~active_mask]):
                raise ValueError('restoration altered pixels outside its refinement mask')
            output = run.directory / 'background.png'
            if not cv2.imwrite(str(output), cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)):
                raise OSError('background image write failed')
            value = {'backend': backend, 'camera': metadata['camera_calibration'],
                'coordinate_frame': metadata['coordinate_frame'], 'source_layers': str(source),
                'frames': metadata['frames'], 'timestamps_us': metadata['timestamps_us'],
                'model': restorer.metadata, 'inference_seconds': elapsed,
                'edited_fraction': float(holes.mean()), 'protected_pixels_unchanged': True,
                'active_edit_fraction': float(active_mask.mean()),
                'initial_background_run': initial_background_run,
                'background_policy': 'one static restored plate per calibrated camera',
                'synthesis_ready': False}
            atomic_json(run.directory / 'background.json', value)
            run.complete([output, run.directory / 'background.json'], metrics={
                'backend': backend, 'inference_seconds': elapsed, 'edited_fraction': float(holes.mean()),
                'protected_pixels_unchanged': True, 'synthesis_ready': False})
            return {'run_id': run.run_id, 'path': str(run.directory), 'metadata': value}
        finally:
            restorer.close()
