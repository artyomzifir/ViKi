"""Encoded previews shared by CLI and transport adapters; no FastAPI."""
import cv2
import numpy as np

from viki.perception import RecordedSceneReader


def recorded_preview(ep, camera, frame=0, *, channel="rgb", max_width=640):
    with RecordedSceneReader(ep, (camera,)) as reader:
        observation = reader.read(camera, frame, max_width=max_width)
    if channel == "rgb":
        pixels = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR)
    elif channel == "depth":
        z = observation.depth_m
        valid = observation.depth_valid
        normalized = np.zeros(z.shape, np.uint8)
        if valid.any():
            lo, hi = np.percentile(z[valid], [2, 98])
            normalized[valid] = np.clip(255 * (z[valid]-lo) / max(hi-lo, 0.001), 0, 255).astype(np.uint8)
        pixels = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        pixels[~valid] = 0
    else:
        raise ValueError("channel must be rgb or depth")
    ok, encoded = cv2.imencode(".jpg", pixels)
    if not ok:
        raise OSError("cannot encode recorded preview")
    return encoded.tobytes()
