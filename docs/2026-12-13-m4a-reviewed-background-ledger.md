# M4a ledger — reviewed camera backgrounds

- Moved `restore_camera_background` to `viki/reconstruction/background.py`.
  `viki.synthesis.background` is now a thin compatibility re-export; the neural
  restoration branch is byte-for-byte unchanged apart from relative imports.
- Added public `viki.reconstruction.import_camera_background`: reviewed
  photographic input import, not regeneration.
- Validation is pre-allocation: absolute resolved paths, exact per-file SHA-256
  map, non-empty provenance, strict camera/world/clocks, RGB dimensions and
  plate/holes consistency, measured depth validity/NaN.
- Run `scene_background` writes `background.png`, `background_depth.npz`,
  `background.json`, `layers.json` (and pinned plate/holes); completion follows
  output readback. Metadata keeps `synthesis_ready=false` and
  `grasp_success=unverified`.
- Added `scripts/import_reviewed_rig_backgrounds.py` for the eight archived
  reviewed plates and exact RGB/depth/NaN/provenance checks.
- Focused tests were authored but **not run** in this step. Archived data and
  baselines were not edited.
