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
- Re-checked every imported input SHA-256 immediately before `complete`; late
  drift leaves the run incomplete. Copied `plate.png`/`holes.png` are compared
  to the pinned caller hash, not merely the bytes read at copy time.
- Images decode with `IMREAD_UNCHANGED`: uint8 RGB/RGBA only (alpha dropped),
  16-bit and grayscale plates are rejectedable instead of silently quantised;
  `holes.png` must be an 8-bit single-channel mask.
- The eight archived backgrounds remain untouched. The script was left in
  `scripts/` for now (benchmark move or removal waits for the CLI).
- Focused tests for the new guards were added but **not run** (host suite not
  available in this root review); only syntax compilation was checked.
