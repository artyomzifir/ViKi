# viki.perception — video → 3-D hand skeleton

**Stage 2** · `episodes/<id>/raw/` → `rec.npz`

Offline. Decode the recorded colour + depth, run a pluggable hand-pose backend
per camera per frame, lift the 2-D detection to 3-D with measured depth,
transform into the workspace frame with the recorded extrinsics, and write
per-camera landmark trajectories. Cross-camera fusion is **not** done here — it
is deferred to `viki.prepare`.

## Files

| file | what |
|---|---|
| `extract.py` | offline orchestrator: `raw/` → `rec.npz`. Assumes depth aligned to colour (identity colour→depth projector). |
| `cloud.py` | offline Viewer cloud fusion with calibrated depth geometry, background subtraction, angular/metric depth-edge rejection, voxel deduplication and workspace crop |
| `backends/` | `HandPoseBackend` ABC + implementations — see `backends/README.md` |
| `camera_prep.py` | `prepare_frame` : `Frame` → `PreparedFrame` (RGB, depth in metres, depth K) |
| `geometry.py` | `lift_to_3d` (2-D + depth → camera-frame 3-D), `camera_landmarks_to_world` (apply extrinsics) |
| `segmentation.py` | prompted SAM 2.1 video masks and calibrated RGB-D lift |
| `object_model.py` | core/shell rigid models, robust SE(3) tracks, contact freeze and compact point decisions over a semantic cloud |
| `scene.py` | resumable episode stage: prompts → masks → semantic cloud → object models |
| `hand_angles.py` | `compute_end_effector_pose` — the single site that derives the wrist SE(3) pose from landmarks (also used by `prepare`) |
| `pipeline.py` | `SkeletonPipeline` — per-`SyncedFrameGroup` orchestration (kept for tooling; the offline path is `extract.py`) |
| `models.py` | compat re-export of the perception DTOs from `viki.contracts` |

## Contract

`cloud.py` also accepts an *experimental* per-frame depth-range bias and an
explicit alternate output directory. This never changes the canonical Viewer
cloud or raw depth. For the two-Kinect board-depth diagnosis, validation and
the corrected comparison artifact, see
[`docs/2026-10-04-two-kinect-cloud-handedness.md`](../../docs/2026-10-04-two-kinect-cloud-handedness.md).

- **in:** `PreparedFrame`, `DepthProjector` (Protocol), `CalibrationExtrinsics`.
- **out:** `rec.npz` — keys in `contracts.REC_KEYS`:
  `device_ids`, `timestamps`, `points (N,21,3)`, `landmark_ids (21,)`,
  `confidence (N,21)` *(stub: detector visibility only)*.

## Palm frame

`compute_end_effector_pose` builds the wrist rotation from the MCP knuckle
spread (INDEX→PINKY), **not** the thumb: `x = norm(MIDDLE_MCP − WRIST)`,
`z = norm(x × (PINKY_MCP − INDEX_MCP))`, `y = z × x`. Missing a required
landmark falls back to the centroid of the available palm landmarks with an
identity rotation.

## Scene perception

SAM 2.1 is intentionally isolated from the normal ViKi image because the
PyTorch CUDA wheels are several gigabytes. Build/run the dedicated profile:

The complete supported branch is one resumable command. It records `segment`
and `object_model` in `status.json`; rerunning it skips durable completed stages:

```bash
docker compose run --rm sam2 scene episodes/<id> --objects 3
```

It can also be included in the complete episode pipeline:

```bash
docker compose run --rm sam2 run episodes/<id> --scene-prompts data/prompts/<scene>.json
```

The explicit object count and dedicated image are deliberate: recordings may
contain no manipulable object, and the normal hand/IK path must not acquire a
multi-gigabyte CUDA dependency. The individual commands below remain available
for correction, inspection and recovery.

For an episode recorded against a stored empty-scene depth plate, frame-zero
prompts can first be proposed from fused 3-D foreground components:

```bash
docker compose run --rm cli auto-prompts episodes/<id> \
  --objects 3 --out data/prompts/<scene>.json
```

The proposal generator treats the largest foreground component as the operator
and compact, multi-view, colour-saturated components as object candidates. It
projects the same selected 3-D components into every RGB camera to produce a
box, a positive click, and negative clicks on the other components. Candidate
objects default to `other_dynamic`: frame-zero geometry alone cannot determine
their task role. Component measurements and thresholds remain in the prompt
JSON for audit.

```bash
docker compose build sam2
docker compose run --rm sam2 segment episodes/<id> \
  --prompts data/prompts/<scene>.json --lift-3d
```

If a long 2-D run completed but the optional 3-D lift was interrupted, reuse
the masks without rerunning SAM:

```bash
docker compose run --rm cli segment-lift episodes/<id>
```

Build the non-destructive rigid object model after the 3-D lift:

```bash
docker compose run --rm cli object-model episodes/<id>
```

The official `sam2.1_hiera_small.pt` checkpoint goes in `models/sam2/`; its
expected SHA-256 is
`6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`.
The image pins upstream commit
`2b90b9f5ceec907a1c18123530e92e794ad901a4` and PyTorch 2.8 CUDA 12.8.
The default 100-frame chunk is chosen for the repository's 11 GiB container
ceiling; reduce it when tracking more than three simultaneous instances.

Prompts use schema `viki_sam2_prompts_v1`: declare stable positive integer
object IDs and labels (`operator`, `manipulated_object`, `other_object`, or
`other_dynamic`), then give every object a frame-0 box and/or positive/negative
points for each camera. Later prompts are corrections. Coordinates are in the
original colour-video pixels.

Outputs live under
`intermediates/segmentation/sam2.1_hiera_small/`: bit-packed mask chunks,
per-camera overlay videos, prompt/model provenance, and—when `--lift-3d` is
used—mask-supported world-frame point clouds plus a provisional centroid and
visible-dimensions track. Nothing downstream reads these artifacts implicitly.
Missing or unlabelled points remain unknown, never free space.

Offline extract, SAM masks, semantic lift and object-model wrappers now write
generic manifests under `intermediates/runs/{extract,segment,segment_lift,object_model}/`.
They record source content hashes, settings, upstream runs and outputs. Detector
loading records resolved backend options and model weight hashes; SAM records
its checkpoint as an input. Consumed preset/background-depth files are also
fingerprinted. Derived observation/triangulation NPZ and JSON sidecars in `raw/`
are tracked separately from source recordings to avoid circular dependencies.

The scene orchestrator checks requested settings and freshness before resuming.
Legacy artifacts remain readable; explicit Python
`ScenePerceptionOpts(adopt_legacy=True)` retains the historical adoption behavior
with unknown provenance. Normal execution recomputes artifacts without a
matching manifest rather than certifying them retrospectively.

Both the Viewer cloud builder and the semantic RGB-D lift reject mixed depth
samples near discontinuities. The neighbourhood is specified in ray angle
(`CLOUD_EDGE_RADIUS_RAD`) and converted through the recorded depth focal length,
so it keeps the same physical meaning when recording resolution changes. The
depth jump itself is metric (`max(CLOUD_EDGE_JUMP_MM,
CLOUD_EDGE_JUMP_RELATIVE * depth)`). Exact libk4a colour-to-depth warping is on
by default so RGB and SAM masks are sampled at the same depth pixels used for
XYZ. After its one-time SDK setup, measured warmed cost is about 4.9–6.7 ms per
camera/frame. Semantic lift also applies the saved empty-scene depth plate when
available; this prevents a correct 2-D mask from admitting static background
behind the object.

`object-model` adds `object_models.npz` beside those artifacts. It does not copy
or rewrite XYZ/RGB. The archive holds a temporally supported canonical
core/shell surface, `T_world_object(t)`, tracking residual/coverage/confidence,
rotation information, an operator-proximity contact flag, and compact
accepted/reassigned/rejected/ambiguous decisions referring to point indices in
each source semantic-cloud frame. Shell promotion is disabled on contact
frames. This is a supported perception artifact with explicit limitations, not
an unconditional source of physical truth: cube-aware retarget explicitly
requires one labelled `manipulated_object`, while hand-only IK ignores it.
Trajectory export copies a completed `object_models.npz` as a
sidecar and records its stage provenance. Object-relative IK remains separately
gated until pose observability and contact phases have acceptance tests.
The blue-object tracker predicts motion from each camera's visible centroid.
It permits a larger frame step only when both cameras agree, and a lost track
may reacquire from their last reliable centroid-to-model offsets only when the
two views and the re-fitted model agree. Single-view jumps cannot trigger this
reacquisition. Low-confidence tracks still fail the batch quality gate. The
October cube-batch measurements are in
[`experiments/2026-10-09-status.md`](../../experiments/2026-10-09-status.md).

Measured results and known failure modes from the first two real scenes are in
[`docs/2026-09-14-sam2-segmentation-probe.md`](../../docs/2026-09-14-sam2-segmentation-probe.md)
and the follow-on core/shell experiment is recorded in
[`docs/2026-09-14-object-model-filter-probe.md`](../../docs/2026-09-14-object-model-filter-probe.md).
The calibrated background-to-prompt experiment on the complete `pyramid` scene
is recorded in
[`docs/2026-09-14-pyramid-auto-prompts.md`](../../docs/2026-09-14-pyramid-auto-prompts.md).

## Recorded scene reader

`RecordedSceneReader` and `inspect_recording` are public offline APIs for scene
reconstruction. They read calibrated recordings from rigs or imported datasets,
rectify RGB, register/z-buffer measured depth into the colour frame, preserve
missing depth as NaN, update K on resize, and retain source frame/timestamps.
The context manager closes decoders and offline calibration resources. Native
depth without a registration calibration is rejected; resizing cannot replace
registration. Existing cloud geometry and frozen perception profiles are unchanged.

`load_recorded_object_track` and `inspect_object_tracks` expose object-model
poses to reconstruction through the public package. They validate rigid poses,
confidence, canonical support and the recorded microsecond clock. The DTO retains
provided/reference/oracle provenance and does not certify an inherited track as
newly estimated. No model or frozen perception profile is modified by this read.

`load_object_pose_batch(ep, *, tracks_path=None, object_ids=None,
pose_provenance=None, min_confidence=.5)` normalizes either a caller-supplied
archive or the native `object_models.npz` tracks into an immutable
`ObjectPoseBatch` `(timestamps_us, object_ids, poses_world (T,M,4,4),
valid (T,M), coordinate_frame, provenance)` — one clock, one world frame, the
caller's ID order, nothing interpolated or estimated.

A supplied archive (`poses_world`, `object_ids`, `valid`, `timestamps_us`,
`world_frame`) is always `source_kind == "supplied"`; `pose_provenance` is a
required declaration of where those poses came from, poses/timestamps/mask are
kept unchanged, and no confidence is invented. Native reads use only the public
`inspect_object_tracks` / `load_recorded_object_track` APIs and are
`source_kind == "native_object_models"`: the artifact schema does not prove the
poses were estimated (benchmark import can write the same schema), so
`pose_source` is `"unknown"` unless the upstream provenance documents one, every
input provenance is preserved verbatim, and validity is the upstream
`confidence >= min_confidence`.

`load_fitted_hand_joints(ep)` returns a validated `FittedHandJointTrack` with
explicit scalar joint names, angles and timestamps. New geometry/capsule fits
serialize names and q indices alongside the fitted configuration. Legacy V4
artifacts can be read without rewriting CLN by rebuilding the named model from
stored `geometry_hand_params_json`. An unnamed array without model parameters
is rejected. Pinocchio's scalar-coordinate order must never be inferred from
`FINGERS` dictionary insertion order.

`load_hand_geometry(ep)` / `hand_geometry_from_clean(clean)` return a validated
`HandGeometryTrack`: 21 `LM`-ordered landmarks in the neutral palm frame,
`hand_fit_positions/rotations` as world wrist poses, and clean `timestamps`,
`valid` and `coordinate_frame`. The palm-frame rows are FK of the stored fitted
angles after `q[:3]=0`, `q[3:7]=[0,0,0,1]` — exactly the experiment input, not
an inverse-transform reconstruction. Stored `hand_fit_model_nq` must be an
integer equal to the rebuilt model's `nq`. The model stays internal: only the
DTO and these two functions are public, read-only, and Pinocchio is imported
lazily.
- `track_camera_masks(ep, config, report=None)` propagates explicit frame-0 boxes/points, or a reviewed `camera_masks` seed revision, across all frames of one source camera with SAM 2.1 and writes the same versioned `camera_masks` contract as the importer. `parse_camera_mask_tracking_config` is the strict JSON factory; the profile is `sam2-whole-video-v1` (whole video, CPU-offloaded state, JPEG 96, no chunking, no CPU fallback). `CameraMaskTrackingConfig` is frozen and pins the small checkpoint SHA-256 from the SAM registry. A `seed_revision` seed is bound to the capture it was made from: its nested `metadata["source"]` must match the tracking clock digest, world frame, resized K/T and first RGB frame hash before SAM runs; missing source identity is rejected, while frame-0 mask IDs may arrive in any unique order and are mapped id→row to the declared roles. Relative `checkpoint`, `prompts_json`, `source_episode` and `MODELS_DIR` paths resolve against `WORKSPACE_ROOT`, never `Path.cwd`.
- Tracking records `backend='sam2_whole_video'`, `regeneration='performed'`, `reviewed_input='not_provided'` and `mask_quality='unverified'`. A seed revision is an explicit reference: the run records `reference_provided=true` and does not claim independent estimation.
- `camera_mask_revision(ep, run_id)` is the public read API for a completed, current revision: it returns the run path, mask directory and metadata after validating the run ID, freshness and `viki_camera_masks_v1`. Neighbours must use it instead of importing `viki.perception.masks` internals.
- `import_camera_masks` is the public entry point for importing externally produced camera masks; call it through `viki.perception`, never a private module.
- Imported masks are keyed by `filename_prefix` plus the `person` field, so a revision is identified by both the file series and the tracked person.
- Import is strict: every expected frame must be present and each mask file is hash-checked against the recorded digest.
- A mask whose hash matches is still `mask_quality_unverified`: hash integrity does not imply segmentation correctness.
- Root cause of the `object_ids=[]` mask-import failure: `_ids` rejected each role list individually before the import-level check ran. A single role may now be empty; `import_camera_masks` still rejects an import where both person and object roles are empty.
- Decoded RGB from the recorded reader is already rectified, so the processed calibration records `rectified: true`, stores `distortion` as zeros and keeps the raw coefficients only in `native_distortion`. Applying the native distortion downstream would undistort twice.
- Source-scoped metadata pins now include `hocap_world_frame` alongside `source`, `coordinate_frame` and `calibration_preset`.
