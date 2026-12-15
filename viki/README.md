# viki — package map

One directory per arrow of the pipeline. Stages talk to each other only through
`viki.contracts` (DTOs, enums, Protocols, artifact schemas) and through file
artifacts inside an **episode directory**.

```
record        cameras/      live RGB-D  ->  episodes/<id>/raw/
extract       perception/   raw/        ->  rec.npz      per-camera hand landmark trajectories
prepare       prepare/      rec.npz     ->  cln.npz      fused + smoothed landmarks + palm pose + gripper
segment       perception/   raw/        ->  intermediates/segmentation/  instance masks + semantic cloud
object        perception/   segmentation -> object_models.npz  rigid core/shell + pose/confidence
retarget      retarget/     cln.npz     ->  plan.h5      pinch/palm target -> adapter -> gripper TCP -> robot joints
object-rel    object_centric.py  object_models.npz + cln.npz + plan.h5 -> intermediates/object_relative.npz
replay        replay/       plan.h5     ->  replay.h5    optional offline dry-run, planned copies
label         labeling.py   -> meta.json["labels"]       task string / phase segments / outcome
export        export/       episodes/*  ->  datasets/<name>/   trajectory bundle; LeRobot  [partial]

benchmark/    HO-Cap import and external-reference evaluation
calibration/  intrinsics + extrinsics (board -> world), a side input to perception
render/       depth colourise, MJPEG, 3-D matplotlib views — no FastAPI, no hardware
server/       transport only: FastAPI over the offline stages + camera preview
cli.py        `viki record|extract|scene|prepare|retarget|object-relative|replay|label|export|run`
```

## Cross-cutting

| module | purpose |
|---|---|
| `contracts.py` | every cross-stage DTO, `LM` enum, Protocols, `Episode`/`EpisodeLabels`, `*_KEYS` schema tuples |
| `config.py` | `Config` (frozen) + `load()`; UPPER_SNAKE keys mirror `data/*_configuration.json` |
| `episode.py` | episode-directory helpers: `new_episode`, meta/status r/w, `mark_stage` |
| `runs.py` | durable run manifests, content fingerprints, code snapshots and upstream freshness checks |
| `object_centric.py` | post-IK object-relative hand and TCP sidecar, never implicit IK input |
| `dsp.py` | Savitzky-Golay + NaN interpolation for perception preparation |
| `gripper.py` | `Gripper` ABC + default continuous `LinearGripper`; legacy `BinaryGripper` |

## Rules

- A stage imports `viki.contracts` and the public `__init__` of a neighbour — never a neighbour's internal module.
- `render/` depends only on `contracts` + numpy/cv2/matplotlib.
- `server/` depends on everything; nothing depends on `server/`.
- There is **no live pipeline**: record scenes, then extract/prepare/retarget offline.

Modules tagged `[stub]` are contract-complete but not implemented; each cites the
thesis section it must satisfy (`paper/thesis/ch3_methodology.tex`).

`Episode.plan_run_dir` scopes a plan and its object-relative/dry-run sidecars.
Consumers obtain this view via public `viki.retarget.plan_episode`; they must
retain the resolved view throughout a read/write operation, even if another
caller changes the selected plan. See the
[named-plan/run contract](../docs/2026-11-22-named-plans-and-run-provenance.md).

## Scene preparation

- `reconstruction/`: recorded RGB-D → metric observations → neural foreground
  masks/LaMa RGB completion → depth-supervised trained Gaussians; separate
  measured object surfaces and supplied pose tracks.
- `synthesis/`: durable scene-worker queue, archived robot motion previews and
  versioned camera/exposure/plan drafts;
  final robot-image synthesis is pending.
- CLI: `scene-inspect`, `scene-prepare`, `scene-clean`, `scene-train`, `scene-runs`,
  `scene-objects`, `scene-recipe`, `scene-worker`.
- API/UI: `/api/scene-studio` and the **Scene Studio** tab after Retarget.

These stages use `viki.perception.RecordedSceneReader` through its public API.
They do not use the background-subtracted viewer cloud as reconstruction input,
change frozen perception profiles, or overwrite raw recordings.
