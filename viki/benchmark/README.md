# External hand-pose benchmark connector

The HO-Cap importer was restored from the older `hocap-ingest` branch. It
converts one **left- or right-hand, single-hand** sequence into ViKi's normal multi-camera
episode layout without importing the GPL-3.0 HO-Cap Toolkit or MANO code.
The [HO-Cap dataset](https://irvlutd.github.io/HOCap/) itself is CC BY 4.0;
the authors' hand labels are semi-automatic multi-view MANO estimates, not
direct motion-capture ground truth.

## Inputs and run

Download the published `calibration.zip` and one subject archive from the
official HO-Cap page, and extract them under
`data/raw_datasets/hocap/{calibration,subject_1,...}`. The example sequence
below was used in the historical pilot; it is **not** a finished accuracy
result in the current checkout.

```bash
docker compose run --rm cli hocap-import data/raw_datasets/hocap \\
  --subject subject_1 --sequence 20231025_170650 --max-frames 120
docker compose run --rm cli extract data/datasets/hocap/<imported-episode>
docker compose run --rm cli prepare data/datasets/hocap/<imported-episode>
docker compose run --rm cli hocap-evaluate \\
  data/datasets/hocap/<imported-episode> \\
  --out data/datasets/hocap/<imported-episode>/gt/evaluation.json
```

`hocap-import` selects two of the eight RealSense views by baseline and
convergence relative to a ViKi episode when `--viki-ref` is supplied.
Otherwise inspect its pair table and use `--cameras CAM_A CAM_B` to freeze
the pair, or pass any two or more unique serials for an explicit multi-view
run. `--pipeline-check` runs extract and prepare during import;
`--backend-check` measures detector drift introduced by the MP4 encoding.
The import report is written inside the episode as `hocap_import.md`;
ground truth is in `gt/joints3d_world.npz`. Re-importing over an episode
with processed artifacts is refused even with `--force`.

## Score contract

`hocap-evaluate` reports per-camera `rec.npz` error plus three prepare
views: `fused_observed` (before filling), `smoothed_observed` (only joints
with direct observation evidence), and `smoothed_all` (including finite
filled values). It maps rows to HO-Cap frames by **exact synthetic capture
timestamp** and compares all 21 joints in the stored `tag_1` world frame.
There is no time search, rigid alignment, root alignment or GT-based frame
selection. MPJPE, median, p95 and PCK are conditional on matched valid joints;
always report their `matched_joints / gt_joints` coverage beside error.
Missing `rec.npz` or `cln.npz` is explicit, never treated as zero error.

This is a ViKi-specific multi-view protocol, **not** the HO-Cap official HPE
leaderboard split or its single-view metric. Freeze subjects/sequences and
camera pairs before comparing algorithms, and keep an untouched test split.
The importer does not score object poses, retargeting or sim-to-real transfer.

The earlier branch's four-sequence import failed depth checks. A subsequent
two-sequence, 120-frame-per-sequence pilot measured smoothed-observed MPJPE
of 11.33/11.67 mm for the selected pair and 11.34/10.50 mm for all eight
views, each with 2,520/2,520 matched joints. These are historical values
recovered from the task log: the source archives and generated episodes were
lost locally. The pair was selected on these same sequences, and the depth
check still fails on one view. Reacquire source artifacts and rerun before
claiming a reproducible or held-out benchmark result. The pinned PnP archive plan includes 24 right-hand and four left-hand
sequences. The batch protocol and GPU command are in
[`docs/2026-10-13-hocap-batch-protocol.md`](../../docs/2026-10-13-hocap-batch-protocol.md).
Downloading alone does not imply that any sequence has been evaluated.

## Pinned fixture integrity (`verify-fixture`)

`viki/benchmark/fixtures/*.json` are versioned, **read-only** integrity
descriptors for archived experiment results. Schema `viki_fixture_v1` lists
repository-relative paths with explicit SHA-256 digests:

```json
{"schema": "viki_fixture_v1",
 "metadata": {"integrity_only": true, "...": "lineage and explicit thresholds"},
 "files": [{"path": "data/.../candidate.npz", "sha256": "..."}]}
```

```bash
docker compose run --rm cli verify-fixture \
  viki/benchmark/fixtures/shadow-control-20261203.json --root /app
```

The command prints a JSON report and exits nonzero on any problem: unknown
schema, non-object `metadata`, absolute/traversing paths, symlinks resolving
outside `--root` (or unresolvable, e.g. a symlink loop), duplicate entries after
path canonicalisation (`a//b` / `a/./b` vs `a/b`), malformed digests, missing
files, empty files, unreadable files, or hash mismatches. Files
are hashed in streaming fashion; verification never writes to the manifest, the
artifacts, or any baseline. It checks **archive integrity only** — it does not
claim that an optimizer run is repeatable, and the pinned MP4 hashes are not a
universal tolerance for a newly encoded video.

`shadow-control-20261203.json` pins the 831-state full Shadow control, its
190-state frozen prefix candidate/report, input CLN/object tracks, old and new
URDF sources, the two orchestration scripts and two timing/fit experiments
(the four working sources are preserved as exact local snapshots under
`data/integration_baselines/shadow-control-20261203/sources/<origin path>`
before their planned refactor; descriptor entries point at the snapshots and
keep `origin_path`, `origin_commit`, digest and reason),
rig manifest/render status/validation/renderer, 11 reviewed videos and the
reviewed background/calibration/depth files for each of the eight cameras.

### M0.2 extension (rendering inputs and working-source snapshots)

The same descriptor now also pins what the full-rig renderer consumed and the
pre-refactor sources, still integrity-only:

- the 54 `mesh_inputs` of `data/rig_stack_full_20261203/renderer.json`, with
  each `/app/<path>` mapped to the repository-relative `<path>` by stripping
  only the literal `/app/` prefix (the original string is kept as
  `renderer_path`);
- the eight `data/rig_stack_full_20261203/<camera>/inputs/layers.json`
  manifests, each added only after its declared `source_rgb_sha256` matched,
  plus the eight source RGB videos it declares;
- nine exact working-source snapshots from commit `da4f06f` under
  `data/integration_baselines/shadow-control-20261203/sources/<origin path>`
  (local and gitignored), with `origin_path`, `origin_commit` and digest.

`metadata.m0_2_extension` records the counts and the verification protocol;
`metadata.local_model_weights` records the *current* SAM 2.1 small and Big-LaMa
weight hashes as an **integrity pin only**. It is not evidence that an archived
run used those bytes (`historical_weight_usage: unverified`), no repeatability
tolerance is declared, no mismatching hash was blessed, and per-frame mask
trees are left to durable import manifests rather than expanded here.


## Named-plan probe (benchmark driver)

`run_hocap_named_plan_probe.py` (public `run_named_plan_probe`) is a
**benchmark driver, not a core pipeline stage**. It probes one target on the
benchmark-specific 190-frame protocol — two objects with an oracle reference
supplied by the caller — and writes a report. The caller chooses fresh paths and
must provide the required source layout; the driver never runs tests and never
overwrites an existing destination.

```bash
docker compose run --rm --entrypoint python3 cli \
  scripts/run_hocap_named_plan_probe.py \
  --source ... --root data/probes/NEW_EP --report data/probes/NEW_REPORT
```

Final evidence for this driver, including its CLI guards, is in
[`../../docs/2026-12-13-integration-acceptance.md`](../../docs/2026-12-13-integration-acceptance.md).

## Public API

`import viki.benchmark` re-exports the dataset connector only; batch, report,
probe and scene-backend helpers are resolved lazily through module
`__getattr__`, so the import never loads Torch or the reconstruction stack.

| Callable | Module | Role |
|---|---|---|
| `import_sequence`, `render_report` | `hocap.py` | published HO-Cap sequence → capture-time episode |
| `evaluate_episode` | `evaluate.py` | hand-joint error against published labels |
| `stage_sequence`, `reuse_camera_tracks`, `run_batch` | `hocap_batch.py` | flat-archive staging, eight-view detection reuse, resumable hand batch |
| `build_oracle_cloud`, `run_oracle_sequence` | `hocap_oracle.py` | **oracle-only** object tracks from published instance masks |
| `run_object_batch` | `hocap_object_batch.py` | thin orchestrator over `run_oracle_sequence` |
| `run_retarget_batch` | `hocap_retarget_batch.py` | resumable hand-only UR10/Robotiq retarget batch |
| `prepare_named_probe`, `run_named_plan_probe` | `hocap_named_plan_probe.py` | one-target probe; never launches pytest |
| `build_results_report`, `build_retarget_report`, `build_tables` | `reports.py` | lossless Markdown/LaTeX from archived JSON |
| `workspace_mask`, `stats`, `score`, `metrics` | `scene_backends.py` | pure RGB/depth/PSNR metric definitions |
| `run_scene_backend_comparison`, `run_scene_training_orchestrator` | `scene_backends.py` | GPU orchestrators; heavy imports are function-local |

The oracle constructor takes the published labels as its segmentation input and
makes no segmentation or ground-truth claim for ViKi. Historical negative
quality reports remain unchanged.
