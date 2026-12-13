# Integration execution ledger — M0.1

Date: 2026-12-13. Branch: `codex/integrate-experimental-pipeline`.
Plan: [experimental pipeline integration](2026-12-13-experimental-pipeline-integration-plan.md).
The overall plan is **not complete**; this ledger records one task only.

## Completed (review pending)

- **M0.1 — read-only fixture integrity check.**
  `viki/benchmark/fixture.py` implements schema `viki_fixture_v1` verification:
  repository-relative entries with explicit SHA-256, streaming hashing, and
  explicit rejection of unknown schemas, non-object `metadata`, absolute paths,
  `..` traversal, symlinks resolving outside the root or unresolvable (symlink
  loop), duplicates after path canonicalisation, malformed hashes, missing
  files, empty files, unreadable files (per-entry `OSError`, reported, never
  raised) and mismatched hashes. Report DTOs (`FixtureError`,
  `FixtureFileResult`, `FixtureVerifyReport`, `FIXTURE_SCHEMA`) live in
  `viki/contracts.py` per the cross-stage DTO rule. The API is exported from
  `viki/benchmark/__init__.py`; `viki verify-fixture <manifest> [--root <root>]`
  prints a JSON report and exits nonzero when verification fails. It never
  modifies the manifest, artifacts, or any baseline.
- **Pinned descriptor** `viki/benchmark/fixtures/shadow-control-20261203.json`
  (54 entries), created only after every expected hash in
  `data/full_shadow_20261203/control/protocol.json` inputs and
  `data/rig_stack_full_20261203/render_status.json` outputs (and the rig
  manifest outputs) was re-computed and agreed. Existing acceptance
  thresholds and prefix lineage are preserved in `metadata`. Paths are
  repository-relative; the descriptor is **integrity-only** and makes no
  optimizer-repeatability claim.
- **Tests** `tests/unit_tests/benchmark/test_fixture.py`: match, tamper,
  missing, empty, traversal, absolute path, symlink escape, symlink loop,
  duplicate + canonical alias, non-string path, invalid metadata type,
  unreadable file, invalid hash, unknown schema, read-only behaviour, and CLI
  exit code.
- **Snapshot preservation.** The four `scripts/*` / `experiments/*` sources are
  pinned as exact local copies under
  `data/integration_baselines/shadow-control-20261203/sources/<origin path>`
  (gitignored, not committed) after re-checking their declared digests; only
  then were the descriptor entries redirected to the snapshot paths with
  `origin_path`, `origin_commit: da4f06f`, digest and reason retained. This is
  snapshot preservation, not reblessing: no original baseline file or hash was
  altered and nothing was overwritten with different bytes.
- **README** section documenting the command and its limits.

## Unverified / remaining limitations

- Protected-baseline reproduction, comparison tolerances, import/replay of the
  control through named plans, and every M0.2+ item remain **unverified**.
- The descriptor verifies only the current local archive; it does not establish
  that these files are re-generatable from source data.
- Docker-based test and CLI runs are recorded in the task report; no claim is
  made beyond their actual output.

## Verification (supervising review)

Supervising review accepted the manifest fixes in
`viki/benchmark/fixture.py` and
`tests/unit_tests/benchmark/test_fixture.py`; every M0.2+ item remains
**pending**.

- Full Docker suite: **700 passed, 13 skipped, 100 warnings in 41.48s**.
- Real baseline fixture: **exit 0**.
- Empty descriptor: **exit 1**.

---

# Integration execution ledger — M1.1

Date: 2026-12-13. Branch: current integration branch.
Plan: [experimental pipeline integration](2026-12-13-experimental-pipeline-integration-plan.md).
The overall plan is **not complete**; this ledger records one task only.

## Completed (definition only, review pending)

- **M1.1 — one Dockerfile, one Compose file.** `docker/Dockerfile` now owns
  every image as a named stage: `base` (unchanged system/perception build),
  `runtime` (former `backend`), `test` (`FROM runtime` + `.[dev]`),
  `gpu-runtime` (`FROM runtime`, CUDA 12.8 toolkit, Torch 2.8.0 /
  torchvision 0.23.0, gsplat 1.5.3, LaMa/diffusers stack, Warp 1.10.1, and the
  audited SAM 2 commit installed **once**), `gpu-test`, `experimental`
  (`experiments/requirements.txt`) and `experimental-test`. No stage is built
  `FROM` a local ViKi tag. `docker/Dockerfile.scene`, `experiments/Dockerfile`
  and `docker-compose.experiments.yml` were removed after their contents were
  ported.
- **Compose mapping.** `web`/`cli`/`terminal` → `runtime` (`viki-runtime` tag);
  `test` → `test` (keeps the pre-existing `viki` tag for cache reuse; no tag is
  shared with `runtime`); `scene-worker`/`scene-gpu`/`sam2` → `gpu-runtime`
  (`viki-gpu`); `test-gpu` → `gpu-test`; `sim` → `experimental` and
  `test-experiments` → `experimental-test`, both `profiles: [experimental]`
  with label `org.viki.status=experimental`. `additional_contexts: service:web`
  is gone. `web` + `scene-worker` still start on plain `up`; tools and
  experimental services are explicit.
- **Preserved host grants.** Camera device cgroup rules, `/dev/bus/usb`,
  `/dev:/dev` (V4L2), `/run/udev`, X11 socket, `/dev/dri`, `SYS_NICE`, UID/GID
  and group additions, GL environment and the CPU/RAM/pid ceilings are
  unchanged for the app services. `sim` keeps its historical isolated mounts,
  output paths, `HOME=/tmp`, `MUJOCO_GL=egl`, entrypoint and limits. No
  `cpu-worker` was added (its command is M6 work).
- **Build context.** `.dockerignore` excludes `data/` recordings except
  `data/default_configuration.json`, plus `models/`, `intermediates/`,
  `datasets/`, `paper/`, `docs/` and Python/media caches; no source needed by a
  `COPY` is excluded.
- **Smoke helpers.** `scripts/docker_smoke_gpu.sh` (imports + device/provider
  report) and `scripts/docker_smoke_experimental.sh` (isolated image load
  check).
- **Docs.** `AGENTS.md`, `README.md`, `viki/reconstruction/README.md` and
  `experiments/README.md` describe the single-file layout and the experimental
  profile. Historical reports and the audit snapshot are untouched.

## Unverified / remaining limitations

- **Nothing was built in this task.** The fresh `gpu-runtime`, `gpu-test`,
  `experimental` and `experimental-test` images, dependency locks and the
  `PYTHONNOUSERSITE=1` follow-up remain pending; the supervising reviewer
  builds them separately.
- The GPU smoke script only proves imports and device *availability*; it does
  not run SAM/LaMa/Warp/gsplat computation and is **not** the M1 GPU gate.
- No CUDA execution, camera capture, X11/GUI or two-Kinect topology was
  re-validated. Version pins were carried over unchanged; no Torch/CUDA/SAM
  upgrade was attempted.

## Verification (executed)

All commands were run on 2026-12-13 against the current integration branch.
They exercise the **compose file, the Dockerfile stage/target wiring and the
unchanged Python sources only** — they do **not** build or run the new
`gpu-runtime`, `gpu-test`, `experimental` or `experimental-test` images, and
they exercise no GPU, lock or hardware path.

- `docker compose --profile tools --profile experimental config --quiet`:
  **exit 0** (only the pre-existing unset-`DISPLAY` warnings). Every service's
  `target` resolves to a `docker/Dockerfile` stage.
- `docker compose run --rm test` (existing `viki` image tag, no build):
  **700 passed, 13 skipped, 100 warnings in 41.62s**, exit 0.
- `bash -n scripts/docker_smoke_gpu.sh` and
  `bash -n scripts/docker_smoke_experimental.sh`: **exit 0**.
- `git diff --check` (unstaged and staged): clean, no whitespace errors.
- `scripts/docker_smoke_gpu.sh` was corrected to probe by entrypoint override
  (`docker compose run --rm -T --entrypoint python3 test-gpu -c ...`), because
  `test-gpu`'s entrypoint is `pytest` and a bare `python3 -c` argument was
  consumed by pytest. It remains an **availability-only** import/device report,
  not the M1 GPU execution gate.

**Still unverified (unchanged):** no `gpu-runtime`/`gpu-test`/`experimental`/
`experimental-test` image was built; no dependency locks were regenerated; the
`PYTHONNOUSERSITE=1` follow-up, CUDA/SAM/LaMa/Warp/gsplat execution, camera
capture, X11/GUI, two-Kinect topology and real hardware remain pending. Every
M0.2+ plan item is still outstanding.
