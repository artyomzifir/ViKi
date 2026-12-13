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
