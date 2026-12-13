# Offline operation requests (`viki.workflows`)

`viki/workflows.py` is the canonical, data-only boundary for offline work.
A **request** is the whole description of one operation and contains no
request ID, wall-clock timestamp, callable or shell fragment.

Schema: `viki_offline_request_v1`.

```
schema        "viki_offline_request_v1"
kind          implemented operation ("articulated_retarget")
episode       absolute episode-root path
lane          "cpu"
plan_id       validated with viki.retarget.validate_plan_id
method        name, registry status, lane, requires_prefix, production_ready
config        normalized ArticulatedRetargetConfig as plain JSON
profiles      code-owned profile names used by the stage
inputs        ordered [{name, path, sha256}]: cln, both URDFs, every
              resolved assembly mesh, prefix control/report when required,
              the supplied object track or native object_models
object_input  source kind, selection, confidence/provenance, clock metadata
clock         cln frame count, first/last microsecond stamp, coordinate frame
dependencies  executor id, Python and pinned package versions
fingerprint   SHA-256 over everything above except clock stamps
```

## Rules

- `normalize_operation(ep, kind, config, **options)` accepts only `plan_id` and
  `lane`; unknown kinds, config keys and options are rejected. Known pipeline
  stages that are not implemented (`extract`, `prepare`, `retarget`, …) raise
  `OperationNotImplemented` with a `NEXT_SMALL_TASK` note — nothing pretends to
  work.
- Normalization performs no robot-model construction, FK, fitting or solving.
  It uses the public `viki.retarget.articulated_input_preflight` helper, which
  the execution stage also calls, so pinning has one implementation.
- Paths in `config` resolve against `WORKSPACE_ROOT`, never the process CWD.
- `execute_operation(request, report=None)` revalidates the fingerprint,
  re-normalizes the request and re-hashes every input and dependency
  immediately before calling `retarget_articulated_episode`. A changed config,
  rewritten request or stale file fails before an accepted `Run` exists.
  `report` stays a local programmatic callback and is never serialized.
- `request_to_json` / `request_from_json` round-trip requests with sorted keys,
  tuples as arrays and paths as strings.
- `list_capabilities()` advertises only implemented operations.

Not wired into CLI, the job queue or HTTP yet; those callers will use
`normalize_operation` before enqueueing and `execute_operation` in the worker so
direct, queued and HTTP paths share the exact same effective configuration.

## Ledger

- 2026-12-13 — added `viki.workflows` and the public
  `articulated_input_preflight` helper; `retarget_articulated_episode` now uses
  the helper for input resolution. No queue/CLI/UI changes.
