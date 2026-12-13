"""
viki.benchmark.fixture
----------------------
Read-only integrity checks for pinned experiment fixtures.

A fixture is a versioned JSON descriptor listing repository-relative file paths
and their expected SHA-256 digests.  Verification never writes: it resolves each
path under an explicit ``root`` (repository root by default), rejects absolute
and escaping paths, hashes regular files in a streaming fashion and reports every
problem instead of stopping at the first one.  It is an archive-integrity check,
not a claim that an optimizer run is bitwise repeatable.

Report DTOs live in :mod:`viki.contracts`; this module only performs the work.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
from pathlib import Path, PurePosixPath

from viki.contracts import (
    FIXTURE_SCHEMA,
    FixtureError,
    FixtureFileResult,
    FixtureVerifyReport,
)

SCHEMA = FIXTURE_SCHEMA
_HASH_CHARS = frozenset("0123456789abcdefABCDEF")
_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hash(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HASH_CHARS


def _relative_problem(rel) -> str | None:
    """Return an error code for an unsafe entry path, else ``None``."""
    if not isinstance(rel, str) or not rel:
        return "invalid_path"
    if "\\" in rel:
        return "invalid_path"
    pure = PurePosixPath(rel)
    if pure.is_absolute():
        return "absolute_path"
    if any(part in ("..", "") for part in pure.parts):
        return "path_traversal"
    return None


def canonical_path(rel: str) -> str:
    """Normalise ``rel`` so ``a//b`` and ``a/./b`` collide with ``a/b``."""
    return posixpath.normpath(rel)


def load_fixture(manifest: Path) -> dict:
    with Path(manifest).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_fixture(manifest: str | Path, root: str | Path | None = None) -> FixtureVerifyReport:
    """Verify every entry of ``manifest`` against files under ``root``.

    The returned report is always produced; no file is created or modified.
    """
    manifest_path = Path(manifest)
    root_path = Path(root).resolve() if root is not None else Path.cwd().resolve()

    errors: list[FixtureError] = []
    results: list[FixtureFileResult] = []
    data = None
    loaded = False
    try:
        data = load_fixture(manifest_path)
        loaded = True
    except FileNotFoundError:
        errors.append(FixtureError("manifest_missing", str(manifest_path), "manifest file not found"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append(FixtureError("manifest_invalid", str(manifest_path), f"cannot read manifest: {exc}"))

    metadata: dict = {}
    files: list = []
    if loaded:
        if not isinstance(data, dict):
            errors.append(FixtureError(
                "manifest_invalid", str(manifest_path),
                f"top level must be an object, got {type(data).__name__}",
            ))
        else:
            if data.get("schema") != SCHEMA:
                errors.append(FixtureError(
                    "unknown_schema", str(manifest_path),
                    f"expected schema {SCHEMA!r}, got {data.get('schema')!r}",
                ))
            metadata = data.get("metadata", {})
            if not isinstance(metadata, dict):
                errors.append(FixtureError(
                    "invalid_metadata", "metadata", "metadata must be an object",
                ))
                metadata = {}
            if "files" not in data:
                errors.append(FixtureError("manifest_invalid", "files", "manifest must list files"))
                files = []
            else:
                files = data["files"]
                if not isinstance(files, list):
                    errors.append(FixtureError("manifest_invalid", "files", "files must be a list"))
                    files = []
                elif not files:
                    errors.append(FixtureError("manifest_invalid", "files", "manifest lists no files"))
                    files = []

    seen: set[str] = set()
    for index, entry in enumerate(files):
        label = f"files[{index}]"
        if not isinstance(entry, dict):
            errors.append(FixtureError("invalid_entry", label, "entry must be an object"))
            continue
        rel = entry.get("path")
        expected = entry.get("sha256")
        problem = _relative_problem(rel)
        if problem:
            errors.append(FixtureError(problem, str(rel), f"{problem.replace('_', ' ')} is not allowed"))
            continue
        rel = str(rel)
        canonical = canonical_path(rel)
        if canonical in seen:
            errors.append(FixtureError("duplicate_entry", rel, "path listed more than once"))
            continue
        seen.add(canonical)
        if not _is_hash(expected):
            errors.append(FixtureError(
                "invalid_sha256", rel, "sha256 must be 64 hexadecimal characters",
            ))
            results.append(FixtureFileResult(rel, str(expected), None, "invalid"))
            continue

        target = root_path / rel
        try:
            resolved = target.resolve()
            resolved.relative_to(root_path)
        except ValueError:
            errors.append(FixtureError(
                "path_escapes_root", rel, f"resolves outside root {root_path}",
            ))
            results.append(FixtureFileResult(rel, expected, None, "unsafe"))
            continue
        except (OSError, RuntimeError) as exc:
            errors.append(FixtureError(
                "unreadable_file", rel, f"cannot resolve path: {exc}",
            ))
            results.append(FixtureFileResult(rel, expected, None, "unreadable"))
            continue
        try:
            if not resolved.is_file():
                errors.append(FixtureError("missing_file", rel, "file does not exist"))
                results.append(FixtureFileResult(rel, expected, None, "missing"))
                continue
            # An empty file is legitimate here: this checks integrity against an
            # explicit digest (whose owner may pin b"" as the expected content),
            # not plausibility of non-emptiness.
            actual = sha256_file(resolved)
        except OSError as exc:
            errors.append(FixtureError("unreadable_file", rel, f"cannot read file: {exc}"))
            results.append(FixtureFileResult(rel, expected, None, "unreadable"))
            continue
        if actual.lower() != expected.lower():
            errors.append(FixtureError(
                "hash_mismatch", rel, f"expected {expected.lower()}, got {actual}",
            ))
            results.append(FixtureFileResult(rel, expected.lower(), actual, "mismatch"))
            continue
        results.append(FixtureFileResult(rel, expected.lower(), actual, "ok"))

    return FixtureVerifyReport(
        manifest=str(manifest_path),
        root=str(root_path),
        ok=not errors,
        files=tuple(results),
        errors=tuple(errors),
        metadata=metadata,
    )
