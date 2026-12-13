"""Tests for the read-only pinned-fixture integrity checker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from viki.benchmark import load_fixture, sha256_file, verify_fixture
from viki.benchmark.fixture import SCHEMA
from viki.contracts import FixtureFileResult, FixtureVerifyReport


def _write_fixture(root: Path, files: dict[str, str | None], *, schema: str = SCHEMA) -> Path:
    entries = []
    for rel, value in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"payload:" + rel.encode())
        entries.append({"path": rel, "sha256": value if value is not None else sha256_file(target)})
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"schema": schema, "files": entries}))
    return manifest


def test_matching_fixture_passes(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None, "sub/b.bin": None})
    report = verify_fixture(manifest, root=tmp_path)
    assert report.ok
    assert [f.status for f in report.files] == ["ok", "ok"]
    assert report.errors == ()


def test_tampered_file_is_reported(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None})
    (tmp_path / "a.bin").write_bytes(b"changed")
    report = verify_fixture(manifest, root=tmp_path)
    assert not report.ok
    assert [(e.code, e.path) for e in report.errors] == [("hash_mismatch", "a.bin")]
    assert report.files[0].status == "mismatch"


def test_missing_file_is_reported(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None})
    (tmp_path / "a.bin").unlink()
    report = verify_fixture(manifest, root=tmp_path)
    assert [(e.code, e.path) for e in report.errors] == [("missing_file", "a.bin")]


@pytest.mark.parametrize(
    ("rel", "code"),
    [
        ("../outside.bin", "path_traversal"),
        ("/etc/passwd", "absolute_path"),
        ("", "invalid_path"),
    ],
)
def test_unsafe_paths_rejected(tmp_path: Path, rel: str, code: str) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": SCHEMA, "files": [{"path": rel, "sha256": "0" * 64}]}))
    report = verify_fixture(manifest, root=tmp_path)
    assert not report.ok
    assert report.errors[0].code == code


def test_symlink_escaping_root_rejected(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-fixture.bin"
    outside.write_bytes(b"outside")
    (tmp_path / "link.bin").symlink_to(outside)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": SCHEMA,
        "files": [{"path": "link.bin", "sha256": hashlib.sha256(b"outside").hexdigest()}],
    }))
    report = verify_fixture(manifest, root=tmp_path)
    assert [(e.code, e.path) for e in report.errors] == [("path_escapes_root", "link.bin")]


def test_duplicate_invalid_hash_and_unknown_schema(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "viki_fixture_v2",
        "files": [
            {"path": "a.bin", "sha256": "not-a-hash"},
            {"path": "a.bin", "sha256": "0" * 64},
        ],
    }))
    report = verify_fixture(manifest, root=tmp_path)
    codes = [e.code for e in report.errors]
    assert "unknown_schema" in codes
    assert "invalid_sha256" in codes
    assert "duplicate_entry" in codes


def test_verification_does_not_modify_baseline(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None})
    before = (manifest.read_bytes(), (tmp_path / "a.bin").read_bytes())
    verify_fixture(manifest, root=tmp_path)
    assert (manifest.read_bytes(), (tmp_path / "a.bin").read_bytes()) == before


def test_load_fixture_round_trip(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None})
    assert load_fixture(manifest)["schema"] == SCHEMA


def test_cli_returns_nonzero_on_failed_verification(tmp_path: Path, capsys) -> None:
    from viki.cli import main

    manifest = _write_fixture(tmp_path, {"a.bin": None})
    assert main(["verify-fixture", str(manifest), "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    (tmp_path / "a.bin").write_bytes(b"tampered")
    assert main(["verify-fixture", str(manifest), "--root", str(tmp_path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "hash_mismatch"


def test_empty_file_with_matching_sha_passes(tmp_path: Path) -> None:
    """An empty file is legitimate when its explicit digest is the b"" digest."""
    (tmp_path / "empty.bin").write_bytes(b"")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": SCHEMA,
        "files": [{"path": "empty.bin", "sha256": hashlib.sha256(b"").hexdigest()}],
    }))
    report = verify_fixture(manifest, root=tmp_path)
    assert report.ok, report.errors
    assert [(f.path, f.status) for f in report.files] == [("empty.bin", "ok")]
    assert report.errors == ()


@pytest.mark.parametrize("payload", [
    {"schema": SCHEMA, "files": []},
    {"schema": SCHEMA},
    None,
])
def test_empty_null_or_files_less_manifest_is_invalid(tmp_path: Path, payload) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    report = verify_fixture(manifest, root=tmp_path)
    assert not report.ok
    assert [e.code for e in report.errors] == ["manifest_invalid"]
    assert report.files == ()


def test_non_utf8_manifest_text_is_invalid(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b'\xff\xfe{"schema": ' + SCHEMA.encode())
    report = verify_fixture(manifest, root=tmp_path)
    assert not report.ok
    assert [(e.code, e.path) for e in report.errors] == [("manifest_invalid", str(manifest))]
    assert report.files == ()


def test_invalid_metadata_type_is_rejected(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None})
    payload = json.loads(manifest.read_text())
    payload["metadata"] = ["not", "an", "object"]
    manifest.write_text(json.dumps(payload))
    report = verify_fixture(manifest, root=tmp_path)
    assert not report.ok
    assert [(e.code, e.path) for e in report.errors] == [("invalid_metadata", "metadata")]
    assert report.metadata == {}


def test_non_string_path_is_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": SCHEMA, "files": [{"path": 7, "sha256": "0" * 64}]}))
    report = verify_fixture(manifest, root=tmp_path)
    assert [(e.code, e.path) for e in report.errors] == [("invalid_path", "7")]


@pytest.mark.parametrize("alias", ["a//b.bin", "a/./b.bin", "./a/b.bin"])
def test_duplicate_detection_canonicalises_paths(tmp_path: Path, alias: str) -> None:
    manifest = _write_fixture(tmp_path, {"a/b.bin": None})
    payload = json.loads(manifest.read_text())
    payload["files"].append({"path": alias, "sha256": payload["files"][0]["sha256"]})
    manifest.write_text(json.dumps(payload))
    report = verify_fixture(manifest, root=tmp_path)
    assert not report.ok
    assert [(e.code, e.path) for e in report.errors] == [("duplicate_entry", alias)]
    assert [f.status for f in report.files] == ["ok"]


def test_canonical_alias_without_duplicate_is_verified(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a/b.bin": None})
    payload = json.loads(manifest.read_text())
    payload["files"][0]["path"] = "a//b.bin"
    manifest.write_text(json.dumps(payload))
    report = verify_fixture(manifest, root=tmp_path)
    assert report.ok, report.errors
    assert report.files[0].path == "a//b.bin"


def test_unreadable_file_reports_error_without_traceback(tmp_path: Path, monkeypatch) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None})

    def boom(_path):
        raise OSError("simulated read failure")

    monkeypatch.setattr("viki.benchmark.fixture.sha256_file", boom)
    report = verify_fixture(manifest, root=tmp_path)
    assert not report.ok
    assert [(e.code, e.path) for e in report.errors] == [("unreadable_file", "a.bin")]
    assert report.files[0].status == "unreadable"


def test_symlink_loop_reports_error_without_traceback(tmp_path: Path) -> None:
    (tmp_path / "loop.bin").symlink_to("loop.bin")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": SCHEMA, "files": [{"path": "loop.bin", "sha256": "0" * 64}]}))
    report = verify_fixture(manifest, root=tmp_path)
    assert [(e.code, e.path) for e in report.errors] == [("unreadable_file", "loop.bin")]


def test_report_dtos_come_from_contracts(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path, {"a.bin": None})
    report = verify_fixture(manifest, root=tmp_path)
    assert isinstance(report, FixtureVerifyReport)
    assert all(isinstance(f, FixtureFileResult) for f in report.files)
