"""Provenance protects actual content and lineage, including failed attempts."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from viki.episode import new_episode, mark_stage, read_status, stage_done
from viki.runs import recording, freshness, load_run, list_runs, tracked


def test_upstream_content_changes_invalidate_consumers_without_deleting_history(tmp_path):
    ep = new_episode(tmp_path)
    source = ep.raw_dir / "camera.mp4"
    source.write_bytes(b"original")
    with recording(ep, "extract", config={"detector": "fixed-v1"}, inputs=[source]) as extract:
        ep.rec_npz.write_bytes(b"reconstruction")
        extract.complete([ep.rec_npz])
    with recording(ep, "prepare", config={"window": 7}, inputs=[ep.rec_npz],
                   dependencies=["extract"]) as prepare:
        ep.cln_npz.write_bytes(b"prepared")
        prepare.complete([ep.cln_npz])
    assert stage_done(ep, "prepare")
    # Same size, and restore mtime: hashing must still detect an edit.
    import os
    stamp = source.stat().st_mtime_ns
    source.write_bytes(b"modified")
    os.utime(source, ns=(stamp, stamp))
    assert not stage_done(ep, "extract")
    assert not stage_done(ep, "prepare")
    assert "upstream extract" in freshness(ep, "prepare", prepare.run_id)["reasons"][0]
    assert load_run(ep, "prepare", prepare.run_id)["state"] == "done"
    assert ep.cln_npz.read_bytes() == b"prepared"
    with pytest.raises(ValueError, match="upstream extract"):
        with recording(ep, "prepare", config={}, inputs=[ep.rec_npz], dependencies=["extract"]):
            pytest.fail("a stale upstream run must be rejected before computation")
    assert any(run["state"] == "error" for run in list_runs(ep))


def test_skipping_requires_matching_configuration_and_unmodified_outputs(tmp_path):
    ep = new_episode(tmp_path)
    ep.rec_npz.write_bytes(b"input")

    @tracked("prepare", lambda a: {"config": {"window": a["window"]},
                                   "inputs": [a["ep"].rec_npz], "outputs": [a["ep"].cln_npz]})
    def prepare(ep, window=7):
        ep.cln_npz.write_text(str(window))

    prepare(ep)
    assert prepare.is_current(ep)
    assert not prepare.is_current(ep, window=9)
    ep.cln_npz.write_text("tampered")
    assert not prepare.is_current(ep)


def test_failure_and_changed_inputs_never_claim_a_completed_run(tmp_path):
    ep = new_episode(tmp_path)
    ep.rec_npz.write_bytes(b"before")
    with pytest.raises(RuntimeError, match="inputs changed"):
        with recording(ep, "prepare", config={}, inputs=[ep.rec_npz]) as run:
            ep.rec_npz.write_bytes(b"during")
            ep.cln_npz.write_bytes(b"untrusted")
            run.complete([ep.cln_npz])
    assert load_run(ep, "prepare", run.run_id)["state"] == "error"
    assert not stage_done(ep, "prepare")
    with pytest.raises(KeyboardInterrupt):
        with recording(ep, "extract", config={}, inputs=[]) as interrupted:
            raise KeyboardInterrupt
    assert load_run(ep, "extract", interrupted.run_id)["state"] == "interrupted"


def test_legacy_completion_has_unknown_provenance_and_is_not_reused(tmp_path):
    from viki.runs import stage_provenance
    ep = new_episode(tmp_path)
    mark_stage(ep, "prepare")
    assert stage_provenance(ep, "prepare")["state"] == "unknown"
    assert stage_done(ep, "prepare")  # historical readers remain usable


def test_status_updates_from_parallel_lanes_are_not_lost(tmp_path):
    ep = new_episode(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: mark_stage(ep, "extract" if i % 2 else "cloud", **{f"value_{i}": i}), range(24)))
    stages = read_status(ep)["stages"]
    for i in range(24):
        assert stages["extract" if i % 2 else "cloud"][f"value_{i}"] == i


def test_missing_optional_input_becoming_available_invalidates_run(tmp_path):
    ep = new_episode(tmp_path)
    optional = ep.raw_dir / "world_anchor.json"
    with recording(ep, "prepare", config={}, inputs=[optional]) as run:
        ep.cln_npz.write_bytes(b"output")
        run.complete([ep.cln_npz])
    optional.write_text("{}")
    assert freshness(ep, "prepare", run.run_id)["state"] == "stale"


def test_metadata_projection_ignores_labels_but_tracks_frame_conventions(tmp_path):
    ep = new_episode(tmp_path)
    source = {"path": str(ep.meta_path), "json_fields": ["source", "hocap_world_frame"]}
    with recording(ep, "prepare", config={}, inputs=[source]) as run:
        ep.cln_npz.write_bytes(b"output")
        run.complete([ep.cln_npz])
    meta = json.loads(ep.meta_path.read_text())
    meta["labels"] = {"task": "new label"}
    ep.meta_path.write_text(json.dumps(meta))
    assert freshness(ep, "prepare", run.run_id)["state"] == "current"
    meta["hocap_world_frame"] = "different-frame"
    ep.meta_path.write_text(json.dumps(meta))
    assert freshness(ep, "prepare", run.run_id)["state"] == "stale"


def test_derived_raw_sidecars_are_not_treated_as_source_recordings(tmp_path):
    from viki.runs import raw_inputs
    ep = new_episode(tmp_path)
    source = ep.raw_dir / "camera.mp4"
    source.write_bytes(b"source")
    before = raw_inputs(ep)
    for name in ("observations.npz", "observations_meta.json", "joints3d.npz", "joints3d_summary.json"):
        (ep.raw_dir / name).write_bytes(b"derived")
    assert raw_inputs(ep) == before
