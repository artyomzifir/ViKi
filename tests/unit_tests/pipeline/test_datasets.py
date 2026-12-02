"""viki.datasets — on-disk dataset/episode CRUD + the path-safety guard."""

import pytest

from viki import datasets
from viki.episode import new_episode


@pytest.fixture
def roots(tmp_path, monkeypatch):
    ds = tmp_path / "datasets"
    eps = tmp_path / "episodes"
    monkeypatch.setattr("viki.config.DATASETS_DIR", str(ds), raising=False)
    monkeypatch.setattr("viki.config.EPISODES_DIR", str(eps), raising=False)
    return ds, eps


def test_dataset_crud(roots):
    ds, _ = roots
    datasets.create_dataset("rig-A")
    assert (ds / "rig-A").is_dir()
    assert [d["name"] for d in datasets.list_datasets()] == ["rig-A"]

    with pytest.raises(FileExistsError):
        datasets.create_dataset("rig-A")

    datasets.rename_dataset("rig-A", "rig-B")
    assert (ds / "rig-B").is_dir() and not (ds / "rig-A").exists()

    datasets.delete_dataset("rig-B")
    assert not (ds / "rig-B").exists()


def test_list_and_move_episodes(roots):
    ds, eps = roots
    datasets.create_dataset("d1")
    ep = new_episode(ds / "d1", {"task": "pick"})

    listed = datasets.list_episodes("d1")
    assert len(listed) == 1 and listed[0]["task"] == "pick" and listed[0]["dataset"] == "d1"

    # a legacy flat episode shows up in the un-filtered listing
    new_episode(eps, {"task": "old"})
    allep = datasets.list_episodes()
    assert {e["dataset"] for e in allep} == {"d1", None}

    datasets.create_dataset("d2")
    datasets.move_episode(ep.root, "d2")
    assert datasets.list_episodes("d1") == []
    assert len(datasets.list_episodes("d2")) == 1


def test_path_safety(roots, tmp_path):
    for bad in ("/etc", str(tmp_path / "elsewhere"), "../../secrets"):
        with pytest.raises(ValueError):
            datasets.delete_episode(bad)


def test_imported_nested_episodes_ignore_diagnostics_and_isolated_evaluation(roots):
    ds,_=roots
    root=datasets.create_dataset('imported')
    ep=new_episode(root/'episodes',{'task':'full rig'})
    new_episode(ep.root/'evaluation',{'task':'held out camera'})
    (root/'diagnostics').mkdir()
    (root/'unpacked_source').mkdir()
    listed=datasets.list_episodes('imported')
    assert len(listed)==1 and listed[0]['path']==str(ep.root)
    assert listed[0]['task']=='full rig'
    assert datasets.list_datasets()[0]['episodes']==1
    assert [e['path'] for e in datasets.list_episodes()]==[str(ep.root)]


def test_processed_episode_stays_listed_after_raw_media_are_archived(roots):
    import shutil
    ds,_=roots
    root=datasets.create_dataset('processed')
    ep=new_episode(root,{'task':'retained trajectory'})
    ep.cln_npz.write_bytes(b'prepared artifact')
    shutil.rmtree(ep.raw_dir)
    summary=datasets.list_episodes('processed')[0]
    assert summary['has']['cln'] and not summary['has']['raw']
    assert datasets.list_datasets()[0]['episodes']==1


def test_rename_episode(roots):
    ds, _ = roots
    datasets.create_dataset("d")
    ep = new_episode(ds / "d")
    dst = datasets.rename_episode(ep.root, "take-01")
    assert dst.name == "take-01" and dst.is_dir()


def test_update_episode_meta(roots):
    import json

    ds, _ = roots
    datasets.create_dataset("d")
    ep = new_episode(ds / "d", {"task": "pick", "hand": "right", "demonstrator": "a"})

    datasets.update_episode_meta(ep.root, task="pour the cup", hand="left")

    # directory id is untouched; meta.json carries the edits
    assert (ds / "d" / ep.id).is_dir()
    summary = datasets.list_episodes("d")[0]
    assert summary["task"] == "pour the cup"
    assert summary["hand"] == "left"
    assert summary["demonstrator"] == "a"  # left alone when not passed
    meta = json.loads((ep.root / "meta.json").read_text())
    assert meta["hand"] == "left" and meta["task"] == "pour the cup"

    with pytest.raises(ValueError):
        datasets.update_episode_meta(ep.root, hand="middle")
