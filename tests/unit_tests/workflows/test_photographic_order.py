"""Photographic recipe pins are independent of background mapping order.

A background mapping is unordered identity. JSON persistence sorts its keys,
so a request built before and after a round trip (or with a reversed caller
mapping) must keep one fingerprint while explicitly ordered fields are not
reordered.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import viki.workflows as workflows


def test_reversed_backgrounds_and_json_roundtrip_keep_fingerprint(tmp_path, monkeypatch):
    episode = workflow_episode(tmp_path)

    def recipe_config(value):
        return SimpleNamespace(
            plan_id=value["plan_id"],
            backgrounds=dict(value["backgrounds"]),
            object_assets_path=value["object_assets_path"],
            renderer_profile=None,
            comparison_camera=None,
            diagnostics=False,
        )

    def recipe_inputs(_ep, cfg):
        # Deliberately insertion-ordered, exactly like the public preflight.
        order = list(cfg.backgrounds)
        return {
            "plan": {"requested": "p", "run_id": "run-1"},
            "inputs": [{"path": f"{camera}/background.png", "sha256": camera}
                       for camera in order],
            "upstream": [{"stage": "scene_background", "run_id": camera}
                         for camera in order],
            "details": {"ordered": order},
        }

    monkeypatch.setattr(workflows, "_recipe_config", recipe_config)
    monkeypatch.setattr(workflows, "_recipe_config_value",
                        lambda cfg: {"plan_id": cfg.plan_id,
                                     "backgrounds": dict(cfg.backgrounds),
                                     "object_assets_path": cfg.object_assets_path,
                                     "renderer_profile": cfg.renderer_profile,
                                     "comparison_camera": cfg.comparison_camera,
                                     "diagnostics": cfg.diagnostics})
    monkeypatch.setattr("viki.synthesis.photographic_recipe_inputs", recipe_inputs)

    forward = {"plan_id": "p", "backgrounds": {"a": "r1", "b": "r2"},
               "object_assets_path": "assets"}
    reverse = {"plan_id": "p", "backgrounds": {"b": "r2", "a": "r1"},
               "object_assets_path": "assets"}

    first = workflows.normalize_operation(episode, "photographic_recipe", forward)
    second = workflows.normalize_operation(episode, "photographic_recipe", reverse)
    assert first["fingerprint"] == second["fingerprint"]
    assert [entry["path"] for entry in first["inputs"]] == sorted(
        entry["path"] for entry in first["inputs"])
    assert [(entry["stage"], entry["run_id"]) for entry in first["upstream"]] == sorted(
        (entry["stage"], entry["run_id"]) for entry in first["upstream"])

    restored = workflows.request_from_json(workflows.request_to_json(first))
    assert restored == first
    assert restored["fingerprint"] == first["fingerprint"]


def workflow_episode(tmp_path: Path):
    from viki.contracts import Episode
    root = tmp_path / "episode"
    root.mkdir()
    return Episode(root=root)
