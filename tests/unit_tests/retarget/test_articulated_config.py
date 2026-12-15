"""Focused cases for the articulated retarget configuration DTO and registry.

These cases are intentionally not part of a full-suite run for this task.
"""

import pytest

from viki.contracts import WORKSPACE_ROOT, ArticulatedRetargetConfig
from viki.retarget import (
    config_from_articulated_options,
    list_retarget_methods,
    retarget_method_info,
)

_PREFIX = {
    "prefix_control": "data/control.npz",
    "prefix_report": "data/report.json",
    "prefix_sha256": "a" * 64,
    "prefix_source_sha256": "b" * 64,
}
_BASE = {
    "assembly_urdf": "models/assembly.urdf",
    "fitting_urdf": "models/fitting.urdf",
    "base_position": [0.1, -0.2, 0.3],
}


def test_prefix_free_config_normalises_relative_paths_against_workspace():
    cfg = config_from_articulated_options(
        {
            "method": "shadow-anatomical-object-v1",
            **_BASE,
            "object_tracks_path": "data/tracks.npz",
            "object_pose_provenance": "measured",
            "object_ids": ["cube"],
            "initial_q": [0.0] * 8,
        }
    )
    assert cfg.assembly_urdf == str(WORKSPACE_ROOT / "models" / "assembly.urdf")
    assert cfg.object_tracks_path == str(WORKSPACE_ROOT / "data" / "tracks.npz")
    assert cfg.base_rpy_deg == (0.0, 0.0, 0.0)
    assert cfg.min_object_confidence == 0.5


def test_continuation_requires_every_prefix_field():
    with pytest.raises(ValueError, match="requires prefix_control"):
        config_from_articulated_options(
            {"method": "shadow-verified-continuation-v1", **_BASE}
        )


def test_prefix_free_forbids_prefix_fields_and_continuation_forbids_initial_q():
    with pytest.raises(ValueError, match="prefix-free"):
        config_from_articulated_options(
            {"method": "shadow-anatomical-object-v1", **_BASE, **_PREFIX}
        )
    with pytest.raises(ValueError, match="initial_q"):
        config_from_articulated_options(
            {
                "method": "shadow-verified-continuation-v1",
                **_BASE,
                **_PREFIX,
                "initial_q": [0.0] * 8,
            }
        )


def test_supplied_tracks_require_provenance():
    with pytest.raises(ValueError, match="object_pose_provenance"):
        config_from_articulated_options(
            {
                "method": "shadow-anatomical-object-v1",
                **_BASE,
                "object_tracks_path": "data/tracks.npz",
            }
        )


@pytest.mark.parametrize(
    "patch",
    [
        {"base_position": [True, 0.0, 0.0]},
        {"base_rpy_deg": [0.0, 0.0]},
        {"base_rpy_deg": [0.0, float("nan"), 0.0]},
        {"min_object_confidence": False},
        {"object_ids": ["a", "a"]},
    ],
)
def test_strict_field_validation(patch):
    with pytest.raises(ValueError):
        config_from_articulated_options(
            {"method": "shadow-anatomical-object-v1", **_BASE, **patch}
        )


def test_unknown_method_and_unknown_json_key_are_rejected():
    with pytest.raises(ValueError, match="method must be one of"):
        ArticulatedRetargetConfig(
            method="made-up", assembly_urdf="a.urdf", fitting_urdf="f.urdf",
            base_position=(0, 0, 0),
        )
    with pytest.raises(ValueError, match="unknown articulated retarget option"):
        config_from_articulated_options(
            {"method": "shadow-anatomical-object-v1", **_BASE, "weights": {}}
        )
    with pytest.raises(ValueError, match="missing required"):
        config_from_articulated_options({"method": "shadow-anatomical-object-v1"})


def test_registry_lists_legacy_and_both_experimental_methods():
    methods = {info.method: info for info in list_retarget_methods()}
    assert set(methods) == {
        "default",
        "shadow-verified-continuation-v1",
        "shadow-anatomical-object-v1",
    }
    assert methods["default"].status == "legacy"
    for name in ("shadow-verified-continuation-v1", "shadow-anatomical-object-v1"):
        assert methods[name].status == "experimental"
        assert methods[name].lane == "cpu"
        assert methods[name].production_ready is False
    assert methods["shadow-verified-continuation-v1"].requires_prefix is True
    assert methods["shadow-anatomical-object-v1"].requires_prefix is False
    assert retarget_method_info("default").method == "default"
    with pytest.raises(ValueError, match="unknown retarget method"):
        retarget_method_info("nope")
