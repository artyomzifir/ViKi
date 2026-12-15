"""Configuration and method registry for articulated retargeting.

This module is deliberately side-effect free: importing it loads no robot
description, solver, camera SDK or GPU library, and normalising options does
not touch the filesystem. Path normalisation happens lexically in
:class:`viki.contracts.ArticulatedRetargetConfig` against the workspace root.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from viki.contracts import (
    ARTICULATED_PREFIX_FREE_METHOD,
    ARTICULATED_PREFIX_METHOD,
    ArticulatedRetargetConfig,
)

_FIELD_NAMES = frozenset(
    {
        "method",
        "assembly_urdf",
        "fitting_urdf",
        "base_position",
        "base_rpy_deg",
        "object_tracks_path",
        "object_ids",
        "object_pose_provenance",
        "min_object_confidence",
        "prefix_control",
        "prefix_report",
        "prefix_sha256",
        "prefix_source_sha256",
        "initial_q",
    }
)
_REQUIRED_FIELDS = frozenset(
    {"method", "assembly_urdf", "fitting_urdf", "base_position"}
)


@dataclass(frozen=True)
class RetargetMethodInfo:
    """Capability declaration for one retarget registry entry."""

    method: str
    status: str
    lane: str
    description: str
    requires_prefix: bool
    production_ready: bool = False


_RETARGET_METHODS: dict[str, RetargetMethodInfo] = {
    "default": RetargetMethodInfo(
        method="default",
        status="legacy",
        lane="cpu",
        description="Existing RetargetConfig pipeline; unchanged compatible entry point.",
        requires_prefix=False,
    ),
    ARTICULATED_PREFIX_METHOD: RetargetMethodInfo(
        method=ARTICULATED_PREFIX_METHOD,
        status="experimental",
        lane="cpu",
        description=(
            "Reproduction of the verified articulated control with a required "
            "pinned prefix; prefix provenance is retained."
        ),
        requires_prefix=True,
    ),
    ARTICULATED_PREFIX_FREE_METHOD: RetargetMethodInfo(
        method=ARTICULATED_PREFIX_FREE_METHOD,
        status="experimental",
        lane="cpu",
        description=(
            "Full articulated recomputation without a prefix; experimental "
            "method requiring per-episode kinematic validation."
        ),
        requires_prefix=False,
    ),
}


def retarget_method_info(method: str) -> RetargetMethodInfo:
    """Return the registry entry for ``method`` or raise ``ValueError``."""
    if not isinstance(method, str) or not method.strip():
        raise ValueError("method must be a non-empty string")
    try:
        return _RETARGET_METHODS[method.strip()]
    except KeyError:
        known = ", ".join(sorted(_RETARGET_METHODS))
        raise ValueError(f"unknown retarget method {method!r}; expected one of {known}") from None


def list_retarget_methods() -> tuple[RetargetMethodInfo, ...]:
    """Return every registered method, legacy first, as immutable entries."""
    return tuple(_RETARGET_METHODS.values())


def config_from_articulated_options(
    options: Mapping[str, object],
) -> ArticulatedRetargetConfig:
    """Build an :class:`ArticulatedRetargetConfig` from a JSON-like mapping.

    Unknown keys, missing required keys and JSON ``null`` for a required value
    are rejected explicitly. All type/shape/finite checks and method/prefix
    invariants live in the DTO constructor so direct construction and this
    factory cannot diverge.
    """
    if not isinstance(options, Mapping):
        raise ValueError("articulated retarget options must be a mapping")

    unknown = sorted(str(key) for key in options if key not in _FIELD_NAMES)
    if unknown:
        raise ValueError(f"unknown articulated retarget option(s): {', '.join(unknown)}")
    missing = sorted(_REQUIRED_FIELDS.difference(options))
    if missing:
        raise ValueError(
            f"missing required articulated retarget option(s): {', '.join(missing)}"
        )
    for key in _REQUIRED_FIELDS:
        if options[key] is None:
            raise ValueError(f"{key} is required and must not be null")

    return ArticulatedRetargetConfig(**dict(options))
