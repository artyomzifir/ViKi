"""Compatibility alias for the neutral offline job store.

The implementation moved unchanged to :mod:`viki.jobs` so non-synthesis
stages can use it without importing this package. ``SceneJobStore`` stays the
public name for old callers.
"""
from viki.jobs import OfflineJobStore

SceneJobStore = OfflineJobStore

__all__ = ["SceneJobStore", "OfflineJobStore"]
