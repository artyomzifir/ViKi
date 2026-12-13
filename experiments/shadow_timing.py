"""Compatibility re-export; the canonical implementation moved to retarget.

Existing experiment scripts keep importing ``retime_commands`` from here, but
the math and validation now live in :mod:`viki.retarget.timing` so the required
retarget path and the experiments share one implementation.
"""

from viki.retarget.timing import command_velocity_margin, retime_commands

__all__ = ["retime_commands", "command_velocity_margin"]
