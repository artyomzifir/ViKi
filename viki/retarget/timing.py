"""Validated multi-joint command retiming for the required retarget path.

The canonical implementation previously lived in ``experiments/shadow_timing.py``.
It retimes saved arm and hand commands without changing their poses: every
segment is stretched so no channel exceeds its declared speed limit, while the
original interval remains the minimum. Microsecond action times are converted
only after the integer inputs have been validated.
"""

from __future__ import annotations

import numpy as np

from viki.contracts import strict_int64_vector

__all__ = ["retime_commands", "command_velocity_margin"]

VELOCITY_RESERVE = 1.02
_INT64_MAX = int(np.iinfo(np.int64).max)
_INT64_OVERFLOW_FLOAT = float(2**63)


def _validated_timestamps(timestamps) -> np.ndarray:
    times = strict_int64_vector(timestamps, name="timestamps")
    if times.size < 2:
        raise ValueError("retiming requires at least two timestamps")
    # Adjacent comparison, never np.diff: the subtraction can overflow int64
    # for a strictly increasing pair such as (int64.min, int64.max).
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("timestamps must be strictly increasing integers")
    if int(times[-1]) - int(times[0]) > _INT64_MAX:
        raise ValueError("timestamp span overflows int64 microseconds")
    return times


def _validated_commands(commands, speed_limits) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(commands)
    if raw.dtype.kind in "bO" or raw.dtype.kind not in "iuf":
        raise ValueError("commands must be a finite numeric NxD array")
    q = np.array(raw, dtype=float, copy=True)
    if q.ndim != 2 or q.shape[0] < 2 or q.shape[1] < 1:
        raise ValueError("commands must be a finite NxD array with N >= 2")
    if not np.isfinite(q).all():
        raise ValueError("commands must be finite")

    raw_limits = np.asarray(speed_limits)
    if raw_limits.dtype.kind in "bO" or raw_limits.dtype.kind not in "iuf":
        raise ValueError("speed limits must be a finite numeric vector")
    limits = np.array(raw_limits, dtype=float, copy=True)
    if limits.shape != (q.shape[1],):
        raise ValueError("speed limits must match the command columns")
    if not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("speed limits must be finite and positive")
    return q, limits


def _validated_aligned(timestamps, commands, speed_limits):
    times = _validated_timestamps(timestamps)
    q, limits = _validated_commands(commands, speed_limits)
    if times.size != q.shape[0]:
        raise ValueError(
            "timestamps and commands must be aligned: "
            f"{times.size} timestamps require {times.size} command rows, "
            f"got {q.shape[0]}"
        )
    return times, q, limits


def _velocity_margin(times_us: np.ndarray, q: np.ndarray, limits: np.ndarray) -> float:
    """Smallest per-channel speed reserve using each actual segment duration."""
    dt_s = np.diff(times_us) / 1e6
    if np.any(dt_s <= 0):
        raise ValueError("action intervals must be positive")
    rates = np.abs(np.diff(q, axis=0)) / dt_s[:, None]
    return float(np.min(limits - rates))


def command_velocity_margin(timestamps, commands, speed_limits) -> float:
    """Independently validate inputs and return the minimum speed reserve.

    The margin is ``min(limit - |q[k+1]-q[k]|/Δt)`` over every channel and
    every actual action segment. Non-negative means all commands respect the
    declared limits; a negative value indicates a limit violation, but the
    scalar only reports the minimum reserve and does not identify which
    channel is violated.
    """
    times, q, limits = _validated_aligned(timestamps, commands, speed_limits)
    return _velocity_margin(times, q, limits)


def retime_commands(timestamps, commands, speed_limits):
    """Return ``(action_timestamps_us, velocity_margin)``.

    Inputs are validated before any integer conversion. The 1.02 velocity
    reserve is preserved, required durations are rounded up to whole
    microseconds, and the original source interval is always the minimum.
    """
    times, q, limits = _validated_aligned(timestamps, commands, speed_limits)

    deltas = np.abs(np.diff(q, axis=0))
    required_us_float = np.ceil(
        np.max(deltas / limits, axis=1) * VELOCITY_RESERVE * 1e6
    )
    if not np.isfinite(required_us_float).all() or np.any(
        required_us_float >= _INT64_OVERFLOW_FLOAT
    ):
        raise ValueError("retiming duration overflows int64 microseconds")
    required_us = required_us_float.astype(np.int64)
    if np.any(required_us < 0):
        raise ValueError("retiming produced a negative duration")

    original_us = np.diff(times)
    segment_us = np.maximum(original_us, required_us)

    total_us = sum(int(value) for value in segment_us)
    if total_us > _INT64_MAX or int(times[0]) + total_us > _INT64_MAX:
        raise ValueError("retimed timeline overflows int64 microseconds")

    retimed = np.empty(times.size, dtype=np.int64)
    retimed[0] = times[0]
    np.cumsum(segment_us, out=retimed[1:])
    retimed[1:] += times[0]

    return retimed, _velocity_margin(retimed, q, limits)
