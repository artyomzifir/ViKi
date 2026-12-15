import numpy as np
import pytest

from viki.contracts import CommandTimeline, validate_command_timeline
from viki.retarget.timing import command_velocity_margin, retime_commands


def test_variable_rate_applies_every_channel_and_segment():
    q = np.zeros((4, 28))
    q[1, 0] = 0.4   # channel 0 requires a long first segment
    q[2, 0] = 0.4
    q[2, 13] = 0.1  # channel 13 still fits in the original 100 ms
    q[3, 0] = 0.4
    q[3, 27] = 0.2  # channel 27 requires a longer third segment
    t = np.array([100, 100100, 200100, 300100], dtype=np.int64)
    limits = np.full(28, 2.0)

    actual, margin = retime_commands(t, q, limits)

    dt_s = np.diff(actual) / 1e6
    rates = np.abs(np.diff(q, axis=0)) / dt_s[:, None]
    assert np.all(rates <= limits)
    assert np.diff(actual)[0] >= 204000
    assert np.diff(actual)[1] == 100000
    assert np.diff(actual)[2] >= 102000
    assert margin == pytest.approx(np.min(limits - rates))
    assert margin >= 0
    assert command_velocity_margin(actual, q, limits) == pytest.approx(margin)


def test_zero_motion_keeps_source_intervals():
    t = np.array([1000, 1100, 1250], dtype=np.int64)
    q = np.zeros((3, 7))
    actual, margin = retime_commands(t, q, np.full(7, 0.5))
    assert np.array_equal(actual, t)
    assert margin == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [[0.0, 100.0], [False, True], [0, 100.5]])
def test_fractional_or_bool_timestamps_rejected(bad):
    with pytest.raises(ValueError):
        retime_commands(bad, np.zeros((2, 3)), np.ones(3))
    with pytest.raises(ValueError):
        command_velocity_margin(bad, np.zeros((2, 3)), np.ones(3))


@pytest.mark.parametrize("timestamps,rows", [(3, 2), (2, 3)])
@pytest.mark.parametrize("call", [
    lambda t, q: retime_commands(t, q, np.ones(3)),
    lambda t, q: command_velocity_margin(t, q, np.ones(3)),
])
def test_misaligned_timestamps_and_commands_rejected(call, timestamps, rows):
    t = np.arange(timestamps, dtype=np.int64) * 100
    q = np.zeros((rows, 3))
    expected = (
        f"{timestamps} timestamps require {timestamps} command rows, got {rows}"
    )
    with pytest.raises(ValueError, match=expected):
        call(t, q)


def test_int64_span_overflow_uses_safe_adjacent_comparison():
    # np.diff would overflow this strictly increasing pair to -1 and report a
    # spurious ordering error; the span itself is not a positive int64 value.
    t = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max], dtype=np.int64)
    for call in (
        lambda: retime_commands(t, np.zeros((2, 3)), np.ones(3)),
        lambda: command_velocity_margin(t, np.zeros((2, 3)), np.ones(3)),
    ):
        with pytest.raises(ValueError, match="span overflows int64"):
            call()


def test_command_timeline_rejects_descending_extreme_inputs_without_diff_overflow():
    # int64.max -> int64.min overflows np.diff to a positive value, which the
    # old check read as "increasing". Every vector must be checked directly.
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    descending = [int(hi), int(lo)]
    for source, action, frames, message in (
        (descending, [0, 100], [0, 1], "source timestamps must be strictly increasing"),
        ([0, 100], descending, [0, 1], "action timestamps must be strictly increasing"),
        # A frame vector that could overflow also starts negative, so the
        # non-negative check rejects it first.
        ([0, 100], [0, 100], descending, "source frame indices must be non-negative"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_command_timeline(source, action, frames)


def test_command_timeline_rejects_fractional_and_bool_timestamps():
    with pytest.raises(ValueError):
        CommandTimeline(np.array([0.0, 100.0]), np.array([0, 100]), np.array([0, 1]))
    with pytest.raises(ValueError):
        CommandTimeline(np.array([0, 100]), np.array([False, True]), np.array([0, 1]))


def test_command_timeline_rejects_unordered_or_unaligned_arrays():
    with pytest.raises(ValueError):
        CommandTimeline([0, 100], [0, 100], [1, 0])
    with pytest.raises(ValueError):
        CommandTimeline([0, 100], [0, 100], [-1, 0])
    with pytest.raises(ValueError):
        CommandTimeline([0, 100], [0, 100], [0])
    with pytest.raises(ValueError):
        validate_command_timeline([0, 100], [100, 100], [0, 1])


def test_retiming_duration_overflow_rejected():
    q = np.array([[0.0], [1e13]])
    with pytest.raises(ValueError):
        retime_commands([0, 100], q, [1.0])


def test_retimed_span_overflow_rejected():
    big = np.iinfo(np.int64).max - 100
    t = np.array([big, big + 50], dtype=np.int64)
    q = np.array([[0.0], [1e9]])
    with pytest.raises(ValueError):
        retime_commands(t, q, [1.0])


def test_inputs_are_not_mutated_and_timeline_copies_exactly():
    t = np.array([0, 100, 250], dtype=np.int64)
    q = np.array([[0.0, 1.0], [0.1, 1.0], [0.2, 1.0]])
    limits = np.array([1.0, 2.0])
    t_before, q_before, limits_before = t.copy(), q.copy(), limits.copy()

    actual, _ = retime_commands(t, q, limits)

    assert np.array_equal(t, t_before)
    assert np.array_equal(q, q_before)
    assert np.array_equal(limits, limits_before)
    assert actual.dtype == np.int64 and actual[0] == t[0]

    source = np.array([0, 100, 250], dtype=np.int32)
    action = np.array([0, 120, 300], dtype=np.int64)
    frames = np.array([0, 2, 3], dtype=np.int32)
    timeline = CommandTimeline(source, action, frames)
    source[1] = 99
    assert timeline.source_timestamps_us[1] == 100
    assert timeline.source_timestamps_us.dtype == np.int64
    assert not timeline.source_timestamps_us.flags.writeable
    with pytest.raises(ValueError):
        timeline.action_timestamps_us[1] = 1
