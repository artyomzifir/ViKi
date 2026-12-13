"""Exact action-clock H.264 encoding shared by rig renders and archive checks.

The encoder preserves the verified variable-frame-rate recipe used for the
archived rig videos: a ``ffconcat`` manifest with per-file ``framerate 1000000``
and integer-microsecond segment durations, x264 with ``-bf 0``, encoder time
base ``1:1000000`` and MP4 ``video_track_timescale`` ``1:1000000``. PTS are
normalized to the first action stamp (origin 0); the last frame carries an
explicit hold duration in the manifest.

ffmpeg's concat demuxer does not turn that trailing hold into a final packet
duration: the archived videos report a 1-microsecond last packet. The encoder
therefore remuxes the encoded stream with ``-c:v copy`` and the
``setts=duration=if(eq(N,<last>),<hold>,DURATION)`` bitstream filter, which
rewrites only the last packet's duration and leaves every PTS untouched. The
result is validated with ``expected_last_duration_us`` before publication, so
the measured terminal hold must equal the requested hold. Validation without
that argument stays opt-in, so the known legacy 1-microsecond outputs remain
inspectable.

Validation decodes every frame and compares exact integer PTS, then reads
packet timing from a stream copy (``framecrc``) without ffprobe. Packet count
is reported but never treated as decoded frame count.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from viki.contracts import strict_int64_vector

__all__ = ["encode_action_video", "validate_action_video"]

PACKET_TIMESCALE = 1_000_000
_INT64_MAX = int(np.iinfo(np.int64).max)
_SHOWINFO = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")
_TIMEBASE = re.compile(r"^#tb 0:\s*(-?\d+)/(\d+)\s*$", re.MULTILINE)
_PACKET = re.compile(r"^0,\s*(-?\d+),\s*(-?\d+),\s*(\d+),\s*(\d+),", re.MULTILINE)


def _ffmpeg() -> str:
    """Import imageio_ffmpeg lazily so the module stays import-light."""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str]) -> subprocess.CompletedProcess:
    """Run ffmpeg from an argument list; kill the child on cancellation."""
    proc = subprocess.Popen(
        args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, shell=False,
    )
    try:
        out, err = proc.communicate()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, args, output=out, stderr=err)
    return subprocess.CompletedProcess(args, proc.returncode, out, err)


def _positive_ticks(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer number of microseconds")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return int(value)


def _action_stamps(timestamps_us) -> np.ndarray:
    """Validate strictly increasing integer-microsecond action stamps.

    The vector is validated by the shared :func:`strict_int64_vector`, so an
    unsigned, floating, boolean, nested or empty input is rejected instead of
    being flattened or truncated. Python-entry type checks keep a mixed
    ``[False, 33333]`` list from silently becoming the integers ``[0, 33333]``.
    """
    if not isinstance(timestamps_us, np.ndarray):
        values = list(timestamps_us)
        if not values:
            raise ValueError("timestamps_us must contain at least one stamp")
        for value in values:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError("timestamps_us entries must be integers, not floats or bools")
    stamps = strict_int64_vector(timestamps_us, name="timestamps_us")
    if stamps.size > 1:
        # Exact Python-integer span first: an int64 subtraction of the extreme
        # values would wrap, so the adjacent diffs below are only taken once
        # the span is known to fit.
        span = int(stamps[-1]) - int(stamps[0])
        if span > _INT64_MAX:
            raise ValueError("timestamps_us span exceeds int64 microseconds")
        if span <= 0 or np.any(np.diff(stamps) <= 0):
            raise ValueError("timestamps_us must be strictly increasing")
    return stamps


def _frame_paths(frame_directory, count: int) -> list[Path]:
    directory = Path(frame_directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"frame directory not found: {directory}")
    expected = [f"{index:06d}.png" for index in range(count)]
    present = sorted(p.name for p in directory.glob("*.png"))
    if present != expected:
        missing = sorted(set(expected) - set(present))[:5]
        extra = sorted(set(present) - set(expected))[:5]
        raise ValueError(
            f"frames are not contiguous 000000.png..{count - 1:06d}.png in {directory}: "
            f"{len(present)} png files, missing {missing}, unexpected {extra}"
        )
    return [directory / name for name in expected]


def _seconds(ticks: int) -> str:
    """Exact decimal seconds for an integer microsecond count."""
    return f"{ticks // 1_000_000}.{ticks % 1_000_000:06d}"


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pts_digest(stamps: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(stamps, dtype="<i8").tobytes()).hexdigest()


def _decode_pts(ffmpeg: str, path: Path) -> np.ndarray:
    """Decode every frame and return its PTS in exact microseconds."""
    decoded = _run([
        ffmpeg, "-hide_banner", "-nostdin", "-copyts", "-i", str(path),
        "-vf", "settb=expr=1/1000000,showinfo", "-f", "null", "-",
    ])
    matches = _SHOWINFO.findall(decoded.stderr)
    indices = [int(match[0]) for match in matches]
    if indices != list(range(len(indices))):
        raise ValueError(f"decoder reported non-contiguous frame numbers in {path}")
    if not indices:
        raise ValueError(f"decoder produced no frames for {path}")
    return np.asarray([int(match[1]) for match in matches], dtype=np.int64)


def _packet_timing(ffmpeg: str, path: Path):
    """Stream-copy packet table: timebase (Fraction) and (dts, pts, duration, size)."""
    copied = _run([
        ffmpeg, "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0",
        "-c", "copy", "-f", "framecrc", "-",
    ])
    tb = _TIMEBASE.search(copied.stdout)
    if tb is None:
        raise ValueError(f"stream copy exposed no video packet timebase for {path}")
    timebase = Fraction(int(tb.group(1)), int(tb.group(2)))
    packets = [
        (int(a), int(b), int(c), int(d)) for a, b, c, d in _PACKET.findall(copied.stdout)
    ]
    if not packets:
        raise ValueError(f"stream copy exposed no video packets for {path}")
    return timebase, packets


def _ticks_in(timebase: Fraction, microseconds: int) -> int:
    """Exact packet ticks for a microsecond count at a seconds-per-tick base."""
    ticks = Fraction(microseconds, PACKET_TIMESCALE) / timebase
    if ticks.denominator != 1:
        raise ValueError(
            f"{microseconds} us is not an exact packet tick at timebase {timebase}"
        )
    return int(ticks)


def validate_action_video(path, timestamps_us, *, expected_last_duration_us=None) -> dict:
    """Decode ``path`` fully and verify exact integer PTS against the action clock.

    The returned ``last_packet_duration_us`` is the measured final packet
    duration in microseconds (``ticks * timebase * 1e6``). It is reported, not
    asserted unless ``expected_last_duration_us`` is passed: that opt-in checks
    the exact tick count and is what the encoder itself always requests, while
    the default keeps known legacy outputs (whose last packet is 1 us) readable.
    """
    stamps = _action_stamps(timestamps_us)
    video = Path(path)
    if not video.is_file():
        raise FileNotFoundError(f"video not found: {video}")
    expected_last = (
        None if expected_last_duration_us is None
        else _positive_ticks(expected_last_duration_us, "expected_last_duration_us")
    )
    ffmpeg = _ffmpeg()
    pts = _decode_pts(ffmpeg, video)
    if pts.size != stamps.size:
        raise ValueError(
            f"decoded {pts.size} frames in {video}, expected {stamps.size}"
        )
    origin = int(pts[0])
    if origin != 0:
        raise ValueError(f"video time origin is {origin} us, expected normalized 0 in {video}")
    relative = pts - pts[0]
    action = stamps - stamps[0]
    if not np.array_equal(relative, action):
        bad = np.flatnonzero(relative != action)
        first = int(bad[0])
        raise ValueError(
            f"decoded PTS differ from the action clock in {video}: "
            f"{bad.size} frames, first n={first} decoded={int(relative[first])} us "
            f"expected={int(action[first])} us"
        )
    timebase, packets = _packet_timing(ffmpeg, video)
    _, last_pts, last_duration, _ = packets[-1]
    # timebase is seconds per tick, so ticks * s/tick * 1e6 = microseconds.
    last_duration_us = Fraction(last_duration) * timebase * PACKET_TIMESCALE

    def _microseconds(ticks: int):
        value = Fraction(ticks) * timebase * PACKET_TIMESCALE
        return int(value) if value.denominator == 1 else float(value)

    if expected_last is not None:
        expected_ticks = _ticks_in(timebase, expected_last)
        if last_duration != expected_ticks:
            raise ValueError(
                f"final packet duration is {last_duration} ticks "
                f"({last_duration_us} us at {timebase}), expected {expected_ticks} "
                f"({expected_last} us) in {video}"
            )
    return {
        "path": str(video),
        "sha256": _sha256(video),
        "frame_count": int(stamps.size),
        "decoded_frames": int(pts.size),
        "packet_count": len(packets),
        "packet_count_matches_decoded_frames": len(packets) == pts.size,
        "packet_timebase": str(timebase),
        "time_origin_us": origin,
        "first_pts_us": int(pts[0]),
        "last_pts_us": int(pts[-1]),
        "action_span_us": int(action[-1]),
        "decoded_pts_us_sha256": _pts_digest(pts),
        # Normalized to the first action stamp, the same frame as the decoded
        # PTS, so the two digests are comparable without a stored origin.
        "expected_pts_us_sha256": _pts_digest(action),
        "exact_integer_action_pts": True,
        "exact_microsecond_action_pts": True,
        "last_packet_pts_ticks": last_pts,
        "last_packet_duration_ticks": last_duration,
        "last_packet_duration_us": _microseconds(last_duration),
        # Every packet duration, in microseconds: lets a caller confirm that
        # only the terminal hold changed and the other packets kept their spans.
        "packet_durations_us": [_microseconds(packet[2]) for packet in packets],
        "expected_last_duration_us": expected_last,
    }


def _sibling_temp(destination: Path) -> Path:
    """Empty temporary file next to ``destination`` (same filesystem for link)."""
    handle, name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp",
    )
    os.close(handle)
    return Path(name)


def _encode_concat(ffmpeg: str, listing: Path, target: Path, fps: int) -> None:
    """Encode the ffconcat listing with the frozen archived x264 recipe."""
    _run([
        ffmpeg, "-y", "-hide_banner", "-nostdin", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(listing),
        "-fps_mode", "vfr", "-enc_time_base", f"1:{PACKET_TIMESCALE}",
        "-c:v", "libx264", "-threads", "2",
        "-x264-params", f"fps={fps}/1", "-bf", "0", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-video_track_timescale", str(PACKET_TIMESCALE),
        "-movflags", "+faststart", "-f", "mp4", str(target),
    ])


def _remux_terminal_hold(ffmpeg: str, source: Path, target: Path,
                         last_index: int, hold_us: int) -> None:
    """Copy the stream, rewriting only the last packet's duration.

    The concat demuxer leaves the terminal packet at 1 us regardless of the
    manifest's trailing hold. ``setts`` with ``DURATION`` in the false branch
    keeps every other packet exactly as encoded, and ``-c:v copy`` keeps every
    PTS (and the encoded frames) untouched.
    """
    expression = (
        f"setts=duration=if(eq(N\\,{last_index})\\,{hold_us}\\,DURATION)"
    )
    _run([
        ffmpeg, "-y", "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(source), "-map", "0:v:0", "-an", "-c", "copy",
        "-bsf:v", expression,
        "-video_track_timescale", str(PACKET_TIMESCALE),
        "-movflags", "+faststart", "-f", "mp4", str(target),
    ])


def encode_action_video(frame_directory, output, timestamps_us, *,
                        last_duration_us=33333, nominal_fps=30) -> dict:
    """Encode contiguous PNG frames with the exact action clock, then verify.

    The frames are encoded to an intermediate temporary MP4 with the archived
    recipe, remuxed to a second temporary MP4 whose final packet duration is
    the requested ``last_duration_us``, and published atomically (hard link,
    no overwrite) only after validation decodes every frame, matches exact PTS
    and asserts the measured terminal hold. An existing output file is refused.
    """
    stamps = _action_stamps(timestamps_us)
    frames = _frame_paths(frame_directory, int(stamps.size))
    last_duration = _positive_ticks(last_duration_us, "last_duration_us")
    fps = _positive_ticks(nominal_fps, "nominal_fps")
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg()
    durations = [*(np.diff(stamps).tolist()), last_duration]
    last_index = int(stamps.size) - 1
    temporaries: list[Path] = []
    try:
        with tempfile.TemporaryDirectory(prefix="action-video-") as scratch:
            # Relative listing in a private directory: no path quoting in the
            # ffconcat manifest and no writes into the frame directory.
            scratch_dir = Path(scratch)
            for frame in frames:
                os.symlink(frame.resolve(), scratch_dir / frame.name)
            listing = scratch_dir / "frames.ffconcat"
            listing.write_text(
                "ffconcat version 1.0\n"
                + "".join(
                    f"file {frame.name}\n"
                    f"option framerate 1000000\nduration {_seconds(int(duration))}\n"
                    for frame, duration in zip(frames, durations)
                )
            )
            encoded = _sibling_temp(destination)
            temporaries.append(encoded)
            _encode_concat(ffmpeg, listing, encoded, fps)
            if encoded.stat().st_size == 0:
                raise ValueError(f"encoder produced an empty file: {encoded}")
            final = _sibling_temp(destination)
            temporaries.append(final)
            _remux_terminal_hold(ffmpeg, encoded, final, last_index, last_duration)
            if final.stat().st_size == 0:
                raise ValueError(f"remuxer produced an empty file: {final}")
            report = validate_action_video(
                final, stamps, expected_last_duration_us=last_duration)
            try:
                # Hard link publishes without a truncate/overwrite window: it
                # fails atomically if the destination appeared in the meantime.
                os.link(final, destination)
            except FileExistsError:
                raise FileExistsError(
                    f"refusing to overwrite existing output: {destination}") from None
            final.unlink()
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
    return {
        **report,
        "path": str(destination),
        # The encoder asserts the hold, so requested and measured agree for
        # fresh output; the keys stay so legacy reports remain comparable.
        "last_requested_hold_us": last_duration,
        "last_packet_hold_matches_requested": (
            report["last_packet_duration_us"] == last_duration
        ),
        "nominal_fps": fps,
        "frame_rate_recipe": "concat framerate 1000000 / enc_time_base 1:1000000 "
                             "/ video_track_timescale 1000000 / x264 bf=0 crf=20 yuv420p",
        "final_packet_duration_recipe": "stream copy + setts=duration="
                                        "if(eq(N,last_packet_index),last_hold_us,DURATION)",
    }
