"""Contract and codec cases for :mod:`viki.synthesis.video`."""
import subprocess

import imageio_ffmpeg
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("imageio_ffmpeg")

import cv2

from viki.synthesis.video import encode_action_video, validate_action_video

STAMPS = np.array([0, 33333, 66666, 150000, 150001, 400000], dtype=np.int64)


def _frames(directory, count):
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        image = np.full((48, 64, 3), 40 + index * 20, np.uint8)
        assert cv2.imwrite(str(directory / f"{index:06d}.png"), image)
    return directory


def test_encode_preserves_exact_variable_rate_action_pts(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    video = tmp_path / "clip.mp4"
    report = encode_action_video(folder, video, STAMPS)
    assert video.is_file()
    assert report["decoded_frames"] == STAMPS.size
    assert report["frame_count"] == STAMPS.size
    assert report["time_origin_us"] == 0
    assert report["action_span_us"] == int(STAMPS[-1] - STAMPS[0])
    assert report["exact_integer_action_pts"] is True
    again = validate_action_video(video, STAMPS)
    assert again["decoded_pts_us_sha256"] == again["expected_pts_us_sha256"]
    assert again["sha256"] == report["sha256"]


def test_validate_does_not_treat_packet_count_as_frame_count(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    video = tmp_path / "clip.mp4"
    encode_action_video(folder, video, STAMPS)
    report = validate_action_video(video, STAMPS)
    # Both are reported, and the packet table is never substituted for decode.
    assert "packet_count" in report and "decoded_frames" in report
    assert report["packet_timebase"].endswith("/1000000")


def test_encode_refuses_existing_output_and_leaves_no_temporary(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        encode_action_video(folder, video, STAMPS)
    assert video.read_bytes() == b"existing"
    assert not list(tmp_path.glob(".clip.mp4.*"))


@pytest.mark.parametrize("bad", [
    np.array([0.0, 33333.0], np.float64),
    [0, 33333.5],
    [False, 33333],
    np.array([0, 33333], np.uint64)[None, :],
    [33333, 0],
    [0, 0],
    [],
])
def test_stamps_must_be_strict_increasing_integers(tmp_path, bad):
    folder = _frames(tmp_path / "frames", 2)
    with pytest.raises((TypeError, ValueError)):
        encode_action_video(folder, tmp_path / "clip.mp4", bad)
    assert not (tmp_path / "clip.mp4").exists()


def test_stamps_reject_unsigned_and_int64_span_overflow(tmp_path):
    folder = _frames(tmp_path / "frames", 2)
    with pytest.raises(ValueError):
        encode_action_video(
            folder, tmp_path / "clip.mp4", np.array([0, 2**63], np.uint64))
    extreme = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max], np.int64)
    with pytest.raises(ValueError):
        encode_action_video(folder, tmp_path / "clip.mp4", extreme)
    assert not (tmp_path / "clip.mp4").exists()


@pytest.mark.parametrize("count", [4, 6])
def test_frames_must_be_contiguous_numbered_png(tmp_path, count):
    folder = _frames(tmp_path / "frames", count - 1)
    if count == 6:
        # gap plus an unexpected tail frame is still not a contiguous series
        assert cv2.imwrite(str(folder / "000004.png"), np.zeros((48, 64, 3), np.uint8))
        assert cv2.imwrite(str(folder / "000006.png"), np.zeros((48, 64, 3), np.uint8))
    with pytest.raises(ValueError):
        encode_action_video(folder, tmp_path / "clip.mp4", STAMPS[:count])


def test_encode_rejects_nonpositive_last_duration(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    for bad in (0, -1, 33333.0, True):
        with pytest.raises((TypeError, ValueError)):
            encode_action_video(folder, tmp_path / "clip.mp4", STAMPS, last_duration_us=bad)


def test_validate_rejects_dropped_duplicate_or_shifted_frames(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    video = tmp_path / "clip.mp4"
    encode_action_video(folder, video, STAMPS)
    dropped = np.delete(STAMPS, 2)
    with pytest.raises(ValueError):
        validate_action_video(video, dropped)
    bumped = STAMPS.copy()
    bumped[2] += 1
    with pytest.raises(ValueError):
        validate_action_video(video, bumped)
    # A container-level offset must not vanish: -copyts exposes the real origin.
    offset = tmp_path / "offset.mp4"
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video), "-c", "copy", "-output_ts_offset", "0.5", str(offset),
    ], check=True)
    with pytest.raises(ValueError):
        validate_action_video(offset, STAMPS)
    assert validate_action_video(video, STAMPS)["decoded_frames"] == STAMPS.size


def test_last_packet_duration_is_reported_in_microseconds(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    video = tmp_path / "clip.mp4"
    report = encode_action_video(folder, video, STAMPS)
    # 1 tick at timebase 1/1000000 is 1 us, not 1e-6 s.
    assert report["last_packet_duration_us"] == 1
    assert report["last_packet_hold_matches_requested"] is False
    assert report["last_requested_hold_us"] == 33333
    assert validate_action_video(video, STAMPS)["last_packet_duration_us"] == 1


def test_expected_pts_digest_is_normalized_to_the_first_stamp(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    video = tmp_path / "clip.mp4"
    encode_action_video(folder, video, STAMPS)
    shifted = STAMPS + 7_000_000
    report = validate_action_video(video, shifted)
    assert report["decoded_pts_us_sha256"] == report["expected_pts_us_sha256"]
    assert report["first_pts_us"] == 0
    assert report["action_span_us"] == int(STAMPS[-1] - STAMPS[0])


def test_validate_checks_final_packet_duration_when_expected(tmp_path):
    folder = _frames(tmp_path / "frames", STAMPS.size)
    video = tmp_path / "clip.mp4"
    encode_action_video(folder, video, STAMPS)
    assert validate_action_video(
        video, STAMPS, expected_last_duration_us=1)["last_packet_duration_us"] == 1
    with pytest.raises(ValueError):
        validate_action_video(video, STAMPS, expected_last_duration_us=12_345)
