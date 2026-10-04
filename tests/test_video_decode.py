import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "video_decode.py"
spec = importlib.util.spec_from_file_location("video_decode_test_target", SCRIPT)
decode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decode)


class ChunkedPipe(io.BytesIO):
    def read(self, amount=-1):
        return super().read(min(amount, 5) if amount > 0 else amount)


class Process:
    def __init__(self, data, code=0, timeout=False):
        self.stdout = ChunkedPipe(data)
        self.returncode = None
        self.code, self.timeout, self.killed, self.waits = code, timeout, False, 0

    def wait(self, timeout):
        self.waits += 1
        if self.timeout and self.waits == 1:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        self.returncode = -9 if self.killed else self.code
        return self.returncode

    def kill(self):
        self.killed = True


def mocked_capture(monkeypatch, *, data=None, pts=(1.5, 1.7, 1.9), code=0,
                   fail_version=False, fail_spawn=False, timeout=False):
    raw = bytes(range(36)) if data is None else data
    process = Process(raw, code, timeout)
    commands, temporary = [], []
    def run(command, **kwargs):
        commands.append(command)
        if command[0] == "ffprobe":
            return SimpleNamespace(stdout=json.dumps({"streams": [{"width": 2, "height": 2, "avg_frame_rate": "5/1"}],
                "frames": [{"best_effort_timestamp_time": str(value)} for value in pts]}))
        if fail_version:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(stdout="ffmpeg fixture-version\nconfiguration: local\n")
    def popen(command, **kwargs):
        commands.append(command)
        if fail_spawn:
            raise OSError("cannot spawn decoder")
        return process
    def tempfile():
        handle = io.BytesIO()
        temporary.append(handle)
        return handle
    monkeypatch.setattr(decode.subprocess, "run", run)
    monkeypatch.setattr(decode.subprocess, "Popen", popen)
    monkeypatch.setattr(decode.tempfile, "TemporaryFile", tempfile)
    return process, commands, temporary


def test_partial_pipe_reads_keep_frame_boundaries_and_actual_pts(monkeypatch):
    process, commands, _ = mocked_capture(monkeypatch)
    reader = decode.FFmpegVideoCapture("immutable.mp4")
    for index, pts in enumerate((1.5, 1.7, 1.9)):
        ok, frame = reader.read()
        assert ok and frame.shape == (2, 2, 3)
        assert frame.tobytes() == bytes(range(index * 12, (index + 1) * 12))
        assert reader.get(cv2.CAP_PROP_POS_MSEC) == pytest.approx(pts * 1000)
    reader.release()
    assert process.stdout.closed and reader.stderr.closed and not reader.isOpened()
    assert commands[-1][-1] == "pipe:1" and "libdav1d" in commands[-1]
    assert "-r" not in commands[-1] and "-vf" not in commands[-1]
    reader.release()  # Idempotent even after full consumption.
    with pytest.raises(RuntimeError, match="released"):
        reader.read()


def test_subset_release_closes_pipe_and_accepts_expected_broken_pipe(monkeypatch):
    process, _, _ = mocked_capture(monkeypatch, code=32)
    reader = decode.FFmpegVideoCapture("source.mp4")
    assert reader.read()[0]
    reader.release()
    assert process.stdout.closed and reader.stderr.closed and process.waits == 1


@pytest.mark.parametrize("extra", [b"x", bytes(12)])
def test_release_detects_extra_bytes_even_without_an_extra_read(monkeypatch, extra):
    process, _, _ = mocked_capture(monkeypatch, data=bytes(36) + extra)
    reader = decode.FFmpegVideoCapture("source.mp4")
    for _ in range(3):
        assert reader.read()[0]
    with pytest.raises(ValueError, match="exceed probed"):
        reader.release()
    assert process.stdout.closed and reader.stderr.closed
    reader.release()


@pytest.mark.parametrize("raw", [bytes(24), bytes(29)])
def test_missing_or_partial_last_frame_is_rejected(monkeypatch, raw):
    process, _, _ = mocked_capture(monkeypatch, data=raw)
    reader = decode.FFmpegVideoCapture("source.mp4")
    assert reader.read()[0] and reader.read()[0]
    with pytest.raises(ValueError, match="ended before complete"):
        reader.read()
    reader.release()
    assert process.stdout.closed and reader.stderr.closed


def test_failed_complete_decode_exit_is_not_accepted(monkeypatch):
    process, _, _ = mocked_capture(monkeypatch, code=1)
    reader = decode.FFmpegVideoCapture("source.mp4")
    for _ in range(3):
        reader.read()
    with pytest.raises(RuntimeError, match="failed at the end"):
        reader.release()
    assert process.stdout.closed and reader.stderr.closed


def test_decoder_wait_timeout_kills_and_reaps_process(monkeypatch):
    process, _, _ = mocked_capture(monkeypatch, timeout=True)
    reader = decode.FFmpegVideoCapture("source.mp4")
    reader.read()
    reader.release()
    assert process.killed and process.waits == 2
    assert process.stdout.closed and reader.stderr.closed


def test_version_failure_never_starts_process_or_opens_stderr(monkeypatch):
    process, commands, temporary = mocked_capture(monkeypatch, fail_version=True)
    with pytest.raises(subprocess.CalledProcessError):
        decode.FFmpegVideoCapture("source.mp4")
    assert len(commands) == 2 and not temporary and process.waits == 0


def test_spawn_failure_closes_temporary_stderr(monkeypatch):
    _, _, temporary = mocked_capture(monkeypatch, fail_spawn=True)
    with pytest.raises(OSError):
        decode.FFmpegVideoCapture("source.mp4")
    assert len(temporary) == 1 and temporary[0].closed


@pytest.mark.parametrize("pts", [(0., 0., .2), (0., float("nan"), .2), ()])
def test_invalid_pts_are_rejected_without_fabricating_a_clock(monkeypatch, pts):
    _, commands, temporary = mocked_capture(monkeypatch, pts=pts)
    with pytest.raises(ValueError, match="source timestamps"):
        decode.FFmpegVideoCapture("source.mp4")
    assert len(commands) == 1 and not temporary


def test_actual_av1_fixture_preserves_source_bytes_color_and_nonzero_pts(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("local FFmpeg/ffprobe unavailable")
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True, timeout=15).stdout
    decoders = subprocess.run(["ffmpeg", "-hide_banner", "-decoders"], capture_output=True, text=True, check=True, timeout=15).stdout
    if "libaom-av1" not in encoders or "libdav1d" not in decoders:
        pytest.skip("local AV1 fixture encoder or libdav1d unavailable")
    frames = np.zeros((3, 16, 16, 3), dtype=np.uint8)
    for index in range(3):
        frames[index, :, :, index] = 255
    source = tmp_path / "synthetic_av1.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", "16x16", "-framerate", "5", "-i", "pipe:0",
        "-frames:v", "3", "-c:v", "libaom-av1", "-cpu-used", "8", "-crf", "30", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-output_ts_offset", "2", str(source)],
        input=frames.tobytes(), capture_output=True, check=True, timeout=60)
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    reader = decode.FFmpegVideoCapture(source)
    try:
        assert reader.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        for index in range(3):
            ok, bgr = reader.read()
            assert ok
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            assert rgb.mean(axis=(0, 1)).argmax() == index
            assert reader.get(cv2.CAP_PROP_POS_MSEC) == pytest.approx(2000 + index * 200, abs=1e-6)
    finally:
        reader.release()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original
