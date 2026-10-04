"""Explicit CPU AV1 decoding with source timestamps, for reproducible intake."""
from fractions import Fraction
import json
import subprocess
import tempfile
import cv2
import numpy as np


class FFmpegVideoCapture:
    """Small VideoCapture-compatible reader using the installed libdav1d decoder.

    ffprobe obtains actual frame presentation timestamps; none are fabricated
    from a requested frame rate. The source video is never changed or resampled.
    """
    def __init__(self, path):
        probe = subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
            '-show_frames','-show_entries','stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time',
            '-of','json',str(path)], capture_output=True, text=True, check=True, timeout=300)
        meta = json.loads(probe.stdout)
        stream = meta['streams'][0]
        self.width, self.height = stream['width'], stream['height']
        if any(type(size) is not int or size <= 0 for size in (self.width, self.height)):
            raise ValueError('video dimensions must be positive integers')
        self.fps = float(Fraction(stream['avg_frame_rate']))
        self.pts = [float(frame['best_effort_timestamp_time']) for frame in meta['frames']]
        if not self.pts or not np.isfinite(self.pts).all() or not np.isfinite(self.fps) or not self.fps > 0 or any(b <= a for a,b in zip(self.pts,self.pts[1:])):
            raise ValueError('video needs finite, strictly increasing source timestamps')
        self.index = 0
        self._released = self._read_failed = False
        # Complete fallible metadata/version probing before owning a live pipe.
        versions = subprocess.run(['ffmpeg','-version'], capture_output=True, text=True,
                                  check=True, timeout=15).stdout.splitlines()
        if not versions:
            raise ValueError('ffmpeg did not report its version')
        self.version = versions[0]
        self.stderr = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(['ffmpeg','-v','error','-nostdin','-threads','4',
                '-c:v','libdav1d','-i',str(path),'-map','0:v:0','-vsync','0','-f','rawvideo',
                '-pix_fmt','bgr24','pipe:1'], stdout=subprocess.PIPE, stderr=self.stderr)
        except BaseException:
            self.stderr.close()
            raise

    def isOpened(self):
        return not self._released and self.process.stdout is not None

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT: return len(self.pts)
        if prop == cv2.CAP_PROP_FPS: return self.fps
        if prop == cv2.CAP_PROP_POS_MSEC: return self.pts[max(0,self.index-1)] * 1000
        raise ValueError('unsupported video property')

    def read(self):
        if self._released:
            raise RuntimeError('video capture is already released')
        size = self.width*self.height*3
        chunks, received = [], 0
        while received < size:
            chunk = self.process.stdout.read(size-received)
            if not chunk:
                if received or self.index < len(self.pts):
                    self._read_failed = True
                    raise ValueError('decoded video ended before complete probed frames')
                return False, None
            chunks.append(chunk)
            received += len(chunk)
        if self.index >= len(self.pts):
            self._read_failed = True
            raise ValueError('decoded frames exceed probed timestamps')
        self.index += 1
        raw = b''.join(chunks)
        return True, np.frombuffer(raw, dtype=np.uint8).reshape(self.height,self.width,3)

    def release(self):
        if self._released:
            return
        error = None
        try:
            # A caller consuming exactly the probed frame count need not issue
            # one more read(). Check EOF here as well, including a partial extra
            # frame; otherwise buffered surplus bytes could silently pass.
            if not self._read_failed and self.index == len(self.pts):
                if self.process.stdout.read(1):
                    error = ValueError('decoded bytes exceed probed timestamps')
        finally:
            self.process.stdout.close()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=15)
            finally:
                self.stderr.close()
                self._released = True
        if error is not None:
            raise error
        # Early subset consumption deliberately closes the pipe. Full input
        # decoding must end successfully; truncated input cannot become evidence.
        if not self._read_failed and self.index == len(self.pts) and self.process.returncode != 0:
            raise RuntimeError('ffmpeg failed at the end of the complete stream')
