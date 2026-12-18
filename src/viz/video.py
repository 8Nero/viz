"""Timestamped video inputs and worker-side decoding."""

from concurrent.futures import wait as wait_for
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np


@dataclass(frozen=True, eq=False)
class Video:
    """A local movie with one presentation time in session seconds per frame."""

    path: Path | str
    t: np.ndarray

    def __post_init__(self):
        path = Path(self.path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        times = np.asarray(self.t, dtype=np.float64)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
            raise ValueError("Expected a nonempty vector of finite frame times")
        if np.any(times[1:] < times[:-1]):
            raise ValueError("Frame times must be sorted in presentation order")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "t", times)

    def index_at(self, center):
        """Last frame at or before center, or None outside recorded coverage."""
        if center < self.t[0] or center > self.t[-1]:
            return None
        return int(self.t.searchsorted(center, side="right")) - 1


class Decoder:
    """One lazy asyncvideo reader per camera. Access only on the loader thread.

    At most one decode is in flight, so asyncvideo never supersedes work that is
    nearly done. When a frame is taken, decoding of the latest wanted index starts
    at once and overlaps the display of the frame just taken.
    """

    def __init__(self, video):
        self.video = video
        self.reader = None
        self.inflight = None
        self.wanted = None

    def want(self, index):
        self.wanted = index
        if self.inflight is None:
            self._start(index)

    def _start(self, index):
        if self.reader is None:
            from asyncvideo import AsyncVideoReader

            self.reader = AsyncVideoReader(
                self.video.path, time=self.video.t, mp_context="spawn", buffer_size=30
            )
            if self.reader.shape[0] != len(self.video.t):
                self.close()
                raise ValueError(f"{self.video.path} needs one timestamp per frame")
        self.inflight = index, self.reader[index]

    def take(self, cancelled, wait):
        """Return (index, pixels) once the decode in flight finishes, else None."""
        if self.inflight is None:
            return None
        index, future = self.inflight
        # Never cancel the Future directly or wait indefinitely for a dead worker.
        deadline = monotonic() + 30
        while not future.done():
            if not wait or cancelled.is_set():
                return None
            if monotonic() > deadline:
                self.close()
                raise TimeoutError(f"Timed out decoding {self.video.path.name}")
            wait_for([future], timeout=0.02)

        self.inflight = None
        frames = future.result()
        if self.wanted is not None and self.wanted != index:
            self._start(self.wanted)
        return index, self._pixels(frames)

    def _pixels(self, frames):
        fmt = str(self.reader.colorspace)
        if fmt == "rgb24":
            return frames[0]
        if fmt == "yuvj420p":
            # fastplotlib 0.7 assumes limited range for YUV. Pack these planes
            # so asyncvideo preserves full range when converting them to RGB.
            packed = np.concatenate([plane.ravel() for plane in frames])
            return self.reader.to_rgb(packed.reshape(-1, frames[0].shape[-1]))
        return tuple(plane[0] for plane in frames)

    def close(self):
        self.inflight = None
        if self.reader is not None:
            self.reader.shutdown(wait=True)
            self.reader = None
