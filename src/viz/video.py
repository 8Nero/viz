"""Timestamped video inputs and worker-side decoding."""

from concurrent.futures import wait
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
    """One lazy asyncvideo reader per camera. Access only on the loader thread."""

    def __init__(self, video):
        self.video = video
        self.reader = None

    def request(self, index):
        if self.reader is None:
            from asyncvideo import AsyncVideoReader

            self.reader = AsyncVideoReader(
                self.video.path, time=self.video.t, mp_context="spawn", buffer_size=30
            )
            if self.reader.shape[0] != len(self.video.t):
                self.close()
                raise ValueError(f"{self.video.path} needs one timestamp per frame")
        return self.reader[index]

    def resolve(self, future, cancelled):
        # A new index automatically supersedes an unfinished asyncvideo request.
        # Never cancel its Future directly or wait indefinitely for a dead worker.
        deadline = monotonic() + 30
        while not future.done():
            if cancelled.is_set():
                return None
            if monotonic() > deadline:
                self.close()
                raise TimeoutError(f"Timed out decoding {self.video.path.name}")
            wait([future], timeout=0.02)

        frames = future.result()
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
        if self.reader is not None:
            self.reader.shutdown(wait=True)
            self.reader = None
