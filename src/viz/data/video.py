"""Timestamped video inputs and worker-side decoding."""

from collections.abc import Sequence
from concurrent.futures import wait as wait_for
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Lock
from time import monotonic

import numpy as np
import pynapple as nap

from .adapters import PoseReader, neighbor

# Multiple viewers can start their own reader process at once.
_open_lock = Lock()


@dataclass(frozen=True, eq=False)
class Video:
    """A movie with the time of each of its frames, and the body parts to draw on it.

    `t` has one time in session seconds per frame, as an array or as the timestamps of a Ts or
    Tsd. `pose` is a TsdFrame with a row at each of these times and the columns `<name>_x` and
    `<name>_y` for each body part, in pixels from the top left of the picture. `connections`
    are the pairs of parts to link, such as ("snout", "ear").
    """

    path: Path | str
    t: np.ndarray
    pose: nap.TsdFrame | None = None
    connections: Sequence[tuple[str, str]] | None = None
    parts: tuple = field(default=(), init=False, repr=False)  # names of the body parts
    _pose_reader: PoseReader | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        path = Path(self.path).expanduser().absolute()  # it is opened later
        if not path.is_file():
            raise FileNotFoundError(path)
        times = np.asarray(getattr(self.t, "t", self.t), dtype=np.float64)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
            raise ValueError("Expected a nonempty vector of finite frame times")
        if np.any(times[1:] < times[:-1]):
            raise ValueError("Frame times must be sorted in presentation order")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "t", times)
        connections = () if self.connections is None else tuple(self.connections)
        if self.pose is not None:
            reader = PoseReader(self.pose, times, connections)
            object.__setattr__(self, "_pose_reader", reader)
            object.__setattr__(self, "parts", reader.parts)
        elif connections:
            raise ValueError("Connections require a video pose")
        object.__setattr__(self, "connections", tuple(map(tuple, connections)))

    def index_at(self, time):
        """Index of the last frame at or before a session time, or None outside of the movie."""
        if time < self.t[0] or time > self.t[-1]:
            return None
        return int(self.t.searchsorted(time, side="right")) - 1

    def step(self, time, forward):
        """Time of the next frame, or of the previous one with forward=False, or None.

        From the middle of a frame, going back leads to the one before it, not to its own start.
        """
        index = self.index_at(time)
        if not forward and index is not None:
            time = self.t[index]
        return neighbor(self.t, time, forward)


def _threaded(read, **kwargs):
    """Run asyncvideo's reader process so that it decodes on several cores.

    asyncvideo 0.1.2 has no option for this. PyAV accepts the setting only before the
    first frame is decoded, so make it as soon as the movie is open.
    """
    import av

    open_movie = av.open

    def open_threaded(*args, **options):
        movie = open_movie(*args, **options)
        for stream in movie.streams.video:
            if stream.codec_context is not None:  # a second stream may have no decoder
                stream.codec_context.thread_type = "AUTO"
        return movie

    av.open = open_threaded  # in this process only
    try:
        read(**kwargs)
    finally:
        av.open = open_movie


def _open_reader(path):
    """Wrap the spawn target only while asyncvideo constructs this reader."""
    from asyncvideo import AsyncVideoReader, vr_async

    # Passing timestamps would block until the child imports the main script.
    # A release without the private hook uses its normal decoder settings.
    with _open_lock:
        read = getattr(vr_async, "_reader_process", None)
        if read is not None:
            vr_async._reader_process = partial(_threaded, read)
        try:
            return AsyncVideoReader(path, mp_context="spawn", buffer_size=30)
        finally:
            if read is not None:
                vr_async._reader_process = read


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
        self.overdue = None  # when to give up on the decode in flight
        self.wanted = None
        self.broken = None  # why the movie did not open, unless another try may work

    def want(self, index):
        self.wanted = index
        if self.inflight is None:
            self._start(index)

    def _start(self, index):
        if self.broken is not None:
            raise self.broken
        if self.reader is None:
            try:
                self._open()
            except OSError:
                raise  # the file may come back, for example on a network drive
            except Exception as exc:
                self.broken = exc
                raise
        self.inflight = index, self.reader[index]
        self.overdue = monotonic() + 30

    def _open(self):
        self.reader = _open_reader(self.video.path)
        count, times = self.reader.shape[0], len(self.video.t)
        if count != times:
            self.close()
            raise ValueError(f"{self.video.path} has {count} frames but {times} timestamps")

    def take(self, cancelled, wait):
        """Return (index, pixels, pose) for the completed decode, else None."""
        while self.inflight is not None:
            index, future = self.inflight
            if not self._ready(future, cancelled, wait):
                return None
            self.inflight = None
            if index != self.wanted:
                self._start(self.wanted)
                # Playback waits for the requested frame. A drag shows the
                # older one while the new one decodes, unless it failed.
                if wait and not cancelled.is_set():
                    continue
                if future.cancelled() or future.exception() is not None:
                    continue
            frames = future.result()
            reader = self.video._pose_reader
            pose = reader.read(index, self.reader.shape[1:3]) if reader is not None else None
            return index, self._pixels(frames), pose
        return None

    def _ready(self, future, cancelled, wait):
        # Never cancel the Future directly or wait indefinitely for a dead worker.
        process = getattr(self.reader, "_worker", None)
        while not future.done():
            if process is not None and not process.is_alive():
                self.close()  # asyncvideo would never answer
                raise RuntimeError(f"The process that reads {self.video.path.name} has ended")
            if monotonic() > self.overdue:
                self.close(wait=False)  # the process may hang for much longer
                raise TimeoutError(f"Timed out decoding {self.video.path.name}")
            if not wait or cancelled.is_set():
                return False
            wait_for([future], timeout=0.02)
        return True

    def _pixels(self, frames):
        fmt = str(self.reader.colorspace)
        if fmt == "rgb24":
            if frames.ndim < 4:  # asyncvideo 0.1.2 has no axis for the colors, so it cuts them
                raise ValueError("Movies of RGB pixels cannot be read. Convert it to yuv420p")
            return frames[0]
        if fmt == "yuvj420p":
            import av

            # fastplotlib 0.7 assumes limited range for YUV, so convert these planes here. The
            # GPU has no RGB textures, and pygfx would take long to add the fourth channel.
            packed = np.concatenate([plane.ravel() for plane in frames])
            packed = packed.reshape(-1, frames[0].shape[-1])
            return av.VideoFrame.from_ndarray(packed, format=fmt).to_ndarray(format="rgba")
        return tuple(plane[0] for plane in frames)

    def close(self, wait=True):
        self.inflight = None
        if self.reader is not None:
            self.reader.shutdown(wait=wait)
            self.reader = None
