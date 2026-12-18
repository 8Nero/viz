"""Clock, layout and coordinated presentation of a single time window."""

import logging
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter

from .adapters import Track, Window
from .video import Decoder, Video

logger = logging.getLogger(__name__)


def _layout(n_cameras, tracks):
    """Cameras share the top row. Time plots have equal widths and aligned gutters."""
    top = 0
    rects = []
    if n_cameras:
        top = 1 if not tracks else (0.46 if len(tracks) > 1 else 0.56)
        rects = [(i / n_cameras, 0, 1 / n_cameras, top) for i in range(n_cameras)]
    weights = [
        0.5 if track.kind == "intervals" else min(1.6, 0.7 + 0.1 * len(track.labels))
        for track in tracks
    ]
    scale = (1 - top) / sum(weights) if tracks else 0
    for weight in weights:
        height = scale * weight
        rects.append((0, top, 1, height))
        top += height
    return rects


def _read(tracks, decoders, indices, window, cancelled):
    """Start all cameras before slicing signals. Only this worker waits for I/O."""
    requests = {}
    for name, index in indices.items():
        if cancelled.is_set():
            return
        requests[name] = decoders[name].request(index)
    data = [track.read(window) for track in tracks]
    frames = {}
    for name, future in requests.items():
        if cancelled.is_set():
            return
        frames[name] = (indices[name], decoders[name].resolve(future, cancelled))
    return data, frames


class Viewer:
    """One shared clock in seconds. All graphics updates happen in the draw loop."""

    def __init__(self, objects, *, center, span):
        if not isinstance(objects, Mapping) or not objects:
            raise TypeError("Pass a nonempty mapping of names to Pynapple objects or videos")
        videos = {k: v for k, v in objects.items() if isinstance(v, Video)}
        self.tracks = [Track(k, v) for k, v in objects.items() if k not in videos]
        bounds = [t.bounds for t in self.tracks if t.bounds is not None]
        bounds.extend((v.t[0], v.t[-1]) for v in videos.values())
        if not bounds:
            raise ValueError("The inputs need a time support")
        self.start = float(min(lo for lo, hi in bounds))
        self.stop = float(max(hi for lo, hi in bounds))
        self.initial = center, span
        self.speed = 1.0
        self._anchor = None
        self._loaded = None
        self._pending = None
        self._cancelled = Event()
        self._closed = False
        if span is None:
            raise ValueError("Span must be positive and finite")
        self.seek(center, span)

        # Import imgui-bundle before fastplotlib to select a single GLFW on macOS.
        from .controls import Controls
        from .views import Camera, Panel

        # isort: split
        import fastplotlib as fpl

        self.figure = fpl.Figure(rects=_layout(len(videos), self.tracks), size=(1180, 720))
        self.figure.canvas.set_title("viz  |  " + "  /  ".join(map(str, objects)))
        self.figure.remove_imgui_right_click()
        subplots = iter(self.figure)
        self.cameras = {k: Camera(next(subplots), k, video) for k, video in videos.items()}
        longest = max((len(str(s)) for t in self.tracks for s in t.labels), default=0)
        gutter = max(48, min(160, longest * 8 + 20))
        self.panels = [Panel(next(subplots), t, gutter) for t in self.tracks]
        self._decoders = {k: Decoder(v) for k, v in videos.items()}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viz")
        self.controls = Controls(self)
        self.figure.canvas.add_event_handler(self._on_close, "close")
        self.figure.add_animations(self._animate)
        self.figure.show(autoscale=False, axes_visible=False)

    @property
    def playing(self):
        return self._anchor is not None

    @property
    def offset(self):
        """While scrubbing, project previous vertices at their actual timestamps."""
        return self.center - self._loaded.center if self._loaded else 0.0

    @property
    def frame_indices(self):
        """Displayed zero-based indices. Missing or pending frames are None."""
        return {
            k: cam.index if cam.index == cam.video.index_at(self.center) else None
            for k, cam in self.cameras.items()
        }

    def _on_close(self, event):
        if self._closed:
            return
        self._closed = True
        self.pause()
        # Serialize shutdown with initialization and any decode still in flight.
        for decoder in self._decoders.values():
            self._worker.submit(decoder.close)
        self._worker.shutdown(wait=False)

    def close(self):
        """Close the figure and release its readers, including during a seek."""
        self._on_close(None)
        self.figure.canvas.close()

    def seek(self, center, span=None):
        """Move the cursor to a session time, optionally changing the visible duration."""
        if not math.isfinite(center):
            raise ValueError("Center must be finite")
        if span is not None:
            if not math.isfinite(span) or span <= 0:
                raise ValueError("Span must be positive and finite")
            self.span = float(span)
        self.center = min(self.stop, max(self.start, float(center)))
        self._cancelled.set()
        self.error = None
        if self.playing:
            self._anchor = perf_counter(), self.center

    def play(self, speed=1.0):
        """Play forward at a multiple of real time, restarting at the end."""
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Playback speed must be positive and finite")
        if self.start == self.stop:
            return
        self.seek(self.start if self.center == self.stop else self.center)
        self.speed = speed
        self._anchor = perf_counter(), self.center

    def pause(self):
        self._anchor = None
        self._cancelled.set()

    def _poll(self):
        completed, self._pending = self._pending, None
        if self._cancelled.is_set():
            return
        try:
            data, frames = completed.result()
            for name, (index, pixels) in frames.items():
                self.cameras[name].update(index, pixels)
            for panel, values in zip(self.panels, data):
                panel.update(values)
        except Exception as exc:
            logger.exception("Could not display the window at %.6f s", self._target.center)
            self.error = f"{type(exc).__name__} · {exc}"
            self.pause()
            return
        self._loaded = self._target
        self.center = self._loaded.center
        if self.center == self.stop:
            self.pause()

    def _schedule(self):
        pixels = max(1, int(self.panels[0].subplot.viewport.rect[2])) if self.panels else 1
        target = Window(self.center, self.span, pixels)
        if self.playing and target == self._loaded:
            wall, start = self._anchor
            t = start + self.speed * (perf_counter() - wall)
            target = Window(min(self.stop, t), self.span, pixels)
        if target == self._loaded:
            return

        changed = {}
        for name, camera in self.cameras.items():
            index = camera.video.index_at(target.center)
            if index is not None and index != camera.index:
                changed[name] = index
        self._target = target
        self._cancelled = Event()
        self._pending = self._worker.submit(
            _read, self.tracks, self._decoders, changed, target, self._cancelled
        )

    def _animate(self, figure):
        if self._closed:
            return
        # Let a playback request complete before sampling the clock again. Seeks
        # invalidate that request and coalesce to the latest desired window.
        if self._pending is not None and self._pending.done():
            self._poll()
        if self._pending is None and self.error is None:
            self._schedule()
        for camera in self.cameras.values():
            camera.sync(self.center)
        for panel in self.panels:
            panel.subplot.x_range = (self.offset - self.span / 2, self.offset + self.span / 2)


def show(objects, *, center, span):
    """Show a mapping of named Pynapple objects and videos. Times are in seconds."""
    return Viewer(objects, center=center, span=span)


def run():
    """Run the desktop event loop once after opening the figures."""
    import fastplotlib as fpl

    fpl.loop.run()
