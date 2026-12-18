"""Clock, layout and coordinated presentation of a single time window."""

import logging
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter

from .adapters import Track, Window, neighbor, union
from .video import Decoder, Video

logger = logging.getLogger(__name__)

# fastplotlib redraws its ImGui figures on every tick, even when nothing has changed.
FPS = 60.0  # its own cap, used while anything moves
IDLE_FPS = 20.0  # once the clock, the loader and the user have rested for a second
INPUT = "pointer_move", "pointer_down", "wheel", "key_down", "char", "resize"  # end a rest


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


def _read(tracks, decoders, indices, window, cancelled, wait):
    """Start all cameras before slicing signals. Only this worker waits for I/O.

    A newer seek stops the wait for frames but keeps everything already done:
    the signals and any frame that has arrived are still drawn at their true times.
    Outside playback the signals never wait for a frame; it arrives with a later read.
    """
    for name, index in indices.items():
        decoders[name].want(index)
    data = [track.read(window) for track in tracks]
    frames = {}
    for name in indices:
        taken = decoders[name].take(cancelled, wait)
        if taken is not None:
            frames[name] = taken
    return data, frames


def frame_step(videos, center, forward):
    """Time of the nearest frame, of any camera, that changes the pictures on display.

    Going back from the middle of a frame skips that frame's own start, which would
    leave the same pictures on screen.
    """

    def toward(t):
        times = [neighbor(video.t, t, forward) for video in videos]
        return (min if forward else max)((t for t in times if t is not None), default=None)

    def shown(t):
        return [video.index_at(t) for video in videos]

    t = toward(center)
    if not forward and t is not None and shown(t) == shown(center):
        t = toward(t)
    return t


class Viewer:
    """One shared clock in seconds. All graphics updates happen in the draw loop."""

    def __init__(self, objects, *, center, span):
        if not isinstance(objects, Mapping) or not objects:
            raise TypeError("Pass a nonempty mapping of names to Pynapple objects or videos")
        videos = {k: v for k, v in objects.items() if isinstance(v, Video)}
        self.tracks = [Track(k, v) for k, v in objects.items() if k not in videos]
        filmed = [(v.t[0], v.t[-1]) for v in videos.values()]
        bounds = [t.bounds for t in self.tracks if t.bounds is not None] + filmed
        if not bounds:
            raise ValueError("The inputs need a time support")
        self.start = float(min(lo for lo, hi in bounds))
        self.stop = float(max(hi for lo, hi in bounds))
        self.initial = center, span
        self.speed = 1.0
        self.loop = None
        # Where anything was recorded. The overview strip leaves the rest as gaps.
        spans = [t.support for t in self.tracks if t.kind != "intervals"] + filmed
        self.coverage = union(spans or [(self.start, self.stop)])
        self._anchor = None
        self._loaded = None
        self._pending = None
        self._cancelled = Event()
        self._closed = False
        self._touched = perf_counter()
        self._fps = FPS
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
        # A lone IntervalSet tints the other plots. Jumps and loops default to it.
        intervals = [panel for panel in self.panels if panel.track.kind == "intervals"]
        self.epochs = intervals[0] if len(intervals) == 1 else None
        self._decoders = {k: Decoder(v) for k, v in videos.items()}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viz")
        self.controls = Controls(self)
        self.figure.canvas.add_event_handler(self._on_close, "close")
        self.figure.canvas.add_event_handler(self._on_input, *INPUT)
        self.figure.add_animations(self._animate)
        self.figure.show(autoscale=False, axes_visible=False)

    @property
    def playing(self):
        return self._anchor is not None

    @property
    def loop(self):
        """The (start, end) session times that playback repeats, or None."""
        return self._loop

    @loop.setter
    def loop(self, bounds):
        if bounds is not None:
            lo, hi = (min(self.stop, max(self.start, float(t))) for t in bounds)
            if not lo < hi:
                raise ValueError("A loop needs a start before its end, within the data")
            bounds = lo, hi
        self._loop = bounds

    @property
    def pixels(self):
        """Width in logical pixels that the visible span is drawn across."""
        if self.panels:
            return max(1, int(self.panels[0].subplot.viewport.rect[2]))
        return max(1, int(self.figure.canvas.get_logical_size()[0]))

    @property
    def waiting(self):
        """Seconds that the read in flight has been pending, or zero."""
        return perf_counter() - self._requested if self._pending is not None else 0.0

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

    def _on_input(self, event):
        self._touched = perf_counter()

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

    def frame_time(self, forward, camera=None):
        """Time of the next or previous frame of one camera, or of whichever changes first."""
        videos = [c.video for name, c in self.cameras.items() if camera in (None, name)]
        return frame_step(videos, self.center, forward)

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
        # A superseded result is still drawn at its own times (see offset). Only
        # the clock ignores it, so a drag that seeks every frame never starves.
        superseded = self._cancelled.is_set()
        try:
            data, frames = completed.result()
            for name, (index, pixels) in frames.items():
                self.cameras[name].update(index, pixels)
            for panel, values in zip(self.panels, data):
                panel.update(values)
        except Exception as exc:
            if superseded:
                return
            logger.exception("Could not display the window at %.6f s", self._target.center)
            self.error = f"{type(exc).__name__} · {exc}"
            self.pause()
            return
        if data or not self.panels:
            self._loaded = self._target
        if superseded:
            return
        self.center = self._loaded.center
        if self.center == self.stop:
            self.pause()

    def _clock(self):
        """Session time of playback now. Reaching the end of a loop returns to its start."""
        now = perf_counter()
        wall, start = self._anchor
        t = start + self.speed * (now - wall)
        if self.loop and start < self.loop[1] <= t:
            lo, hi = self.loop
            t = lo + (t - hi) % (hi - lo)
            self._anchor = now, t
        return min(self.stop, t)

    def _schedule(self):
        target = Window(self.center, self.span, self.pixels)
        if self.playing and target == self._loaded:
            target = Window(self._clock(), self.span, target.pixels)
        changed = {}
        for name, camera in self.cameras.items():
            index = camera.video.index_at(target.center)
            if index is not None and index != camera.index:
                changed[name] = index
        # A camera can still be catching up after the signals have settled.
        if target == self._loaded and not changed:
            return
        tracks = self.tracks if target != self._loaded else []
        self._target = target
        self._requested = perf_counter()
        self._cancelled = Event()
        wait = self.playing or not tracks
        self._pending = self._worker.submit(
            _read, tracks, self._decoders, changed, target, self._cancelled, wait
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
        # Draw less often while idle. The first frame after a rest is up to 50 ms late.
        busy = self.playing or self._pending is not None or perf_counter() - self._touched < 1
        fps = FPS if busy else IDLE_FPS
        if fps != self._fps:
            self._fps = fps
            self.figure.canvas.set_update_mode("ondemand", max_fps=fps)


def show(objects, *, center, span):
    """Show a mapping of named Pynapple objects and videos. Times are in seconds."""
    return Viewer(objects, center=center, span=span)


def run():
    """Run the desktop event loop once after opening the figures."""
    import fastplotlib as fpl

    fpl.loop.run()
