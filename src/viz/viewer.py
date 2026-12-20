"""Clock, layout and coordinated presentation of a single time window."""

import logging
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter

from .adapters import StateReader, Track, Window, neighbor, runs, union
from .theme import check_color, palette
from .video import Decoder, Video

logger = logging.getLogger(__name__)

# fastplotlib redraws its ImGui figures on every tick, even when nothing has changed.
FPS = 60.0  # its own cap, used while anything moves
IDLE_FPS = 20.0  # once the clock, the loader and the user have rested for a second
INPUT = "pointer_move", "pointer_down", "wheel", "key_down", "char", "resize"  # end a rest


def _layout(n_spatial, tracks, lanes=None):
    """Spatial views share the top row. Time plots span the figure below them."""
    top = 0
    rects = []
    if n_spatial:
        top = 1 if not tracks else (0.46 if len(tracks) > 1 else 0.56)
        rects = [(i / n_spatial, 0, 1 / n_spatial, top) for i in range(n_spatial)]
    # Traces and rasters share the height. A row of intervals or one event train is slim.
    weights = []
    for track in tracks:
        if track.kind == "intervals":
            weights.append(0.3 * (lanes or {}).get(track, 1))
        else:
            weights.append(0.5 if _lone_train(track) else 1.0)
    scale = (1 - top) / sum(weights) if tracks else 0
    for i, weight in enumerate(weights):
        # fastplotlib rejects even a one-ulp overshoot of the bottom edge.
        height = 1 - top if i == len(weights) - 1 else scale * weight
        rects.append((0, top, 1, height))
        top += height
    return rects


def _lone_train(track):
    return track.kind == "events" and len(track.labels) == 1


def _read(requests, decoders, indices, window, cancelled, wait):
    """Start all cameras before slicing signals. Only this worker waits for I/O.

    A newer seek stops the wait for frames but keeps everything already done:
    the signals and any frame that has arrived are still drawn at their true times.
    Outside playback the signals never wait for a frame; it arrives with a later read.
    """
    for name, index in indices.items():
        decoders[name].want(index)
    data = {key: read(window) for key, read in requests.items()}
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

    def __init__(self, objects, *, center, span, theme="dark", scales=False, units=None):
        if not isinstance(objects, Mapping) or not objects:
            raise TypeError("Pass a nonempty mapping of names to Pynapple objects or videos")
        if len({str(k) for k in objects}) < len(objects):
            raise ValueError("Names must stay distinct as text, for the menu and hide()")
        videos = {k: v for k, v in objects.items() if isinstance(v, Video)}
        self.tracks = [Track(k, v) for k, v in objects.items() if k not in videos]
        units = {} if units is None else units
        traces = {t.name for t in self.tracks if t.kind == "trace"}
        if not isinstance(units, Mapping) or any(
            k not in traces or not isinstance(v, str) for k, v in units.items()
        ):
            raise ValueError("units must map trace names to unit labels")
        self._units = {
            t.name: units.get(t.name, t.unit) for t in self.tracks if t.kind == "trace"
        }
        self._theme = theme
        self.palette = palette(theme)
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
        self._strip = None
        self._refit = False
        self._results = {}  # shared window results and any explicit reference clouds
        self._reading = set()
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

        self.figure = fpl.Figure(rects=_layout(len(videos), self.tracks), size=(1280, 800))
        self.figure.canvas.set_title("viz  |  " + "  /  ".join(map(str, objects)))
        self.figure.remove_imgui_right_click()
        subplots = iter(self.figure)
        self.cameras = {
            k: Camera(next(subplots), k, video, self.palette) for k, video in videos.items()
        }
        self.panels = [
            Panel(next(subplots), t, self.palette, self._units.get(t.name, ""))
            for t in self.tracks
        ]
        self.views = {view.name: view for view in (*self.cameras.values(), *self.panels)}
        # A lone IntervalSet shades the top plot. Jumps and loops default to it.
        # Its own row waits in the menu while there is another plot to shade.
        self.intervals = [t for t in self.tracks if t.kind == "intervals"]
        for slot, track in enumerate(self.intervals):
            self.views[track.name].primary.slot = slot
        self._automatic = self.intervals[0] if len(self.intervals) == 1 else None
        self._auto_row = True
        self._place_automatic()
        self._arrange()
        self._decoders = {k: Decoder(v) for k, v in videos.items()}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viz")
        self.controls = Controls(self)
        self.scales = bool(scales)  # a time scale and one amplitude scale per trace plot
        self.figure.canvas.add_event_handler(self._on_close, "close")
        self.figure.canvas.add_event_handler(self._on_input, *INPUT)
        self.figure.add_animations(self._animate)
        self.figure.show(autoscale=False, axes_visible=False)

    @property
    def theme(self):
        """Name of this figure's palette, 'dark' or 'light'."""
        return self._theme

    @theme.setter
    def theme(self, name):
        self.palette = palette(name)
        self._theme = name
        for view in self.views.values():
            view.set_theme(self.palette)
        self.controls.set_theme(self.palette)

    @property
    def time_panels(self):
        """Only these visible panels share the horizontal time axis."""
        return [p for p in self.panels if p.visible and p.state is None]

    @property
    def spatial_panels(self):
        """Visible state spaces beside the video cameras."""
        return [p for p in self.panels if p.visible and p.state is not None]

    def _arrange(self):
        """Share the figure among the visible views."""
        spatial = [camera for camera in self.cameras.values() if camera.visible]
        spatial.extend(self.spatial_panels)
        panels = self.time_panels
        lanes = {p.track: p.lanes for p in panels if p.track.kind == "intervals"}
        rects = _layout(len(spatial), [panel.track for panel in panels], lanes)
        for i, (view, rect) in enumerate(zip((*spatial, *panels), rects)):
            frame = view.subplot.frame
            frame.spacing["sides"] = int(i < len(spatial) - 1)
            frame.rect = rect

    def _place_automatic(self):
        """Until explicitly placed, a lone set follows the first visible data plot."""
        if self._automatic is None:
            return
        first = next((p for p in self.time_panels if p.track is not self._automatic), None)
        if self._auto_row:
            # Keep the set accessible when the last time axis becomes a spatial view.
            row = self.views[self._automatic.name]
            row.set_visible(all(p is row or p.state is not None for p in self.panels))
        self._move_automatic(first)

    def _move_automatic(self, destination):
        track = self._automatic
        for panel in self.panels:
            if panel.track is track:
                continue
            if panel is destination:
                if track.name not in panel.layers:
                    panel.place(track)
            elif track.name in panel.layers:
                panel.detach(track.name)

    def _panel(self, name, *kinds, spatial=False):
        panel = self.views[str(name)]
        if panel not in self.panels or (panel.state is not None and not spatial):
            raise ValueError("Choose a time panel")
        if kinds and panel.track.kind not in kinds:
            raise ValueError(f"Expected a panel for {' or '.join(kinds)}")
        return panel

    def layer_issue(self, panel, source, kind=None):
        """Explanation for a disabled Add layer item, also used by the Python API."""
        if panel not in self.panels or panel.state is not None:
            return "Choose a time panel"
        if source not in self.panels:
            return "Video needs its own panel"
        track = source.track
        if track.kind == "intervals":
            if kind not in (None, "bands"):
                return "Interval sets use kind='bands'"
            return None
        if kind == "bands":
            return "Only interval sets can be placed as bands"
        if kind not in (None, "trace") or track.kind != "trace":
            return "Choose a single trace or interval bands"
        if len(track.labels) != 1 or panel.track.kind != "trace" or len(panel.labels) != 1:
            return "Both panels must contain a single trace"
        unit = self._units.get(track.name)
        if panel.unit and unit and panel.unit != unit:
            return f"Incompatible units ({panel.unit} and {unit}). Use separate panels"
        return None

    def add_layer(self, panel, *, source, kind=None, color=None):
        """Place a single trace or interval bands on an existing time panel once."""
        dest, src = self.views[str(panel)], self.views[str(source)]
        issue = self.layer_issue(dest, src, kind)
        if issue:
            raise ValueError(issue)
        check_color(color)
        track = src.track
        if track is self._automatic and src is not dest:
            self._move_automatic(dest)
            self._automatic = None
        if track.name not in dest.layers:
            if track.kind == "intervals":
                slot = self.intervals.index(track)
            else:
                used = {
                    layer.slot for layer in dest.layers.values() if layer.track.kind == "trace"
                }
                slot = next(i for i in range(1, len(used) + 1) if i not in used)
                dest.unit = dest.unit or self._units.get(track.name, "")
            dest.place(track, slot)
        if color is not None:
            self.set_layer_color(panel, source, color)
        if dest.track.kind == "intervals":
            self._arrange()
        self._present()

    def remove_layer(self, panel, source):
        """Remove an overlay without affecting the source or any other placement."""
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        if layer is dest.primary:
            raise ValueError("Hide the primary layer or its panel instead")
        if layer.track is self._automatic:
            self._automatic = None
        dest.detach(layer.name)
        dest.unit = next(
            (self._units[name] for name in dest.layers if self._units.get(name)), ""
        )
        if dest.track.kind == "intervals":
            self._arrange()
        self._present()

    def set_layer_visible(self, panel, source, visible):
        """Toggle one contributor, including a trace panel's own line."""
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        if layer.track is self._automatic and layer is not dest.primary:
            self._automatic = None
        layer.visible = bool(visible)
        if dest.track.kind == "intervals":
            self._arrange()
        self._present()

    def set_layer_color(self, panel, source, color):
        """Set one line or band's #rrggbb color. None restores the theme color."""
        check_color(color)
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        if layer.track.kind == "events":
            raise ValueError("Event colors belong to individual rows")
        if dest.primary is layer and dest.mapping:
            dest.color_by(None, "categorical", None)
        if layer.track is self._automatic and layer is not dest.primary:
            self._automatic = None
        layer.custom_color = color
        layer.recolor()

    def select_interval(self, panel, source):
        """Set the interval layer for loop and jump commands over a time panel."""
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        if layer.track.kind != "intervals" or not layer.enabled:
            raise ValueError("Choose a visible interval layer")
        dest.selected = layer.name

    def group_intervals(self, source, field=None, *, separate=False):
        """Color an interval set by metadata everywhere. Optionally split its row."""
        track = self._panel(source, "intervals").track
        current = track.groups.field if track.groups else None
        if current != field:
            track.group_intervals(field)
        if track.groups:
            track.groups.separate = bool(separate)
        self._arrange()
        self._present()

    def set_category_visible(self, source, category, visible):
        """Filter one interval category across all placements and navigation."""
        track = self._panel(source, "intervals").track
        if track.groups is None:
            raise ValueError("Group the interval set by a field first")
        track.groups.show(track.support[:, 0], category, visible)
        self._arrange()
        self._present()

    def show_categories(self, source):
        """Show all categories of an interval set again."""
        self.set_category_visible(source, None, True)

    def set_state_space(self, panel, x, y, *, reference=None, trail=None, equal_aspect=True):
        """Plot two TsdFrame column labels against each other on the shared clock.

        By default the path covers the visible window. Set trail to a duration
        in seconds, or zero for just the current point. An optional IntervalSet
        supplies a fixed reference cloud. For columns measured in different
        units, equal_aspect=False fits each axis independently.
        """
        dest = self._panel(panel, spatial=True)
        reader = StateReader(dest.track, x, y, reference=reference, trail=trail)
        dest.set_state(reader, equal_aspect=equal_aspect)
        self._relayout()

    def set_traces(self, panel):
        """Return to the time axis with the original trace settings and layers."""
        dest = self._panel(panel, "trace", spatial=True)
        if dest.state is not None:
            dest.set_state(None)
            self._relayout()

    def set_scale(self, panel, mode="shared", *, locked=False, limits=None):
        """Use a shared range, independent stack fits or a fixed (low, high) range."""
        self._panel(panel, "trace").set_scale(mode, locked, limits)

    def refit(self, panel):
        """Fit the spatial camera or reset the scale of the visible traces."""
        self._panel(panel, "trace", spatial=True).refit()

    def sort_by(self, panel, field, *, descending=False):
        """Order the rows by metadata, or restore source order with field=None."""
        self._panel(panel, "trace", "events").sort_by(field, descending)

    def color_by(self, panel, field, *, mode="categorical", limits=None):
        """Color rows by categorical, linear or cyclic metadata. None restores defaults."""
        self._panel(panel, "trace", "events").color_by(field, mode, limits)

    def _present(self, refresh=True):
        # Drop results for representations that changed, including late completions.
        configured = {key for p in self.panels for key in p.readers(enabled_only=False)}
        for key in self._results.keys() - configured:
            del self._results[key]
        for panel in self.panels:
            panel.present(self._results, refresh)

    def _relayout(self):
        self._place_automatic()
        self._arrange()
        self._touched = perf_counter()
        self._present()

    def _set_visible(self, name, visible):
        """Lay out the visible views again and read only the plots that need it."""
        view = self.views[str(name)]
        if self._automatic and view.name == self._automatic.name:
            self._auto_row = False
        if view.visible == visible:
            return
        view.set_visible(visible)
        self._relayout()

    def hide(self, name):
        """Take one view out of the figure by name. The others share its space."""
        self._set_visible(name, False)

    def show(self, name):
        """Bring a hidden view back."""
        self._set_visible(name, True)

    def _requests(self):
        """Snapshot reader functions, never live layers, for this window's worker."""
        return {
            key: read
            for panel in self.panels
            if panel.visible
            for key, read in panel.readers().items()
        }

    def panel_waiting(self, panel):
        """A camera or newly shown row should not mark an up-to-date plot as late."""
        if self._pending is not None and not self._reading.isdisjoint(panel.readers()):
            return self.waiting
        return 0.0

    def overview(self, columns):
        """Recorded runs of the strip's pixel columns. Recompute only on resize."""
        if self._strip is None or self._strip[0] != columns:
            self._strip = columns, runs(self.coverage, self.start, self.stop, columns).tolist()
        return self._strip[1]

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
        panels = self.time_panels
        if panels:
            return max(1, int(panels[0].subplot.viewport.rect[2]))
        return max(1, int(self.figure.canvas.get_logical_size()[0]))

    @property
    def window(self):
        return Window(self.center, self.span, self.pixels)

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

    def quit(self):
        """Close once the frame in progress is done. Its surface must outlive the draw."""
        import fastplotlib as fpl

        fpl.loop.call_soon(self.close)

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
        """Time of the next or previous frame of one camera, even a hidden one.

        Without a camera, the time at which any visible camera changes first.
        """
        if camera is not None:
            videos = [self.cameras[camera].video]
        else:
            videos = [c.video for c in self.cameras.values() if c.visible]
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

    def reset(self):
        """Restore the opening window and refit views when its samples arrive."""
        self.pause()
        self.loop = None
        self.seek(*self.initial)
        self._refit = True
        for camera in self.cameras.values():
            camera.reset()

    def _poll(self):
        completed, self._pending = self._pending, None
        # A superseded result is still drawn at its own times (see offset). Only
        # the clock ignores it, so a drag that seeks every frame never starves.
        superseded = self._cancelled.is_set()
        try:
            data, frames = completed.result()
            for name, (index, pixels) in frames.items():
                self.cameras[name].update(index, pixels)
            if self._loaded != self._target:
                self._results = {k: v for k, v in self._results.items() if k.fixed}
            self._results.update(data)
            self._present(refresh=False)
        except Exception as exc:
            if superseded:
                return
            logger.exception("Could not display the window at %.6f s", self._target.center)
            self.error = f"{type(exc).__name__} · {exc}"
            self.pause()
            return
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
        target = self.window
        requests = self._requests()
        fresh = target == self._loaded
        if self.playing and fresh and requests.keys() <= self._results.keys():
            target = Window(self._clock(), self.span, target.pixels)
            fresh = target == self._loaded
        requests = {
            key: read
            for key, read in requests.items()
            if key not in self._results or not (fresh or key.fixed)
        }
        changed = {}
        for name, camera in self.cameras.items():
            index = camera.video.index_at(target.center)
            if camera.visible and index is not None and index != camera.index:
                changed[name] = index
        # A camera can still be catching up after the signals have settled.
        if fresh and not changed and not requests:
            return
        self._reading = set(requests)
        self._target = target
        self._requested = perf_counter()
        self._cancelled = Event()
        wait = self.playing or not requests
        self._pending = self._worker.submit(
            _read, requests, self._decoders, changed, target, self._cancelled, wait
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
        if self._refit and self._loaded == self.window:
            self._refit = False
            for panel in self.panels:
                if panel.track.kind == "trace":
                    panel.refit()
        for camera in self.cameras.values():
            camera.sync(self.center)
        for panel in self.time_panels:
            panel.subplot.x_range = (self.offset - self.span / 2, self.offset + self.span / 2)
        # Draw less often while idle. The first frame after a rest is up to 50 ms late.
        busy = self.playing or self._pending is not None or perf_counter() - self._touched < 1
        fps = FPS if busy else IDLE_FPS
        if fps != self._fps:
            self._fps = fps
            self.figure.canvas.set_update_mode("ondemand", max_fps=fps)


def show(objects, *, center, span, theme="dark", scales=False, units=None):
    """Show named Pynapple objects and videos. Times are in seconds.

    Choose a dark or light theme. Set scales=True for the time and amplitude
    scale bars. Optional units map trace names to labels without rescaling data.
    """
    return Viewer(objects, center=center, span=span, theme=theme, scales=scales, units=units)


def run():
    """Run the desktop event loop once after opening the figures."""
    import fastplotlib as fpl

    fpl.loop.run()
