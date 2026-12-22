"""Clock, layout and coordinated presentation of a single time window."""

import logging
import math
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import pairwise
from threading import Event
from time import perf_counter
from traceback import format_exc

import numpy as np

from .adapters import (
    Abandoned,
    Categories,
    StateReader,
    Track,
    Window,
    neighbor,
    runs,
    union,
)
from .probe import Probe, ProbeSelection
from .theme import (
    CYCLIC,
    HeatmapColors,
    IntervalColors,
    check_color,
    palette,
    row_palette,
)
from .video import Decoder, Video

logger = logging.getLogger(__name__)

# fastplotlib redraws its ImGui figures on every tick, even when nothing has changed.
FPS = 60.0  # its own cap, used while anything moves
IDLE_FPS = 20.0  # once the clock, the loader and the user have rested for a second
REST = 1.0, 10.0  # playback skips a failed source for 1 s, or 10 times its read if longer
INPUT = "pointer_move", "pointer_down", "wheel", "key_down", "char", "resize"  # end a rest


def _height(panel):
    """A row of intervals or one event train starts slim."""
    if panel.track.kind == "intervals":
        # Splitting categories never resizes neighboring plots.
        return 0.3 * len(panel.interval_layers)
    if panel.track.kind == "events" and len(panel.track.labels) == 1:
        return 0.5
    return 1.0


def _spans(weights, ratios):
    """Allocate fractional lengths. The final edge must be exactly one."""
    sizes = {item: weight * ratios.get(item, 1) for item, weight in weights.items()}
    total = sum(sizes.values())
    start = 0
    for i, (item, size) in enumerate(sizes.items()):
        end = 1 if i == len(sizes) - 1 else start + size / total
        yield item, start, end
        start = end


def _read(requests, decoders, indices, window, cancelled, wait):
    """Start all cameras before slicing signals. Only this worker waits for I/O.

    A newer seek stops the wait for frames but keeps everything already done:
    the signals and any frame that has arrived are still drawn at their true times.
    Outside playback the signals never wait for a frame; it arrives with a later read.
    A source that fails is reported by itself, so everything else still arrives.
    """
    failures = {}  # message, seconds that the attempt took, and traceback

    def attempt(source, call, *args):
        start = perf_counter()
        try:
            return call(*args)
        except Abandoned:
            raise  # nobody waits for this window any more
        except Exception as exc:
            failures[source] = _describe(exc), perf_counter() - start, format_exc()
            exc.with_traceback(None)  # its frames hold the samples of this window

    for name, index in indices.items():
        attempt(name, decoders[name].want, index)
    data = {key: attempt(key, read, window) for key, read in requests.items()}
    frames = {name: attempt(name, decoders[name].take, cancelled, wait) for name in indices}
    data = {key: result for key, result in data.items() if key not in failures}
    frames = {name: taken for name, taken in frames.items() if taken is not None}
    return data, frames, failures


def _describe(exc):
    return f"{type(exc).__name__} · {exc}"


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

    def __init__(
        self,
        objects,
        *,
        center=None,
        span=None,
        theme="dark",
        scales=False,
        units=None,
        guides=None,
        probes=None,
    ):
        if not isinstance(objects, Mapping) or not objects:
            raise TypeError("Pass a nonempty mapping of names to Pynapple objects or videos")
        # A loaded NWB file builds each object when it is read by name, not through items().
        objects = {name: objects[name] for name in objects}
        if len({str(k) for k in objects}) < len(objects):
            raise ValueError("Names must stay distinct as text, for the menu and hide()")
        videos = {k: v for k, v in objects.items() if isinstance(v, Video)}
        self.tracks = [Track(k, v) for k, v in objects.items() if k not in videos]
        # Validate every join before allocating a figure or a worker.
        self._probes = {}
        self._probe_for = {}
        if probes is not None:
            if not isinstance(probes, Mapping):
                raise TypeError("probes must map input names to Probe objects")
            tracks = {t.name: t for t in self.tracks}
            for name, probe in probes.items():
                name = str(name)
                if name not in tracks or name in self._probe_for:
                    raise ValueError(f"Unknown or repeated probe panel {name!r}")
                if not isinstance(probe, Probe):
                    raise TypeError("probes must map input names to Probe objects")
                if probe not in self._probes:
                    self._probes[probe] = ProbeSelection(probe)
                link = self._probes[probe]
                link.bind(tracks[name])
                self._probe_for[name] = link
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
        self.guides = guides if guides is not None else ("bars" if scales else "none")
        filmed = [(v.t[0], v.t[-1]) for v in videos.values()]
        bounds = [t.bounds for t in self.tracks if t.bounds is not None] + filmed
        if not bounds:
            raise ValueError("The inputs need a time support")
        self.start = float(min(lo for lo, hi in bounds))
        self.stop = float(max(hi for lo, hi in bounds))
        if span is None:
            span = min(10.0, self.stop - self.start) or 1.0
        if center is None:
            center = self.start + min(span, self.stop - self.start) / 2
        self.initial = center, span
        self._speed = 1.0
        self.loop = None
        # Where anything was recorded. The overview strip leaves the rest as gaps.
        spans = [t.support for t in self.tracks if t.kind != "intervals"] + filmed
        self.coverage = union(spans or [(self.start, self.stop)])
        self._strip = None
        self._past = deque(maxlen=50)  # time, zoom and loop of the views to go back to
        self._refit = None  # 'views' or 'ranges' to fit once the window has loaded
        self._results = {}  # shared window results and any explicit reference clouds
        # Message of each source that failed, by read key or camera, until it works again.
        # With it the time from which playback tries again, or zero for the next read.
        self._failures = {}
        self._logged = set()  # names of the sources that are in the log since they failed
        self._fault = None  # an unexpected error while drawing
        self._reported = set()  # unexpected errors that are already in the log
        self._reading = set()
        self._anchor = None
        self._loaded = None
        self._pending = None
        self._cancelled = Event()
        self._closed = False
        self._touched = self._drawn = perf_counter()
        self._fps = FPS
        self.seek(center, span)

        # Import imgui-bundle before fastplotlib to select a single GLFW on macOS.
        from .controls import Controls
        from .views import Camera, Panel

        # isort: split
        import fastplotlib as fpl

        # Allocate the subplots first. The initial layout depends on their active layers.
        self.figure = fpl.Figure(rects=[(0, 0, 1, 1)] * len(objects), size=(1280, 800))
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
        self.maximized = None
        self._order = list(self.views.values())
        self._ratios = {}, {}  # width and height multipliers follow their view
        self.spatial_below = False
        self._place_automatic()
        self._arrange()
        self._decoders = {k: Decoder(v) for k, v in videos.items()}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viz")
        self.controls = Controls(self)
        self.figure.canvas.add_event_handler(self._on_close, "close")
        self.figure.canvas.add_event_handler(self._on_input, *INPUT)
        self.figure.add_animations(self._animate)
        self.figure.show(autoscale=False, axes_visible=False)

    def _repr_mimebundle_(self, **options):
        """Show the live canvas where a notebook cell ends with this viewer."""
        canvas = getattr(self.figure.canvas, "_repr_mimebundle_", None)
        return canvas(**options) if canvas else {"text/plain": repr(self)}

    @property
    def guides(self):
        """In-plot guides for this figure: 'none', 'bars' or 'axes'."""
        return self._guides

    @guides.setter
    def guides(self, mode):
        if mode not in ("none", "bars", "axes"):
            raise ValueError("guides must be 'none', 'bars' or 'axes'")
        self._guides = mode

    @property
    def scales(self):
        """Whether scale bars are active. Kept for callers using the boolean API."""
        return self.guides == "bars"

    @scales.setter
    def scales(self, visible):
        self.guides = "bars" if visible else "none"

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

    def _arrange(self):
        """Keep time plots full width and cameras and trajectories in a single row."""
        from .views import Panel

        self.tiles, self.time_panels, self.spatial_panels = [], [], []
        for view in self._order:
            visible = view.shown and self.maximized in (None, view)
            if visible != view.visible:
                view.set_visible(visible)
            if not visible:
                continue
            if isinstance(view, Panel):
                if view.state is None:
                    self.time_panels.append(view)
                    continue
                self.spatial_panels.append(view)
            self.tiles.append(view)

        heights = {panel: _height(panel) for panel in self.time_panels}
        if self.tiles:
            # None denotes the entire spatial row, above or below the time plots.
            share = 0.46 if len(heights) > 1 else 0.56
            spatial = {None: sum(heights.values()) * share / (1 - share) or 1}
            heights = heights | spatial if self.spatial_below else spatial | heights
        self.dividers = {}
        for panel, y, bottom in self._split(1, heights):
            if panel is not None:
                frame = panel.subplot.frame
                frame.spacing["sides"] = 0
                frame.rect = (0, y, 1, bottom - y)
                continue
            self.tile_bounds = y, bottom
            for tile, x, right in self._split(0, dict.fromkeys(self.tiles, 1)):
                frame = tile.subplot.frame
                frame.spacing["sides"] = int(tile is not self.tiles[-1])
                frame.rect = (x, y, right - x, bottom - y)

    def _split(self, axis, weights):
        spans = list(_spans(weights, self._ratios[axis]))
        for (a, start, pos), (b, _, end) in pairwise(spans):
            self.dividers[axis, a, b] = start, pos, end
        return spans

    def _resize(self, divider, bounds, ratios, delta):
        """Scale just the adjacent pair relative to the start of a drag."""
        axis, a, b = divider
        start, pos, end = bounds
        sizes = self._ratios[axis]
        sizes[a] = ratios.get(a, 1) * (1 + delta / (pos - start))
        sizes[b] = ratios.get(b, 1) * (1 - delta / (end - pos))
        self._touched = perf_counter()
        self._arrange()

    def _move(self, view, index):
        """Insert at a visible group index, leaving hidden and other views in place."""
        group = self.tiles if view in self.tiles else self.time_panels
        if group.index(view) == index:
            return
        ordered = group.copy()
        ordered.remove(view)
        ordered.insert(index, view)
        replacements = dict(zip(group, ordered))
        self._order = [replacements.get(item, item) for item in self._order]
        self._relayout()

    def _flip_spatial_row(self):
        """Move the entire spatial row without changing the order of its views."""
        self.spatial_below = not self.spatial_below
        self._arrange()

    def reset_layout(self):
        """Restore the default sizes and order, keeping hidden views and the clock."""
        self._order = list(self.views.values())
        self._ratios = {}, {}
        self.spatial_below = False
        self.maximized = None
        self._relayout()

    def maximize(self, name=None):
        """Fill the figure with one visible view, or restore the layout with None."""
        view = self.views[str(name)] if name is not None else None
        if view is not None and not view.shown:
            raise ValueError("Show the view before maximizing it")
        self.maximized = view
        self._arrange()
        self._present()

    def _place_automatic(self):
        """Until explicitly placed, a lone set follows the first visible data plot."""
        if self._automatic is None:
            return
        # Maximizing a view must not move the bands to a different plot.
        first = next(
            (
                p
                for p in self._order
                if p in self.panels
                and p.shown
                and p.state is None
                and p.track is not self._automatic
            ),
            None,
        )
        if self._auto_row:
            # Keep the set accessible when the last time axis becomes a spatial view.
            row = self.views[self._automatic.name]
            row.shown = all(p is row or p.state is not None for p in self.panels)
            if self.maximized is row and not row.shown:
                self.maximized = None
        self._move_automatic(first)

    def _move_automatic(self, destination):
        track = self._automatic
        for panel in self.panels:
            if panel.track is track:
                continue
            if panel is destination:
                if track.name not in panel.layers:
                    layer = panel.place(track, owner=self.views[track.name])
                    layer.automatic = True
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
        """Return the reason a layer is incompatible, or None if it can be added."""
        return self.layer_option(panel, source, kind)[1]

    def layer_option(self, panel, source, kind=None):
        """Resolve the placement kind or explain why the source cannot be placed."""
        if panel not in self.panels or panel.state is not None:
            return None, "Choose a time panel"
        if source not in self.panels:
            return None, "Video needs its own panel"
        track = source.track
        if track.kind == "intervals":
            if kind not in (None, "bands"):
                return None, "Interval sets use kind='bands'"
            return "bands", None
        if kind == "bands":
            return None, "Only interval sets can be placed as bands"
        if kind not in (None, "trace") or track.kind != "trace":
            return None, "Choose a single trace or interval bands"
        if panel.heatmap:
            return None, "Image view accepts interval bands"
        if (
            len(track.labels) != 1
            or panel.track.kind != "trace"
            or len(panel.track.labels) != 1
        ):
            return None, "Both panels must contain a single trace"
        unit = self._units.get(track.name)
        if panel.unit and unit and panel.unit != unit:
            return None, f"Incompatible units ({panel.unit} and {unit}). Use separate panels"
        return "trace", None

    def add_layer(self, panel, *, source, kind=None, color=None):
        """Place a single trace or interval bands on an existing time panel once."""
        dest, src = self.views[str(panel)], self.views[str(source)]
        kind, issue = self.layer_option(dest, src, kind)
        if issue:
            raise ValueError(issue)
        track = src.track
        pin_bands = track is self._automatic and src is not dest
        if track.name in dest.layers and not pin_bands:
            if color is not None:
                self.set_layer_color(panel, source, color)
            return

        check_color(color)
        if pin_bands:
            self._move_automatic(dest)
            layer = dest.layers[track.name]
            self._pin(layer)
        elif kind == "bands":
            layer = dest.place(track, self.intervals.index(track), owner=src)
        else:
            used = {layer.slot for layer in dest.layers.values() if layer.track.kind == "trace"}
            slot = next(i for i in range(1, len(used) + 1) if i not in used)
            dest.unit = dest.unit or self._units.get(track.name, "")
            layer = dest.place(track, slot)
        if color is not None:
            layer.custom_color = color
        self._layers_changed(dest)

    def _layers_changed(self, panel):
        """Only a dedicated interval panel changes height with its layer count."""
        if panel.track.kind == "intervals":
            self._arrange()
        self._present()

    def _pin(self, layer):
        """An explicit edit ends automatic placement of the lone interval overlay."""
        if layer.track is self._automatic and layer is not layer.panel.primary:
            layer.automatic = False
            self._automatic = None

    def remove_layer(self, panel, source):
        """Remove an overlay without affecting the source or any other placement."""
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        if layer is dest.primary:
            raise ValueError("Hide the primary layer or its panel instead")
        self._pin(layer)
        dest.detach(layer.name)
        dest.unit = next(
            (self._units[name] for name in dest.layers if self._units.get(name)), ""
        )
        self._layers_changed(dest)

    def set_layer_visible(self, panel, source, visible):
        """Toggle one contributor, including a trace panel's own line."""
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        self._pin(layer)
        layer.visible = bool(visible)
        self._layers_changed(dest)

    def set_layer_color(self, panel, source, color):
        """Set one line or band's #rrggbb color. None restores the theme color."""
        check_color(color)
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        if layer.track.kind == "events":
            raise ValueError("Event colors belong to individual rows")
        if layer is dest.heatmap:
            raise ValueError("Use set_heatmap to choose a value palette")
        self._pin(layer)
        layer.custom_color = color
        if dest.primary is layer and dest.mapping:
            dest.color_by(None)
        else:
            layer.recolor()

    def select_interval(self, panel, source):
        """Set the interval layer for loop and jump commands over a time panel."""
        dest = self._panel(panel)
        layer = dest.layers[str(source)]
        if layer.track not in dest.jump_targets:
            raise ValueError("Choose a visible interval layer")
        dest.selected = layer.name

    def group_intervals(self, source, field=None, *, separate=False):
        """Choose one label per epoch, optionally displaying each category on its own row."""
        panel = self._panel(source, "intervals")
        track = panel.track
        current = track.groups.field if track.groups else None
        if current != field:
            track.group_intervals(field)
            mapping = panel.interval_colors
            if mapping.categories and mapping.categories.field == field:
                panel.interval_colors = IntervalColors(mapping.palette)
        if track.groups:
            track.groups.separate = bool(separate)
        self._present()

    def color_intervals(self, source, field=None, *, duration=False, palette=None):
        """Color all placements by a metadata field, duration or the current category."""
        panel = self._panel(source, "intervals")
        track = panel.track
        if duration and field is not None:
            raise ValueError("Choose either an interval field or duration")
        categories = None
        if field is not None and (track.groups is None or field != track.groups.field):
            categories = Categories(track.source, field)
        lengths = track.source.end - track.source.start if duration else None
        panel.interval_colors = IntervalColors(
            palette, categories=categories, durations=lengths
        )
        for dest in self.time_panels:
            if panel.name in dest.layers:
                dest.layers[panel.name].recolor()

    def set_category_visible(self, source, category, visible):
        """Filter one interval category across all placements and navigation."""
        groups = self._panel(source, "intervals").track.groups
        if groups is None:
            raise ValueError("Choose an interval category field first")
        self._set_category_visible(groups, groups.code_for(category), visible)

    def _set_category_visible(self, groups, code, visible):
        groups.set_visible(code, visible)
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
        if dest.state or dest.heatmap:
            dest.set_traces()
            self._relayout()

    def set_columns(self, panel, columns=None):
        """Select TsdFrame columns by original label for Traces and Image. None restores all."""
        dest = self._panel(panel, "trace")
        self._select_columns(dest, dest.track.column_indices(columns))

    def _select_columns(self, panel, indices):
        """The menu already knows source positions, including for duplicate labels."""
        if panel.set_rows(indices):
            self._detach_probe(panel)
            self._present()

    def _detach_probe(self, panel):
        """A manual channel selection stops following the probe until rechecked."""
        if link := self._probe_for.get(panel.name):
            link.targets.discard(panel.name)

    def show_probe(self, probe, visible=True):
        """Open or close a floating selector without changing the selection."""
        self.controls.probe_windows[self._probes[probe]].visible = visible

    def selected_contacts(self, probe):
        """Selected IDs in probe order, before thinning frame rows."""
        link = self._probes[probe]
        return tuple(key for key, on in zip(probe.contact_ids, link.selected) if on)

    def select_contacts(self, probe, contact_ids=None, *, step=1, targets=None):
        """Select contacts for linked panels. None restores all contacts or all targets.

        Step counts depth rows per shank for frames only. Omitted panels retain
        their current rows until rechecked or included in another selection.
        """
        link = self._probes[probe]
        selected = np.ones(len(probe.contact_ids), dtype=bool)
        if contact_ids is not None:
            if np.isscalar(contact_ids):
                contact_ids = (contact_ids,)
            selected[:] = False
            selected[link.indices(contact_ids)] = True
        if isinstance(targets, str):
            targets = (targets,)
        names = set(link.contacts) if targets is None else set(map(str, targets))
        self._select_probe(link, selected, step, names)

    def _select_probe(self, link, selected, step, targets):
        link.select(selected, step, targets)
        for name in targets:
            self.views[name].set_rows(link.source_rows(name))
        self._present()

    def set_heatmap(
        self, panel, *, statistic="mean", columns=None, palette="auto", limits=None
    ):
        """Show a TsdFrame as time by channel, retaining the panel's selection and bands.

        Choose 'mean' or 'rms' and optionally supply column labels, a palette or
        fixed (low, high) color limits. Otherwise fit the first finite window.
        """
        dest = self._panel(panel, spatial=True)
        if statistic not in ("mean", "rms"):
            raise ValueError("Image statistic must be 'mean' or 'rms'")
        indices = dest.columns if columns is None else dest.track.column_indices(columns)
        mapping = HeatmapColors(palette, limits)
        heat = dest.heatmap
        if heat and heat.statistic == statistic:
            heat.mapping = mapping
            if dest.columns == indices:
                heat.recolor()
            else:
                self._select_columns(dest, indices)
            return
        reader = dest.track.frame_reader(indices, statistic)
        selection_changed = dest.set_heatmap(indices, reader, mapping)
        if selection_changed:
            self._detach_probe(dest)
        self._relayout()

    def set_scale(self, panel, mode="shared", *, locked=False, limits=None):
        """Use a shared range, independent stack fits or a fixed (low, high) range."""
        dest = self._panel(panel, "trace")
        if dest.heatmap:
            raise ValueError("Use set_heatmap to choose color limits")
        dest.set_scale(mode, locked, limits)

    def refit(self, panel):
        """Fit the camera, trace amplitude or image colors to the visible data."""
        view = self.views[str(panel)]
        if view not in self.panels:
            view.reset()  # a video
        else:
            self._panel(panel, "trace", spatial=True).refit()

    def sort_by(self, panel, field, *, descending=False):
        """Order the rows by metadata, or restore source order with field=None."""
        self._panel(panel, "trace", "events").sort_by(field, descending)

    def color_by(self, panel, field, *, palette=None, mode=None, limits=None):
        """Color rows by metadata, or restore defaults with field=None.

        A palette determines how to map values. Cyclic palettes default to one
        turn in radians. Mode-only calls keep the original data-range behavior.
        """
        dest = self._panel(panel, "trace", "events")
        if dest.heatmap:
            raise ValueError("Image colors apply to values across all rows")
        if palette in CYCLIC and limits is None:
            limits = (0, math.tau)
        dest.color_by(field, row_palette(mode, palette), limits)

    def _present(self, refresh=True):
        # Drop results for views that changed, including late completions.
        configured = {key for p in self.panels for key in p.readers(enabled_only=False)}
        for key in self._results.keys() - configured:
            del self._results[key]
        for key in self._failures.keys() - configured - self.cameras.keys():
            del self._failures[key]
        for panel in self.panels:
            panel.present(self._results, self._failures, refresh)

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
        if view.shown == visible and self.maximized is None:
            return
        self.maximized = None
        view.shown = visible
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

    def view_waiting(self, view):
        """Seconds that this view has waited for its sources, or for those that failed."""
        failed = {source for source, _, _ in self._failed(view)}
        return 0.0 if self._reading.isdisjoint(failed or self._sources(view)) else self.waiting

    def overview(self, columns):
        """Recorded runs of the strip's pixel columns. Recompute only on resize."""
        if self._strip is None or self._strip[0] != columns:
            self._strip = columns, runs(self.coverage, self.start, self.stop, columns).tolist()
        return self._strip[1]

    @property
    def playing(self):
        return self._anchor is not None

    @property
    def center(self):
        """The cursor in session seconds. Assigning it seeks."""
        return self._center

    @center.setter
    def center(self, center):
        self.seek(center)

    @property
    def span(self):
        """The visible seconds. Assigning them zooms around the cursor."""
        return self._span

    @span.setter
    def span(self, span):
        self.seek(self.center, span)

    @property
    def speed(self):
        """Playback speed as a multiple of real time. Assigning it never moves the cursor."""
        return self._speed

    @speed.setter
    def speed(self, speed):
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Playback speed must be positive and finite")
        if self.playing:
            self._anchor = perf_counter(), self._clock()
        self._speed = float(speed)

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

    def _sources(self, view):
        """Read keys of a plot, or the key of a camera."""
        if view in self.panels:
            return view.readers()
        return [key for key, camera in self.cameras.items() if camera is view]

    def _source_name(self, source, view=None):
        """The input behind a source. One object can have two names, so ask its view first."""
        if source in self.cameras:
            return self.cameras[source].name
        placed = [layer.track for layer in view.layers.values()] if view in self.panels else []
        return next(t.name for t in (*placed, *self.tracks) if id(t.source) == source.source)

    def _failed(self, view):
        """Failed sources that this view needs now, each with its message and retry time."""
        if not self._failures:
            return []
        if view not in self.panels and view.video.index_at(self.center) in (None, view.index):
            return []  # the picture on screen is the right one
        return [(k, *self._failures[k]) for k in self._sources(view) if k in self._failures]

    def problem(self, view):
        """Why this view misses something, or None. The text stays during another try."""
        failed = {self._source_name(key, view): text for key, text, _ in self._failed(view)}
        own = failed.pop(view.name, None)
        # A long text about an overlay would hide the healthy data below it.
        others = ", ".join(f"{k}: {text.partition(' · ')[0]}" for k, text in failed.items())
        return "\n".join(filter(None, (own, others))) or None

    @property
    def error(self):
        """Why drawing or a visible source failed since the last seek or pause, or None."""
        if self._fault is not None:
            return self._fault
        for view in self.views.values():
            for source, text, until in self._failed(view) if view.visible else ():
                if until:
                    return f"{self._source_name(source, view)}: {text}"
        return None

    def _try_again(self):
        self._failures = {key: (text, 0) for key, (text, _) in self._failures.items()}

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
        # fastplotlib keeps closed figures. Let go of the callbacks that hold the data.
        self.figure.clear_animations()
        self.figure.remove_imgui_window("bottom")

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
            self._span = float(span)
        self._center = min(self.stop, max(self.start, float(center)))
        self._cancelled.set()
        # Stop a long read only when the next one is far cheaper. Pans still finish and draw.
        if self._pending is not None and self._target.span > 2 * self.span:
            self._target.abandoned.set()
        self._try_again()
        self._fault = None
        self._stalled = False  # after an unexpected error, reads wait for the next seek
        if self.playing:
            self._anchor = perf_counter(), self.center

    def jump(self, center, span=None):
        """Seek, and keep the present view for back()."""
        here = self.center, self.span, self.loop
        self.seek(center, span)  # a refused value leaves nothing to go back to
        self._past.append(here)

    def back(self):
        """Pause and return to the time, zoom and loop before the last jump or reset."""
        while self._past and self._past[-1] == (self.center, self.span, self.loop):
            self._past.pop()  # that jump changed nothing
        if self._past:
            self.pause()
            center, span, self.loop = self._past.pop()
            self.seek(center, span)
            self._refit = self._refit or "ranges"  # a louder part may have widened them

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
        """Play at a multiple of real time. At the end, restart from the loop or the start."""
        self.speed = speed
        if self.start == self.stop:
            return
        first = self.loop[0] if self.loop else self.start
        self.seek(first if self.center == self.stop else self.center)
        self._anchor = perf_counter(), self.center

    def pause(self):
        if self.playing:
            self._try_again()  # playback may have passed over a failed source
        self._anchor = None
        self._cancelled.set()

    def reset(self):
        """Restore the opening window and refit views when its samples arrive."""
        self._past.append((self.center, self.span, self.loop))
        self.pause()
        self.loop = None
        self.seek(*self.initial)
        self._refit = "views"
        for camera in self.cameras.values():
            camera.reset()

    def _poll(self):
        completed, self._pending = self._pending, None
        # A superseded result is still drawn at its own times (see offset). Only
        # the clock ignores it, so a drag that seeks every frame never starves.
        superseded = self._cancelled.is_set()
        try:
            data, frames, failures = completed.result()
        except Abandoned:
            return
        for name, frame in frames.items():
            self.cameras[name].update(*frame)
        if self._loaded != self._target:
            self._results = {k: v for k, v in self._results.items() if k.fixed}
        self._results.update(data)
        for source in data.keys() | frames.keys():
            self._failures.pop(source, None)
        for source, (text, took, trace) in failures.items():
            name = self._source_name(source)
            if name not in self._logged:  # once, until all its reads work
                self._logged.add(name)
                logger.error("Could not read %s\n%s", name, trace)
            shortest, factor = REST
            until = perf_counter() + max(shortest, factor * took)
            self._failures[source] = text, 0 if superseded else until
        self._logged &= set(map(self._source_name, self._failures))
        self._present(refresh=False)
        self._loaded = self._target
        if superseded:
            return
        self._center = self._loaded.center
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
        done = self._results.keys() | self._failures.keys()
        if self.playing and fresh and requests.keys() <= done:
            target = Window(self._clock(), self.span, target.pixels)
            fresh = target == self._loaded
        # A failed source waits for the next seek. Playback tries it again after a rest.
        now = perf_counter()
        resting = {
            source
            for source, (_, until) in self._failures.items()
            if until and (now < until or not self.playing)
        }
        requests = {
            key: read
            for key, read in requests.items()
            if key not in resting and (key not in self._results or not (fresh or key.fixed))
        }
        changed = {}
        for name, camera in self.cameras.items():
            index = camera.video.index_at(target.center)
            if camera.visible and name not in resting and index not in (None, camera.index):
                changed[name] = index
        if self._loaded is None and requests:
            changed = {}  # opening a movie takes a while, so show the signals first
        # A camera can still be catching up after the signals have settled.
        if fresh and not changed and not requests:
            return
        self._reading = requests.keys() | changed.keys()
        self._target = target = replace(target, abandoned=Event())
        self._requested = perf_counter()
        self._cancelled = Event()
        wait = self.playing or not requests
        self._pending = self._worker.submit(
            _read, requests, self._decoders, changed, target, self._cancelled, wait
        )

    def _report(self, exc):
        """Show an unexpected error until the next seek and log each distinct one once.

        A frame that fails usually fails again on the next draw.
        """
        self._fault = _describe(exc)
        if self._fault not in self._reported:
            self._reported.add(self._fault)
            logger.error("Could not draw the figure", exc_info=exc)

    def _animate(self, figure):
        # ImGui takes every frame for 1/60 s. Held keys and double-clicks need the real time,
        # positive and at most 0.08 s, so that no key starts to repeat after a long pause.
        now = perf_counter()
        figure.imgui_renderer.backend.io.delta_time = min(max(now - self._drawn, 1e-6), 0.08)
        self._drawn = now
        # An animation that raises would stop all later drawing.
        try:
            self._advance()
        except Exception as exc:
            self._report(exc)
            self._stalled = not self._cancelled.is_set()  # a newer seek still gets its read
            self.pause()

    def _advance(self):
        if self._closed:
            return
        # Let a playback request complete before sampling the clock again. Seeks
        # invalidate that request and coalesce to the latest desired window.
        if self._pending is not None and self._pending.done():
            self._poll()
        # A read of another window that still runs would widen the ranges again.
        if self._refit and self._pending is None and self._loaded == self.window:
            fit, self._refit = self._refit, None
            for panel in self.panels:
                if panel.track.kind == "trace":
                    panel.refit() if fit == "views" else panel.refit_range()
        if self._pending is None and not self._stalled:
            self._schedule()
        for camera in self.cameras.values():
            camera.sync(self.center)
        for panel in self.time_panels:
            panel.subplot.x_range = (self.offset - self.span / 2, self.offset + self.span / 2)
            if panel.interval_layers:
                panel.resize_bands()
        # Draw less often while idle. The first frame after a rest is up to 50 ms late.
        busy = self.playing or self._pending is not None or perf_counter() - self._touched < 1
        fps = FPS if busy else IDLE_FPS
        if fps != self._fps:
            self._fps = fps
            self.figure.canvas.set_update_mode("ondemand", max_fps=fps)


def show(
    objects,
    *,
    center=None,
    span=None,
    theme="dark",
    scales=False,
    units=None,
    guides=None,
    probes=None,
):
    """Show named Pynapple objects and videos. Times are in seconds.

    The window opens on the first 10 s unless you pass a center or a span.
    Choose a dark or light theme. Guides ('none', 'bars' or 'axes') override
    scales=True, the shorthand for bars. Units label traces without rescaling data.
    Map frame and unit group names to the same Probe in probes to link their rows.
    """
    return Viewer(
        objects,
        center=center,
        span=span,
        theme=theme,
        scales=scales,
        units=units,
        guides=guides,
        probes=probes,
    )


def run():
    """Run the desktop event loop once after opening the figures."""
    import fastplotlib as fpl

    fpl.loop.run()
