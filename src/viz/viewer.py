"""The public viewer API and the draw loop that keeps the views on one clock."""

import logging
import math
import os
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from inspect import iscoroutinefunction
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from weakref import finalize

import numpy as np
from pandas import isna
from pandas.api.types import is_scalar

from . import code
from .clock import Clock
from .data import edits
from .data.adapters import StateReader, Track, closest, neighbor
from .data.filters import wanted
from .data.loader import WindowLoader, describe_error
from .data.reductions import Window
from .data.session import Session
from .layout import Tree, leaves, parse
from .style.coloring import (
    AUTOMATIC,
    EACH,
    ONE,
    ROWS,
    TIME,
    VALUE,
    ColorRule,
    Paint,
    check_paint,
)
from .style.colormaps import colormap, hex_color
from .style.scales import increasing
from .style.theme import palette
from .views import viewport
from .views.base import Marks
from .views.panel import Panel
from .views.probe_view import ProbeView

logger = logging.getLogger(__name__)

AWAKE = 1.0  # seconds that the figure goes on to draw after an input or a change
HEARTBEAT = 1.0  # frames per second at rest, for what changed without a word to the viewer
COVERED_FPS = 4.0  # tries to draw while something moves but the window is covered or asleep
INPUT = (  # each ends a rest
    *("pointer_move", "pointer_down", "pointer_up", "pointer_enter", "pointer_leave"),
    *("double_click", "wheel", "key_down", "key_up", "char", "resize"),
)
TOLD = (  # what `on_change` follows
    *("time", "center", "span", "playing", "range", "selection"),
    *("editing", "edits", "thresholds", "threshold_methods"),
)
TELLS = 0.1  # seconds between two times that it gets during playback
UNDOS = 100  # changes by hand that can be taken back
ROUNDING = 1e-6  # seconds that new intervals may lie beyond the ends of the session
SOURCES = {
    "trace": "a Tsd or TsdFrame",
    "events": "a Ts or TsGroup",
    "intervals": "an IntervalSet",
}


def _npz(path):
    """The path with .npz at its end. Any other dot, as in rat.01.05, belongs to the name."""
    path = Path(path).absolute()
    return path if path.suffix == ".npz" else path.with_name(f"{path.name}.npz")


def _write(source, path):
    """Save intervals to a file beside the old one, which goes only once the new one is whole."""
    target = path.resolve()  # a link stays one
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(f"{path} is write-protected")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"There is no folder {target.parent}")
    part = target.with_name(f".{uuid4().hex}.npz")
    try:
        source.save(str(part))
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


class Viewer:
    """An open figure, as `viz.show` returns it. All its views share one clock in seconds.

    Its `figure` is the fastplotlib figure. All graphics updates happen in the draw loop. On
    macOS, import viz before fastplotlib.
    """

    def __init__(
        self,
        objects,
        *,
        center=None,
        span=None,
        theme="dark",
        units=None,
        guides=False,
        probes=None,
        layout=None,
        controls=True,
    ):
        session = Session(objects, probes=probes, units=units)
        if layout is not None:
            parse(layout, session.names)
        self.keys, self.inputs = session.keys, session.inputs
        self.tracks, self.intervals = session.tracks, session.intervals
        self._probes, self._probe_for = session.probes, session.probe_for
        self._units = session.units
        viewport.share_labels(self.tracks)
        self._theme = theme
        self.palette = palette(theme)
        _check_flag(guides, "guides")
        _check_flag(controls, "controls")
        self.start, self.stop = session.bounds
        if span is None:
            span = min(10.0, self.stop - self.start) or 1.0
        if center is None:
            center = self.start + min(span, self.stop - self.start) / 2
        shortest = closest(self.tracks, self.stop - self.start, videos=bool(session.videos))
        self._clock = Clock(self.start, self.stop, center, span, shortest)
        self._fits = set()  # panels to fit once the window has loaded
        self._fault = None  # an unexpected error while drawing
        self._reported = set()  # unexpected errors that are already in the log
        self._closed = False
        self._listeners = []  # what `on_change` was given
        self._known = {}  # what they have been told last
        self._noticing = False  # whether a look for changes is on its way
        self._told_at = 0.0  # when that was
        self._drawn = perf_counter()  # the last draw
        self._awake = self._drawn + AWAKE  # until when to draw even if nothing seems to move
        self._resting = False
        self._stalled = False  # whether an error has stopped the reads until the next seek

        # Import imgui-bundle before fastplotlib to select a single GLFW on macOS.
        from .interface.controls import Controls
        from .views.renderer import Renderer
        from .views.turntable import Turntable

        # isort: split
        import fastplotlib as fpl

        renderer = Renderer(size=(1280, 800))
        self.figure = fpl.Figure(
            rects=[(0, 0, 1, 1)] * len(session.names),
            canvas=renderer.target,
            renderer=renderer,
            controllers=[Turntable() for _ in session.names],
        )
        self.figure.canvas.set_title("viz  |  " + "  /  ".join(self.keys))
        self.figure.remove_imgui_right_click()
        self.cameras, self.panels, self.probe_views = viewport.make_views(
            self.figure, session, self.palette
        )
        for panel in self.panels:
            panel.cell = span / 1000  # about a pixel of the first window
        views = *self.cameras.values(), *self.panels, *self.probe_views
        self.views = {view.name: view for view in views}
        self.guides = guides
        self.selected = None  # the view with a selected row, interval, event or body part
        self._pointed = None, None, None  # the view, row and label under the pointer
        self._range = None
        self._focused = None  # the view that was clicked last
        self._editing = None  # the view whose intervals the pointer can change
        self._edits = 0
        self._undone, self._done = [], deque(maxlen=UNDOS)  # views and their former intervals
        self._saved = {}  # views with edits and their intervals as they were last in a file
        self._files = {}  # where the intervals of a view were saved last
        self._exchanged = set()  # names of inputs that are not those of the session any more
        self.layout = Tree(viewport.shapes(self.views))
        self.layout.ruled = bool(controls)
        self.loader = WindowLoader(session.videos)
        self.controls = Controls(self, bool(controls))
        try:
            for name, given in self.inputs.items():
                given._apply(self, name)
            self.opened = code.settings(self)
            plan = self._plan(layout)
        except Exception:
            self.close()  # an empty window would stay
            raise
        # Another look may not take what the layout puts on top. So a reset also brings back the
        # look that these views have now.
        under = [self.views[name] for name in plan.over] if plan else ()
        looks = {p.name: p.view_type.lower() for p in under if p.track.kind == "trace"}
        self._opening = deepcopy(layout), looks  # the user can still change the list
        self._adopt(plan)
        self.figure.canvas.add_event_handler(self._on_close, "close")
        # After fastplotlib, which stretches the plots with the canvas.
        self.figure.canvas.add_event_handler(self._on_resize, "resize", order=1)
        # Count input even when a divider drag consumes the event.
        self.figure.canvas.add_event_handler(self._on_input, *INPUT, order=-101)
        self.figure.add_animations(self._animate)
        # A frame that the system cancels asks for no other. Try again until the window is seen.
        self.figure.canvas.set_update_mode("ondemand", min_fps=COVERED_FPS)
        self.figure.show(autoscale=False, axes_visible=False)
        self.figure.canvas.request_draw(self._draw)

    def _repr_mimebundle_(self, **options):
        """Show the live canvas where a notebook cell ends with this viewer."""
        canvas = getattr(self.figure.canvas, "_repr_mimebundle_", None)
        return canvas(**options) if canvas else {"text/plain": repr(self)}

    @property
    def guides(self):
        """Whether all views keep their row names, values and scale bars on screen.

        A view without them shows them under the pointer. Set True or False for all views at
        once, or use `show_guides` for one.
        """
        views = [view for view in self.views.values() if view.has_guides]
        return bool(views) and all(view.guides for view in views)

    @guides.setter
    def guides(self, visible):
        _check_flag(visible, "guides")
        for view in self.views.values():
            view.guides = visible and view.has_guides
        self._wake()

    def show_guides(self, name, visible=True):
        """Keep the row names, values and scale bar of one view on screen, or stop with False."""
        view = self._view(name)
        if not view.has_guides:
            raise ValueError(f"{view.name} has no rows or values to name")
        view.guides = bool(visible)
        self._wake()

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
        self._wake()

    @property
    def maximized(self):
        """The view that fills the figure, or None. Its `name` is what `maximize` takes."""
        return self.views.get(self.layout.maximized)

    def set_layout(self, layout=None):
        """Arrange the views. A list stacks them and a tuple puts them side by side.

        Either can hold the other. A view is its name. `"position:path"` also chooses how it is
        drawn, as "traces", "image", "areas" or "path", and `"units + speed"` puts speed on top
        of units. In `[2, "LFP", "units"]` the LFP has twice the room of the units, and
        `"trials:60"` is 60 pixels high.

        Views that are left out are hidden. Without a layout every view is back in the default
        arrangement.
        """
        self._adopt(self._plan(layout))

    def reset_layout(self):
        """Go back to the layout that the figure opened with. The clock and colors stay."""
        for view in self.probe_views:
            view.orientation = "auto"
        layout, looks = self._opening
        self._adopt(self._plan(layout, looks, again=True))

    def reset_style(self):
        """Leave the colors, color limits, sizes and ranges of all views to viz again."""
        for view in self.views.values():
            view.rules.clear()
            view.preview = None
            self._set_marks(view, **vars(Marks()))
            if view in self.panels:
                view.reset_ranges()
            self._repaint(view)

    def code(self, selection=False):
        """The look of this figure as Python that brings it back, or what is selected in it.

        Run it with this `viewer`, or with one of the same `session`, units and probes. A look
        has one call for each thing that differs from what viz.show(session) does by itself.
        """
        return code.selection(self) if selection else code.look(self)

    def _plan(self, layout, looks=(), *, again=False):
        """Check a layout completely, so that a failed call changes nothing.

        The `looks` are for views to which it gives none. The opening layout comes back `again`
        without the lines whose image has lost its scale since, such as for a hidden column.
        """
        if layout is None:
            return None
        plan = parse(layout, self.views)
        plan.looks = dict(looks) | plan.looks
        self.layout.check(plan)
        viewport.check_layers(plan, self.views, self._units, again=again)
        return plan

    def _adopt(self, plan):
        """Apply a checked layout: the looks and what lies on top, then the places.

        A view that gets another shape forgets its pixels, so those come last.
        """
        names, looks, over = self.views, {}, {}
        if plan is not None:
            names, looks, over = tuple(leaves(plan.root)), plan.looks, plan.over
        for name, look in looks.items():
            self._set_look(self.views[name], look)
        for name in names:
            panel, tops = self.views[name], over.get(name, ())
            if panel in self.panels:
                for layer in tuple(panel.layers.values()):
                    if layer is not panel.primary and layer.name not in tops:
                        self.remove_layer(name, layer.name)
            for top in tops:
                self.add_layer(name, source=top)
                self.set_layer_visible(name, top, True)
        if plan is None:
            self.layout.arrange(names)
        else:
            self.layout.set(plan)
        self._relayout()

    def _set_look(self, view, look):
        """Draw a frame in one of the words of `LOOKS`, with the settings it last had there."""
        if look == "traces":
            self.set_traces(view.name)
        elif look in ("image", "areas"):
            statistic = view.statistic if look == "image" else "mean"
            self._set_cells(view, look, view.columns, statistic)
        elif view.state is None:
            self.set_state_space(view.name, **view.path_choice)

    def _arrange(self):
        """Keep the visible views in layout order for drawing and navigation."""
        self.placed = viewport.place(self.figure, self.layout, self.views)
        shown = [self.views[name] for name in self.placed.views]
        self.time_panels = [v for v in shown if self.layout.views[v.name].kind == "time"]
        self.tiles = [v for v in shown if v not in self.time_panels]
        self.spatial_panels = [v for v in self.tiles if v in self.panels]

    def maximize(self, name=None):
        """Fill the figure with one visible view, or bring the others back with None."""
        view = self._view(name) if name is not None else None
        if view is not None and not self._shown(view):
            raise ValueError("Show the view before maximizing it")
        self.layout.maximized = view and view.name
        self._relayout()

    def _shown(self, view):
        """Whether the layout has a place for a view, even while another one fills the figure."""
        return view.name in self.layout.shown

    def shade(self, name, visible=True):
        """Tint the other time views wherever the intervals of `name` are.

        With visible=False the tint is gone, and also while their own view is hidden. At first,
        and again with None, only the first IntervalSet has one.
        """
        panel = self._panel(name, "intervals")
        panel.shades = self._shades_first(panel) if visible is None else bool(visible)
        self._tint()
        self._present()

    def _shades_first(self, panel):
        """Whether these intervals tint the other views unless the user decides."""
        return bool(self.intervals) and panel.track is self.intervals[0]

    def _tint(self):
        """Give each time view the tints of the interval sets that shade it."""
        shades = [p for p in self.panels if p.shades and self._shown(p)]
        for panel in self.panels:
            # A plot that has them as a layer, such as their own, needs no tint of them.
            wanted = shades if panel.state is None else ()
            panel.tint([p for p in wanted if p.name not in panel.layers])

    def _view(self, name):
        if str(name) not in self.views:
            raise ValueError(
                f"No view is called {str(name)!r}. Choose from {', '.join(self.views)}"
            )
        return self.views[str(name)]

    def _panel(self, name, *kinds, spatial=False):
        panel = self._view(name)
        if panel not in self.panels or (panel.state is not None and not spatial):
            raise ValueError(f"{panel.name} is not plotted over time")
        if kinds and panel.track.kind not in kinds:
            types = " or ".join(SOURCES[kind] for kind in kinds)
            raise ValueError(f"{panel.name} is not {types}")
        return panel

    def _layer(self, name, source, *, spatial=False):
        """A plot over time and one of the layers on it. A path keeps those of its traces."""
        panel = self._panel(name, spatial=spatial)
        if str(source) not in panel.layers:
            raise ValueError(
                f"{panel.name} has no layer {str(source)!r}, only {', '.join(panel.layers)}"
            )
        return panel, panel.layers[str(source)]

    def _can_overlay(self, panel, source):
        """Offer the same placements in the inspector and when dragging a view by name."""
        return viewport.layer_issue(panel, source, self._units) is None

    def add_layer(self, name, *, source):
        """Draw the single trace or the intervals called `source` on top of the time view `name`.

        `source` keeps a view of its own. A layer that is there already stays as it is.
        """
        dest, src = self._view(name), self._view(source)
        if issue := viewport.layer_issue(dest, src, self._units):
            raise ValueError(issue)
        track = src.track
        if track.name in dest.layers:
            return
        if track.kind == "intervals":
            dest.place(track, src.primary.slot, src)
        else:
            # Over other lines it needs a color that tells it apart.
            used = {layer.slot for layer in dest.layers.values() if layer.track.kind == "trace"}
            slot = next(i for i in range(len(used) + 1) if i not in used)
            if dest.shares_range:
                dest.unit = dest.unit or self._units.get(track.name, "")
            dest.place(track, slot, src)
        self._relayout()

    def remove_layer(self, name, source):
        """Take the layer `source` off the view `name`. The view of `source` stays."""
        dest, layer = self._layer(name, source, spatial=True)
        if layer is dest.primary:
            raise ValueError("This is the view's own layer. Hide it or the view instead")
        dest.detach(layer.name)
        if dest.shares_range:
            dest.unit = next(
                (self._units[name] for name in dest.layers if self._units.get(name)), ""
            )
        self._relayout()

    def set_layer_visible(self, name, source, visible):
        """Show or hide the layer `source` on the view `name`.

        A view is the first layer of itself, so its own line can be hidden too.
        """
        _, layer = self._layer(name, source)
        layer.visible = bool(visible)
        self._relayout()

    def set_color(self, name, color=None, *, by=None, cmap=None, limits=None):
        """Color an input wherever it is drawn. With only a name, viz decides again.

        `color` is one color, or a dict that changes only what it names. Its keys are columns,
        units, contacts, body parts or the labels of intervals, or with `by` the labels of that
        field. The value None takes a color back.

        `by` is what the colors follow: a metadata field, "each" row, the "value" of a trace or,
        along a path, "time" or another trace. The contacts of a probe take the colors of the
        "rows" that it shows. `cmap` is any color map of the cmap package or your own list of
        colors, and `limits` are the (low, high) values at its ends.

        An image, a path and traces keep separate choices.
        """
        view = self._view(name)
        rule = self._color_rule(view, color, by, cmap, limits)
        self._set_rule(view, rule)

    def _color_words(self, view):
        """What colors can follow besides a metadata field. The usual one is first."""
        if view.look == "points":
            return (EACH,)
        if view in self.probe_views:
            return (ROWS,) if view.shown else ()
        track = view.track
        if view.look == "path":
            traces = [p for p in self.panels if p.track.kind == "trace"]
            return TIME, *(p.name for p in traces if not p.track.is_frame)
        if view.look == "image" or (track.kind == "trace" and not track.is_frame):
            return (VALUE,)
        if track.kind == "intervals":
            return ("length",)
        return (EACH,) if track.is_frame or track.is_group else ()

    def _color_rule(self, view, color, by, cmap, limits):
        """Check a choice completely, so that a failed call changes nothing."""
        look, words = view.look, self._color_words(view)
        if look == "points" and view.points is None:
            raise ValueError(f"{view.name} has no body parts to color")
        fields = view.color_fields
        is_dict, named = isinstance(color, Mapping), by is not None
        mapped = cmap is not None or limits is not None
        if color is not None and not is_dict:
            if named or mapped:
                raise ValueError("Pass one color, or what the colors follow, but not both")
            if look == "image":
                raise ValueError("An image takes its colors from a map. Pass cmap")
            return ColorRule(by=ONE, color=hex_color(color))
        if named and not (isinstance(by, str) and (by in fields or by in words)):
            options = ", ".join(map(repr, dict.fromkeys((*words, *fields)))) or "nothing"
            raise ValueError(f"The colors of {view.name} can follow {options}, not {by!r}")
        rule = view.chosen if is_dict else AUTOMATIC  # a dict changes only what it names
        usual = view.follows(look, rule)
        if not named and mapped:
            by = words[0] if usual == ONE and words else usual
            if by == ONE:
                raise ValueError(f"{view.name} has one color. Pass it without cmap or limits")
        if named or by not in (None, usual):
            # A map alone leaves the usual field to viz, so that it can follow other labels.
            rule = replace(rule, by=by)
        if cmap is not None:
            found = colormap(cmap, self.palette)
            rule = rule.with_map(by, found.key or found)
        if limits is not None:
            if look == "path" and by == TIME:
                raise ValueError("The colors of time always span the whole trail")
            rule = rule.with_limits(by, increasing(limits))
        new = replace(rule, own={})  # colors of labels from before can wait for another map
        for key, own in color.items() if is_dict else ():
            place = view.color_key(key, by or usual, chosen=named)
            own = None if own is None else hex_color(own)
            rule, new = rule.with_own(*place, own), new.with_own(*place, own)
        view.check_colors(look, new, limits)
        return rule

    def _set_rule(self, view, rule):
        view.preview = None
        view.rules[view.look] = rule
        self._repaint(view)

    def _repaint(self, view):
        """Follow a new choice in every place that draws this input."""
        self._wake()
        if view not in self.panels:
            view.repaint()
            return
        # Also what lies on it, because a line over ticks has another color than they have.
        for layer in dict.fromkeys((*self._layers(view), *view.layers.values())):
            layer.repaint()
        if view.state is not None:
            view.state.recolor(self._shaded(view, view.state.reader))
            self._present()

    def _shaded(self, panel, reader):
        """The reader of a path that also brings the values behind its colors."""
        by = panel.follows("path")
        other = None if by in (ONE, TIME) else self.views[by]
        panel.shade_kind = other.value_kind if other else (None, None)
        shade = other and other.track.source
        stepped = other is not None and other.marks.shape == "steps"
        same = reader.shade is shade and reader.stepped == stepped
        return reader if same else reader.with_shade(shade, stepped)

    def set_marks(
        self,
        name,
        *,
        height=None,
        width=None,
        opacity=None,
        shape=None,
        brightness=None,
        contrast=None,
    ):
        """Size the marks of an input wherever it is drawn. What you leave out is automatic.

        `height`, `width`, `brightness` and `contrast` are factors, so that 2 doubles what fits
        the plot now and keeps doing so when it changes. `opacity` goes up to 1. `shape` draws
        traces as a "line", as "steps" that hold each value, or as "dots" without a line.
        """
        view = self._view(name)
        chosen = {
            "height": height,
            "width": width,
            "opacity": opacity,
            "shape": shape,
            "brightness": brightness,
            "contrast": contrast,
        }
        chosen = {key: value for key, value in chosen.items() if value is not None}
        for key in chosen:
            if key not in view.sizes:
                known = f", only {', '.join(view.sizes)}" if view.sizes else ""
                raise ValueError(f"{view.name} has no {key} as it is shown now{known}")
        # What this look does not have stays as it is for the others.
        usual = {key: getattr(type(view.marks), key) for key in view.sizes}
        self._set_marks(view, **usual | chosen)

    def _set_marks(self, view, **changes):
        self._wake()
        shape, view.marks = view.marks.shape, replace(view.marks, **changes)
        view.resize()
        reshaped = view.marks.shape != shape
        for layer in self._layers(view):
            layer.resize()
            if reshaped and layer.data is not None:
                layer.panel._plot_traces()  # steps can lie outside the range of the line
        for path in self.panels if reshaped else ():
            if path.state is not None and path.follows("path") == view.name:
                self._repaint(path)  # with the values that the steps hold

    def show_fields(self, name, *fields):
        """Choose the fields that the inspector tells about each row, in this order.

        Every metadata field has a name, and so have the facts that viz knows itself, such as
        the "length" of an interval or the value "now" of a column. Without fields viz chooses
        a few.
        """
        view = self._view(name)
        known = *view.fields, *view.live_fields
        for field in fields:
            if not isinstance(field, str) or field not in known:
                names = f", only {', '.join(map(repr, known))}" if known else ""
                raise ValueError(f"{view.name} has no field {field!r}{names}")
        view.chosen_fields = tuple(dict.fromkeys(fields)) or None
        self._wake()

    def inspect(self, name=None):
        """Open the inspector for an input by name. Without a name close it."""
        self._wake()
        if name is None:
            self.controls.inspector.close()
            return
        view = self._view(name)
        if not self._has_plot(view):
            raise ValueError(f"Show {view.name} before you inspect it")
        if not self.controls.shown:
            raise ValueError("A figure with controls=False has no inspector")
        self.controls.inspector.open(view)

    def _has_plot(self, view):
        """Whether an input has a plot of its own or a place on another, even hidden there."""
        return view.visible or any(p.visible and view.name in p.layers for p in self.panels)

    def _in_sight(self, view):
        """Whether a plot shows this input, if only as a tint, or the timeline what is selected."""
        return self._is_drawn(view) or self.controls.timeline.shows_picked(view.name)

    def _is_drawn(self, view):
        """Whether a plot shows this input, if only as a tint."""
        return view.visible or any(q.enabled and q.panel.visible for q in self._layers(view))

    def _focus(self, view):
        """Let the keys act on a view, which also takes the folded bar."""
        self._focused = view
        self.controls.timeline.take(view)

    def _layers(self, view):
        """Every layer that draws this input, in its own plot, over others and behind them."""
        layers = (q for p in self.panels for q in (*p.layers.values(), *p.tints.values()))
        return [layer for layer in layers if layer.owner is view]

    def _select(self, view=None, index=None):
        """Select one row, interval, event or body part of the whole figure, or nothing."""
        self._range = None
        before, self.selected = self.selected, None if index is None else view
        if before is not None:
            self.controls.steps.leave(before)
        if before is not None and before is not view:
            self._pick(before, None)
        if view is not None:
            self._pick(view, index)
        self._wake()
        self._notice()

    def _pick(self, view, index):
        view.picked = index
        self._recolor(view)

    def _recolor(self, view):
        """Let other rows step back or come forward again, wherever this input is drawn."""
        for layer in self._layers(view):
            if layer.fades:
                layer.recolor()

    def _point(self, view=None, row=None, label=None):
        """Let a row or a label stand out in the plots as long as the inspector points at it."""
        pointed = view, row, label
        if pointed == self._pointed:
            return
        before, self._pointed = self._pointed[0], pointed
        if before is not None:
            before.pointed = before.pointed_label = None
        if view is not None:
            view.pointed, view.pointed_label = row, label
        for changed in {before, view} - {None}:
            self._recolor(changed)
        self._wake()  # the contact of a row is drawn before the table knows the pointer

    @property
    def focused(self):
        """The view that was clicked last, or the first time plot if that is out of sight.

        The keys act on it. Its `name` is what the calls of the viewer take.
        """
        view = self._focused
        if view is not None and (self._has_plot(view) or self._in_sight(view)):
            return view
        return next(iter((*self.time_panels, *self.tiles)), None)

    @property
    def range(self):
        """Start and end of the measured time in session seconds, or None.

        It takes the place of a selected row, interval or event, and they take its place.
        """
        return self._range

    @range.setter
    def range(self, bounds):
        if bounds is not None:
            bounds = self._clock.checked(bounds, "range")
            self._select()
        self._range = bounds
        self._wake()
        self._notice()

    @property
    def selection(self):
        """The name of a view and what is selected in it, or None.

        That is the original label of a column or unit, the position of an event or interval in
        its object, the ID of a contact or the name of a body part.
        """
        view = self.selected
        if view is None or view.told is None or not self._in_sight(view):
            return None
        item = view.told
        if view in self.probe_views:
            item = view.link.probe.contact_ids[item]
        elif view not in self.panels:
            item = view.row_name(item)
        elif view.has_rows:
            item = view.track.labels[item]
        return view.name, item.item() if isinstance(item, np.generic) else item

    def on_change(self, function):
        """Call a function with what has changed, whether by hand, by playback or from Python.

        It gets a dictionary with the new values of `time`, `center`, `span`, `playing`, `range`,
        `selection`, `editing`, `edits`, `thresholds` and `threshold_methods`, but only of those
        that differ from the last call. Changes that come together make one call. During playback
        the time comes about ten times a second.

        The call comes after a draw, on the thread that draws. So the function can use the
        viewer, but should start long work elsewhere. Return a function that ends the calls.
        """
        if not callable(function) or iscoroutinefunction(function):
            raise TypeError("on_change takes a function that is not async")
        if not self._listeners:
            self._known = self._state()
        entry = [function]  # the same function can be given twice
        self._listeners.append(entry)

        def stop():
            self._listeners = [other for other in self._listeners if other is not entry]

        return stop

    def _state(self):
        return {name: getattr(self, name) for name in TOLD}

    def _notice(self):
        """Look for changes soon, outside of the draw or call that has made them."""
        if self._listeners and not self._noticing:
            import fastplotlib as fpl

            self._noticing = True
            fpl.loop.call_soon(self._tell)

    def _tell(self):
        """Tell the listeners what is new since the last time."""
        self._noticing = False
        if self._closed or not self._listeners:
            return
        state, now = self._state(), perf_counter()
        changes = {name: new for name, new in state.items() if new != self._known[name]}
        moves = changes.keys() <= {"time", "center"}
        if not changes or (self.playing and moves and now - self._told_at < TELLS):
            return
        self._known, self._told_at = state, now
        for entry in tuple(self._listeners):
            try:
                entry[0](dict(changes))
            except Exception as exc:  # it must stop neither the figure nor the others
                fault = f"on_change: {describe_error(exc)}"
                if fault not in self._reported:
                    self._reported.add(fault)
                    logger.error("A function given to on_change failed", exc_info=exc)

    @property
    def _picked_interval(self):
        """Start and end of the selected interval, or None if no plot shows it."""
        view = self.selected
        if view not in self.panels or view.track.kind != "intervals":
            return None
        if not self._in_sight(view) or view.told is None:
            return None
        return tuple(map(float, view.track.support[view.picked]))

    def select_interval(self, name, source):
        """Choose the intervals `source` on the view `name` as those that a loop there takes."""
        dest, layer = self._layer(name, source)
        if layer.track not in dest.jump_targets:
            raise ValueError(f"{layer.name} is no visible interval set on {dest.name}")
        dest.selected = layer.name
        self._wake()

    def group_intervals(self, name, field=None, *, separate=False, named=True, labels=None):
        """Label the intervals by a metadata field. With only a name they lose their labels.

        With separate=True each label has a row of its own. With named=False the texts or
        numbers on the intervals are left out.

        `labels` are all that can occur, in the order of their colors, their rows and the keys
        1 to 9 of an edit. No interval needs to have them yet, nor the field. Others that occur
        come after them.
        """
        if (separate or labels is not None) and field is None:
            raise ValueError("Name the field of the labels")
        panel = self._panel(name, "intervals")
        track = panel.track
        if labels is not None:
            labels = [labels] if isinstance(labels, str) else list(labels)
            if not labels or not all(is_scalar(q) and not isna(q) for q in labels):
                raise ValueError("Give at least one label, each a text or a number")
            self._exchange(panel, track.source, define=(field, labels))
        if field is not None:
            track.field(field)  # refuses anything but the name of a field
        current = track.groups.name if track.groups else None
        if current != field:
            track.group_intervals(field)
            for layer in self._layers(panel):
                layer.clear()  # the loaded bands have the labels of the field before
            self._repaint(panel)
        if track.groups:
            track.groups.separate = bool(separate)
        panel.named = bool(named)
        self._relayout()

    def set_category_visible(self, name, category, visible):
        """Show or hide the intervals with the label `category`, wherever they are drawn.

        Steps and loops skip hidden ones.
        """
        track = self._labeled(name)
        self._show_label(track, track.groups.field.code_for(category), visible)

    def _labeled(self, source):
        track = self._panel(source, "intervals").track
        if track.groups is None:
            raise ValueError(f"Choose a field for the labels of {track.name} first")
        return track

    def _show_label(self, track, code, visible):
        track.show_label(code, visible)
        self._relayout()

    def show_categories(self, name):
        """Show all categories of an interval set again."""
        self._show_label(self._labeled(name), None, True)

    def show_lengths(self, name, shortest=None, longest=None):
        """Show only the intervals that take between two lengths in seconds.

        Leave out a bound to have none. Without any, all intervals are back.
        """
        panel = self._panel(name, "intervals")
        low = 0.0 if shortest is None else float(shortest)
        high = math.inf if longest is None else float(longest)
        if not 0 <= low <= high:
            raise ValueError("The shortest length must not be above the longest or below zero")
        kept = (low or -math.inf, high) if low > 0 or high < math.inf else None
        self._filter(panel, panel.track.lengths, kept)

    def show_pose(self, name, *, points=True, links=True):
        """Show or hide the body parts of a video and the links between them."""
        view = self._view(name)
        if view.look != "points" or view.points is None:
            raise ValueError(f"{view.name} has no body parts")
        view.show_points, view.show_connections = bool(points), bool(links)
        self._wake()

    def set_state_space(
        self,
        name,
        x,
        y,
        z=None,
        *,
        reference=None,
        trail=None,
        equal_aspect=True,
        follow=False,
        angle=None,
    ):
        """Plot two or three columns of a TsdFrame against each other, as a path on the clock.

        `x`, `y` and `z` are the labels of the columns. The path covers the visible window, or
        with a `trail` so many seconds before the cursor. A trail of zero leaves only the current
        point. The samples inside of `reference`, an IntervalSet, lie behind the path as a faint
        cloud. For columns in different units, equal_aspect=False fits each axis by itself.

        A closer view holds its place. With follow=True it moves along with the current point.

        With `z` the path lies in a box that a drag turns. Its `angle` is the azimuth and the
        elevation of the viewer in degrees: (-90, 90) looks straight down with x to the right,
        and (-90, 0) from the front.
        """
        dest = self._panel(name, spatial=True)
        columns = (x, y) if z is None else (x, y, z)
        reader = StateReader(dest.track, *columns, reference=reference, trail=trail)
        if angle is not None:
            if z is None:
                raise ValueError("Only a path of three columns has an angle")
            angle = tuple(map(float, angle))
            if len(angle) != 2 or not (math.isfinite(angle[0]) and -90 <= angle[1] <= 90):
                raise ValueError("The angle is an azimuth and an elevation from -90 to 90")
        dest.set_state(self._shaded(dest, reader), equal_aspect, angle, bool(follow))
        self._relayout()

    def set_traces(self, name):
        """Draw a frame as lines over time again, with the settings and layers that they had."""
        dest = self._panel(name, "trace", spatial=True)
        if dest.state or dest.primary.fills:
            dest.set_traces()
            self._relayout()

    def set_columns(self, name, columns=None):
        """Show these columns of a TsdFrame or units of a TsGroup. None brings all back.

        An empty list hides them all, and the view stays in its place without reading anything.
        The first one is on top, unless the rows are sorted. The view stops following the
        contacts of its probe until the next `select_contacts`.
        """
        dest = self._panel(name, "trace", "events")
        self._select_columns(dest, dest.track.column_indices(columns))

    def _select_columns(self, panel, indices):
        """Take source positions, which tell duplicate labels apart."""
        if panel in self.probe_views:
            link, mask = panel.link, np.isin(np.arange(panel.count), list(indices))
            self._select_probe(link, mask, link.step, link.targets, amend=True)
            return
        changed = panel.set_rows(indices)
        if changed:
            self._detach_probe(panel)
        self._present(refresh=changed)  # a line also comes back with the scale of its image

    def filter_rows(self, name, field=None, *, low=None, high=None, labels=None):
        """Show only the columns, units or intervals with these values of a field.

        `low` and `high` are the ends of a range of numbers, and one of them is enough. `labels`
        are the values to keep of any other field. Several fields count together. A field
        without values lets go of its filter, and without a field all filters are gone. Rows
        that were hidden in another way stay hidden, such as those that a probe leaves out. To
        show one that a filter leaves out ends that filter.

        Intervals are hidden in every plot, and steps and loops skip them. With the name of a
        probe its contacts are kept by their shank or their position, as by `select_contacts`.
        """
        owner = view = self._view(name)
        if view not in self.probe_views:
            owner = self._panel(name, "trace", "events", "intervals").track
            if not view.has_rows and not view.bands:
                raise ValueError(f"{view.name} has no columns, units or intervals to filter")
        if field is not None:
            kept = wanted(owner.field(field), low, high, labels)
        elif any(value is not None for value in (low, high, labels)):
            raise ValueError("Name the field of these values")
        else:
            kept = None
        self._filter(view, field, kept)

    def _filter(self, view, field, kept):
        """Set the filter of one field, or let go of it or of all."""
        if view in self.probe_views:
            link, mask = view.link, np.zeros(view.count, bool)
            mask[list(view.filters.choose(field, kept, sorted(view.column_set)))] = True
            self._follow_probe(link, mask, link.step, link.targets)
            return
        if not view.bands:
            self._present(refresh=view.filter_rows(field, kept))
            return
        before = view.filters.chosen
        view.track.filter(field, kept)
        if view.filters.chosen != before:
            self._relayout()

    def _detach_probe(self, panel):
        """A manual channel selection stops following the probe until rechecked."""
        if link := self._probe_for.get(panel.name):
            link.targets.discard(panel.name)

    def _linked(self, probe):
        for own, link in self._probes.items():
            if probe is own or probe == own.name:
                return link
        raise ValueError("Pass a Probe that you gave to viz.show(probes=...), or its name")

    def selected_contacts(self, probe):
        """The IDs of the kept contacts in probe order, also of those that a step skips."""
        link = self._linked(probe)
        return tuple(key for key, on in zip(link.probe.contact_ids, link.selected) if on)

    def select_contacts(self, probe, contact_ids=None, *, step=1, targets=None):
        """Keep only these contacts of a probe, and their rows in the views that follow it.

        `probe` is the object that viz.show got, or its name. Without `contact_ids` all contacts
        are back. With a `step` of 4 a TsdFrame shows only every fourth depth row of each shank,
        while a TsGroup keeps the units of all these contacts.

        `targets` are the views that follow, by default all that are linked to the probe. Others
        keep the rows that they have. A filter of a view goes on to count for the rows that
        follow.
        """
        link = self._linked(probe)
        selected = np.ones(len(link.selected), dtype=bool)
        if contact_ids is not None:
            if np.isscalar(contact_ids):
                contact_ids = (contact_ids,)
            selected[:] = False
            selected[link.indices(contact_ids)] = True
        if isinstance(targets, str):
            targets = (targets,)
        names = set(link.contacts) if targets is None else set(map(str, targets))
        self._select_probe(link, selected, step, names)

    def set_probe(self, probe, shows=None):
        """Choose the input whose rows a probe shows, by its name. None leaves it to viz.

        A contact is bright where this input has a row on show, faint where that is left out
        and dim where there is none. For units, bars beside the shanks count them at each depth.
        The contacts have the colors of these rows unless `set_color` gives them others.
        `probe` is the object that viz.show got, or its name.
        """
        view = self.views[self._linked(probe).probe.name]
        if shows is not None and str(shows) not in view.inputs:
            raise ValueError(f"{view.name} can show {', '.join(map(repr, view.inputs))}")
        view.chosen_input = None if shows is None else str(shows)
        self._present()

    def set_orientation(self, probe, orientation="auto"):
        """Keep a probe "upright" or "sideways", wherever it is and whatever room it has.

        With "auto" the depth goes along the longer side of its view, so that it stands beside
        the plots and lies above or below them. `probe` is the object that viz.show got, or its
        name.
        """
        if orientation not in ProbeView.orientations:
            choices = ", ".join(map(repr, ProbeView.orientations))
            raise ValueError(f"The orientation is one of {choices}")
        self.views[self._linked(probe).probe.name].orientation = orientation
        self._relayout()

    def _select_probe(self, link, selected, step, targets, amend=False):
        """Keep these contacts. A filter of the probe that one of them fails is over.

        When the other filters go, they bring back what they hid if this only changes some
        contacts, to `amend` the choice. Otherwise these are all that there were.
        """
        filters, before = self.views[link.probe.name].filters, link.selected
        if not np.array_equal(selected, before):
            new = tuple(np.flatnonzero(selected).tolist())
            filters.settle(new, tuple(np.flatnonzero(before).tolist()))
            if not amend:
                filters.among(new)
        self._follow_probe(link, selected, step, targets)

    def _follow_probe(self, link, selected, step, targets):
        link.select(selected, step, targets)
        for name in targets:
            view = self.views[name]
            view.follow_rows(link.source_rows(name))  # which its filters can narrow down
        view = self.selected
        linked = view is not None and view.name in targets | {link.probe.name}
        if linked and not view.shows(view.picked):
            self._select()
        self._present()

    def set_heatmap(self, name, *, statistic="mean", columns=None, scale=None):
        """Draw a TsdFrame as an image of time by column. Its intervals and row order stay.

        Samples that share a pixel show their "mean", or as "rms" their root mean square.
        `columns` are the labels to show, by default the present ones. The colors span the
        values of the whole session, unless `set_color` gives them limits.

        With scale=True the columns lie along a scale, such as frequencies, with the highest on
        top. Their labels must be numbers in even steps. viz does that by itself for a
        probability over one variable, unless scale is False.
        """
        if statistic not in Panel.statistics:
            raise ValueError("Image statistic must be 'mean' or 'rms'")
        dest, indices = self._cells(name, columns)
        if scale and not any(dest.column_scales(indices)):
            raise ValueError(f"The columns of {dest.name} are not even steps along a scale")
        dest.scaled = scale
        self._set_cells(dest, "image", indices, statistic)

    def set_areas(self, name, *, columns=None):
        """Stack the columns of a TsdFrame of floats that add up to one, such as states."""
        dest, indices = self._cells(name, columns)
        if not dest.track.shares:
            raise ValueError(dest.track.shares_issue)
        self._set_cells(dest, "areas", indices, "mean")

    def _cells(self, name, columns):
        """The panel of a frame and the source positions of the columns to show."""
        dest = self._panel(name, spatial=True)
        if not dest.track.is_frame:
            raise TypeError(f"{dest.name} needs to be a TsdFrame")
        if columns is None:
            return dest, dest.columns
        if not (indices := dest.track.column_indices(columns)):
            raise ValueError("Choose at least one column, or hide all with set_columns")
        return dest, indices

    def _set_cells(self, dest, look, indices, statistic):
        if dest.view_type.lower() == look and dest.primary.statistic == statistic:
            self._select_columns(dest, indices)
            return
        if dest.set_cells(look, indices, statistic):
            self._detach_probe(dest)
        self._relayout()

    def set_scale(self, name, mode="shared", *, locked=False, limits=None, gain=None):
        """Set the range of values that the rows of traces fill.

        The `mode` is "shared" for one range, or "independent" to fit each row for itself.
        `limits` are a fixed (low, high) range for all rows. With locked=True the present range
        holds. Without either one it is that of the whole session, without rare values far
        beyond all others. A `gain` of 2 draws the traces twice as high as the range does. It
        stays between 1/32 and 32.
        """
        dest = self._panel(name, "trace")
        if dest.primary.fills:
            raise ValueError("Traces have this range. Use set_color for the limits of an image")
        if gain is not None and not 0 < gain < math.inf:
            raise ValueError("The gain must be positive and finite")
        dest.set_scale(mode, bool(locked), limits)
        if gain is not None:
            dest.set_gain(gain)
        self._wake()

    def set_threshold(self, name, value, method=None):
        """Draw a line at a value of a trace, or none with None. The inspector can move it.

        The time that `Tsd.threshold` of Pynapple finds with this value and `method`, which is
        "above" or "below", is shaded. Without a method a threshold keeps the one that it has,
        first "above". For a TsdFrame give the values by column, such as {"theta": 0.5}. Columns
        that are left out keep theirs. `threshold_intervals` returns what is found.
        """
        if method not in (None, "above", "below"):
            raise ValueError(f'The method of a threshold is "above" or "below", not {method!r}')
        panel = self._panel(name, "trace", spatial=True)
        if value is None:
            new = dict.fromkeys(panel.thresholds)
        elif panel.track.is_frame:
            if not isinstance(value, Mapping):
                raise ValueError(
                    f"{panel.name} has columns, so give its thresholds as {{column: value}}"
                )
            new = {
                panel.track.position(column): _checked_threshold(q)
                for column, q in value.items()
            }
        else:
            new = {0: _checked_threshold(value)}
        for column, number in new.items():
            self._set_threshold(panel, column, number, method)

    def _set_threshold(self, panel, column, value, method=None):
        """The same for the column at a position, also while others have the same label."""
        panel.set_threshold(column, value, method)
        self._present(refresh=False)
        self._notice()

    def threshold_intervals(self, name, column=None):
        """The intervals of the whole recording that the threshold of a trace finds.

        This is `tsd.threshold(value, method).time_support`. For a TsdFrame name the column.
        """
        panel = self._panel(name, "trace", spatial=True)
        if panel.track.is_frame != (column is not None):
            needs = "columns, so name one" if panel.track.is_frame else "no columns to name"
            raise ValueError(f"{panel.name} has {needs}")
        i = panel.track.position(column) if panel.track.is_frame else 0
        if i not in panel.thresholds:
            raise ValueError(f"{panel.name} has no threshold there")
        return panel.threshold_reader(i).whole()

    @property
    def thresholds(self):
        """The thresholds of all traces that have any, by the name of the input.

        That of a Tsd is a number, and those of a TsdFrame are a dictionary by column.
        """
        return self._by_column("thresholds")

    @property
    def threshold_methods(self):
        """Whether each of the `thresholds` finds what is "above" or "below", in the same form."""
        return self._by_column("methods")

    def _by_column(self, kind):
        found = {}
        for panel in self.panels:
            if values := getattr(panel, kind):
                labels = panel.track.labels
                named = {_plain(labels[i]): values[i] for i in sorted(values)}
                found[panel.name] = named if panel.track.is_frame else values[0]
        return found

    def refit(self, name):
        """Fit a video or path, the traces or the colors of an image to what is visible.

        Traces and images then hold this range wherever the window goes. `reset`, or `set_scale`
        and `set_color` without limits, return to the range of the whole session. This drops
        limits, a lock and a gain that were set before.
        """
        view = self._view(name)
        if not view.fits:
            raise ValueError(f"{view.name} has no range to fit")
        self._wake()
        if view not in self.panels:
            view.reset()  # a video
            return
        view.refit()
        self._repaint(view)
        loader = self.loader
        if loader.busy or loader.outdated or loader.loaded != self._window:
            self._fits.add(view)  # again when the last samples have arrived

    def sort_by(self, name, field, *, descending=None, scale=False):
        """Order the rows by metadata, or restore source order with field=None.

        With scale=True a raster places each unit at its value. `descending` tells whether the
        highest value is on top. Without it that is so only on a scale.
        """
        dest = self._panel(name, "trace", "events")
        if dest.graded and (field, descending) != (None, None):
            raise ValueError(
                f"The rows of {dest.name} lie on a scale. Pass scale=False to set_heatmap first"
            )
        if scale:
            if not dest.track.is_group:
                raise ValueError(
                    "Only the units of a TsGroup can lie on a scale of their field"
                )
            if field is None or not dest.track.field(field).measured:
                raise ValueError(f"{field!r} has no numbers for a scale")
        dest.sort_by(field, descending, scale)
        self._wake()

    def _present(self, refresh=True):
        # Drop results for views that changed, including late completions.
        configured = {key for p in self.panels for key in p.readers(enabled_only=False)}
        loader = self.loader
        loader.retain(configured)
        for panel in self.panels:
            panel.present(loader.results, loader.failures, refresh)
        self._wake()

    def _relayout(self):
        self._arrange()
        self._tint()
        self._present()

    def hide(self, name):
        """Take one view out of the figure by name. The others share its space."""
        self.layout.remove(self._view(name).name)
        self.layout.maximized = None
        self._relayout()

    def show(self, name):
        """Bring a hidden view back to its place."""
        self.layout.show(self._view(name).name)
        self._relayout()

    def _requests(self):
        """Snapshot reader functions, never live layers, for this window's worker."""
        return {
            key: read
            for panel in self.panels
            if panel.visible
            for key, read in panel.readers().items()
        }

    def _view_waiting(self, view):
        """Seconds that this view has waited for its sources, or for those that failed."""
        loader = self.loader
        if loader.pending is None:
            return 0.0
        failed = {source for source, _, _ in self._failed(view)}
        sources = failed or set(self._sources(view))
        late = sources & loader.reading
        if not failed and view in self.panels:
            # What was chosen during this read gets its turn after it.
            late |= sources - loader.results.keys()
        return loader.waiting if late else 0.0

    @property
    def playing(self):
        """Whether the clock runs."""
        return self._clock.playing

    @property
    def time(self):
        """The cursor in session seconds. Assigning it seeks."""
        return self._clock.time

    @time.setter
    def time(self, time):
        self.seek(time)

    @property
    def center(self):
        """The middle of the window. Assigning it also puts the cursor there."""
        return self._clock.center

    @center.setter
    def center(self, center):
        self._clock.put(center)
        self._after_seek()

    @property
    def span(self):
        """The visible seconds. Assigning them zooms around the cursor.

        If the cursor is out of view, the middle of the window stays in place instead.
        """
        return self._clock.span

    @span.setter
    def span(self, span):
        self._clock.resize(span, self._anchor_time)
        self._after_seek()

    @property
    def _anchor_time(self):
        """The time that stays in place while the window gets another span."""
        return self.time if self._clock.in_view else self.center

    @property
    def speed(self):
        """Playback speed as a multiple of real time. Assigning it never moves the cursor."""
        return self._clock.speed

    @speed.setter
    def speed(self, speed):
        self._clock.speed = speed
        self._wake()

    @property
    def loop(self):
        """The (start, end) session times that playback repeats, or None."""
        return self._clock.loop

    @loop.setter
    def loop(self, bounds):
        self._clock.loop = bounds
        self._wake()

    @property
    def _pixels(self):
        """Width in logical pixels that the visible span is drawn across, at the widest."""
        widths = [panel.subplot.viewport.rect[2] for panel in self.time_panels]
        return max(1, int(max(widths, default=self.figure.canvas.get_logical_size()[0])))

    @property
    def _window(self):
        """What the time plots show now: the window, its width in pixels and the cursor."""
        return Window(self.center, self.span, self._pixels, time=self.time)

    def _sources(self, view):
        """Read keys of a plot, or the key of a camera."""
        return view.readers() if view not in self.cameras.values() else (view.key,)

    def _source_name(self, source, view=None):
        """The input behind a source. One object can have two names, so ask its view first."""
        if source in self.cameras:
            return self.cameras[source].name
        placed = [layer.track for layer in view.layers.values()] if view in self.panels else []
        return next(t.name for t in (*placed, *self.tracks) if id(t.source) == source.source)

    def _failed(self, view):
        """Failed sources that this view needs now, each with its message and retry time."""
        if not self.loader.failures:
            return []
        filmed = view in self.cameras.values()
        if filmed and view.video.index_at(self.time) in (None, view.index):
            return []  # the picture on screen is the right one
        return [
            (k, *self.loader.failures[k])
            for k in self._sources(view)
            if k in self.loader.failures
        ]

    def _problem(self, view):
        """Why this view misses something, or None. The text stays during another try."""
        failed = {self._source_name(key, view): text for key, text, _ in self._failed(view)}
        own = failed.pop(view.name, None)
        # A long text about an overlay would hide the healthy data below it.
        others = ", ".join(f"{k}: {text.partition(' · ')[0]}" for k, text in failed.items())
        return "\n".join(filter(None, (own, others))) or None

    @property
    def error(self):
        """Why drawing or a visible source failed, or None.

        A seek or the start of playback clears it and tries again. So does a pause of the
        playback, but not after a fault in drawing.
        """
        if self._fault is not None:
            return self._fault
        for view in self.views.values():
            for source, text, until in self._failed(view) if view.visible else ():
                if until:
                    return f"{self._source_name(source, view)}: {text}"
        return None

    @property
    def _offset(self):
        """Seconds from the middle of the loaded window to the present one, 0 before a read."""
        return self.center - self.loader.loaded.center if self.loader.loaded else 0.0

    @property
    def frame_indices(self):
        """A dict from the name of each video to its frame on display, counted from zero.

        A missing or pending frame is None.
        """
        return {
            k: cam.index if cam.index == cam.video.index_at(self.time) else None
            for k, cam in self.cameras.items()
        }

    def _on_resize(self, event):
        self.controls.timeline.fit_size()
        if self.controls.inspector.view is not None:
            self.controls.inspector.fit_size()  # first, or the views may have no room at all
        self._arrange()

    def _on_input(self, event):
        self._wake()

    def _wake(self, seconds=AWAKE):
        """Draw for a while. Whatever changes the picture calls this, or it shows a second late."""
        self._awake = max(self._awake, perf_counter() + seconds)
        self.figure.canvas.request_draw()

    @property
    def _moving(self):
        """Whether the next frame can differ from the last one."""
        if self.playing or self.loader.busy or perf_counter() < self._awake:
            return True
        # A held key repeats in a text field, and its caret blinks.
        return self.figure.imgui_renderer.backend.io.want_text_input

    def _draw(self):
        """Draw one frame, and ask for the next only while something moves.

        The figure of fastplotlib asks after every frame, so this does the same without that.
        """
        figure = self.figure
        super(type(figure), figure)._render(draw=False)
        figure.imgui_renderer.render()
        if self._closed:
            return
        moving = self._moving
        if moving:
            figure.canvas.request_draw()
        if moving == self._resting:
            self._resting = not moving
            figure.canvas.set_update_mode(
                "ondemand", min_fps=COVERED_FPS if moving else HEARTBEAT
            )

    def _on_close(self, event):
        if self._closed:
            return
        self._closed = True
        self._listeners.clear()
        self._clock.pause()
        self.loader.close()
        # fastplotlib keeps closed figures. Let go of the callbacks that hold the data.
        for callbacks in self.figure.animations.values():
            callbacks.clear()  # clear_animations() of fastplotlib 0.7 leaves every second one
        for location in tuple(self.figure.imgui_windows):
            self.figure.remove_imgui_window(location)
        # The graphics go later, together with the viewer. Until then its calls still find them.
        finalize(self, _release, self.figure).atexit = False

    def close(self):
        """Close the figure and release its readers, including during a seek."""
        self._on_close(None)
        self.figure.canvas.close()

    def quit(self):
        """Close after the frame in progress. Call this instead of `close` from inside a draw.

        The surface of the figure must outlive the draw.
        """
        import fastplotlib as fpl

        fpl.loop.call_soon(self.close)

    def _after_seek(self):
        self.loader.cancel(self.span)
        self.loader.retry()
        self._fault = None
        self._stalled = False
        self._wake()
        self._notice()

    def seek(self, time, span=None):
        """Move the cursor to a session time, optionally changing the visible duration.

        A time outside of the data goes to its nearest end. The window holds still while the
        cursor stays inside of it and else comes along. With a `span` it always comes along.
        """
        self._clock.seek(time, span)
        self._after_seek()

    def jump(self, time, span=None):
        """Seek like `seek`, and keep the present view for back()."""
        self._clock.jump(time, span)
        self._after_seek()

    def frame(self, start, stop):
        """Show a range of time with 15% of room on each side. back() returns to the present view.

        The cursor moves only if it is outside, and then to the start.
        """
        self._clock.frame(start, stop)
        self._after_seek()

    def _pan(self, center):
        """Move the window and leave the cursor at its time, even out of view."""
        self._clock.move(center)
        self._after_seek()

    def _carry(self, center):
        """Pause and move the window, with the cursor at the same place in it."""
        half = self.span / 2
        away = min(half, max(-half, self.time - self.center))
        # The cursor stops at an end of the session before it loses its place.
        lo, hi = self.start - min(0, away), self.stop - max(0, away)
        center = min(hi, max(lo, center))
        self._clock.pause()
        self._clock.move(center)
        self._clock.point(self.center + away)
        self._after_seek()

    def _scrub(self, time):
        """Pause and move the cursor within a window that holds still."""
        self._clock.pause()
        self._clock.point(time)
        self._after_seek()

    def _zoom(self, factor, about=None):
        """Show more or less time around one that stays in place, usually the cursor."""
        self._clock.zoom(factor, self._anchor_time if about is None else about)
        self._after_seek()

    def back(self):
        """Pause and return to the time, window and loop before the last jump or reset."""
        if self._clock.back():
            self._after_seek()

    def _step_unit(self, view, forward):
        """Go to another spike of the selected unit. Beyond the loaded ones the worker looks."""
        layer, row = view.primary, view.picked
        data = layer.data
        if data is not None and data.window.bounds[0] <= self.time <= data.window.bounds[1]:
            t = neighbor(data.row_times(row), self.time, forward)
            if t is not None:
                self.seek(t)
                return
        self.loader.find_event(view.track, layer.reader.read_key, self.time, forward, row)

    def _finish_step(self):
        lookup = self.loader.poll_event()
        if lookup is None:
            return
        view = self.views[lookup.name]
        layer = view.primary
        wanted = view.picked, layer.reader.read_key
        if not self._in_sight(view) or not layer.enabled or wanted != (lookup.row, lookup.key):
            return
        t = lookup.future.result()
        if t is not None:
            self.seek(t)

    def play(self, speed=1.0):
        """Play at a multiple of real time, to the end of the data or around the loop.

        Without a `speed` it is real time, whatever `Viewer.speed` was. From the end of the data
        it starts over, at the loop or at the start.

        The window stays until the cursor gets to its usual place in it, and then moves along.
        A loop inside of the window keeps it still.
        """
        self._clock.play(speed)
        self._after_seek()

    def pause(self):
        """Stop playback at the present time, and give sources that failed another try.

        At rest it does nothing. There `viewer.seek(viewer.time)` tries them again.
        """
        if self.playing:
            self.loader.retry()
        self._clock.pause()
        self.loader.cancel()
        self._wake()
        self._notice()

    def reset(self):
        """Pause, clear the loop and restore the window and all views. The cursor stays.

        Traces and images take the range of the whole session, and videos and paths are fitted.
        A path in 3D turns back to its usual angle.
        The timeline shows the whole session again.

        The window is the one that the figure opened with, or as long a one around a cursor
        outside of it. Ticks get back their automatic height. `back` returns to the window from
        before.
        """
        self._clock.reset()
        self._after_seek()
        self.controls.timeline.show_all()
        for view in (*self.panels, *self.cameras.values()):
            self._reset_view(view, session=True)

    def reload(self):
        """Read the visible data again, after the values of an array changed in place.

        The viewer cannot notice such a change. Until a reload or a zoom, an image keeps the
        pixels that it has while the window moves. Ranges of the whole session follow the new
        values. One that was fitted or set stays.
        """
        self.loader.reload()
        self._after_seek()

    def replace(self, name, source):
        """Show another IntervalSet in place of the one called `name`, wherever it is drawn.

        Time, layout, labels, colors and filters stay. What was chosen for a label goes with it,
        and is gone once the intervals have no such label. A selected interval stays selected if
        one with the same start and end is there. New intervals must lie within the session. A
        call that fails changes nothing.

        A loop, and a path that was given the old intervals as its reference, keep their times.
        `undo` does not go back beyond this.
        """
        view = self._panel(name, "intervals")
        self._exchange(view, source)
        self._done = deque((q for q in self._done if q[0] is not view), maxlen=UNDOS)
        self._undone = [q for q in self._undone if q[0] is not view]
        self._saved.pop(view, None)
        self._count_edit()

    def _count_edit(self):
        self._edits += 1
        self._notice()

    def _exchange(self, view, source, keep=False, define=None):
        """Put other intervals into a view. To `keep` all labels is for edits by hand.

        To `define` the labels of a field, give its name and them.
        """
        track, chosen = view.track, view.rules.get("rows", AUTOMATIC)
        new = Track(track.name, source)
        if new.kind != "intervals":
            raise TypeError(f"{track.name} needs an IntervalSet, not {type(source).__name__}")
        low, high = new.bounds or (self.start, self.stop)
        if low < self.start - ROUNDING or high > self.stop + ROUNDING:
            raise ValueError(
                f"The intervals from {low:g} to {high:g} s do not lie within the session, "
                f"which goes from {self.start:g} to {self.stop:g} s"
            )
        viewport.share_labels(self.tracks, (new,))
        if define is not None:
            new.define(*define)
        new.follow(track, keep)
        rule = self._moved_rule(chosen, track, new, view.colors)
        index = None
        if view.picked is not None:
            same = (new.support == track.support[view.picked]).all(axis=1)
            index = next(iter(np.flatnonzero(same).tolist()), None)

        fields, before = tuple(track.fields.values()), track.source
        for layer in self._layers(view):
            layer.clear()  # its bands have the positions of the intervals before
        track.become(new)
        if source is not before:
            self._exchanged.add(view.name)
        if rule is not chosen:
            view.rules["rows"] = rule
        if self.loader.loaded is not None:
            # A slice of an array in memory. Waiting for the worker would let the plot blink.
            self.loader.results[track.read_key] = track.read(self.loader.loaded)
        if view.picked is not None:
            self._select(view, index)
        self._repaint(view)
        self.controls.forget(view, fields)  # an open search lists the new ones in their colors
        self._relayout()

    @property
    def editing(self):
        """The name of the intervals that the pointer and the keys can change, or None.

        Assign a name to begin and None to end. Meanwhile a drag of an end moves it in every
        plot that shows these intervals.
        """
        return self._editing and self._editing.name

    @editing.setter
    def editing(self, name):
        view = None if name is None else self._panel(name, "intervals")
        self.controls.editing.cancel()
        self._editing = view
        self.controls.timeline.fit_size()  # the strip with the labels needs room
        self._wake()
        self._notice()

    @property
    def edits(self):
        """How often intervals have changed since the figure opened, by hand or from Python."""
        return self._edits

    def data(self, name):
        """The input called `name` as it is now, with all changes to its intervals."""
        view = self._view(name)
        if view in self.probe_views:
            raise ValueError(f"{view.name} is a probe and has no data of its own")
        return view.track.source if view in self.panels else view.video

    def add_interval(self, name, start, stop, label=None):
        """Add an interval and select it. Its neighbors cut off what they cover.

        The `label` belongs to the field that labels these intervals. Without such a field it
        makes a new one called "label". Other fields have no value.
        """
        view = self._panel(name, "intervals")
        start, stop = self._clock.checked((start, stop), "new interval")
        field = self._label_field(view)
        self._edit(view, *edits.added(view.track, start, stop, field, label))

    def paint_interval(self, name, start, stop, label=None):
        """Give the time from start to stop one label, whatever was there, and select it.

        Intervals that go beyond are cut. One that touches and has the same label joins in. The
        `label` belongs to the same field as in `add_interval`.
        """
        view = self._panel(name, "intervals")
        start, stop = self._clock.checked((start, stop), "painted time")
        field = self._label_field(view)
        self._edit(view, *edits.painted(view.track, start, stop, field, label))

    def clear_intervals(self, name, start, stop):
        """Leave no interval from start to stop. Those that go beyond are cut."""
        view = self._panel(name, "intervals")
        start, stop = self._clock.checked((start, stop), "cleared time")
        self._edit(view, *edits.painted(view.track, start, stop, clear=True))

    def take_intervals(self, name, source, column=None):
        """Put a copy of the intervals called `source` in place of those called `name`.

        A `source` can also be a trace with a threshold, and a `column` of it, for what
        `threshold_intervals` returns. It is one edit, so `undo` brings the former ones back.
        Copied intervals need the field that labels those of `name`.
        """
        view, other = self._panel(name, "intervals"), self._view(source)
        if other in self.panels and other.track.kind == "trace":
            found = self.threshold_intervals(source, column)
            if view.track.groups and len(found):
                raise ValueError(f"What {other.name} finds has no labels, but {view.name} has")
            self._edit(view, found)
            return
        other = self._panel(source, "intervals")
        groups = view.track.groups
        if groups and other.count and groups.name not in other.track.fields:
            raise ValueError(f"{other.name} has no field {groups.name!r} to label {view.name}")
        self._edit(view, other.track.source)

    def remove_interval(self, name, position):
        """Take out the interval at a position, counted from zero."""
        view, i = self._interval(name, position)
        self._edit(view, edits.removed(view.track, i))

    def move_interval(self, name, position, start=None, stop=None):
        """Give the interval at a position another start, another end or both."""
        view, i = self._interval(name, position)
        ends = view.track.support[i]
        start, stop = (
            float(old if new is None else new) for old, new in zip(ends, (start, stop))
        )
        self._edit(view, edits.moved(view.track, i, start, stop), i)

    def label_interval(self, name, position, label):
        """Label the interval at a position, also with a new label. None takes its label away."""
        view, i = self._interval(name, position)
        self._edit(view, edits.labeled(view.track, i, self._label_field(view), label), i)

    def undo(self):
        """Take back the last change to an interval, up to 100 in a row."""
        self._go_back(self._done, self._undone)

    def redo(self):
        """Make the change again that `undo` has taken back."""
        self._go_back(self._undone, self._done)

    def save(self, name, path=None):
        """Save the intervals `name` as they are now for `pynapple.load_file`. Return the path.

        Without a `path` they go to the file of the last call for them, or first to a new one in
        the current folder. A file at a `path` of your own is replaced. So one call with a path
        chooses the file that the key of the window keeps up to date. A name without .npz gets
        it at its end. If saving fails, the file from before stays as it was.
        """
        view = self._panel(name, "intervals")
        source = view.track.source
        path = self._file(view) if path is None else _npz(path)
        _write(source, path)
        self._saved[view], self._files[view] = source, path
        return path

    def _file(self, view):
        """Where `save` writes without a path."""
        if view in self._files:
            return self._files[view]
        stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in view.name)
        tries = (Path(f"{stem}{f'-{i}' if i else ''}.npz") for i in range(10_000))
        return next(path for path in tries if not path.exists()).absolute()

    @property
    def unsaved(self):
        """The names of the intervals with edits that `save` has not written yet.

        A window with any asks what to do with them before it closes. `close` never asks.
        """
        return [view.name for view, q in self._saved.items() if view.track.source is not q]

    def _on_want_close(self):
        """Ask about edits before the window closes. Return whether it can close at once."""
        if self._closed or not (self.controls.shown and self.unsaved):
            return True
        self.controls.unsaved.ask()
        return False

    def _interval(self, name, position):
        view = self._panel(name, "intervals")
        if not 0 <= position < view.count:
            raise ValueError(f"{view.name} has {view.count} intervals and none at {position}")
        return view, int(position)

    def _label_field(self, view):
        """The field that a new label belongs to."""
        return view.track.groups.name if view.track.groups else "label"

    def _edit(self, view, source, index=None):
        """Show changed intervals, select one of them and remember those from before."""
        before = view.track.source
        if source is before:
            return
        self._exchange(view, source, keep=True)
        self._remember(view, before)
        groups = view.track.groups
        if index is not None and groups and not groups.shown[groups.codes[index]]:
            self._show_label(view.track, groups.codes[index], True)  # else it would vanish
        self._select(view, index)

    def _remember(self, view, before):
        self._saved.setdefault(view, before)
        self._done.append((view, before))
        self._undone.clear()
        self._count_edit()

    def _go_back(self, past, future):
        if past:
            view, source = past.pop()
            now = view.track.source
            self._exchange(view, source, keep=True)
            future.append((view, now))
            self._count_edit()

    def _moved_rule(self, rule, old, new, colors):
        """The color choice for the intervals of one track, with the label codes of another."""
        by = rule.by or (new.groups.name if new.groups else ONE)
        field = new.fields.get(by)
        if by != ONE and not (field and field.plain):
            raise ValueError(f"The colors of {new.name} need the field {by!r}")
        own = {}
        for (name, label), color in rule.own.items():
            if name in new.fields and new.fields[name].plain:
                moved = new.fields[name].code_of(old.fields[name], label)
                if moved is not None:
                    own[name, moved] = color
        if own != rule.own:
            rule = replace(rule, own=own)
        paint = Paint(rule, by, len(new.source), colors.stack, colors, field)
        check_paint(paint, rule, None)
        return rule

    def _reset_view(self, view, *, session=False):
        """Take back what scrolling and dragging changed in one view. Time belongs to all.

        Its range then fits what is in view, or with `session` all that there is.
        """
        if view.marks.height != 1:
            self._set_marks(view, height=1.0)
        if not view.fits:
            return
        if view in self.spatial_panels:
            view.state.look_as_usual()
        if session and view in self.panels and view.state is None:
            self._fits.discard(view)
            view.free()
            self._repaint(view)
        else:
            self.refit(view.name)

    def _poll(self):
        loader = self.loader
        result = loader.poll(self._source_name)
        if result is None:
            return
        # A newer seek still displays the completed vertices at their true
        # times, but must never move the clock backwards.
        arrives = not loader.cancelled.is_set()
        time = result.window.time if arrives else self.time
        frames = result.frames.items()
        self._show({k: f for k, f in frames if self.cameras[k].accepts(f[0], time)})
        if arrives:
            self._arrive(result.window)

    def _show(self, frames):
        try:
            for name, frame in frames.items():
                self.cameras[name].update(*frame)
            self._present(refresh=False)
        except Exception:
            # A draw can fail halfway through applying a window. Discard every
            # partial placement so a seek back cannot reuse another time's data.
            self.loader.invalidate()
            for panel in self.panels:
                panel.clear()
            raise

    def _arrive(self, window):
        """Move the clock on to a window that playback has completed."""
        self._clock.time, self._clock.center = window.time, window.center
        if self.playing and self.time == self.stop:
            self.pause()

    def _report(self, exc):
        """Show an unexpected error until the next seek and log each distinct one once.

        A frame that fails usually fails again on the next draw.
        """
        self._fault = describe_error(exc)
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
        except Exception as exc:  # noqa: BLE001 (_report shows and logs it)
            self._report(exc)
            # A newer seek still gets its read.
            self._stalled = not self.loader.cancelled.is_set()
            self.pause()

    def _advance(self):
        if self._closed:
            return
        loader = self.loader
        self._finish_step()
        self._poll()
        settled = not (loader.busy or loader.outdated) and loader.loaded == self._window
        if self._fits and settled:
            fits, self._fits = self._fits, set()
            for panel in fits:  # but limits that were set in the meantime hold
                panel.fit()
                self._repaint(panel)
        view = self.selected
        unit = view in self.time_panels and view.track.is_group and view.picked_row is not None
        for panel in self.spatial_panels:
            panel.state.follow(view if unit else None, loader.results)
        # Sample playback only after the previous window has finished.
        if not loader.busy and not self._stalled:
            self._read()
        self._sync_views()

    def _read(self):
        """Start to read what is missing, or show the window at once if nothing is."""
        window = self.loader.schedule(self._window, self._requests(), self.cameras, self._clock)
        if window is not None:
            self._show({})
            self._arrive(window)

    def _read_ahead(self):
        """Start the read for a window that the controls have just changed.

        They come after the plots of a draw, so the next one would start it and only the one
        after that could show it. Playback reads its clock at the start of a draw instead.
        """
        resting = not (self._closed or self._stalled or self.playing or self.loader.busy)
        if resting and self.loader.loaded not in (None, self._window):
            self._read()

    def _sync_views(self):
        """Place the loaded data at its true time, including during a seek."""
        for camera in self.cameras.values():
            camera.sync(self.time)
        self._link_selection()
        for panel in self.spatial_panels:
            panel.state.settle()
        half = self.span / 2
        bounds = self._offset - half, self._offset + half
        for panel in self.time_panels:
            panel.subplot.x_range = bounds
            panel.fit_rows()
            panel.levels.follow()
            if panel.interval_layers:
                panel.resize_bands()
        self._light_selection()

    def _light_selection(self):
        """Shade the selected interval in its color in every time plot that shows no band of it."""
        view, picked, loaded = self.selected, self._picked_interval, self.loader.loaded
        plots = self.time_panels if picked and loaded else ()
        for panel in self.panels:
            band = panel.layers.get(view.name) if plots else None
            if panel in plots and panel is not view and not (band and band.enabled):
                start, end = (t - loaded.center for t in picked)
                panel.glow.show(start, end, view.primary.ink(view.picked))
            else:
                panel.glow.hide()

    def _link_selection(self):
        """Select the contact of a selected row too, and the first row on it in each other view."""
        view = self.selected
        known = view is not None and self._in_sight(view)
        for probe in self.probe_views:
            site = probe.link.site(view.name, view.picked) if known else None
            for other in (probe, *probe.panels):
                row = site if other is probe else probe.link.row(other, site)
                if other is not view and other.picked != row:
                    self._pick(other, row)


def _plain(label):
    """A label of NumPy as the Python value that it stands for."""
    return label.item() if isinstance(label, np.generic) else label


def _checked_threshold(value):
    """A threshold as a float, or None. Anything else raises ValueError."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"A threshold must be a finite number or None: {value!r}")
    return number


def _check_flag(value, name):
    """Refuse other values, such as a word, that would silently count as True."""
    if not isinstance(value, bool | np.bool_):
        raise TypeError(f"{name} must be True or False, not {value!r}")


def _release(figure):
    """Let the garbage collector have a closed figure, with some 40 MB of buffers and textures.

    fastplotlib lists every graphic until it is deleted. The collector cannot look into its array
    of subplots, which lead back to the figure.
    """
    from pygfx.utils import trackable

    # The collector runs at any moment, in any thread, also while another figure draws. pygfx then
    # notes each attribute that is read as one of the graphic it prepares, which breaks that one.
    with trackable.global_lock:
        noting, trackable.global_context = trackable.global_context, None
        try:
            figure.clear()
            figure._subplots[...] = None
        finally:
            trackable.global_context = noting


def show(
    objects,
    *,
    center=None,
    span=None,
    theme="dark",
    units=None,
    guides=False,
    probes=None,
    layout=None,
    controls=True,
):
    """Open a figure of named Pynapple objects and videos, and return its `Viewer`.

    `objects` maps a name to each of them. An object can bring its settings along, such as
    `viz.Traces(lfp, unit="µV")`. All times are in seconds. The window opens on the first 10 s
    unless you pass a `center` or a `span`.

    `units` maps the names of traces to the units of their values, which are not rescaled.
    `probes` maps the names of frames and unit groups to a `Probe`. It links their rows and is
    a view too. A `layout` arranges the views as in `Viewer.set_layout`. These three win over
    what an object brings along.

    The `theme` is "dark" or "light", and `guides=True` keeps row names, values and
    scale bars on screen, as with `Viewer.guides`.

    For a small figure in an app of your own, `controls=False` leaves out the bar, the rulers,
    the inspector, the menus and all keys. The plots still answer the pointer: a drag, a scroll
    or a click. The app does the rest through the `Viewer` and hears of it with
    `Viewer.on_change`.
    """
    return Viewer(
        objects,
        center=center,
        span=span,
        theme=theme,
        units=units,
        guides=guides,
        probes=probes,
        layout=layout,
        controls=controls,
    )


def run():
    """Keep the figures open until you close the last one. Call it once, at the end of a script.

    A notebook needs no call.
    """
    import fastplotlib as fpl

    fpl.loop.run()
