"""Public viewer API, layer placement and presentation on the render thread."""

import logging
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from time import perf_counter
from weakref import finalize

import numpy as np

from . import code
from .clock import Clock
from .data.adapters import StateReader, Track, neighbor
from .data.inputs import Input
from .data.loader import WindowLoader, describe_error
from .data.probe import Probe, ProbeSelection
from .data.reductions import Window
from .data.video import Video
from .layout import (
    EVENTS,
    Shape,
    Tree,
    band_height,
    leaves,
    parse,
    probe_shape,
)
from .style.coloring import AUTOMATIC, EACH, ONE, ROWS, TIME, VALUE, ColorRule
from .style.colormaps import colormap, hex_color
from .style.scales import increasing
from .style.theme import palette
from .views.camera import Camera
from .views.layers import AreaLayer, HeatmapLayer, Marks
from .views.panel import Panel
from .views.probe_view import ORIENTATIONS, ProbeView

logger = logging.getLogger(__name__)

# fastplotlib redraws its ImGui figures on every tick, even when nothing has changed.
FPS = 60.0  # its own cap, used while anything moves
IDLE_FPS = 20.0  # once the clock, the loader and the user have rested for a second
COVERED_FPS = 4.0  # tries to draw while the window is covered or the display sleeps
INPUT = "pointer_move", "pointer_down", "wheel", "key_down", "char", "resize"  # end a rest
FEW_STATES = 12  # more shares of one than this are an image, because their areas get too thin
SOURCES = {
    "trace": "a Tsd or TsdFrame",
    "events": "a Ts or TsGroup",
    "intervals": "an IntervalSet",
}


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
    ):
        if not isinstance(objects, Mapping) or not objects:
            raise TypeError("Pass a nonempty mapping of names to Pynapple objects or videos")
        # A loaded NWB file builds each object when it is read by name, not through items().
        objects = {name: objects[name] for name in objects}
        self.keys = {str(name): name for name in objects}  # as the session has them
        if len(self.keys) < len(objects):
            raise ValueError("Two names are the same as text, such as 1 and '1'. Rename one")
        # An input with settings stands for its data from here on. They are applied at the end.
        inputs = {k: v for k, v in objects.items() if isinstance(v, Input)}
        self.inputs = {str(name): given for name, given in inputs.items()}
        objects |= {name: given.data for name, given in inputs.items()}
        videos = {k: v for k, v in objects.items() if isinstance(v, Video)}
        self.tracks = [Track(k, v) for k, v in objects.items() if k not in videos]
        # Validate every join before allocating a figure or a worker.
        self._bind_probes(probes, inputs)
        names = [*map(str, objects), *(probe.name for probe in self._probes)]
        for probe in self._probes:
            if names.count(probe.name) > 1:
                raise ValueError(
                    f"A probe is a view with a name of its own, but {probe.name!r} is taken"
                )
        if layout is not None:
            parse(layout, names)
        self._units = {t.name: t.unit for t in self.tracks if t.kind == "trace"}
        own = {k: v.unit for k, v in inputs.items() if v.unit is not None}
        for name, unit in (own | dict(units or {})).items():
            if str(name) not in self._units or not isinstance(unit, str):
                raise ValueError(
                    f"units must map names of traces to unit labels, not {name!r} to {unit!r}"
                )
            self._units[str(name)] = unit
        # A state has one color, in its stack and as the label of an interval or unit.
        for stack in self.tracks:
            few = stack.shares and len(stack.labels) <= FEW_STATES
            if few and all(isinstance(name, str) for name in stack.labels):
                for track in self.tracks:
                    track.share_labels(stack.labels)
        self._theme = theme
        self.palette = palette(theme)
        _check_guides(guides)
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
        self._clock = Clock(self.start, self.stop, center, span)
        # Panels to fit once the window has loaded: True for all of it, False for the range.
        self._fits = {}
        self._fault = None  # an unexpected error while drawing
        self._reported = set()  # unexpected errors that are already in the log
        self._closed = False
        self._touched = self._drawn = perf_counter()  # the last input or change, the last draw
        self._fps = FPS
        self._stalled = False  # whether an error has stopped the reads until the next seek

        # Import imgui-bundle before fastplotlib to select a single GLFW on macOS.
        from .interface.controls import Controls
        from .views.turntable import Turntable

        # isort: split
        import fastplotlib as fpl

        self.figure = fpl.Figure(
            rects=[(0, 0, 1, 1)] * len(names),
            size=(1280, 800),
            controllers=[Turntable() for _ in names],
        )
        self.figure.canvas.set_title("viz  |  " + "  /  ".join(map(str, objects)))
        self.figure.remove_imgui_right_click()
        self._make_views(videos)
        self.guides = guides
        self.selected = None  # the view with a selected row, interval, event or body part
        self._range = None
        self._focused = None  # the view that was clicked last
        self.layout = Tree({name: self._shape(view) for name, view in self.views.items()})
        self.loader = WindowLoader(videos)
        self.controls = Controls(self)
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
        # Each frame asks for the next one, so the first that the system cancels would be the
        # last. Try again until the window can be seen.
        self.figure.canvas.set_update_mode("ondemand", min_fps=COVERED_FPS)
        self.figure.show(autoscale=False, axes_visible=False)

    def _bind_probes(self, probes, inputs):
        """Join the rows of each named input to a probe, which several inputs can share."""
        if not isinstance(probes, Mapping | None):
            raise TypeError("probes must map input names to Probe objects")
        own = {k: v.probe for k, v in inputs.items() if v.probe is not None}
        tracks = {t.name: t for t in self.tracks}
        self._probes = {}  # probe -> what is selected on it
        self._probe_for = {}  # the same by the name of each input
        for name, probe in (own | dict(probes or {})).items():
            name = str(name)
            if name not in tracks or name in self._probe_for:
                raise ValueError(f"Unknown or repeated view {name!r} in probes")
            if not isinstance(probe, Probe):
                raise TypeError("probes must map input names to Probe objects")
            if probe not in self._probes:
                self._probes[probe] = ProbeSelection(probe, len(self._probes) + 1)
            link = self._probes[probe]
            link.bind(tracks[name])
            self._probe_for[name] = link

    def _make_views(self, videos):
        """Make a view of each video, other input and probe, as viz draws them by itself."""
        subplots = iter(self.figure)
        self.cameras = {
            k: Camera(next(subplots), k, video, self.palette) for k, video in videos.items()
        }
        self.intervals = [t for t in self.tracks if t.kind == "intervals"]
        # Interval sets without labels start in different colors: the last one of the palette,
        # then those after the labels.
        labels = max((len(t.groups.names) for t in self.intervals if t.groups), default=0)
        plain_first = sorted(self.intervals, key=lambda t: t.groups is not None)
        slots = {t.name: labels + i if i else 0 for i, t in enumerate(plain_first)}
        self.panels = [
            Panel(
                next(subplots),
                t,
                self.palette,
                self._units.get(t.name, ""),
                slots.get(t.name, 0),
                self._probe_for.get(t.name),
            )
            for t in self.tracks
        ]
        self.probe_views = [
            ProbeView(
                next(subplots),
                link,
                [p for p in self.panels if self._probe_for.get(p.name) is link],
                self.palette,
            )
            for link in self._probes.values()
        ]
        views = *self.cameras.values(), *self.panels, *self.probe_views
        self.views = {view.name: view for view in views}
        for panel in self.panels:
            if panel.track.shares:
                few = panel.states and len(panel.labels) <= FEW_STATES
                panel.set_cells(AreaLayer if few else HeatmapLayer, panel.columns, "mean")
        # Only one interval set shades the others by itself. The tints of two could not be told
        # apart.
        if self.intervals:
            self.views[self.intervals[0].name].shades = True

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
        _check_guides(visible)
        for view in self.views.values():
            view.guides = visible and view.has_guides

    def show_guides(self, name, visible=True):
        """Keep the row names, values and scale bar of one view on screen, or stop with False."""
        view = self._view(name)
        if not view.has_guides:
            raise ValueError(f"{view.name} has no rows or values to name")
        view.guides = bool(visible)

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
        for name, look in plan.looks.items():
            if issue := self._look_issue(self.views[name], look):
                raise ValueError(issue)
        for name, tops in plan.over.items():
            look, fitting = plan.looks.get(name), []
            for top in tops:
                view, source = self.views[name], self.views[top]
                _, issue = self._layer_option(view, source, look=look, beside=fitting)
                if issue is None:
                    fitting.append(top)
                elif not again:
                    raise ValueError(f"{top} cannot lie on top of {name}. {issue}")
            plan.over[name] = fitting
        return plan

    def _look_issue(self, view, look):
        """Why a view cannot be drawn this way, or None."""
        if view not in self.panels or view.track.kind != "trace":
            return f"{view.name} has only one look. Leave out {look!r}"
        if look != "traces" and not view.track.is_frame:
            return f"{view.name} needs to be a TsdFrame for the look {look!r}"
        if look == "areas" and not view.track.shares:
            return view.track.shares_issue
        if look == "path" and len(view.track.state_columns) < 2:
            return f"{view.name} needs two columns with different names for a path"
        return None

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
        elif look == "image":
            self._set_cells(HeatmapLayer, view, view.columns, view.statistic)
        elif look == "areas":
            self._set_cells(AreaLayer, view, view.columns, "mean")
        elif view.state is None:
            self.set_state_space(view.name, **view.path_choice)

    def _shape(self, view):
        """What the layout needs to know about a view as it looks now."""
        if view in self.probe_views:
            shanks, follows = len(view.link.probe.shanks), tuple(view.link.contacts)
            units = any(panel.track.is_group for panel in view.panels)
            return probe_shape(shanks, follows, view.orientation, units)
        if view not in self.panels or view.state is not None:
            return Shape("picture")
        if view.track.kind == "intervals":
            return Shape("time", height=band_height(view.lanes))
        alone = view.track.kind == "events" and not view.track.is_group
        return Shape("time", height=EVENTS if alone else None)

    def _arrange(self):
        """Place the views in the pixels that the bar and the inspector leave.

        `placed` has the rectangles of the views, of the ruler below the last time view of each
        column and of the borders.
        """
        self.layout.follow({name: self._shape(view) for name, view in self.views.items()})
        size = tuple(map(int, self.figure.get_pygfx_render_area()[2:]))
        if size != self.layout.size:
            self.figure._fpl_reset_layout()  # or the frames refuse what the old canvas lacked
        placed = self.layout.rects(*size)
        # A window that is nearly closed has no room for some. fastplotlib takes sizes up to one
        # for shares of the canvas.
        views = {name: rect for name, rect in placed.views.items() if min(rect[2:]) > 1}
        self.placed = placed._replace(views=views)
        for name, view in self.views.items():
            if (name in views) != view.visible:
                view.set_visible(name in views)
        for name, rect in views.items():
            foot = placed.rulers[name][3] if name in placed.rulers else 0
            self.views[name].place_at(rect, foot)
        shown = [self.views[name] for name in views]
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

        With visible=False the tint is gone, and also while their own view is hidden. At first
        only the first IntervalSet has one.
        """
        self._panel(name, "intervals").shades = bool(visible)
        self._tint()
        self._present()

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

    def _layer_option(self, panel, source, *, look=None, beside=None):
        """Resolve the placement kind or explain why the source cannot be placed.

        A layout asks for the `look` that the panel is going to have, by its word, and for the
        names of what will lie on it by then.
        """
        look = look or panel.view_type.lower()
        if panel not in self.panels or look == "path":
            return None, "Choose a time view"
        if source not in self.panels:
            return None, f"{source.type_name} needs its own view"
        track = source.track
        if track.kind == "intervals":
            return "bands", None
        if track.kind != "trace":
            return None, "Choose a single trace or interval bands"
        unit = self._units.get(track.name)
        single = len(track.labels) == 1
        if look == "image":
            axis = panel.image_axis
            if axis and single:
                if unit and axis.unit and unit != axis.unit:
                    return None, f"{panel.name} lies on a scale in {axis.unit}"
                return "trace", None
            if single and any(panel.column_scales(panel.columns)):
                return None, f"The rows of {panel.name} have to lie on a scale for a trace"
        if look in ("image", "areas"):
            return None, f"{look.capitalize()} view accepts interval bands"
        if single and panel.track.is_group:
            return "trace", None  # with a scale of its own
        if not single or panel.track.kind != "trace" or len(panel.track.labels) != 1:
            return None, "Both views must contain a single trace"
        names = panel.name, *(panel.layers if beside is None else beside)
        given = next(filter(None, map(self._units.get, names)), None)
        if given and unit and given != unit:
            return None, f"Incompatible units ({given} and {unit}). Use separate views"
        return "trace", None

    def add_layer(self, name, *, source):
        """Draw the single trace or the intervals called `source` on top of the time view `name`.

        `source` keeps a view of its own. A layer that is there already stays as it is.
        """
        dest, src = self._view(name), self._view(source)
        kind, issue = self._layer_option(dest, src)
        if issue:
            raise ValueError(issue)
        track = src.track
        if track.name in dest.layers:
            return
        if kind == "bands":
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
        if view.look == "image" or track.kind == "trace" and not track.is_frame:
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

    def inspect(self, name=None):
        """Open the inspector for an input by name. Without a name close it."""
        if name is None:
            self.controls.inspector.close()
            return
        view = self._view(name)
        if not self._has_plot(view):
            raise ValueError(f"Show {view.name} before you inspect it")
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

    def _pick(self, view, index):
        view.picked = index
        for layer in self._layers(view):
            if layer.fades:
                layer.recolor()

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

    def group_intervals(self, name, field=None, *, separate=False, named=True):
        """Label the intervals by a metadata field. With only a name they lose their labels.

        With separate=True each label has a row of its own. With named=False the texts or
        numbers on the intervals are left out.
        """
        if separate and field is None:
            raise ValueError("Name the field whose labels get rows of their own")
        panel = self._panel(name, "intervals")
        track = panel.track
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
        track = self._panel(name, "intervals").track
        low = 0.0 if shortest is None else float(shortest)
        high = math.inf if longest is None else float(longest)
        if not 0 <= low <= high:
            raise ValueError("The shortest length must not be above the longest or below zero")
        lengths = (low, high) if low > 0 or high < math.inf else None
        if track.lengths != lengths:
            track.show_lengths(lengths)
            self._relayout()

    def show_pose(self, name, *, points=True, links=True):
        """Show or hide the body parts of a video and the links between them."""
        view = self._view(name)
        if view.look != "points" or view.points is None:
            raise ValueError(f"{view.name} has no body parts")
        view.show_points, view.show_connections = bool(points), bool(links)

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
        changed = panel.set_rows(indices)
        if changed:
            self._detach_probe(panel)
        self._present(refresh=changed)  # a line also comes back with the scale of its image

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
        keep the rows that they have.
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
        if orientation not in ORIENTATIONS:
            raise ValueError(f"The orientation is one of {', '.join(map(repr, ORIENTATIONS))}")
        self.views[self._linked(probe).probe.name].orientation = orientation
        self._relayout()

    def _select_probe(self, link, selected, step, targets):
        link.select(selected, step, targets)
        for name in targets:
            self.views[name].set_rows(link.source_rows(name))
        view = self.selected
        linked = view is not None and view.name in targets | {link.probe.name}
        if linked and not view.shows(view.picked):
            self._select()
        self._present()

    def set_heatmap(self, name, *, statistic="mean", columns=None, scale=None):
        """Draw a TsdFrame as an image of time by column. Its intervals and row order stay.

        Samples that share a pixel show their "mean", or as "rms" their root mean square.
        `columns` are the labels to show, by default the present ones. The colors fit the first
        window with finite values, unless `set_color` gives them limits.

        With scale=True the columns lie along a scale, such as frequencies, with the highest on
        top. Their labels must be numbers in even steps. viz does that by itself for a
        probability over one variable, unless scale is False.
        """
        if statistic not in ("mean", "rms"):
            raise ValueError("Image statistic must be 'mean' or 'rms'")
        dest, indices = self._cells(name, columns)
        if scale and not any(dest.column_scales(indices)):
            raise ValueError(f"The columns of {dest.name} are not even steps along a scale")
        dest.scaled = scale
        self._set_cells(HeatmapLayer, dest, indices, statistic)

    def set_areas(self, name, *, columns=None):
        """Stack the columns of a TsdFrame of floats that add up to one, such as states."""
        dest, indices = self._cells(name, columns)
        if not dest.track.shares:
            raise ValueError(dest.track.shares_issue)
        self._set_cells(AreaLayer, dest, indices, "mean")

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

    def _set_cells(self, layer_type, dest, indices, statistic):
        if type(dest.primary) is layer_type and dest.primary.statistic == statistic:
            self._select_columns(dest, indices)
            return
        if dest.set_cells(layer_type, indices, statistic):
            self._detach_probe(dest)
        self._relayout()

    def set_scale(self, name, mode="shared", *, locked=False, limits=None, gain=None):
        """Set the range of values that the rows of traces fill.

        The `mode` is "shared" for one range, or "independent" to fit each row for itself.
        `limits` are a fixed (low, high) range for all rows. With locked=True the present range
        holds. Without either one the range follows the data again. A `gain` of 2 draws the
        traces twice as high as the range does. It stays between 1/32 and 32.
        """
        dest = self._panel(name, "trace")
        if dest.primary.fills:
            raise ValueError("Traces have this range. Use set_color for the limits of an image")
        if gain is not None and not 0 < gain < math.inf:
            raise ValueError("The gain must be positive and finite")
        dest.set_scale(mode, bool(locked), limits)
        if gain is not None:
            dest.set_gain(gain)

    def refit(self, name):
        """Fit a video or path, the traces or the colors of an image to what is visible.

        This drops limits, a lock and a gain that were set before.
        """
        view = self._view(name)
        if not view.fits:
            raise ValueError(f"{view.name} has no range to fit")
        if view not in self.panels:
            view.reset()  # a video
            return
        view.refit()
        self._repaint(view)
        if self.loader.busy or self.loader.loaded != self._window:
            self._fits[view] = True  # again when the last samples have arrived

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

    def _present(self, refresh=True):
        # Drop results for views that changed, including late completions.
        configured = {key for p in self.panels for key in p.readers(enabled_only=False)}
        loader = self.loader
        loader.retain(configured)
        for panel in self.panels:
            panel.present(loader.results, loader.failures, refresh)

    def _relayout(self):
        self._arrange()
        self._tint()
        self._touched = perf_counter()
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

    @property
    def loop(self):
        """The (start, end) session times that playback repeats, or None."""
        return self._clock.loop

    @loop.setter
    def loop(self, bounds):
        self._clock.loop = bounds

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
        self._touched = perf_counter()

    def _on_close(self, event):
        if self._closed:
            return
        self._closed = True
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
            for panel in self.panels:
                if panel.fits and panel not in self._fits:
                    self._fits[panel] = False  # only the range
                    # One that is locked by now holds. A later lock takes the new range.
                    panel.scale.given = panel.scale.locked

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

    def reset(self):
        """Pause, clear the loop, restore the window and refit all views. The cursor stays.

        The timeline shows the whole session again.

        The window is the one that the figure opened with, or as long a one around a cursor
        outside of it. Ticks get back their automatic height. `back` returns to the window from
        before.
        """
        self._clock.reset()
        self._after_seek()
        self.controls.timeline.show_all()
        for view in (*self.panels, *self.cameras.values()):
            self._reset_view(view)

    def _reset_view(self, view):
        """Take back what scrolling and dragging changed in one view. Time belongs to all."""
        if view.marks.height != 1:
            self._set_marks(view, height=1.0)
        if view.fits:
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
        except Exception as exc:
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
        # A read of another window that still runs would widen the ranges again.
        if self._fits and not loader.busy and loader.loaded == self._window:
            fits, self._fits = self._fits, {}
            for panel, everything in fits.items():
                if everything:  # but limits that were set in the meantime hold
                    panel.fit()
                    self._repaint(panel)
                else:
                    panel.refit_range()
        view = self.selected
        unit = view in self.time_panels and view.track.is_group and view.picked_row is not None
        for panel in self.spatial_panels:
            panel.state.follow(view if unit else None, loader.results)
        # Sample playback only after the previous window has finished.
        if not loader.busy and not self._stalled:
            self._read()
        self._sync_views()
        # Draw less often while idle. The first frame after a rest is up to 50 ms late.
        busy = self.playing or loader.busy or perf_counter() - self._touched < 1
        fps = FPS if busy else IDLE_FPS
        if fps != self._fps:
            self._fps = fps
            self.figure.canvas.set_update_mode("ondemand", max_fps=fps)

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


def _check_guides(visible):
    """Refuse other values, such as a word, that would silently count as True."""
    if not isinstance(visible, bool | np.bool_):
        raise TypeError(f"guides must be True or False, not {visible!r}")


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
    )


def run():
    """Keep the figures open until you close the last one. Call it once, at the end of a script.

    A notebook needs no call.
    """
    import fastplotlib as fpl

    fpl.loop.run()
