"""Views over time, paths and videos, each with its place, its layers and what is picked."""

import math
from time import perf_counter
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from imgui_bundle import imgui

from . import overlays
from .adapters import PathSpikes
from .coloring import AUTOMATIC, EACH, ONE, TIME, VALUE, Paint, ValueColors, check_paint
from .colormaps import colormap
from .fields import first_fields
from .layers import (
    AreaLayer,
    BandLayer,
    EventLayer,
    HeatmapLayer,
    Marks,
    TintLayer,
    TraceLayer,
    tint,
    upload,
)
from .scales import (
    TURNS,
    TraceScale,
    column_axis,
    field_axis,
    increasing,
    within,
)
from .theme import PALETTES, u32, veil

HEAD, FOOT = 28, 4  # pixels that rows leave free for the name of their view, and below
LOW = 100  # a lower view cannot spare them
REACH = 6  # pixels from an event or the end of an interval within which it is meant
GRACE = 0.4  # seconds a view may trail the cursor before it is marked, as in Rerun


def configure(subplot):
    subplot.toolbar = False
    # fastplotlib's own hover box reports vertices relative to the window, not session time.
    subplot.tooltip.enabled = False
    # Zero-width docks can still receive the pointer at an edge or on a dragged divider.
    for dock in subplot.docks.values():
        dock.tooltip.enabled = dock.controller.enabled = False
    subplot.title = ""
    subplot.title.font_size = 1
    subplot.frame.resize_handle.visible = False
    # The viewer owns the layout. Don't highlight or move the frame on pointer input.
    subplot.frame.plane.material.pick_write = False
    # The plot fills its frame, also the pixel of the empty title.
    subplot.frame.spacing.update(
        x0=0, sides=0, title_flanks=-1, resize_handle_space=0, bottom=-1
    )
    subplot.frame.reset_viewport()


class View:
    """A named subplot. The viewer places the visible ones and skips the rest."""

    areas = heatmap = None
    fits = False  # whether a range, colors or a camera can follow the data
    tabled = True  # whether the inspector lists the rows
    line_end = 0  # where the plate of the name line ended in the last draw
    late = False  # whether it has trailed the cursor for a while without an error
    columns = None  # source positions of the rows on show, if some can be hidden
    fields = color_fields = MappingProxyType({})  # what is known about each row, by name

    def __init__(self, subplot, name, type_name, colors):
        configure(subplot)
        self.subplot = subplot
        self.name = str(name)
        self.type_name = type_name  # the source type stays fixed across view changes
        self.visible = True
        self.marks = Marks()
        self.rules = {}  # what the user chose for the colors of each look
        self.preview = None  # a look and its rule while a list only points at one
        self.picked = None  # source position of the selected row, interval, event or body part
        self.chosen_fields = None  # the ones to show, None leaves them to viz
        self.set_theme(colors)

    @property
    def view_type(self):
        return self.type_name

    @property
    def told(self):
        """What is picked, or None as long as it is left out of the plot."""
        return self.picked if self.picked is not None and self.shows(self.picked) else None

    @property
    def shown_fields(self):
        """Names of the few fields that the inspector lists."""
        if self.chosen_fields is None:
            return self._usual_fields()
        # What is known at the moment depends on the look.
        known = self.fields.keys() | set(self.live_fields)
        return [name for name in self.chosen_fields if name in known]

    @property
    def chosen(self):
        """The color choice of the present look, whatever a list previews."""
        return self.rules.get(self.look, AUTOMATIC)

    def rule(self, look):
        """The color choice for "rows", "image", "path" or the "points" of a video."""
        if self.preview is not None and self.preview[0] == look:
            return self.preview[1]
        return self.rules.get(look, AUTOMATIC)

    def set_theme(self, colors):
        self.colors = colors
        self.subplot.frame.plane.material.color = colors.surface
        self.subplot.background_color = (colors.surface,)

    def resize(self):
        """Follow the marks, if the view has any."""

    def set_visible(self, visible):
        self.visible = visible
        self.subplot.scene.visible = self.subplot.frame.plane.visible = visible

    def place_at(self, rect, foot):
        """Take these pixels of the canvas and leave a foot of plain surface below them."""
        x, y, width, height = rect
        frame, rect, foot = self.subplot.frame, (x, y, width, height + foot), foot - 1
        if frame.spacing["bottom"] != foot or tuple(frame.rect) != rect:
            frame.spacing["bottom"] = foot
            frame.rect = rect

    def show_problem(self, draw, text, waiting):
        """Say why a read failed, below the name and legend or beside the name in a slim row."""
        left, top, width, height = self.subplot.viewport.rect
        slim = height < 56  # too low for two lines below the name
        corner = overlays.corner(self)
        side = self.line_end - left + 14 if slim else corner[0] - left
        wrap = max(40, width - 2 * side)
        size = imgui.calc_text_size(text, wrap_width=wrap)
        x = max(corner[0], left + (width - size.x) / 2)
        y = max(corner[1] if slim else top + 28, top + (height - size.y) / 2)
        if waiting > GRACE:
            text += "\nTrying again…"  # below, so that the message stays where it is
            size = imgui.calc_text_size(text, wrap_width=wrap)
        draw.push_clip_rect((left, top), (left + width, top + height))
        overlays.plate(draw, x, y, size, self.colors)
        overlays.wrapped_text(draw, (x, y), self.colors.error, text, wrap)
        draw.pop_clip_rect()


class StateSpace:
    """A fixed reference, a moving path and a cursor in one spatial camera."""

    def __init__(self, panel):
        self.panel = panel
        self.subplot = panel.subplot
        self._time_camera = self.subplot.camera.get_state()
        self.reader = None
        self.data = self.cloud = None
        self.current = None  # original (time, x, y) of the sample at the cursor
        self.ends = None  # what the trace behind the colors of a trail spans in the window
        self._late = False  # whether the path on screen belongs to an earlier choice
        self.paints = {}  # the colors of each source, with the limits that fit it
        initial = np.zeros((2, 2), dtype=np.float32)
        self.reference = self.subplot.add_scatter(initial, mode="simple", sizes=1.4)
        self.graphic = self.subplot.add_line(initial)
        # Single samples between gaps have no line segment of their own.
        self.samples = self.subplot.add_scatter(initial, mode="simple")
        self.unit = self._places = None  # the reader of a selected unit, and what it has read
        self.spikes = self.subplot.add_scatter(initial, mode="simple", sizes=6)
        self.marker = self.subplot.add_scatter(initial, sizes=13, edge_width=2)
        self.graphics = self.reference, self.graphic, self.samples, self.spikes, self.marker
        for i, graphic in enumerate(self.graphics):
            graphic.visible = False
            graphic.world_object.render_order = i
            graphic.world_object.material.aa = True
        self.resize()
        self.set_theme(panel.colors)

    def resize(self):
        marks = self.panel.marks
        self.graphic.thickness, self.samples.sizes = 2.2 * marks.width, 3 * marks.width
        self.graphic.alpha = self.samples.alpha = marks.opacity

    def configure(self, reader, equal_aspect):
        # Changing the trail or its color alone should preserve the user's camera and the path.
        same = self.reader is not None and self.reader.indices == reader.indices
        self._late = same and (self._late or reader.read_key != self.reader.read_key)
        if (
            not same
            or self.reader.reference_key != reader.reference_key
            or self.subplot.camera.maintain_aspect != equal_aspect
        ):
            self._fit_pending = True
        self.reader = reader
        self.subplot.camera.maintain_aspect = equal_aspect

    def readers(self):
        reads = self.reader.readers()
        if self._fit_pending and self.reader.around:
            reads[self.reader.around.read_key] = self.reader.around.read
        if self.unit is not None:
            reads[self.unit.read_key] = self.unit.read
        return reads

    def follow(self, raster, results):
        """Put the spikes of the selected unit of this raster on the path, in its color.

        In a still window they can have been read before, and then nothing else presents them.
        """
        unit = raster and PathSpikes(self.reader, raster.track, raster.picked)
        if unit != self.unit:
            self.unit = unit
            self._show_spikes(unit and results.get(unit.read_key))
        if raster is not None:
            color = tuple(raster.primary.row_colors()[raster.picked].tolist())
            if self.spikes.colors != color:
                self.spikes.colors = color

    def _show_spikes(self, places):
        if places is not self._places:
            self._places = places
            upload(self.spikes, () if places is None else places)

    def recolor(self, reader):
        """Follow a new choice. The path stays while the values behind its colors load."""
        self._late |= reader is not self.reader
        self.reader = reader
        self.repaint()

    @property
    def options(self):
        x, y = self.reader.columns
        return {
            "x": x,
            "y": y,
            "trail": self.reader.trail,
            "reference": self.reader.reference,
            "equal_aspect": self.subplot.camera.maintain_aspect,
        }

    def set_theme(self, colors):
        self.reference.colors = colors.path
        self.marker.colors = colors.accent
        self.marker.edge_colors = colors.on_accent
        self.repaint()

    def repaint(self):
        """The path can follow the time or another trace, whatever the traces follow."""
        panel = self.panel
        colors, rule, by = panel.colors, panel.rule("path"), panel.follows("path")
        if by == ONE:
            self.paint = Paint(rule, by, 1, colors.trace, colors)
        else:
            if by not in self.paints:
                self.paints[by] = ValueColors(*panel.shade_kind, by=by)
            self.paint = self.paints[by]
            # From the oldest point to the newest.
            limits = (0.0, 1.0) if by == TIME else rule.limits.get(by)
            self.paint.choose(colors, rule.maps.get(by), limits, clear=True)
        self._recolor()

    def _recolor(self):
        color = self.paint.color
        if color is None:
            data, by = self.data, self.paint.by
            shade = data and (data.ages if by == TIME else data.shade)
            if shade is None or self._late:
                return  # the values to show are still on their way
            spans = [span for span in (data.span, self.ends) if span is not None]
            if spans:
                lows, highs = zip(*spans)
                self.paint.fit((min(lows), max(highs)))
            color = self.paint.at(shade)
        for graphic in (self.graphic, self.samples):
            tint(graphic, color)

    def remove(self):
        self.subplot.controller.enabled = False
        self.subplot.camera.set_state(self._time_camera)
        for graphic in self.graphics:
            self.subplot.delete_graphic(graphic)

    def present(self, results, patient=False):
        """Draw what has loaded. A patient path stays until the one of a new choice has."""
        cloud = results.get(self.reader.reference_key)
        data = results.get(self.reader.read_key)
        if cloud is not self.cloud:
            self.cloud = cloud
            upload(self.reference, cloud.xy if cloud is not None else ())
        ends = results.get(self.reader.ends_key)
        changed, self.ends = ends != self.ends, ends
        waits = data is None and self._late and patient
        if data is not self.data and not waits:
            self.data = data
            self._late = False
            xy = data.xy if data is not None else ()
            upload(self.graphic, xy)
            upload(self.samples, xy)
            changed = True
        if changed and self.paint.color is None:
            self._recolor()
        self._show_spikes(self.unit and results.get(self.unit.read_key))
        # The point depends on the cursor alone. It moves without another upload of the path.
        current = results.get(self.reader.point_key)
        if current is not self.current:
            self.current = current
            upload(self.marker, [current[1:]] if current is not None else ())
        if self._fit_pending and data is not None:
            around = self.reader.around
            self.refit(around and results.get(around.read_key))

    def refit(self, around=None):
        """Fit once, waiting for the first finite pair if the window is empty.

        Without a reference the camera holds the path of the whole window. The point at the end
        of a short trail would soon leave a closer view.
        """
        self._fit_pending = True
        if self.reader.reference is not None and self.cloud is None:
            return
        if self.reader.around and around is None:
            return
        parts = self.cloud, self.data, around
        bounds = [part.bounds for part in parts if part is not None and part.bounds]
        if self.current is not None:
            bounds.append((self.current[1:],) * 2)
        if not bounds:
            return
        low = np.minimum.reduce([b[0] for b in bounds], dtype=float)
        high = np.maximum.reduce([b[1] for b in bounds], dtype=float)
        x, y = (low + high) / 2
        # Clear of the name line above, and as much on the other sides.
        room = self.subplot.viewport.rect[2:]
        pad = 34 if min(room) >= 220 else 14
        width, height = (high - low) / [1 - 2 * pad / max(size, 4 * pad) for size in room]
        # Cancel any remaining pan/zoom motion before applying the fit.
        with self.subplot.controller.pause():
            self.subplot.camera.set_state(
                {
                    "x": x,
                    "y": y,
                    "width": width or height or 1,
                    "height": height or width or 1,
                    "zoom": 1,
                }
            )
        self._fit_pending = False

    def hover_at(self, x, y):
        """The drawn sample within 14 px of a place on the canvas, on the path or else around it."""
        for part in (self.data, self.cloud):
            if part is None or not part.bounds:
                continue
            every = max(1, len(part.xy) // 100_000)  # so that a long session stays quick
            points = overlays.on_screen(self.subplot, part.xy[::every])
            away = np.hypot(points[:, 0] - x, points[:, 1] - y)
            i = int(np.where(np.isfinite(away), away, np.inf).argmin())
            if away[i] <= 14:
                t = float(part.times[i * every])
                return Hover(t, None, tuple(part.xy[i * every].tolist()), snap=t)
        return Hover(None, None)

    @property
    def suffix(self):
        """The unit after the values of both axes, if one was given."""
        panel = self.panel
        return f" {panel.unit}" if panel.unit and not panel.track.shares else ""

    def overlay(self, hover, waiting, problem, axes):
        draw = imgui.get_background_draw_list()
        if axes:
            overlays.box(draw, self.panel)
        self.panel.show_status(draw, waiting, problem)
        if hover is not None and hover.cell is not None:
            left, top, width, height = self.subplot.viewport.rect
            colors, (point,) = self.panel.colors, overlays.on_screen(self.subplot, [hover.cell])
            draw.push_clip_rect((left, top), (left + width, top + height))
            overlays.marker(draw, tuple(point), colors.bright, colors.surface)
            draw.pop_clip_rect()


class Hover(NamedTuple):
    """What lies under the pointer in one draw, and where a click there goes."""

    time: float | None  # None over a picture, except at a sample of a path
    row: int | None  # as displayed
    cell: tuple | None = None  # indices of an image or areas, or x and y of a path
    item: int | None = None  # source position of the row, event, interval or body part
    snap: float | None = None  # exact time of a spike, an event, an end or a sample


class Panel(View):
    """Keep source identities and placements when changing views."""

    def __init__(self, subplot, track, colors, unit, slot, link=None):
        self.track = track
        self.link = link  # the selection on the probe that its rows belong to
        self.labels = track.labels
        self.order = track.row_order(None)
        self.columns = track.column_indices(None) if track.is_frame else None
        self.column_set = frozenset(self.columns or ())
        self.data_order = self.order
        self.positions = None
        self.sort_field = None
        self.descending = None  # whether the highest is on top. None leaves it to viz
        self.unit = unit  # of the values, or of the scale that shares of one are spread along
        # A unit that the plot takes over from a layer says nothing about its own values.
        self.turn = None if track.shares else TURNS.get(unit)
        # Shares of a few states, and not of the steps along a scale.
        self.states = track.shares and column_axis(track.labels, unit) is None
        self.scaled = None  # whether rows lie on their scale. None leaves it to viz
        self.axis = self.scale_option = None  # the scale in use, and the one that could be
        self.scale = TraceScale()
        self.values = ValueColors(*self.value_kind)  # for a single trace, wherever it is drawn
        self.shade_kind = None, None  # the same for the trace that colors a path
        self.layers = {}
        self.tints = {}  # intervals of other views, behind the data
        self.shades = False  # whether these intervals tint the other time views
        self.state = None
        self.path_options = {}
        self.statistic = "mean"  # of the next image
        self._limits = {}  # color limits of the statistic that is not on show
        self.named = True  # whether intervals show their labels, in every plot of intervals
        self.selected = None
        self._fitted = []
        # Pynapple reads the units of a file into a private subclass of TsGroup.
        names = (cls.__name__ for cls in type(track.source).__mro__)
        public = next(name for name in names if not name.startswith("_"))
        super().__init__(subplot, track.name, public, colors)
        subplot.controller.enabled = False
        subplot.camera.maintain_aspect = False
        self._original = self.place(track, slot, self)

    @property
    def probe_color(self):
        """The color of its probe, which its rows have until they follow something, or None."""
        return self.link and self.colors.probes[(self.link.number - 1) % 4]

    @property
    def value_unit(self):
        """Use a display fallback without making unknown units constrain overlays."""
        return "" if self.track.shares else self.unit or "a.u."

    @property
    def value_kind(self):
        """What kind of value the color maps get, and the full turn of an angle."""
        if self.track.shares:
            return "density", None
        return ("angle" if self.turn else None), self.turn

    @property
    def look(self):
        """The part of the view that has its own choice of colors."""
        return "path" if self.state else "image" if self.heatmap else "rows"

    def follows(self, look, rule=None):
        """What the colors of a look follow: a word, a field or the trace along a path."""
        if (by := (rule or self.rule(look)).by) is not None:
            return by
        if look == "image":
            return VALUE
        if look == "rows":
            if self.track.groups is not None:
                return self.track.groups.name
            if self.areas or self.states:
                return EACH
        return ONE

    def row_paint(self, base, colors, rule=None):
        """The color of every row or interval, or of the values along a single trace."""
        rule = rule or self.rule("rows")
        by = self.follows("rows", rule)
        field = self.track.fields.get(by)
        if by == VALUE and field is None:
            self.values.choose(colors, rule.maps.get(by), rule.limits.get(by), clear=True)
            return self.values
        count = len(self.track.labels)
        if self.track.kind == "intervals":
            count = len(self.track.source)
        return Paint(rule, by, count, base, colors, field)

    def color_key(self, key, by, chosen):
        """Where a color of its own belongs: at a row, or at a label of the field `by`."""
        field = self.track.fields.get(by)
        if (
            self.look == "rows"
            and field is not None
            and (chosen or self.track.kind == "intervals")
        ):
            return by, field.code_for(key)
        if self.track.groups is not None:
            label = self.track.groups.name
            raise ValueError(
                f"The labels of {self.name} have no colors now. Pass by={label!r} as well"
            )
        if self.look != "rows" or not (self.track.is_frame or self.track.is_group):
            raise ValueError(f"{self.name} has no rows or labels with a color of their own")
        return None, self.track.position(key)

    def check_colors(self, look, rule, limits):
        """Raise ValueError if this rule, with these new limits, cannot color the rows."""
        if look == "rows":
            paint = self.row_paint(self.colors.stack, self.colors, rule)
            check_paint(paint, rule, limits)

    @property
    def primary(self):
        return self.layers[self.name]

    @property
    def paint(self):
        """The colors of this look in its own plot."""
        return (self.state or self.primary).paint

    @property
    def fields(self):
        return self.track.fields

    @property
    def color_fields(self):
        """The fields that can color the rows of this look, or the intervals."""
        if self.look != "rows" or self.track.kind == "events" and not self.track.is_group:
            return {}
        return {name: field for name, field in self.track.fields.items() if field.plain}

    def _usual_fields(self):
        fields = self.fields
        if self.track.unit:  # already next to every value
            fields = {k: v for k, v in fields.items() if k not in ("unit", "units")}
        return first_fields(fields, [self.follows("rows"), self.sort_field], self.live_fields)

    @property
    def live_fields(self):
        """Facts of the moment: the value of each column at the cursor, and the mean in view."""
        if not self.track.is_frame or self.state is not None:
            return ()
        return ("now", "in view") if self.areas else ("now",)

    def live(self, name, t):
        """One of these facts for every column at its source position, NaN where unknown."""
        facts = np.full(len(self.track.labels), np.nan)
        if name == "now":
            if (values := self.primary.values_at(t)) is not None:
                facts[self.order] = values
        elif (data := self.primary.data) is not None:
            count = data.valid.sum(axis=0)
            total = np.where(data.valid, data.values, 0).sum(axis=0)
            facts[np.sort(self.order)] = np.where(count, total, np.nan) / np.maximum(count, 1)
        return facts

    def write_live(self, value):
        """A value with as many decimals as matter for the range of those in view."""
        data, ends = self.primary.data, None
        if data is not None and not self.areas:
            ends = data.limits if self.heatmap else (data.low, data.high)
        if self.track.shares:  # two decimals, or more if even the highest share is small
            return within(value, min(1.0, 10 * ends[1]) if ends else 1.0)
        return within(value, ends[1] - ends[0]) if ends else f"{value:.3g}"

    @property
    def noun(self):
        """What one row of the input is."""
        if self.track.kind == "intervals":
            return "interval"
        if self.track.kind == "events":
            return "unit" if self.track.is_group else "event"
        if self.track.shares:
            return "state" if self.states else "bin"
        return "column"

    @property
    def count(self):
        """How many columns, units, events or intervals the input has."""
        return len(self.track.labels if self.has_rows else self.track.source)

    def row_name(self, i):
        """The original label or number at a source position."""
        if self.has_rows:
            return self.track.row_names[i]
        return str(self.track.source.index[i] if self.track.kind == "intervals" else i)

    def shows(self, i):
        """Whether the row or interval at this source position was left in the plot."""
        if self.track.kind == "intervals":
            return self.track.interval_visible(i)
        return self.columns is None or i in self.column_set

    @property
    def shown_count(self):
        """How many of them are left in the plot."""
        if self.track.kind == "intervals":
            return len(self.track.starts)
        return self.count if self.columns is None else len(self.columns)

    @property
    def view_type(self):
        if self.state is not None:
            return "Path"
        if self.primary.fills:
            return "Image" if self.heatmap else "Areas"
        return "Traces" if self.track.kind == "trace" else self.track.kind.capitalize()

    @property
    def sizes(self):
        """The marks that this look has."""
        if self.state is not None:
            return "width", "opacity"
        if self.primary.fills:
            return () if self.heatmap else ("opacity",)
        sizes = {
            "trace": ("shape", "width", "opacity"),
            "events": ("height", "width", "opacity"),
            "intervals": ("opacity",),
        }
        return sizes[self.track.kind]

    @property
    def shares_range(self):
        """Whether a line on top has the range and the unit of this plot."""
        return self.track.kind == "trace" and not self.heatmap

    @property
    def fits(self):
        """Whether a range, colors or a camera can follow the data, as with a line on events."""
        lines = any(isinstance(layer, TraceLayer) for layer in self.layers.values())
        return self.track.kind == "trace" or lines

    @property
    def can_adjust_gain(self):
        """A visible line accepts gain even while its first window is loading."""
        if self.state is not None or self.primary.fills or self.track.kind != "trace":
            return False
        return any(isinstance(q, TraceLayer) and q.enabled for q in self.layers.values())

    @property
    def heatmap(self):
        return self.primary if isinstance(self.primary, HeatmapLayer) else None

    @property
    def areas(self):
        primary = self.layers.get(self.name)  # none yet while the first one asks for its colors
        return primary if isinstance(primary, AreaLayer) else None

    def place(self, track, slot, owner):
        """Draw an input here with the colors and sizes of the panel that owns it."""
        kinds = {"events": EventLayer, "trace": TraceLayer, "intervals": BandLayer}
        layer = self.layers[track.name] = kinds[track.kind](self, track, owner, slot)
        return layer

    def detach(self, name):
        self.layers.pop(name).remove()
        if self.selected == name:
            self.selected = None

    def tint(self, owners):
        """Shade the intervals of these views behind the data, and no others."""
        names = {owner.name for owner in owners}
        for name in self.tints.keys() - names:
            self.tints.pop(name).remove()
        for owner in owners:
            if owner.name not in self.tints:
                self.tints[owner.name] = TintLayer(self, owner.track, owner)

    def x(self, t, window):
        """Where a session time lies on the canvas while this plot shows a window."""
        left, _, width, _ = self.subplot.viewport.rect
        return left + width * (0.5 + (t - window.center) / window.span)

    @property
    def time_layers(self):
        """Another line waits over several traces, and over an image without a scale."""
        primary, one = self.primary, self.track.kind == "events" or len(self.track.labels) == 1
        room = self.axis is not None if primary.fills else one
        return tuple(
            layer
            for layer in self.layers.values()
            if room or layer is primary or not isinstance(layer, TraceLayer)
        )

    @property
    def graphic(self):
        return (self.state or self.primary).graphic

    @property
    def interval_layers(self):
        """Keep filtered layers available so their categories can be restored."""
        return tuple(layer for layer in self.layers.values() if isinstance(layer, BandLayer))

    @property
    def jump_targets(self):
        return [layer.track for layer in self.interval_layers if layer.enabled]

    @property
    def interval(self):
        """Selected visible interval track, defaulting to the first one."""
        targets = self.jump_targets
        if not targets:
            return None
        return next((track for track in targets if track.name == self.selected), targets[0])

    @property
    def lanes(self):
        return max(1, sum(layer.lanes for layer in self.interval_layers))

    @property
    def strip_step(self):
        """Fraction of the panel height per strip, capped at five pixels."""
        return min(5 / max(1, self.subplot.viewport.rect[3]), 0.1 / self.lanes)

    @property
    def strips(self):
        """Pixels at the bottom of the plot that interval strips take."""
        layers = [layer for layer in self.interval_layers if layer.enabled and layer.strip]
        lanes = max((layer.lane + 1 for layer in layers), default=0)
        return lanes * self.strip_step * self.subplot.viewport.rect[3]

    def set_theme(self, colors):
        super().set_theme(colors)
        if self.state is not None:
            self.state.set_theme(colors)
        for layer in (*self.layers.values(), *self.tints.values()):
            layer.repaint()

    def resize(self):
        if self.state is not None:
            self.state.resize()

    def set_visible(self, visible):
        super().set_visible(visible)
        self.subplot.controller.enabled = visible and self.state is not None

    @property
    def path_choice(self):
        """The settings of the last path, or else the first two columns with a name of their own."""
        first = zip("xy", (self.track.labels[i] for i in self.track.state_columns))
        return self.path_options or dict(first)

    def set_state(self, reader, equal_aspect):
        if self.state is None:
            self.set_traces()
            for layer in self.layers.values():
                layer.clear()
            self.state = StateSpace(self)
            self.subplot.controller.enabled = self.visible
        self.state.configure(reader, equal_aspect)

    def set_traces(self):
        # Remember only settings. The inactive view releases its graphics and reads.
        if self.state is not None:
            self.path_options = self.state.options
            self.state.remove()
            self.state = None
        if self.primary.fills:
            self.primary.remove()
            self._original.visible = self.primary.visible
            self.layers[self.name] = self._original
            # The theme and the user's choices can have changed in the meantime.
            self._original.repaint()
            self._original.resize()
            self.arrange_rows()

    def cell_reader(self, columns, statistic):
        """What an image or areas read of these columns."""
        return self.track.frame_reader(columns, statistic, self.turn)

    def set_cells(self, layer_type, columns, statistic):
        """Fill the plot with an image or areas. Report any change in the selected rows."""
        reader = self.cell_reader(columns, statistic)
        if layer_type is HeatmapLayer and statistic != self.statistic:
            rule = self.rules.get("image", AUTOMATIC)
            self._limits[self.statistic] = rule.limits.get(VALUE)
            self.rules["image"] = rule.with_limits(VALUE, self._limits.get(statistic))
            self.statistic = statistic
        cells = self.primary
        if type(cells) is layer_type:
            cells.clear()
            cells.reader = reader
            cells.refit()
        else:
            self.set_traces()
            self._original.clear()
            cells = layer_type(self, self.track, self, reader)
            cells.visible = self._original.visible
            self.layers[self.name] = cells
            for layer in self.interval_layers:
                layer.repaint()
        cells.repaint()
        changed = self._update_rows(columns)
        self.arrange_rows()
        return changed

    def set_rows(self, columns):
        """Change the selection while retaining the active view and its settings."""
        changed = self._update_rows(columns)
        self.arrange_rows()
        cells = self.primary
        if changed and cells.fills:
            cells.reader = self.cell_reader(columns, cells.statistic)
        return changed

    def _update_rows(self, columns):
        """Return whether the source rows changed. A reorder only affects the display."""
        if columns == self.columns:
            return False
        before, self.columns = self.columns, columns
        self.column_set = frozenset(columns)
        reader = self.track.row_reader(columns, self.turn)
        changed = reader.read_key != self._original.reader.read_key
        if changed:
            self._original.reader = reader
            self.primary.clear()
            if self.scale.independent or not self.scale.locked:
                self.scale = self.scale.select(before, columns)
        return changed

    def readers(self, *, enabled_only=True):
        """The active view determines which sources to schedule."""
        if self.state is not None:
            return self.state.readers()
        reads = {}
        for layer in (*self.time_layers, *self.tints.values()):
            if not enabled_only or layer.enabled:
                reads |= layer.readers()
        return reads

    def refit(self):
        """Fit what is in view, also in place of limits that were set before."""
        if self.track.kind == "events":
            self.refit_range()  # of the lines on top. The colors follow no value in view
            return
        by = self.follows("path") if self.state else VALUE
        self.rules[self.look] = self.chosen.with_limits(by, None)
        if self.state is None and not self.primary.fills:
            self.scale = TraceScale(independent=self.scale.independent)
        self.fit()

    def reset_ranges(self):
        """Forget the limits of every look and fit the present one, but move no picture."""
        self.scale, self._limits = TraceScale(), {}
        if self.state is None:
            self.fit()

    def fit(self):
        """Fit what is in view again, wherever no limits hold."""
        if self.state is not None:
            self.state.refit()
            if self.follows("path") != ONE:
                self.state.paint.refit()
        elif self.primary.fills:
            self.primary.refit()
        else:
            self.values.refit()
            self.refit_range()

    def refit_range(self):
        """Fit the traces again with the present gain, unless their range is a given one.

        A lock that was closed while this fit waited for its samples holds the new range.
        """
        held, self.scale.locked = self.scale.locked, self.scale.given
        self._plot_traces(refit=True)
        self.scale.locked = held

    def sort_by(self, field, descending, scaled):
        """Order the rows by a field. A raster can also place them at its values on a scale."""
        self.track.row_order(field)  # refuses unknown fields and values without an order
        self.sort_field, self.descending = field, descending
        if self.track.kind == "events":
            self.scaled = scaled
        self.arrange_rows()

    def column_scales(self, columns, *, asked=True):
        """The scale that these columns are even steps along, and the one of all columns.

        Without one it is None. A hidden column can make the steps of the others uneven.
        """
        labels, unit = np.asarray(self.track.labels), self.unit if self.track.shares else ""
        return [column_axis(q, unit, asked=asked) for q in (labels[sorted(columns)], labels)]

    @property
    def image_axis(self):
        """The scale that the columns lie on in an image, even while they are drawn otherwise."""
        return self._scales(image=True)[0] if self._on_scale else None

    def _scales(self, image):
        """The scale that the rows on show can lie on, and the one to offer, which has more."""
        track, asked = self.track, self.scaled is not None
        if image:
            shown, whole = self.column_scales(self.columns, asked=asked)
            option = shown or whole
            if option is None or asked:
                return shown, option
            if track.shares:
                named = self.states
            else:  # whole numbers can also name channels, so those have to be asked for
                labels = np.asarray(track.labels)[sorted(self.columns)]
                named = (labels.astype(float) % 1 == 0).all()
            return (None, None) if named else (shown, option)
        if track.kind == "events" and self.sort_field is not None:
            field = track.fields[self.sort_field]
            if field.measured:
                return (field_axis(field, self.descending is False),) * 2
        return None, None

    @property
    def down(self):
        """Whether the rows go from the highest value down, as on a scale unless turned."""
        return self.axis is not None if self.descending is None else self.descending

    @property
    def _on_scale(self):
        """Whether the rows lie on their scale, if they have one."""
        return self.track.shares if self.scaled is None else self.scaled

    @property
    def graded(self):
        """Whether an image has its columns in the order of a scale. The traces can differ."""
        return bool(self.heatmap and self.scale_option and self._on_scale)

    def arrange_rows(self):
        """Work out the order, scale and place of the rows again and draw what is loaded."""
        track, field, columns = self.track, self.sort_field, self.columns
        axis, self.scale_option = self._scales(image=self.heatmap)
        self.axis = axis if self._on_scale else None
        if self.graded:
            values = np.asarray(track.labels)[list(columns)].astype(float)
            self.order = np.asarray(columns, dtype=np.intp)[np.argsort(-values, kind="stable")]
        else:
            self.order = track.row_order(field, self.down, columns)
        # Readers return selected columns in source order. Metadata and labels
        # still use the original positions, even for a reordered subset.
        self.data_order = self.order
        if len(self.order) < len(track.labels):
            self.data_order = np.searchsorted(np.sort(self.order), self.order)
        if track.kind == "events":
            # Event data carries original positions, even for noncontiguous subsets.
            self.positions = None
            given = np.arange(len(track.labels))
            if self.axis is not None or not np.array_equal(self.order, given):
                self.positions = np.full(len(track.labels), -1.0)
                self.positions[self.order] = self._places()
        self.labels = np.asarray(track.labels)[self.order]
        for layer in self.layers.values():
            if layer.data is not None and layer not in self.time_layers:
                layer.clear()
        self._plot_traces(reordered=True)
        if self.primary.data is not None and not isinstance(self.primary, TraceLayer):
            self.primary.plot()

    def _places(self):
        """The row of each unit from the top, a fraction where it lies on a scale."""
        count = len(self.order)
        if self.axis is None:
            return np.arange(count)
        values = self.track.fields[self.sort_field].values.to_numpy(float, na_value=np.nan)
        values = values[self.order]
        known = np.isfinite(values)
        # Units without a value stay in sight below the scale.
        heights = np.full(count, self.axis.margin / 2)
        heights[known] = self.axis.fraction(values[known])
        return count * (1 - heights) - 0.5

    @property
    def picked_row(self):
        """Display row of the selected column or unit, or None if it is not shown."""
        rows = np.flatnonzero(self.order == self.picked) if self.has_rows else ()
        return int(rows[0]) if len(rows) else None

    @property
    def has_rows(self):
        """Whether the input is made of rows, unlike a single trace, events or intervals."""
        return self.track.is_frame or self.track.is_group

    @property
    def lane(self):
        """Top and height on the canvas of what the rows share, below the name of the view.

        Images and areas run on behind the name, and intervals and single events are as high as
        their view.
        """
        _, top, _, height = self.subplot.viewport.rect
        lines = self.track.kind == "trace" and not self.primary.fills
        if height < LOW or not (lines or self.track.is_group):
            return top, max(1, height)
        return top + HEAD, height - HEAD - FOOT

    @property
    def row_height(self):
        return self.lane[1] / max(1, len(self.labels))

    def fit_rows(self):
        """Point the camera so that the rows fill their lane, whatever the height of the view."""
        _, top, _, height = self.subplot.viewport.rect
        above, row = self.lane[0] - top, self.row_height
        self.subplot.y_range = 0.5 - (height - above) / row, 0.5 + above / row
        for layer in self.layers.values():
            layer.fit()

    def row_center(self, row):
        """Where a display row lies, as a fraction of the height of the view from the top."""
        if self.positions is not None:
            row = self.positions[self.order[row]]
        _, top, _, height = self.subplot.viewport.rect
        return (self.lane[0] - top + (row + 0.5) * self.row_height) / height

    def row_at(self, t, y):
        """Display row at a session time and a fraction of the height from the top, or None.

        Beside the name of the view there is none, so that pointing there tells about the view.
        """
        count = len(self.labels)
        if not count:
            return None
        if self.areas:
            return self.areas.column_at(t, 1 - y)
        (_, top, _, height), row = self.subplot.viewport.rect, self.row_height
        place = (top + y * height - self.lane[0]) / row
        if place * row < -2:  # a tick of the first row reaches that far
            return None
        if self.track.kind == "events" and (self.axis is not None or row < self.primary.tick):
            return self._row_of_tick(t, place - 0.5, row)
        return max(0, min(int(place), count - 1))

    def _row_of_tick(self, t, place, height):
        """The unit of the tick at this place, because the ticks of other rows reach into it.

        Away from all ticks it is the unit with the closest row.
        """
        places = self.positions
        if places is None:
            places = np.arange(len(self.track.labels))
        closest = int(abs(places[self.order] - place).argmin())
        if (data := self.primary.data) is None:
            return closest
        pixel = data.window.pixel
        near = slice(*data.times.searchsorted((t - 6 * pixel, t + 6 * pixel)))
        units = -data.xy[near, 1].astype(np.intp)
        away = abs(places[units] - place) * height
        apart = np.hypot(away, (data.times[near] - t) / pixel)
        apart[away > self.primary.tick / 2] = math.inf
        if not len(apart) or apart.min() == math.inf:
            return closest
        return int(np.flatnonzero(self.order == units[apart.argmin()])[0])

    def set_scale(self, mode, locked, limits):
        # An isolated column can retain and lock the stack's independent fit.
        if mode == "independent" and len(self.track.labels) > 1 and limits is None:
            independent = True
        elif mode == "shared":
            independent = False
        else:
            raise ValueError(
                "The mode is 'shared', or 'independent' for several traces without limits"
            )
        freed = self.scale.locked and not locked and limits is None
        if limits is not None:
            self.scale = TraceScale.fixed(*increasing(limits))
        else:
            if independent != self.scale.independent:
                self.scale = TraceScale(independent=independent)
            self.scale.locked = locked
            self.scale.given &= locked
        self._plot_traces(refit=freed)

    def clear(self):
        """Hide any partial uploads after a failed presentation."""
        if self.state is not None:
            self.state.present({})
        else:
            for layer in (*self.layers.values(), *self.tints.values()):
                layer.clear()

    def present(self, results, failures, refresh):
        """Resolve live placements against one window, including after a late read."""
        if self.state is not None:
            patient = self.visible and self.state.reader.read_key not in failures
            self.state.present(results if self.visible else {}, patient)
            return
        changed = waiting = False
        traces = []
        lane = 0
        for layer in self.time_layers:
            if refresh and isinstance(layer, BandLayer):
                layer.lane = lane
                lane += layer.lanes
            key = layer.reader.read_key
            active = self.visible and layer.enabled
            data = results.get(key) if active else None
            if layer.fills:
                layer.now = results.get(layer.reader.now_key) if active else None
            trace = isinstance(layer, TraceLayer)
            if trace and active:
                # A late or failed trace keeps its share of the fit so the others don't jump.
                waiting |= data is None
                traces.append(layer.name)
            if data is layer.data:
                if refresh and isinstance(layer, BandLayer) and data is not None:
                    layer.plot()
                continue
            if data is None:
                layer.clear()
            else:
                layer.data = data
                if not trace:
                    layer.plot()
            changed |= trace
        for layer in self.tints.values():
            data = (
                results.get(layer.reader.read_key) if self.visible and layer.enabled else None
            )
            if data is None:
                layer.clear()
            elif refresh or data is not layer.data:
                layer.data = data
                layer.plot()
        if self.visible and (self.track.kind == "trace" or traces):
            # Changing contributors refits the union, while panning only expands it.
            refit = not (self.primary.fills or waiting) and traces != self._fitted
            if changed or refit:
                self._plot_traces(refit=refit)
            if refit:
                self._fitted = traces

    def resize_bands(self):
        """Keep strip heights and header clearance in logical pixels."""
        height = self.subplot.viewport.rect[3]
        for layer in self.interval_layers:
            if layer.data is not None and height != layer.strip_height:
                layer.plot()

    def free_range(self):
        """Fit the displayed samples again, without a gain, a lock or limits."""
        self.scale = TraceScale(independent=self.scale.independent)
        self._plot_traces(refit=True)

    def set_gain(self, gain):
        """Draw the loaded samples larger or smaller without another read."""
        self.scale.gain = min(32, max(1 / 32, gain))
        self._plot_traces()

    @property
    def _loaded_traces(self):
        return [
            layer
            for layer in self.layers.values()
            if isinstance(layer, TraceLayer) and layer.data is not None
        ]

    def _plot_traces(self, *, refit=False, reordered=False):
        layers = self._loaded_traces
        if not self.primary.fills:
            extents = [layer.extent for layer in layers if not layer.alone]
            self.scale.fit(extents, len(self.labels) > 1, refit=refit)
        for layer in layers:
            if layer.alone:
                layer.own.fit([layer.extent], False, refit=refit)
            layer.plot(reordered=reordered)

    def interval_hit(self, t, mouse_y):
        """Resolve the visible band under the pointer and return its source position."""
        _, top, _, height = self.subplot.viewport.rect
        layers = self.interval_layers
        if self.selected is not None:
            layers = sorted(layers, key=lambda layer: layer.name != self.selected)
        for layer in layers:
            i = layer.near(t, (mouse_y - top) / height) if layer.enabled else None
            if i is not None:
                return layer, i
        return None

    def samples_at(self, t, row):
        """Time and value of the loaded sample next to t, for each line in this row."""
        samples = {}
        for layer in self._loaded_traces:
            column = self.data_order[row] if layer is self.primary else 0
            sample = layer.track.sample_at(layer.data, t, column) if layer.drawn else None
            if sample is not None:
                samples[layer] = sample
        return samples

    def hover_at(self, t, y):
        """What is under a session time and a fraction of the height from the top."""
        primary = self.primary
        if self.track.kind == "intervals":
            i = primary.near(t, y) if primary.enabled else None
            snap = None
            if i is not None:
                ends = self.track.support[i]
                end = float(ends[abs(ends - t).argmin()])
                snap = end if abs(end - t) <= REACH * primary.data.window.pixel else None
            return Hover(t, None, item=i, snap=snap)
        row = self.row_at(t, y)
        if row is None or not primary.enabled:
            return Hover(t, None)
        cell = primary.cell_at(t, row) if primary.fills else None
        item, snap = int(self.order[row]) if self.has_rows else None, None
        if self.track.kind == "events" and primary.data is not None:
            reach = REACH * primary.data.window.pixel
            snap = self.track.event_at(primary.data, t, self.order[row], reach)
            if snap is not None and not self.has_rows:
                item = self.track.position_at(snap)
        return Hover(t, row, cell, item, snap)

    @property
    def has_trace(self):
        """Whether a line is on screen in the scale of its own row."""
        return (
            self.track.kind == "trace"
            and not self.primary.fills
            and any(
                isinstance(layer, TraceLayer) and layer.drawn for layer in self.layers.values()
            )
        )

    def highlight_rows(self, mask):
        """Show the same probe contact on other panels without touching their data."""
        left, top, width, height = self.subplot.viewport.rect
        draw, dy = imgui.get_background_draw_list(), self.row_height
        draw.push_clip_rect((left, top), (left + width, top + height))
        for row in np.flatnonzero(mask):
            y = top + self.row_center(row) * height - dy / 2
            draw.add_rect_filled(
                (left, y), (left + width, y + max(2, dy)), veil(self.colors, 0.12)
            )
            draw.add_rect_filled((left, y), (left + 4, y + max(2, dy)), u32(self.colors.bright))
        draw.pop_clip_rect()

    def show_status(self, draw, waiting, problem):
        """A read error takes priority over the line of a late view and an empty window."""
        self.late = not problem and waiting > GRACE
        if problem:
            self.show_problem(draw, problem, waiting)
            return
        if self.late:
            overlays.late_line(draw, self)
        if self.state is None and not len(self.labels):
            kind = "units" if self.track.is_group else "channels"
            text = f"No {kind} selected"
        elif not self.late and self._empty_window():
            text = "No data in view"
        else:
            return
        overlays.centered(draw, self.subplot.viewport.rect, u32(self.colors.hint), text)

    def _empty_window(self):
        if self.state:
            state = self.state
            return state.data is not None and not state.data.bounds and state.current is None
        loaded = False
        for layer in self.layers.values():
            if layer.track.kind == self.track.kind and layer.data is not None:
                if any(graphic.visible for graphic in layer.graphics):
                    return False
                loaded = True
        return loaded

    def overlay(self, window, waiting, problem, guides, hover):
        # The ImGui background sits above the plots and below hover tooltips.
        draw = imgui.get_background_draw_list()
        rect = self.subplot.viewport.rect
        _, _, width, height = rect
        if width <= 0 or height <= 0:
            return
        if self.track.kind == "intervals":
            left, top, _, _ = rect
            draw.push_clip_rect((left, top), (left + width, top + height))
            for layer in self.interval_layers:
                pointed = hover.item if hover is not None and layer is self.primary else None
                layer.draw_details(draw, window, pointed)
            draw.pop_clip_rect()
        self.show_status(draw, waiting, problem)
        if not len(self.labels):
            return
        pointed = hover is not None and guides != "axes"
        single = self.has_trace and len(self.labels) == 1
        if self.axis is not None and guides == "bars" or pointed and (self.axis or single):
            overlays.value_axis(draw, self)
            if self.track.is_group:
                overlays.row_names(draw, self, hover and hover.row)
        elif self.has_rows and not self.areas and (pointed or guides == "bars"):
            overlays.row_names(draw, self, hover and hover.row)
        if self.picked_row is not None and not self.areas:
            overlays.selected_row(draw, self)
        if guides != "axes" and self.has_trace:
            row = hover.row if pointed else None
            # The scale of a single trace is beside its axis already.
            if not (pointed and single) and (row is not None or guides == "bars"):
                overlays.amplitude_bar(draw, self, row)


class Camera(View):
    """One image with independent pan and zoom. Keep only its last texture."""

    def __init__(self, subplot, name, video, colors):
        self.points = self.connections = self.edges = None
        self.show_points = self.show_connections = True
        if video.pose is not None:
            initial = np.zeros((2, 2), dtype=np.float32)
            self.points = subplot.add_scatter(initial, sizes=9, edge_width=1.5)
            if video.connections:
                # Dark edges, as the points have, so that a pale picture does not hide them.
                self.edges = subplot.add_line(initial, thickness=3)
                self.connections = subplot.add_line(initial, thickness=1.4)
            for order, graphic in enumerate((self.edges, self.connections, self.points), 1):
                if graphic is not None:
                    graphic.world_object.render_order = order
                    graphic.world_object.material.depth_test = False
                    graphic.world_object.material.aa = True
                    graphic.visible = False
        self.video = video
        self.parts = np.empty(0, dtype=np.intp)  # which body parts the drawn points are
        super().__init__(subplot, name, "Video", colors)
        self.key = name  # The decoder uses the original mapping key, even for non-text IDs.
        self.graphic = None
        self.picture_size = None  # width and height in pixels of the first frame
        self._fit_pending = True
        self.index = None
        self.wanted = None
        self.caught_up = perf_counter()

    def set_theme(self, colors):
        super().set_theme(colors)
        self.repaint()

    look = "points"
    fits = True
    sizes = "brightness", "contrast"
    noun = "point"
    has_rows = True
    live_fields = "x", "y"

    def _usual_fields(self):
        return self.live_fields

    def live(self, name, t):
        """The pixel column or row of every body part in the picture on display."""
        facts = np.full(len(self.video.parts), np.nan)
        if self.graphic is not None and self.graphic.visible:
            facts[self.parts] = self.points.data.value[: len(self.parts), "xy".index(name)]
        return facts

    value_unit = "px"

    def write_live(self, value):
        return f"{value:.0f}"

    @property
    def count(self):
        return len(self.video.parts)

    def row_name(self, i):
        return self.video.parts[i]

    @property
    def order(self):
        return np.arange(self.count)

    @property
    def shown_count(self):
        return self.count

    def shows(self, i):
        return True

    def resize(self):
        """Move the values shown as black and as white, as image editors define both words."""
        if self.graphic is not None:
            gain = self.marks.brightness * self.marks.contrast
            low = 127.5 * (self.marks.contrast - 1) / gain
            self.graphic.vmin, self.graphic.vmax = low, low + 255 / gain

    def follows(self, look, rule=None):
        return (rule or self.rule(look)).by or EACH

    def color_key(self, key, by, chosen):
        if key not in self.video.parts:
            raise ValueError(f"{self.name} has no body part {key!r}")
        return None, self.video.parts.index(key)

    def check_colors(self, look, rule, limits):
        """The points have no numbers for limits."""
        if limits is not None:
            raise ValueError("Body parts have no numbers for limits")

    def point_paint(self, rule):
        """The color of each body part. The picture below is as dark in either theme."""
        colors, by = PALETTES["dark"], self.follows("points", rule)
        few = self.count <= len(colors.comparisons)
        usual = colormap(colors.comparisons, colors) if few and by == EACH else None
        if usual is not None and by not in rule.maps:
            rule = rule.with_map(by, usual)
        paint = Paint(rule, by, self.count, colors.comparisons[0], colors)
        paint.automatic = usual or paint.automatic
        return paint

    def repaint(self):
        """Color the body parts. Links stay neutral."""
        if self.points is None:
            return
        self.paint = self.point_paint(self.rule("points"))
        self.points.edge_colors = PALETTES["dark"].surface
        self._recolor()
        if self.connections is not None:
            self.edges.colors = PALETTES["dark"].surface
            self.connections.colors = PALETTES["dark"].text

    def _recolor(self):
        tint(self.points, self.paint.table[self.parts])

    def set_visible(self, visible):
        super().set_visible(visible)
        # A hidden image must not pan or zoom under the views that took its place.
        self.subplot.controller.enabled = visible
        # Its frame is not decoded while hidden. Count the grace from its return.
        self.caught_up = perf_counter()

    def reset(self):
        # Outside coverage the hidden texture cannot supply a camera fit.
        self._fit_pending = self.graphic is None or not self.graphic.visible
        if not self._fit_pending:
            with self.subplot.controller.pause():
                self.subplot.auto_scale(maintain_aspect=True, zoom=1.0)

    def update(self, index, pixels, pose):
        if self.graphic is not None:
            self.graphic.data = pixels
        else:
            if isinstance(pixels, tuple):
                fmt = "yuv444p" if pixels[0].shape == pixels[1].shape else "yuv420p"
                self.graphic = self.subplot.add_image_yuv(
                    pixels, colorspace=fmt, interpolation="linear"
                )
            else:
                self.graphic = self.subplot.add_image(
                    pixels, vmin=0, vmax=255, interpolation="linear"
                )
            height, width = (pixels[0] if isinstance(pixels, tuple) else pixels).shape[:2]
            self.picture_size = width, height
            # Images arrive after Figure.show(), which normally flips the y-axis.
            self.subplot.camera.local.scale_y = -1
            self.resize()
        if pose is not None:
            points, self.parts, lines = pose
            upload(self.points, points)
            self._recolor()
            if self.connections is not None:
                upload(self.edges, lines)
                upload(self.connections, lines)
        self.index = index

    def sync(self, time):
        self.wanted = self.video.index_at(time)
        if self.wanted in (None, self.index):
            self.caught_up = perf_counter()
        if self.graphic is None:
            return
        # Keep the previous frame and its pose together while the next decodes.
        visible = self.wanted is not None
        if visible != self.graphic.visible:
            self.graphic.visible = visible
        if visible and self._fit_pending:
            self.reset()
        if self.points is None:
            return
        for graphic, enabled in (
            (self.points, self.show_points),
            (self.edges, self.show_connections),
            (self.connections, self.show_connections),
        ):
            if graphic is not None:
                show = visible and enabled and graphic.data.buffer.draw_range[1] > 0
                if show != graphic.visible:
                    graphic.visible = show

    def _on_screen(self, i):
        """Where the drawn point at this position lies on the canvas."""
        x, y = self.points.data.value[i, :2]
        return self.subplot.map_world_to_screen((x, y, 0))[:2]

    def hover_at(self, x, y):
        """The body part drawn within 9 px of a place on the canvas."""
        if self.points is None or not self.points.visible:
            return Hover(None, None)
        near = [
            (math.dist(self._on_screen(i), (x, y)), part) for i, part in enumerate(self.parts)
        ]
        distance, part = min(near, default=(math.inf, None))
        return Hover(None, None, item=int(part) if distance <= 9 else None)

    def _draw_part(self, draw, part):
        """The selected or pointed body part with a ring and its name."""
        shown = np.flatnonzero(self.parts == part)
        if not len(shown) or not self.points.visible:
            return
        x, y = self._on_screen(shown[0])
        # The picture below is as dark in either theme.
        colors, name = PALETTES["dark"], self.video.parts[part]
        draw.add_circle_filled((x, y), 6.5, u32(self.paint.table[part]))
        draw.add_circle((x, y), 8, u32(colors.bright), 0, 2)
        size = imgui.calc_text_size(name)
        overlays.plate(draw, x + 16, y - size.y / 2, size, colors)
        draw.add_text((x + 16, y - size.y / 2), u32(colors.bright), name)

    def overlay(self, hover, waiting, problem):
        area = self.subplot.viewport
        left, top, width, height = area.rect
        draw = imgui.get_background_draw_list()
        self.late = not problem and perf_counter() - self.caught_up > GRACE
        if problem:
            self.show_problem(draw, problem, waiting)
        elif self.wanted is None:
            overlays.centered(draw, area.rect, u32(self.colors.hint), "Outside recording")
        elif self.late:
            overlays.late_line(draw, self)
        if self.wanted is None or self.graphic is None:
            return
        draw.push_clip_rect((left, top), (left + width, top + height))
        for part in {self.picked, hover and hover.item} - {None}:
            self._draw_part(draw, part)
        draw.pop_clip_rect()
