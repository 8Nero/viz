"""An input over time or as a path: its layers, the rows on show and their range and scale."""

import math
from typing import NamedTuple

import numpy as np
from imgui_bundle import imgui

from ..data.adapters import ThresholdReader
from ..data.fields import first_fields
from ..layout import FOOT, HEAD, LOW
from ..style import overlays
from ..style.coloring import AUTOMATIC, EACH, ONE, VALUE, Paint, ValueColors, check_paint
from ..style.scales import TURNS, TraceScale, column_axis, field_axis, increasing, within
from ..style.theme import u32, veil
from .base import GRACE, Hover, View
from .layers import (
    AreaLayer,
    BandLayer,
    EventLayer,
    Glow,
    Levels,
    HeatmapLayer,
    TintLayer,
    TraceLayer,
)
from .rows import arrange, arrange_units
from .state_space import StateSpace
from .state_space_3d import StateSpace3D

REACH = 6  # pixels from an event or the end of an interval within which it is meant


class ThresholdRow(NamedTuple):
    """Where on the canvas the threshold of a column can lie."""

    scale: TraceScale
    middle: float
    height: float
    top: float
    bottom: float


class Panel(View):
    """Keep source identities and placements when changing views."""

    statistics = "mean", "rms"

    def __init__(self, subplot, track, colors, unit, slot, link=None):
        self.track = track
        self.link = link  # the selection on the probe that its rows belong to
        self.labels = track.labels
        self.rows = arrange(track.row_order(None), len(track.labels))
        self.columns = track.column_indices(None) if track.is_frame else None
        self.column_set = frozenset(self.columns or ())
        self.filters = {}  # by field, the lowest and highest number or the codes to show
        self._unfiltered = None  # the rows that these chose from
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
        self.shade_kind = None, None  # the `value_kind` of the trace that colors a path
        self.layers = {}
        self.tints = {}  # intervals of other views, behind the data
        self.glow = Glow(self)  # and the selected one
        self.levels = Levels(self)  # lines at round values, also behind the data
        self.shades = False  # whether these intervals tint the other time views
        self.state = None  # the path, while the view shows one in place of its layers
        self.path_options = {}  # of the last path
        self.angle = None  # of the last path in 3D
        self.statistic = "mean"  # of the next image
        self.thresholds = {}  # values by the position of their column
        self.methods = {}  # and whether what lies "above" or "below" them is meant
        self.found = {}  # the key of the last read for each of them, and the bands it found
        self._asked = {}  # the reader whose bands come next
        self._limits = {}  # color limits of the statistic that is not on show
        self.named = True  # whether intervals show their labels, in every plot of intervals
        self.selected = None  # name of the interval set that a loop takes, None for the first
        self.cell = 0.01  # seconds of the cells whose values give an image its range
        self._suited = None  # the color limits that the last fit to a window chose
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
        """The unit to write after a value, or nothing while it is unknown."""
        return "" if self.track.shares else self.unit or ""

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
    def order(self):
        """The source position of each row on show, from the top."""
        return self.rows.source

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
        return first_fields(
            fields, [self.follows("rows"), self.sort_field, *self.filters], self.live_fields
        )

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
            facts[np.sort(self.order)] = data.mean()
        return facts

    def write_live(self, value, i):
        """A value of this row with as many decimals as matter for its range in view."""
        data = self.primary.data
        if self.track.shares:  # two decimals, or more if even the highest share is small
            known = data is not None and not self.areas
            return within(value, min(1.0, 10 * data.high) if known else 1.0)
        row = self.rows.find(i)
        if data is None or row is None:  # hidden just now
            return f"{value:.3g}"
        return within(value, data.spans[self.rows.loaded[row]])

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

    def look_issue(self, look):
        if self.track.kind != "trace":
            return super().look_issue(look)
        if look != "traces" and not self.track.is_frame:
            return f"{self.name} needs to be a TsdFrame for the look {look!r}"
        if look == "areas":
            return self.track.shares_issue
        if look == "path" and len(self.track.state_columns) < 2:
            return f"{self.name} needs two columns with different names for a path"
        return None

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
        return self.track.kind == "trace" or bool(self.trace_layers)

    @property
    def can_adjust_gain(self):
        """A visible line accepts gain even while its first window is loading."""
        if self.state is not None or self.primary.fills or self.track.kind != "trace":
            return False
        return any(layer.enabled for layer in self.trace_layers)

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
        layer = self.layers.pop(name)
        layer.remove()
        if self.selected == name:
            self.selected = None
        if isinstance(layer, TraceLayer):
            self._plot_traces()  # on the range of those that stay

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
        """The layers to read and draw.

        Another line waits over several traces, and over an image without a scale.
        """
        primary = self.primary
        if primary.fills:
            room = self.axis is not None
        else:
            room = self.track.kind == "events" or len(self.track.labels) == 1
        return tuple(
            layer
            for layer in self.layers.values()
            if room or layer is primary or not isinstance(layer, TraceLayer)
        )

    @property
    def graphic(self):
        return (self.state or self.primary).graphic

    @property
    def trace_layers(self):
        """The lines of this plot, its own and those on top."""
        return tuple(layer for layer in self.layers.values() if isinstance(layer, TraceLayer))

    @property
    def interval_layers(self):
        """Keep filtered layers available so their categories can be restored."""
        return tuple(layer for layer in self.layers.values() if isinstance(layer, BandLayer))

    @property
    def jump_targets(self):
        return [layer.track for layer in self.interval_layers if layer.enabled]

    @property
    def interval(self):
        """The interval set that a loop takes: the chosen one while it is visible, or the first."""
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
        lanes = max((layer.first_lane + 1 for layer in layers), default=0)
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

    def set_state(self, reader, equal_aspect, angle=None, follow=False):
        kind = StateSpace3D if len(reader.columns) == 3 else StateSpace
        if type(self.state) is not kind:
            self.set_traces()
            for layer in self.layers.values():
                layer.clear()
            self.levels.show(())
            self.state = kind(self)
            self.subplot.controller.enabled = self.visible
        self.state.configure(reader, equal_aspect, angle, follow)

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

    def set_cells(self, look, columns, statistic):
        """Fill the plot with an image or areas. Report any change in the selected rows."""
        layer_type = {"image": HeatmapLayer, "areas": AreaLayer}[look]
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

    @property
    def unfiltered(self):
        """The rows that are on show or only left out by a filter."""
        return self._unfiltered if self.filters else self.columns

    def passes(self, name, kept):
        """Which rows a filter keeps: numbers between two ends, or the codes of labels."""
        field = self.track.field(name)
        if kept is None:
            return np.ones(self.count, bool)
        if isinstance(kept, frozenset):
            return np.isin(field.groups[0], list(kept))
        values = field.values.to_numpy(float)
        return (values >= kept[0]) & (values <= kept[1])  # a missing one never does

    def filter_rows(self, filters):
        """Show what passes all of these, out of the rows that nothing else hides."""
        rows = self.unfiltered
        rows = tuple(range(self.count)) if rows is None else rows
        found = self._passing(filters)
        self.filters, self._unfiltered = filters, rows
        return self._show_rows(tuple(i for i in rows if found[i]))

    def _passing(self, filters):
        """Which rows pass all of these."""
        found = [self.passes(name, kept) for name, kept in filters.items()]
        return np.logical_and.reduce(found) if found else np.ones(self.count, bool)

    def set_rows(self, columns):
        """Show these rows. A filter that one of them does not pass is over."""
        if self.filters and columns != self.columns:
            kept = {
                name: kept
                for name, kept in self.filters.items()
                if columns and self.passes(name, kept)[list(columns)].all()
            }
            found, now = self._passing(kept), set(columns)
            rows = tuple(i for i in self._unfiltered if i in now or not found[i])
            if tuple(i for i in rows if i in now) != columns:  # others, or in another order
                rows = *columns, *(i for i in rows if i not in now)
            self.filters, self._unfiltered = kept, rows
        return self._show_rows(columns)

    def _show_rows(self, columns):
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
            if self.scale.independent or self.scale.centered or not self.scale.locked:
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
        if self._has_lines or not enabled_only:
            for column, reader in self._asked.items():
                if not enabled_only or self.rows.find(column) is not None:
                    reads[reader.read_key] = reader.read
        return reads

    def refit(self):
        """Fit what is in view and hold that, also in place of limits that were set before."""
        self._free_limits()
        if self.state is None:
            self._free_scales()
            for scale in self._scales_in_use:
                scale.fitted = True
            self._suited = None
        self.fit()

    def reset_ranges(self):
        """Forget the limits of every look and fit the session, but move no picture."""
        self.scale, self._limits = TraceScale(), {}
        if self.state is None:
            self.free()

    def free(self):
        """Take the range and the colors of the whole session again. A path fits its window."""
        self._free_limits()
        if self.state is not None:
            self.fit()
            return
        self._free_scales()
        self._plot_traces()

    def _free_limits(self):
        by = self.follows("path") if self.state else VALUE
        if self.track.kind == "trace":
            self.rules[self.look] = self.chosen.with_limits(by, None)

    def _free_scales(self):
        if not self.primary.fills:
            self.scale = TraceScale(independent=self.scale.independent)
        for layer in self.trace_layers:
            layer.own = TraceScale()

    @property
    def _scales_in_use(self):
        """The range of this plot, and those of lines over rows without values."""
        own = [layer.own for layer in self.trace_layers if layer.alone]
        return own if self.primary.fills or self.track.kind == "events" else [self.scale, *own]

    def fit(self):
        """Fit what is in view again, wherever the last fit still holds."""
        if self.state is not None:
            self.state.refit()
            if self.follows("path") != ONE:
                self.state.paint.refit()
            return
        if self.chosen.limits.get(VALUE) == self._suited:
            self._suited = self._suit_colors()
        for scale in self._scales_in_use:
            scale.locked &= not scale.fitted
        self._plot_traces(window=True)
        for scale in self._scales_in_use:
            scale.locked |= scale.fitted

    def _suit_colors(self):
        """Give the map of an image, or of a line that follows its values, those in view."""
        primary = self.primary
        by_value = isinstance(primary, TraceLayer) and primary.by_value
        if not (self.heatmap or by_value) or self.turn or (span := primary.span) is None:
            return None
        limits = primary.paint.suited(span)
        self.rules[self.look] = self.chosen.with_limits(VALUE, limits)
        return limits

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
        labels = np.asarray(self.track.labels)
        unit = self.unit if self.track.shares else ""  # it belongs to the values otherwise
        return [column_axis(q, unit, asked=asked) for q in (labels[sorted(columns)], labels)]

    @property
    def image_axis(self):
        """The scale that the columns lie on in an image, even while they are drawn otherwise."""
        return self._scales(image=True)[0] if self._on_scale else None

    def _scales(self, image):
        """The scale that the rows on show can lie on, and the one to offer, maybe of all rows."""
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
    def scale_choice(self):
        """What was asked about the scale, or None while these rows have none to lie on.

        `scaled` keeps the wish for another field or selection that has one.
        """
        return None if self.scale_option is None else self.scaled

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
            order = np.asarray(columns, dtype=np.intp)[np.argsort(-values, kind="stable")]
        else:
            order = track.row_order(field, self.down, columns)
        if track.kind == "events":
            values = None
            if self.axis is not None:
                values = track.fields[field].values.to_numpy(float, na_value=np.nan)
            self.rows = arrange_units(order, len(track.labels), self.axis, values)
        else:
            self.rows = arrange(order, len(track.labels))
        self.labels = np.asarray(track.labels)[self.order]
        for layer in self.layers.values():
            if layer.data is not None and layer not in self.time_layers:
                layer.clear()
        self._plot_traces(reordered=True)
        if self.primary.data is not None and not isinstance(self.primary, TraceLayer):
            self.primary.plot()

    @property
    def picked_row(self):
        """Display row of the selected column or unit, or None if it is not shown."""
        return self.rows.find(self.picked) if self.has_rows else None

    @property
    def lit(self):
        """Source position of the row that stands out, or None: the one that the inspector points
        at, else the selected one, if the plot shows it."""
        if (
            self.pointed is not None
            and self.has_rows
            and self.rows.find(self.pointed) is not None
        ):
            return self.pointed
        return None if self.picked_row is None else self.picked

    @property
    def lit_label(self):
        """Code of the label that the inspector points at, or None without intervals of it."""
        code, groups = self.pointed_label, self.track.groups
        known = code is not None and groups and code < len(groups.names)
        return code if known and groups.shown[code] else None

    @property
    def has_rows(self):
        """Whether the input is made of rows, unlike a single trace, events or intervals."""
        return self.track.is_frame or self.track.is_group

    @property
    def has_guides(self):
        """Whether it has values or named rows, unlike intervals and single events."""
        return self.track.kind == "trace" or self.track.is_group

    @property
    def lane(self):
        """Top and height on the canvas of what the rows share, below the name of the view.

        Images and areas run on behind the name, and single events are as high as their view.
        Intervals place their rows themselves, below the `headroom`.
        """
        _, top, _, height = self.subplot.viewport.rect
        lines = self.track.kind == "trace" and not self.primary.fills
        if height < LOW or not (lines or self.track.is_group):
            return top, max(1, height)
        return top + HEAD, height - HEAD - FOOT

    @property
    def headroom(self):
        """Pixels that several rows of intervals leave free for the name of their view."""
        rows = self.track.kind == "intervals" and self.lanes > 1
        return HEAD if rows and self.subplot.viewport.rect[3] >= LOW else 0

    @property
    def row_height(self):
        return self.lane[1] / max(1, len(self.labels))

    def fit_rows(self):
        """Point the camera so that the rows fill their lane, whatever the height of the view.

        The middle of row i lies at y = -i, so the upper edge of the first one is at 0.5.
        """
        _, top, _, height = self.subplot.viewport.rect
        above, row_height = self.lane[0] - top, self.row_height
        self.subplot.y_range = 0.5 - (height - above) / row_height, 0.5 + above / row_height
        for layer in self.layers.values():
            layer.fit()

    def row_center(self, row):
        """Where a display row lies, as a fraction of the height of the view from the top."""
        if self.rows.places is not None:
            row = self.rows.places[self.order[row]]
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
            return self.areas.row_at(t, 1 - y)
        (_, top, _, height), row_height = self.subplot.viewport.rect, self.row_height
        place = (top + y * height - self.lane[0]) / row_height
        if place * row_height < -2:  # a tick of the first row reaches that far
            return None
        if self.track.kind == "events":
            if self.axis is not None or row_height < self.primary.tick:
                return self._row_of_tick(t, place - 0.5)
        return max(0, min(int(place), count - 1))

    def _row_of_tick(self, t, place):
        """The row of the tick at this place, because the ticks of other rows reach into it.

        Away from all ticks it is the closest row.
        """
        places = self.rows.places
        if places is None:
            places = np.arange(len(self.track.labels))
        closest = int(abs(places[self.order] - place).argmin())
        if (data := self.primary.data) is None:
            return closest
        pixel = data.window.pixel
        near = slice(*data.times.searchsorted((t - REACH * pixel, t + REACH * pixel)))
        units = -data.xy[near, 1].astype(np.intp)
        away = abs(places[units] - place) * self.row_height
        # A tick is tall and thin, so its ends are as much a part of it as its middle.
        apart = np.hypot(away / self.primary.tick, (data.times[near] - t) / pixel)
        apart[away > self.primary.tick / 2] = math.inf
        if not len(apart) or apart.min() == math.inf:
            return closest
        return self.rows.find(units[apart.argmin()])

    def threshold_reader(self, column):
        """What finds the intervals of a threshold."""
        index = column if self.track.is_frame else None
        value, method = self.thresholds[column], self.methods[column]
        return ThresholdReader(self.track.source, index, value, method)

    def set_threshold(self, column, value, method=None):
        """Put the threshold of a column somewhere else, or nowhere with None."""
        if value is None:
            for known in (self.thresholds, self.methods, self.found, self._asked):
                known.pop(column, None)
            return
        self.thresholds[column] = value
        self.methods[column] = method or self.methods.get(column, "above")
        self._ask()

    def _ask(self, failures=()):
        """Go on to the present thresholds, but only once the bands of the last ones are there.

        A line that moves is somewhere else whenever a read is done. Its bands would else stand
        still until the line does.
        """
        for column in self.thresholds:
            asked = self._asked.get(column)
            done = self.found[column][0] if column in self.found else None
            if asked is None or asked.read_key == done or asked.read_key in failures:
                self._asked[column] = self.threshold_reader(column)

    @property
    def _has_lines(self):
        """Whether the columns are drawn as lines, which can have thresholds."""
        lines = self.track.kind == "trace" and self.state is None and not self.primary.fills
        return lines and self.primary.enabled

    def threshold_row(self, column):
        """The row of a column while it is drawn as a line, or None.

        Rows with one range reach into each other, as their lines do. Others end at their edge,
        because beyond it a threshold would seem to belong to a neighbor.
        """
        if not self._has_lines or (row := self.rows.find(column)) is None:
            return None
        scale, height = self.scale.row(self.rows.loaded[row]), self.row_height
        if not scale.known:
            return None
        _, top, _, tall = self.subplot.viewport.rect
        middle, bottom = self.lane[0] + (row + 0.5) * height, top + tall
        if self.scale.independent or self.scale.centered:
            top, bottom = middle - height / 2, middle + height / 2
        return ThresholdRow(scale, middle, height, top, bottom)

    def threshold_y(self, column, value):
        """Where the line of a threshold lies on the canvas, or None if it is not in sight."""
        if (row := self.threshold_row(column)) is None:
            return None
        y = row.scale.screen_y(value, row.middle, row.height)
        return y if row.top - 0.5 <= y <= row.bottom + 0.5 else None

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
        if limits is not None:
            self.scale = TraceScale.fixed(*increasing(limits))
        else:
            if independent != self.scale.independent:
                self.scale = TraceScale(independent=independent)
            self.scale.locked = locked
            self.scale.fitted &= locked
        self._plot_traces()

    def clear(self):
        """Hide any partial uploads after a failed presentation."""
        if self.state is not None:
            self.state.present({})
        else:
            for layer in (*self.layers.values(), *self.tints.values()):
                layer.clear()
            self.found.clear()

    def present(self, results, failures, refresh):
        """Give every layer its data for this window, or none, also after a late read.

        A `refresh` draws intervals again even if their data stays, as lanes and labels can differ.
        """
        if self.state is not None:
            patient = self.visible and self.state.reader.read_key not in failures
            self.state.present(results if self.visible else {}, patient)
            return
        for column, reader in self._asked.items():
            if (bands := results.get(reader.read_key)) is not None:
                self.found[column] = reader.read_key, bands
        self._ask(failures)
        changed = False
        lane = 0
        for layer in self.time_layers:
            if refresh and isinstance(layer, BandLayer):
                layer.first_lane = lane
                lane += layer.lanes
            key = layer.reader.read_key
            active = self.visible and layer.enabled
            data = results.get(key) if active else None
            if layer.fills:
                layer.now = results.get(layer.reader.now_key) if active else None
            trace = isinstance(layer, TraceLayer)
            if trace or layer is self.heatmap:
                usual = results.get(layer.range_reader.read_key)
                told = usual is not layer.usual and data is layer.data is not None
                layer.usual = usual
                changed |= trace and told
                if told and not trace:
                    layer.plot()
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
            active = self.visible and layer.enabled
            data = results.get(layer.reader.read_key) if active else None
            if data is None:
                layer.clear()
            elif refresh or data is not layer.data:
                layer.data = data
                layer.plot()
        if self.visible and changed:
            self._plot_traces()

    def resize_bands(self):
        """Keep strip heights and header clearance in logical pixels."""
        height = self.subplot.viewport.rect[3]
        for layer in self.interval_layers:
            if layer.data is not None and height != layer.plot_height:
                layer.plot()

    def free_range(self):
        """Fit the whole session again, without a gain, a lock or limits."""
        self.scale = TraceScale(independent=self.scale.independent)
        self._plot_traces()

    def set_gain(self, gain):
        """Draw the loaded samples larger or smaller without another read."""
        self.scale.gain = min(32, max(1 / 32, gain))
        self._plot_traces()

    @property
    def _loaded_traces(self):
        return [layer for layer in self.trace_layers if layer.data is not None]

    def _plot_traces(self, *, window=False, reordered=False):
        """Draw the lines on the range of the session, or fit those that hold one to the `window`.

        Until the worker has read that of the session, or if it found no value, the range grows
        with what is in view.
        """
        layers = self._loaded_traces

        def fit(scale, sources, stacked):
            usual = [layer.session_extent for layer in sources]
            # A fit to a window that has shown nothing so far takes the first one that does.
            if scale.fitted or any(extent is None for extent in usual):
                seen = [layer.extent for layer in sources if layer.data is not None]
                scale.fit(seen, stacked, refit=window)
            elif usual:
                scale.fit(usual, stacked, refit=True)

        if not self.primary.fills:
            # A late or failed trace keeps its share of the range, so the others don't jump.
            sources = [q for q in self.time_layers if isinstance(q, TraceLayer)]
            shared = [q for q in sources if q.enabled and not q.alone]
            fit(self.scale, shared, len(self.labels) > 1)
        for layer in layers:
            if layer.alone:
                fit(layer.own, [layer], False)
            layer.plot(reordered=reordered)

    def interval_hit(self, t, mouse_y):
        """The layer and the source position of the visible band under the pointer, or None."""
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
            if not layer.drawn:
                continue
            column = self.rows.loaded[row] if layer is self.primary else 0
            sample = layer.track.sample_at(layer.data, t, column, layer.stepped)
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
        item = int(self.order[row]) if self.has_rows else None
        snap = None
        if self.track.kind == "events" and primary.data is not None:
            reach = REACH * primary.data.window.pixel
            snap = self.track.event_at(primary.data, t, self.order[row], reach)
            if snap is not None and not self.has_rows:
                item = self.track.position_at(snap)
        if snap is None:
            snap = self._dot_at(t, row)
        return Hover(t, row, cell, item, snap)

    def _dot_at(self, t, row):
        """Time of the sample next to t in this row, while each of them has a dot, or None.

        One at the very edge would take the window along after a click, and is left out.
        """
        lines = [q for q in self.samples_at(t, row).items() if q[0].spaced]
        times = [float(time) for layer, (time, _) in lines if layer.data.window.holds(time)]
        return min(times, key=lambda time: abs(time - t), default=None)

    @property
    def has_trace(self):
        """Whether a line is on screen in the scale of its own row."""
        own = self.track.kind == "trace" and not self.primary.fills
        return own and any(layer.drawn for layer in self.trace_layers)

    def highlight_rows(self, mask):
        """Light up the rows of a mask, such as those on a contact pointed at in another view."""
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
            # A line on top counts too, but not the intervals behind.
            if layer.track.kind in (self.track.kind, "trace") and layer.data is not None:
                if any(graphic.visible for graphic in layer.graphics):
                    return False
                loaded = True
        return loaded

    def overlay(self, window, waiting, problem, hover):
        # The ImGui background sits above the plots and below hover tooltips.
        draw = imgui.get_background_draw_list()
        left, top, width, height = self.subplot.viewport.rect
        if width <= 0 or height <= 0:
            return
        if self.track.kind == "intervals":
            draw.push_clip_rect((left, top), (left + width, top + height))
            for layer in self.interval_layers:
                item = hover.item if hover is not None and layer is self.primary else None
                layer.draw_details(draw, window, item)
            draw.pop_clip_rect()
        for column in self.thresholds:
            self._shade_found(draw, column, window)
        for column, value in self.thresholds.items():
            if (y := self.threshold_y(column, value)) is not None:
                overlays.threshold_line(draw, self, y)
        self.show_status(draw, waiting, problem)
        shown = len(self.labels) and (self.guides or hover is not None)
        self.levels.show(self._draw_guides(draw, hover and hover.row) if shown else ())
        if not len(self.labels):
            return
        if not shown and self.has_trace:
            overlays.amplitude_bar(draw, self)
        for layer in self.trace_layers:
            if layer.drawn:
                overlays.beyond(draw, self, layer, window)
        if self.picked_row is not None and not self.areas:
            overlays.selected_row(draw, self)

    def _shade_found(self, draw, column, window):
        """Shade the row of a column where its threshold finds something."""
        row = self.threshold_row(column)
        if row is None or column not in self.found:
            return
        _, bands = self.found[column]
        left, _, width, _ = self.subplot.viewport.rect
        top = max(row.top, row.middle - row.height / 2)
        bottom = min(row.bottom, row.middle + row.height / 2)
        ends = self.x(bands.paint[0] + bands.window.center, window).clip(left, left + width)
        ink = veil(self.colors, 0.1)
        for start, end in ends[ends[:, 1] > ends[:, 0]].tolist():
            draw.add_rect_filled((start, top), (max(end, start + 1), bottom), ink)

    def _draw_guides(self, draw, row):
        """The values of a plot, or the names of its rows with their scale. One `row` is lit.

        They are the same for a pointer as when they stay, so that pointing changes none.
        Return the lines that belong behind the data.
        """
        levels = ()
        stacked = self.has_trace and len(self.labels) > 1
        if self.axis is not None or self.areas or self.has_trace and not stacked:
            levels = overlays.value_axis(draw, self)
            if self.track.is_group and row is not None:
                overlays.row_names(draw, self, row)  # only the pointed unit, by its value
        elif self.has_rows:
            overlays.row_names(draw, self, row)
            if stacked:
                overlays.amplitude_bar(draw, self, row)
        return levels
