"""Persistent graphics for each placement of a time series or interval set."""

import math
from dataclasses import replace

import numpy as np

from ..data.adapters import runs
from ..data.ranges import RangeReader
from ..data.reductions import stack
from ..style.coloring import VALUE, ValueColors
from ..style.overlays import draw_rule
from ..style.scales import TURNS, TraceScale
from ..style.theme import blend, light_share, mesh_colors, mix, rgba, u32
from ..style.widgets import FONT_SIZE, text_width, typeset
from .buffers import capacity_for, draw_quads, shade, tint, upload

COVER = -1, 2  # beyond the rows on both sides, over the whole height of any view
TICK = 0.74  # height of an event tick, as a fraction of its row
FAINT = 0.25  # brightness of a tick for the smallest part of the most events per pixel
APART = 22  # pixels from one sample of a trace to the next from which each gets a dot
BETWEEN = 0.35  # opacity of the line between those dots, which only tells their order
EDGE = 3  # pixels that the edge of a tick marker adds to its height


def _boxes(bounds, rows, edges):
    """The corners of a box over each start and end, with its edges as `BandLayer.edges`."""
    top, bottom = edges
    corners = np.empty((len(bounds), 4, 2), dtype=np.float32)
    corners[..., 0] = bounds[:, [0, 1, 1, 0]]
    # The middle of row i lies at y = -i, so the rows go from 0.5 down to 0.5 - rows.
    corners[:, :2, 1] = 0.5 - rows * np.reshape(bottom, (-1, 1))
    corners[:, 2:, 1] = 0.5 - rows * np.reshape(top, (-1, 1))
    return corners


def _span(extent):
    """The lowest and the highest value of all rows, or None if they have none."""
    low, high = (float(f(ends)) for f, ends in zip((np.min, np.max), extent))
    return (low, high) if low <= high else None


def _outside(x, out, window):
    """The pixels in which these vertices of a line are outside of the plot, as session times."""
    if not out.any():
        return np.empty((0, 2))
    # Between two of them in one row the line stays outside. Rows are parted by a NaN.
    first = np.flatnonzero(out)
    last = np.where(out[np.minimum(first + 1, len(out) - 1)], first + 1, first)
    half, last = window.span / 2, last.clip(max=len(out) - 1)
    spans = np.column_stack((x[first], x[last]))
    spans = spans[(spans[:, 1] >= -half) & (spans[:, 0] <= half)]
    return window.center - half + runs(spans, -half, half, window.pixels) * window.pixel


class Layer:
    """One placement. Only the immutable worker result is shared between panels."""

    base = None  # the color until the user or a field decides
    fills = False  # covers the whole plot, so that intervals become strips
    fades = False  # other rows step back in color while one stands out
    faded = 1.0  # share of their color that they keep

    def __init__(self, panel, track, owner, slot=0):
        self.panel = panel
        self.track = track
        self.owner = owner  # the panel of this input. Its colors and sizes hold everywhere
        self.reader = track
        self.name = track.name
        self.slot = slot
        self.visible = True
        self.data = None
        self.graphic = None
        self.samples = None
        self.paint = self._new_paint()

    def _new_paint(self):
        return self.owner.row_paint(self.base, self.panel.colors)

    @property
    def color(self):
        """The hex color of this layer, or None if its rows or values differ in color."""
        return self.paint.color

    @property
    def enabled(self):
        has_rows = self.track.kind == "intervals" or len(self.panel.labels) > 0
        return self.visible and has_rows and self.track.has_visible_intervals

    def readers(self):
        return {self.reader.read_key: self.reader.read}

    @property
    def graphics(self):
        return [g for g in (self.graphic, self.samples) if g is not None]

    def clear(self):
        self.data = None
        for graphic in self.graphics:
            graphic.visible = False

    def remove(self):
        self.clear()
        for graphic in self.graphics:
            self.panel.subplot.delete_graphic(graphic)

    def repaint(self):
        """Follow the choice of colors or the theme again, without another read."""
        self.paint = self._new_paint()
        self.recolor()

    def recolor(self):
        """Repaint loaded data unless the layer updates colors in place."""
        if self.data is not None:
            self.plot()

    def resize(self):
        """Apply the sizes that the user chose for this input."""
        self.recolor()

    def fit(self):
        """Follow the height of the rows. Asked on every draw."""

    def row_colors(self):
        """The color of every row. While one stands out, the others step back."""
        table, lit = self.paint.table, self.owner.lit
        if lit is None:
            return table
        faded = blend(table, self.panel.colors, self.faded)
        faded[lit] = self.lit_color(lit)
        return faded

    def lit_color(self, row):
        """The color of a row that stands out. Among rows of one color it turns bright."""
        if self.color is None:
            return self.paint.table[row]
        return rgba([self.panel.colors.bright])[0]


class TraceLayer(Layer):
    """A line and, when zoomed in, its individual samples."""

    faded = 0.36

    fades = True

    def __init__(self, panel, track, owner, slot):
        super().__init__(panel, track, owner, slot)
        # Without a unit of its own a line has that of the scale it lies on.
        axis = None if self.alone else panel.axis
        self.turn = owner.turn or (axis and TURNS.get(axis.unit))
        self.reader = track.frame_reader(None, turn=self.turn)
        self.spaced = False  # whether the samples are so far apart that each has a dot
        self._colored = None  # how many vertices were there when the colors were written last
        self.own = TraceScale()  # for a line over rows that have no values
        self.usual = None  # the `RowEnds` of the session
        self._line = None  # the vertices behind the graphic, before they went into their rows
        self._beyond = None  # the heights of the plot, and where the line left it at these
        initial = np.zeros((2, 2), dtype=np.float32)
        self.graphic = panel.subplot.add_line(initial)
        self.samples = panel.subplot.add_scatter(initial, mode="simple")
        for graphic in self.graphics:
            graphic.world_object.material.aa = True
            graphic.world_object.render_order = int(self.alone)
            graphic.visible = False
        self.resize()

    @property
    def alone(self):
        """Whether the rows below have no values, so that the line has a scale of its own."""
        return self.panel.track.kind == "events"

    @property
    def single(self):
        return len(self.track.labels) == 1

    @property
    def base(self):
        colors, slot = self.panel.colors, self.slot
        if self.alone and self.panel.primary.paint.plain == colors.event:
            slot += 1  # the rows below are as gray as the first line would be
        if slot:
            return colors.comparisons[(slot - 1) % len(colors.comparisons)]
        return self.owner.probe_color or (colors.trace if self.single else colors.stack)

    @property
    def by_value(self):
        """Whether the color changes along the line. A frame can have a field named value."""
        return isinstance(self.paint, ValueColors)

    @property
    def order(self):
        """Source position of each row. A comparison brings its one line to any panel."""
        return self.panel.order if self.panel is self.owner else np.zeros(1, dtype=np.intp)

    @property
    def drawn(self):
        """Whether anything is on screen. Dots can stand without a line."""
        return self.graphic.visible or self.samples.visible

    @property
    def scale(self):
        """Where the values go: into their rows, or across all that is below."""
        panel = self.panel
        if self.alone:
            return self.own.across(max(1, len(panel.labels)))
        if not panel.heatmap:
            return panel.scale
        # Also on the part of a turn that hidden rows leave, an angle has one place.
        return TraceScale.over(replace(panel.axis, turn=self.turn), len(panel.labels))

    @property
    def shape(self):
        """How the loaded samples are drawn: as chosen, or as a line once they are reduced."""
        # The vertices are then the extremes of each pixel. Dots there would hide what lies
        # between, and steps would be too close to see.
        return "line" if self.data.reduced else self.owner.marks.shape

    @property
    def stepped(self):
        """Whether the line holds the value of each sample until the next one."""
        return self.shape == "steps"

    @property
    def extent(self):
        """The lowest and the highest value in each row as it is drawn."""
        return self.data.reach(stepped=True) if self.stepped else self.data.extent

    @property
    def span(self):
        """The lowest and the highest value of all rows, or None if there is nothing to draw."""
        return None if self.data is None else _span(self.extent)

    @property
    def range_reader(self):
        """What reads the range of the whole session, of all columns."""
        return RangeReader(self.track.source, turn=self.turn)

    def readers(self):
        reader = self.range_reader
        return super().readers() | {reader.read_key: reader.read}

    @property
    def session_extent(self):
        """The same as `extent` for the whole session, or None as long as no value is known.

        A row that had no value where a long recording was sampled brings those in view.
        """
        if self.usual is None:
            return None
        indices = getattr(self.reader, "indices", None)  # a track reads them all
        ends = self.usual.low, self.usual.high
        low, high = ends if indices is None else (end[list(indices)] for end in ends)
        if _span((low, high)) is None:
            return None
        if self.data is None:
            return low, high
        (first, last), unknown = self.extent, low > high
        return np.where(unknown, first, low), np.where(unknown, last, high)

    def resize(self):
        marks = self.owner.marks
        self.samples.sizes = (6 if self.single else 5) * marks.width
        self.samples.alpha = marks.opacity
        self._fade()

    def _fade(self):
        """Let the line step back between dots, unless it holds values or has their colors."""
        between = self.spaced and not (self.stepped or self.by_value)
        alpha = self.owner.marks.opacity * (BETWEEN if between else 1)
        if alpha != self.graphic.alpha:
            self.graphic.alpha = alpha

    def fit(self):
        # In a stack that is squeezed, lines of full width would leave no gap between the rows.
        thin = 1.6 if self.single else min(1.6, max(0.8, 0.7 + self.panel.row_height / 70))
        thickness = thin * self.owner.marks.width
        if thickness != self.graphic.thickness:
            self.graphic.thickness = thickness

    def clear(self):
        super().clear()
        self._colored, self.spaced = None, False

    def beyond(self):
        """The (start, end) session times at which the line is above and below the plot."""
        graphic = self.graphic if self.graphic.visible else self.samples
        ends = tuple(self.panel.subplot.y_range)
        if self._beyond is None or self._beyond[0] != ends:
            count = graphic.data.buffer.draw_range[1]
            x, y = graphic.data.value[:count, 0], graphic.data.value[:count, 1]
            window = self.data.window
            found = [_outside(x, out, window) for out in (y > max(ends), y < min(ends))]
            self._beyond = ends, found
        return self._beyond[1]

    def values_at(self, t):
        """The loaded sample of all rows from top to bottom next to a time, or None in a gap."""
        if not self.enabled or self.data is None:
            return None
        sample = self.track.nearest_sample(self.data, t, self.stepped)
        rows = self.panel.rows.loaded if self.panel is self.owner else self.order
        return None if sample is None else sample[1][rows]

    @property
    def _counts(self):
        """How many vertices the line and the dots show. Near an edge either can change alone."""
        return tuple(g.data.buffer.draw_range[1] if g.visible else 0 for g in self.graphics)

    def recolor(self):
        self._fade()
        self._colored = self._counts if self.data is not None else None
        if self.by_value and (span := self.span) is not None:
            if (usual := self.session_extent) is not None:
                self.paint.hold(_span(usual))
            else:
                self.paint.fit(span)
        plain = self.color is not None and self.owner.lit is None
        for graphic in self.graphics:
            if not graphic.visible:
                continue
            if plain:
                tint(graphic, self.color)
                continue
            count = graphic.data.buffer.draw_range[1]
            if self.by_value and graphic is self.graphic:
                places = self.paint.places(np.append(self._line[0, :, -1], np.nan))
                shade(graphic, self.paint.line_map, places, self.paint.endless)
            elif self.by_value:
                tint(graphic, self.paint.at(self.data.xy[0, self.data.dots, 1]))
            else:
                # A stack is one contiguous line buffer, including its row separators.
                rows = self.row_colors()[self.order]
                tint(graphic, np.repeat(rows, count // len(rows), axis=0))

    def plot(self, *, reordered=False):
        data, self._beyond = self.data, None
        if self.span is None:
            self.graphic.visible = self.samples.visible = False
            self.spaced = False
            self._colored = None  # the rows can change places before the next samples
            return
        scale = self.scale
        rows = self.panel.rows.loaded if self.panel is self.owner else self.order
        shape = self.shape
        if shape == "dots":
            self.graphic.visible = False
        else:
            self._line = data.line(scale.axis, self.stepped)
            # One NaN separator per row lets a single line draw the whole stack.
            upload(self.graphic, scale.project(self._line, rows).reshape(-1, 2))
        # Dots mark samples, so the vertices of a reduced line get none by themselves.
        self.spaced = len(data.times) <= max(1, self.panel.subplot.viewport.rect[2] / APART)
        self._fade()
        if self.spaced or shape == "dots":
            dots = scale.project(data.placed(scale.axis)[:, data.dots], rows)[:, :-1]
            upload(self.samples, dots.reshape(-1, 2))
        else:
            self.samples.visible = False
        if self.by_value or reordered or self._colored != self._counts:
            self.recolor()


class CellLayer(Layer):
    """A TsdFrame in cells of one sample or one pixel, for all columns at once."""

    fills = True

    def __init__(self, panel, track, owner, reader):
        super().__init__(panel, track, owner)
        self.reader = reader
        self.now = None  # the time of the cursor and the samples there, unless in a gap

    def readers(self):
        now = {self.reader.now_key: self.reader.read_now} if self.statistic == "mean" else {}
        return super().readers() | now

    def clear(self):
        super().clear()
        self.now = None

    @property
    def statistic(self):
        return self.reader.statistic

    def refit(self):
        """Fit the colors to the next values, if they follow any."""

    def _covers(self, t):
        """Whether cells are loaded here. A gap can be shorter than one of them."""
        if not self.enabled or self.data is None:
            return False
        return not len(self.track.support) or self.track._epoch(t) is not None

    def cell_at(self, t, row):
        """Return the time and column indices into the loaded cells for a display row."""
        if not self._covers(t):
            return None
        column = self.panel.rows.loaded[row]
        i = self.data.cell_at(t, column)
        return None if i is None else (i, column)

    def values_at(self, t):
        """The loaded values of all rows from top to bottom, or None in a gap.

        At the cursor of a mean these are the samples themselves. The RMS of one would only
        lose its sign.
        """
        data = self.data
        i = data.index_at(t) if self._covers(t) else None
        if i is None:
            return None
        values = data.values[i]
        if self.now is not None and t == self.now[0] and self.statistic != "rms":
            values = np.where(data.valid[i], self.now[1], np.nan)
        return values[self.panel.rows.loaded]


class HeatmapLayer(CellLayer):
    """One reusable, nearest-sampled image on the panel's ordinary time camera."""

    usual = None  # the ends of the map for the whole session

    @property
    def range_reader(self):
        """What reads the range of the whole session, with cells as in the first window."""
        reader, shares = self.reader, self.track.shares
        cell = self.panel.cell
        return RangeReader(
            reader.frame, reader.indices, reader.statistic, reader.turn, cell, shares
        )

    def readers(self):
        reader = self.range_reader
        return super().readers() | {reader.read_key: reader.read}

    @property
    def span(self):
        """The lowest and the highest value in view that the colors tell apart, or None."""
        if self.data is None or self.data.limits is None:
            return None
        # The narrow peak of a decoder is as rare as an artifact, but it is what matters.
        return (self.data.low, self.data.high) if self.track.shares else self.data.limits

    def _new_paint(self):
        kind, turn = self.panel.value_kind
        paint = ValueColors(kind, turn)
        self._choose(paint)
        return paint

    def _choose(self, paint):
        rule = self.owner.rule("image")
        paint.choose(self.panel.colors, rule.maps.get(VALUE), rule.limits.get(VALUE))

    def repaint(self):
        # The limits that fit the session stay while only the map changes.
        self._choose(self.paint)
        self.recolor()

    def refit(self):
        self.paint.refit()

    def plot(self):
        data = self.data
        if (span := self.span) is None:
            if self.graphic is not None:
                self.graphic.visible = False
            return
        if self.usual is not None:
            self.paint.hold(self.usual)
        else:
            self.paint.fit(span, grow=True)
        image = self.paint.image(data, self.panel.rows.loaded)
        if self.graphic is None:
            from fastplotlib.graphics import ImageGraphic

            self.graphic = ImageGraphic(image, vmin=0, vmax=255, interpolation="nearest")
            self.panel.subplot.insert_graphic(self.graphic, center=False)
        else:
            self.graphic.data = image
        # pygfx places pixel centers at integer coordinates. Row zero is on top.
        transform = self.graphic.world_object.local
        transform.scale = (data.window.pixel, -1, 1)
        transform.x = data.origin
        self.graphic.visible = True


class AreaLayer(CellLayer):
    """Shares of one, stacked. The first column is on top, and gaps stay empty."""

    fades = True

    def __init__(self, panel, track, owner, reader):
        super().__init__(panel, track, owner, reader)
        self.areas = None
        self._pointed = None  # source position of the column under the pointer
        # Lines in the color of the background keep neighbors apart.
        self.samples = panel.subplot.add_line(np.zeros((2, 2), np.float32), thickness=1.4)
        self.samples.world_object.material.aa = True
        self.samples.visible = False

    @property
    def base(self):
        return self.panel.colors.stack

    def point(self, column):
        """Bring the column under the pointer forward. Asked on every draw, seldom new."""
        if column != self._pointed:
            self._pointed = column
            self.recolor()

    def _table(self):
        lit = self.owner.lit
        share = np.full(len(self.paint.table), 0.74 if lit is None else 0.34)
        forward = self._pointed if lit is None else lit
        if forward is not None:
            share[forward] = 0.95
        share *= self.owner.marks.opacity
        return blend(self.paint.table, self.panel.colors, share[:, None])

    def plot(self):
        self.areas = areas = stack(self.data, self.panel.rows.loaded)
        x, start, stop = areas.x, areas.starts, areas.starts + 1
        rows = max(1, len(self.panel.labels))
        # The stack fills the plot from the bottom, whatever the rows of its camera are.
        y = 0.5 - rows * (1 - areas.heights)
        low, high = y[:, :-1], y[:, 1:]  # the edges of each area at each point
        corners = np.empty((len(start), low.shape[1], 4, 2), dtype=np.float32)
        corners[..., 0] = np.stack((x[start], x[stop], x[stop], x[start]), axis=1)[:, None]
        corners[..., 1] = np.stack((low[start], low[stop], high[stop], high[start]), axis=2)
        table = mesh_colors(self._table()[self.panel.order[::-1]])
        table = np.broadcast_to(table, (len(start), *table.shape)).reshape(-1, 4)
        corners = corners.reshape(-1, 4, 2)
        self.graphic = draw_quads(self.panel.subplot, self.graphic, corners, table)
        lines = y[:, 1:-1].T
        lines = np.stack((np.broadcast_to(x, lines.shape), lines), axis=-1)
        # Lift the pen between two runs and after the last point of each line.
        ends = np.setdiff1d(np.arange(len(x)), start) + 1
        lines = np.insert(lines, ends, np.nan, axis=1)
        upload(self.samples, lines.reshape(-1, 2))
        tint(self.samples, self.panel.colors.surface)

    def row_at(self, t, height):
        """Display row of the area at a session time and a height, or None beside the stack."""
        if self.data is None:
            return None
        heights = self.areas.at(t - self.data.window.center)
        if heights is None or not 0 <= height < heights[-1]:
            return None
        return len(heights) - 1 - int(heights.searchsorted(height, side="right"))


class EventLayer(Layer):
    """One tick per event. Color by row even after the buffer grows.

    Where the ticks of a unit would run together there is one per pixel, and the more events it
    stands for the brighter it is.
    """

    fades = True
    faded = 0.42

    def __init__(self, panel, track, owner, slot):
        super().__init__(panel, track, owner, slot)
        self.tick = 12
        self._ticks(2)

    @property
    def base(self):
        return self.owner.probe_color or self.panel.colors.event

    def _ticks(self, capacity):
        if self.graphic is not None:
            self.panel.subplot.delete_graphic(self.graphic)
        self.graphic = self.panel.subplot.add_scatter(
            np.zeros((capacity, 3), dtype=np.float32),
            markers="tick",
            sizes=max(1, self.tick - EDGE),
            edge_colors=np.zeros((capacity, 4), dtype=np.float32),
        )
        self.graphic.world_object.material.aa = True
        self.graphic.visible = False
        self.resize()

    def resize(self):
        marks = self.owner.marks
        self.graphic.edge_width = 1.5 * marks.width
        self.graphic.alpha = marks.opacity
        self.recolor()

    def fit(self):
        # Ticks nearly fill their rows, whatever the height of the plot.
        # A square is shaded for each, so more than 12,000 in view get shorter, down to
        # 24 pixels.
        count = 1 if self.data is None else max(1, len(self.data.xy))
        limit = min(40, max(24, 4500 / math.sqrt(count)))
        height = TICK * self.panel.row_height
        if not self.owner.has_rows:
            height = min(30, 0.56 * height / TICK)
        tick = max(3, round(min(limit, height) * self.owner.marks.height))
        if tick != self.tick:
            self.tick = tick
            self.graphic.sizes = max(1, tick - EDGE)

    def _source_rows(self):
        """The original row of each tick, even after sorting."""
        return -self.data.xy[self.data.drawn, 1].astype(np.intp)

    def recolor(self):
        if self.graphic.visible:
            self._color_rows(self._source_rows())

    def _color_rows(self, rows):
        buffer, data = self.graphic.edge_colors.buffer, self.data
        colors = self.row_colors()[rows]
        if data.crowd is not None:
            # The root tells slow units apart as well as fast ones.
            share = np.sqrt(np.minimum(1, data.crowd / data.full))
            # Mixed with the background and not seen through, because a tick is wider than its
            # pixel and would add to the light of its neighbors.
            colors = blend(colors, self.panel.colors, (FAINT + (1 - FAINT) * share)[:, None])
        buffer.data[: len(rows)] = colors
        buffer.update_range(0, len(rows))

    def plot(self):
        xy = self.data.xy[self.data.drawn]
        count = len(xy)
        if count > self.graphic.data.buffer.nitems:
            self._ticks(capacity_for(count))
        upload(self.graphic, xy)
        if not count:
            return
        rows = self._source_rows()
        if self.data.pixels is not None:
            self.graphic.data[: len(rows), 0] = self.data.pixels.astype(np.float32)
        if self.panel.rows.places is not None:
            self.graphic.data[: len(rows), 1] = -self.panel.rows.places[rows]
        self._color_rows(rows)

    def draw_picked(self, draw, window):
        """The selected event of a Ts in bright, a little taller than the others. A gap parts
        it from the line of the cursor, which a click takes to the same place."""
        if self.data is None or self.owner.has_rows or self.owner.picked is None:
            return
        left, top, width, height = self.panel.subplot.viewport.rect
        x = self.panel.x(self.track.source.t[self.owner.picked], window)
        y, half = top + height / 2, self.tick / 2 + 3
        if left <= x <= left + width:
            ends = max(top, y - half), min(top + height, y + half)
            colors = self.panel.colors
            gap = max(top, ends[0] - 4), min(top + height, ends[1] + 4)
            draw_rule(draw, *gap, x - 2.5, u32(colors.surface), width=5)
            draw_rule(draw, *ends, x - 1.5, u32(colors.bright), width=3)

    def over_cursor(self, draw, time, x):
        """Draw events at exactly the cursor's time over its line, which would hide them."""
        if self.data is None:
            return
        times = self.data.xy[:, 0]
        # Rounded like the events, so a jump finds its own.
        now = np.float32(time - self.data.window.center)
        _, top, _, height = self.panel.subplot.viewport.rect
        (first, _), row_height = self.panel.lane, self.panel.row_height
        half = self.tick / 2 + 1
        here = slice(times.searchsorted(now), times.searchsorted(now, "right"))
        # Of all events, also those that have no tick of their own.
        rows = -self.data.xy[here, 1].astype(np.intp)
        if not len(rows):
            return
        places = rows if self.panel.rows.places is None else self.panel.rows.places[rows]
        for place, color in zip(places, self.row_colors()[rows]):
            y = first + (0.5 + place) * row_height
            ends = max(top, y - half), min(top + height, y + half)
            draw_rule(draw, *ends, x - 1, u32(color), width=4)


class BandLayer(Layer):
    """One interval placement."""

    first_lane = 0  # of its `lanes`, counted over all interval sets in the plot
    fades = True
    faded = 0.3
    plot_height = None  # pixels of the whole plot when the bands were drawn last

    @property
    def base(self):
        labels = self.panel.colors.labels
        return labels[(self.slot - 1) % len(labels)]

    @property
    def lanes(self):
        if not self.enabled:
            return 0
        groups = self.track.groups
        if self.panel.track.kind == "intervals" and groups and groups.separate:
            return groups.n_visible
        return 1

    @property
    def strip(self):
        return self.panel.primary.fills

    @property
    def group_colors(self):
        """One color per group, or None if the colors follow something else."""
        groups = self.track.groups
        return self.paint.swatches if groups and self.paint.by == groups.name else None

    def key(self, i):
        """Colors as painted over data: of loaded band i, or a few of the set without one."""
        paint = self.paint
        if paint.color is not None:
            table = rgba([paint.color])
        elif i is not None:
            table = paint.table[self.data.first + i][None]
        elif paint.swatches is None:
            table = paint.map.strip(3)
        elif self.track.visible is not None:
            # Leave out a color that only hidden bands have.
            codes = paint.field.codes[self.track.visible] % len(paint.swatches)
            table = paint.swatches[np.flatnonzero(np.bincount(codes))[:3]]
        else:
            table = paint.swatches[: min(3, max(1, len(paint.swatches) - 1))]
        return table if self.strip else blend(table, self.panel.colors, self.panel.colors.fill)

    def ink(self, position):
        """The color of one interval at full strength, as a table of one row."""
        color = self.paint.color
        return self.paint.table[position][None] if color is None else rgba([color])

    def edges(self, code):
        """Fractional bounds from the panel top for both drawing and hit testing."""
        lane = self.first_lane
        if self.panel.track.kind != "intervals":
            if not self.strip:
                return COVER
            step = self.panel.strip_step
            return 1 - (lane + 1) * step, 1 - lane * step
        groups = self.track.groups
        if groups and groups.separate:
            lane = lane + groups.positions[code]
        height = max(1, self.plot_height)
        head = self.panel.headroom / height
        step = (1 - head) / self.panel.lanes
        # With more rows than pixels they overlap, but a band never falls between two pixels.
        inset = min(5 if step * height > 30 else 3, 0.15 * step * height) / height
        top = head + lane * step + inset
        return top, np.maximum(head + (lane + 1) * step - inset, top + 1 / height)

    def edges_at(self, row):
        groups = self.track.groups
        return self.edges(groups.codes[row] if groups else None)

    def _bands(self):
        """Bounds, group codes and colors of what is painted."""
        bands, paint = self.data, self.paint
        bounds, codes, rows = bands.painted(self.track.visible)
        if paint.color is not None:
            return bounds, codes, np.repeat(rgba([paint.color]), len(bounds), axis=0)
        if self.group_colors is not None:
            # Bands shorter than a pixel merge within a group, which has one color.
            return bounds, codes, self.group_colors[codes]
        # Keep colors indexed by original row, even with a clipped first interval.
        bounds = bands.bounds[rows]
        bounds[:, 1] = np.minimum(
            bands.window.span / 2,
            np.maximum(bounds[:, 1], bounds[:, 0] + bands.window.pixel),
        )
        codes = None if bands.codes is None else bands.codes[rows]
        return bounds, codes, paint.table[bands.first + rows]

    def plot(self):
        panel, colors = self.panel, self.panel.colors
        self.plot_height = panel.subplot.viewport.rect[3]
        bounds, codes, table = self._bands()
        corners = _boxes(bounds, max(1, len(panel.labels)), self.edges(codes))
        strip, lit = self.strip, self.owner.lit_label
        share = np.full(len(table), 1.0 if strip else colors.fill)
        if lit is not None:
            share[codes != lit] *= self.faded
        table = blend(table, colors, share[:, None])
        self.graphic = draw_quads(panel.subplot, self.graphic, corners, mesh_colors(table))
        if self.graphic is not None:
            mesh = self.graphic.world_object
            mesh.render_order = 1 if strip else -1
            mesh.material.depth_test = not strip
            crossing = not strip and panel.track.kind != "intervals" and panel.lanes > 1
            opacity = (0.72 if crossing else 1.0) * self.owner.marks.opacity
            if mesh.material.opacity != opacity:
                mesh.material.opacity = opacity

    def near(self, t, y=None):
        """Source position of the band painted at t. A fraction y of the height picks a lane."""
        if self.data is None:
            return None
        for i in self.data.first + self.data.near(t - self.data.window.center):
            if not self.track.interval_visible(i):
                continue
            top, bottom = self.edges_at(i)
            if y is None or top <= y <= bottom:
                return int(i)
        return None

    def active(self, t):
        """Position of the loaded band at a session time, or None."""
        if self.data is None:
            return None
        i = self.data.active(t - self.data.window.center)
        if i is not None and not self.track.interval_visible(self.data.first + i):
            return None
        return i

    def _draw_names(self, draw, window):
        """The label or the number of each band that has room for it."""
        bands, groups = self.data, self.track.groups
        left, top, width, height = self.panel.subplot.viewport.rect
        active = self.active(window.time) if window.in_view else None
        candidates = bands.wide
        if active is not None and active not in candidates:
            candidates = (*candidates, active)
        colors, picked, lit = self.panel.colors, self.owner.picked, self.owner.lit_label
        for i in candidates:
            row = bands.first + i
            code = None if bands.codes is None else bands.codes[i]
            if not self.track.interval_visible(row):
                continue
            x0, x1 = self.panel.x(bands.window.center + bands.bounds[i], window)
            if x1 < left or x0 > left + width:
                continue
            y0, y1 = (top + edge * height for edge in self.edges(code))
            # The name line stands in front of the first row.
            start = max(self.panel.line_end + 1 if y0 < top + 20 else left, x0)
            room = min(left + width, x1) - start
            if room >= 16 and y1 - y0 >= FONT_SIZE:
                text = self.owner.row_name(row) if code is None else groups.names[code]
                if room >= text_width(text) + 16:
                    place = round(start + 8), math.floor((y0 + y1 - FONT_SIZE) / 2)
                    ink = colors.bright if row == picked else colors.text
                    if lit is not None:
                        ink = colors.bright if code == lit else colors.muted
                    draw.add_text(place, u32(ink), typeset(text))

    def draw_details(self, draw, window, pointed):
        """The names of the bands, and an outline of the pointed and of the selected one."""
        if self.data is None:
            return
        if self.owner.named:
            self._draw_names(draw, window)
        _, top, _, height = self.panel.subplot.viewport.rect
        ink = u32(self.panel.colors.bright)
        for row, thickness in (pointed, 1), (self.owner.picked, 2):
            if row is not None and self.track.interval_visible(row):
                x0, x1 = self.panel.x(self.track.support[row], window)
                y0, y1 = (top + edge * height for edge in self.edges_at(row))
                draw.add_rect((x0, y0), (max(x1, x0 + 2), y1), ink, thickness=thickness)


class TintLayer(Layer):
    """Intervals that have a view of their own as a faint light behind the data of another."""

    fades = True  # while the inspector points at a label, only its intervals are there

    def _new_paint(self):
        """Which label an interval has is told in its own view."""

    def plot(self):
        colors = self.panel.colors
        # The light of two labels must not add up where they share a pixel. Starts and ends are
        # sorted on their own, and a stretch is over once as many have ended as have started.
        bounds, codes, _ = self.data.painted(self.track.visible)
        lit = self.owner.lit_label
        start, end = np.sort(bounds if lit is None else bounds[codes == lit], axis=0).T
        first, last = np.ones((2, len(start)), dtype=bool)
        first[1:] = last[:-1] = start[1:] > end[:-1]
        bounds = np.stack((start[first], end[last]), axis=1)
        corners = _boxes(bounds, max(1, len(self.panel.labels)), COVER)
        table = mesh_colors(np.repeat(rgba([colors.bright]), len(bounds), axis=0))
        table[:, 3] = colors.tint
        self.graphic = draw_quads(self.panel.subplot, self.graphic, corners, table)
        if self.graphic is not None:
            self.graphic.world_object.render_order = -2
            self.graphic.world_object.material.depth_test = False


class Glow:
    """The selected interval in its color behind the data of another view.

    It needs no read, so it works for every set, also for one without a view.
    """

    def __init__(self, panel):
        self.panel = panel
        self.graphic = None
        self._drawn = None

    def show(self, start, end, ink):
        """Lie between two times in seconds from the middle of the loaded window."""
        panel, colors = self.panel, self.panel.colors
        rows = max(1, len(panel.labels))
        drawn = start, end, ink.tobytes(), rows, colors
        if drawn == self._drawn:
            return
        self._drawn = drawn
        table = mesh_colors(ink)
        table[:, 3] = light_share(colors, ink[0], colors.glow)
        corners = _boxes(np.array([[start, end]]), rows, COVER)
        self.graphic = draw_quads(panel.subplot, self.graphic, corners, table)
        self.graphic.world_object.render_order = -1.5  # over the tints and behind bands
        self.graphic.world_object.material.depth_test = False

    def hide(self):
        if self._drawn is not None:
            self._drawn = None
            self.graphic.visible = False


class Levels:
    """Lines at round values behind the data, as the guides ask for them.

    Guides come after the plots of a draw, so the next one shows these lines.
    """

    def __init__(self, panel):
        self.panel = panel
        self.graphic = None
        self._drawn = None

    def show(self, levels):
        """Draw lines from the left edge. Each has its end and its top in pixels of the plot."""
        panel, colors = self.panel, self.panel.colors
        size = panel.subplot.viewport.rect[2:]
        drawn = tuple(levels), size, colors
        if drawn == self._drawn:
            return
        self._drawn = drawn
        # As shares of the plot, so that a pan or a zoom only moves the whole.
        corners = [[(0, y), (x, y), (x, y + 1), (0, y + 1)] for x, y in levels]
        corners = np.array(corners, dtype=float).reshape(-1, 4, 2) / size
        ink = mix(colors.surface, colors.bright, 0.08)
        table = mesh_colors(np.tile(ink, (len(corners), 1)))
        self.graphic = draw_quads(panel.subplot, self.graphic, corners, table)
        if len(corners):
            self.graphic.world_object.render_order = -0.5  # over all bands behind the data
            self.graphic.world_object.material.depth_test = False
            self.follow()

    def follow(self):
        """Stay in place on the canvas, wherever the camera goes."""
        if self.graphic is None or not self.graphic.visible:
            return
        (left, right), (bottom, top) = self.panel.subplot.x_range, self.panel.subplot.y_range
        transform = self.graphic.world_object.local
        transform.position = left, top, 0
        transform.scale = right - left, bottom - top, 1
