"""Persistent graphics for each placement of a time series or interval set."""

from itertools import pairwise

import numpy as np
from imgui_bundle import imgui

from .overlays import draw_rule
from .scales import number
from .theme import PALETTES, HeatmapColors, mesh_colors, rgba, u32


def _capacity(count):
    """Grow vertex and mesh buffers in powers of two."""
    return 1 << (count - 1).bit_length()


def upload(graphic, xy):
    """Grow the vertex buffer only when needed and draw just the live prefix."""
    count = len(xy)
    graphic.visible = count > 0
    if count > graphic.data.buffer.nitems:
        graphic.data = np.zeros((_capacity(count), 3), dtype=np.float32)
    if count:
        graphic.data[:count, :2] = xy
    graphic.data.buffer.draw_range = 0, count


def _quads(subplot, graphic, bounds, low, high, color):
    """One mesh with a quad per (start, end) row, including in Figure exports."""
    count = len(bounds)
    if not count:
        if graphic is not None:
            graphic.visible = False
        return graphic
    if graphic is None or count > graphic.indices.buffer.nitems:
        from fastplotlib.graphics import MeshGraphic

        if graphic is not None:
            subplot.delete_graphic(graphic)
        capacity = _capacity(count)
        vertices = np.zeros((4 * capacity, 3), dtype=np.float32)
        quads = np.arange(4 * capacity, dtype=np.int32).reshape(-1, 4)
        colors = np.ones((4 * capacity, 4), dtype=np.float32)
        # Basic bands need no lights. add_mesh installs two persistent lights
        # each time a mesh is replaced. Insert behind the data without recentering.
        graphic = MeshGraphic(vertices, quads, mode="basic", colors=colors)
        subplot.insert_graphic(graphic, center=False)
        graphic.world_object.render_order = -1
        graphic.world_object.material.depth_write = False
    graphic.positions[: 4 * count, 0] = bounds[:, [0, 1, 1, 0]].ravel()
    y = graphic.positions.buffer.data[: 4 * count, 1].reshape(count, 4)
    y[:, 0] = y[:, 1] = low
    y[:, 2] = y[:, 3] = high
    graphic.positions.buffer.update_range(0, 4 * count)
    graphic.colors.buffer.data[: 4 * count].reshape(count, 4, 4)[:] = color[:, None, :]
    graphic.colors.buffer.update_range(0, 4 * count)
    graphic.indices.buffer.draw_range = 0, count
    graphic.visible = True
    return graphic


class Layer:
    """One placement. Only the immutable worker result is shared between panels."""

    def __init__(self, panel, track, slot=0):
        self.panel = panel
        self.track = track
        self.reader = track
        self.name = track.name
        self.slot = slot
        self.visible = True
        self.data = None
        self.graphic = None
        self.samples = None
        self.custom_color = None

    @property
    def enabled(self):
        has_rows = self.track.kind == "intervals" or len(self.panel.labels) > 0
        return self.visible and has_rows and self.track.has_visible_categories

    def clear(self):
        self.data = None
        for graphic in (self.graphic, self.samples):
            if graphic is not None:
                graphic.visible = False

    def remove(self):
        self.clear()
        for graphic in (self.graphic, self.samples):
            if graphic is not None:
                self.panel.subplot.delete_graphic(graphic)

    def recolor(self):
        """Repaint loaded data unless the layer updates colors in place."""
        if self.data is not None:
            self.plot()


class TraceLayer(Layer):
    """A line and, when zoomed in, its individual samples."""

    def __init__(self, panel, track, slot=0):
        super().__init__(panel, track, slot)
        single = len(track.labels) == 1
        self._colored = None
        initial = np.zeros((2, 2), dtype=np.float32)
        self.graphic = panel.subplot.add_line(
            initial, colors=self.color, thickness=2 if single else 1
        )
        self.samples = panel.subplot.add_scatter(
            initial, colors=self.color, sizes=6 if single else 5, mode="simple"
        )
        for graphic in (self.graphic, self.samples):
            graphic.world_object.material.aa = True
            graphic.visible = False

    @property
    def color(self):
        colors = self.panel.colors
        if self.custom_color:
            return self.custom_color
        if self.slot:
            return colors.comparisons[(self.slot - 1) % len(colors.comparisons)]
        return colors.trace if len(self.track.labels) == 1 else colors.stack

    @property
    def _row_colors(self):
        """Comparison lines keep their own colors when the primary is mapped."""
        return self.panel.row_colors if self is self.panel.primary else None

    def clear(self):
        super().clear()
        self._colored = None

    @property
    def _drawn(self):
        """Vertices of the line and of the dots. Near an edge either can change alone."""
        dots = self.samples.data.buffer.draw_range[1] if self.samples.visible else 0
        return self.graphic.data.buffer.draw_range[1], dots

    def recolor(self):
        # A stack is one contiguous line buffer, including its row separators.
        table = self._row_colors
        self._colored = self._drawn if self.graphic.visible else None
        for graphic in (self.graphic, self.samples):
            if not graphic.visible:
                continue
            capacity = graphic.data.buffer.nitems
            buffer = getattr(graphic.colors, "buffer", None)
            if (buffer is None and table is not None) or (
                buffer is not None and buffer.nitems != capacity
            ):
                graphic.colors = np.zeros((capacity, 4), dtype=np.float32)
            if table is None:
                graphic.colors = self.color
            else:
                count = graphic.data.buffer.draw_range[1]
                rows = graphic.colors.buffer.data[:count].reshape(len(self.panel.order), -1, 4)
                rows[:] = table[self.panel.order, None]
                graphic.colors.buffer.update_range(0, count)

    def plot(self, scale, *, reordered=False):
        if self.data.low > self.data.high:
            self.graphic.visible = self.samples.visible = False
            return
        # One NaN separator per row lets a single line draw the whole stack.
        xy = scale.project(self.data.xy, self.panel.data_order)
        upload(self.graphic, xy.reshape(-1, 2))
        # Dots mark samples, so the vertices of a reduced line never get one.
        if len(self.data.times) <= max(1, self.panel.subplot.viewport.rect[2] / 22):
            upload(self.samples, xy[:, self.data.dots].reshape(-1, 2))
        else:
            self.samples.visible = False
        if reordered or self._colored != self._drawn:
            self.recolor()

    def screen_row(self, row, window):
        """Project only this row of the displayed, already reduced line buffer."""
        left, top, width, height = self.panel.subplot.viewport.rect
        n = self.data.xy.shape[1]
        start = row * (n + 1)
        points = self.graphic.data.buffer.data[start : start + n, :2].astype(float)
        points[:, 0] += self.data.window.center - window.center
        points[:, 0] = left + width * (0.5 + points[:, 0] / window.span)
        points[:, 1] = top + (0.5 - points[:, 1]) * (height / len(self.panel.labels))
        return points

    def highlight(self, draw, row, points):
        table = self._row_colors
        ink = u32(self.color if table is None else table[self.panel.order[row]])
        thickness = 3 if len(self.track.labels) > 1 else 4
        valid = np.isfinite(points).all(axis=1)
        edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
        for start, stop in edges.reshape(-1, 2):
            if stop - start == 1:
                draw.add_circle_filled(tuple(points[start]), 3, ink)
                continue
            # ImGui extends sharp corners into spikes that are not in the data. Start
            # a new line wherever the trace turns back.
            run = points[start:stop]
            step = np.diff(run, axis=0)
            turns = np.flatnonzero((step[1:] * step[:-1]).sum(axis=1) < 0) + 1
            for a, b in pairwise([0, *turns.tolist(), len(run) - 1]):
                draw.add_polyline(run[a : b + 1].tolist(), ink, thickness, 0)


class HeatmapLayer(Layer):
    """One reusable, nearest-sampled image on the panel's ordinary time camera."""

    color = None  # the legend uses a gradient instead of a layer swatch

    @property
    def statistic(self):
        return self.reader.statistic

    @property
    def label(self):
        return "RMS" if self.statistic == "rms" else "Mean"

    def refit(self):
        self.mapping = HeatmapColors(self.mapping.palette)
        self.recolor()

    def plot(self):
        data = self.data
        if data.limits is None:
            if self.graphic is not None:
                self.graphic.visible = False
            return
        self.mapping.fit(data.limits)
        image = self.mapping.image(data, self.panel.data_order)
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

    def cell_at(self, t, row):
        """Return the time and column indices into the loaded image for a display row."""
        if not self.enabled or self.data is None:
            return None
        if len(self.track.support) and self.track._epoch(t) is None:
            return None
        column = self.panel.data_order[row]
        i = self.data.cell_at(t, column)
        return None if i is None else (i, column)

    def describe(self, cell):
        data = self.data
        i, _ = cell
        if data.times is None:
            low, high = data.bounds[i]
            time = f"{low:.6f} – {high:.6f} s"
        else:
            time = f"{data.times[i]:.6f} s"
        # Bins are float64. Read them at the precision of the samples.
        kind = np.result_type(self.track.source.dtype, np.float32)
        value = number(data.values[cell].astype(kind))
        return f"{self.label}  ·  {time}  ·  {value} {self.panel.value_unit}"


class EventLayer(Layer):
    """One tick per visible event. Color by row even after the buffer grows."""

    def __init__(self, panel, track):
        super().__init__(panel, track)
        self.tick = 12
        self._ticks(2)

    @property
    def color(self):
        return self.panel.colors.events[0]

    def _ticks(self, capacity):
        if self.graphic is not None:
            self.panel.subplot.delete_graphic(self.graphic)
        self.graphic = self.panel.subplot.add_scatter(
            np.zeros((capacity, 3), dtype=np.float32),
            markers="tick",
            sizes=self.tick,
            edge_width=1.5,
            edge_colors=np.zeros((capacity, 4), dtype=np.float32),
        )
        self.graphic.world_object.material.aa = True
        self.graphic.visible = False

    def _source_rows(self):
        """The shared buffer keeps original row positions even after sorting."""
        return -self.data.xy[:, 1].astype(np.intp)

    def recolor(self):
        if self.graphic.visible:
            self._color_rows(self._source_rows())

    def _color_rows(self, rows):
        table = self.panel.row_colors
        if table is None:
            table = rgba(self.panel.colors.events)
        buffer = self.graphic.edge_colors.buffer
        buffer.data[: len(rows)] = table[rows % len(table)]
        buffer.update_range(0, len(rows))

    def plot(self):
        count = len(self.data.xy)
        if count > self.graphic.data.buffer.nitems:
            self._ticks(_capacity(count))
        upload(self.graphic, self.data.xy)
        if not count:
            return
        rows = self._source_rows()
        if self.panel.positions is not None:
            self.graphic.data[: len(rows), 1] = -self.panel.positions[rows]
        self._color_rows(rows)

    def over_cursor(self, draw, offset, x):
        """Draw events at exactly the cursor's time over its line, which would hide them."""
        if self.data is None:
            return
        times = self.data.xy[:, 0]
        now = np.float32(offset)  # rounded like the events, so a jump finds its own
        _, top, _, height = self.panel.subplot.viewport.rect
        half = self.tick / 2 + 1
        for i in range(times.searchsorted(now), times.searchsorted(now, "right")):
            y = top + (0.5 - self.graphic.data.value[i, 1]) * height / len(self.panel.labels)
            ends = max(top, y - half), min(top + height, y + half)
            draw_rule(draw, *ends, x - 1, u32(self.graphic.edge_colors.buffer.data[i]), width=3)


class BandLayer(Layer):
    """One interval placement. Its source panel owns the shared color settings."""

    lane = 0
    strip_height = None
    show_labels = True
    automatic = False

    def __init__(self, panel, track, slot, owner):
        super().__init__(panel, track, slot)
        self.owner = owner

    @property
    def color(self):
        colors = self.panel.colors
        if self.custom_color:
            return self.custom_color
        if self.slot:
            return colors.bands[(self.slot - 1) % len(colors.bands)]
        return colors.interval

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
        return self.panel.heatmap is not None or (
            self.automatic and self.owner.visible and self.owner.primary.visible
        )

    @property
    def swatches(self):
        mapping = self.owner.interval_colors
        if mapping.indices is None and self.track.groups is None:
            return (self.color,)
        return mapping.swatches(self.panel.colors)

    @property
    def category_swatches(self):
        """A filter category has no single color when a different field sets the fill."""
        return self.swatches if self.owner.interval_colors.indices is None else ()

    def color_at(self, row):
        mapping = self.owner.interval_colors
        if mapping.indices is not None:
            code = mapping.indices[row]
        elif self.track.groups:
            code = self.track.groups.codes[row]
        else:
            return self.color
        colors = self.swatches
        return colors[code % len(colors)]

    def key(self, i):
        """Colors as painted over data: of loaded band i, or a few of the set without one."""
        mapping = self.owner.interval_colors
        categories = mapping.categories or self.track.groups
        if mapping.limits is None and categories is None:
            return (self.color,)
        colors = mapping.painted(self.panel.colors, strip=self.strip)
        if i is not None:
            codes = self.track.groups.codes if mapping.indices is None else mapping.indices
            return (colors[codes[self.data.first + i] % len(colors)],)
        if mapping.limits is not None:
            return colors[0], colors[len(colors) // 2], colors[-1]
        groups, codes = self.track.groups, np.arange(len(categories.names))
        if groups and not groups.shown.all():
            # Leave out a color that only hidden bands have.
            codes = np.flatnonzero(np.bincount(categories.codes[groups.shown[groups.codes]]))
        return tuple(colors[code % len(colors)] for code in codes[:3]) or (self.color,)

    def edges(self, code):
        """Fractional bounds from the panel top for both drawing and hit testing."""
        lane = self.lane
        if self.panel.track.kind != "intervals":
            if not self.strip:
                return 0, 1
            step = self.panel.strip_step
            return 1 - (lane + 1) * step, 1 - lane * step
        groups = self.track.groups
        if groups and groups.separate:
            lane = lane + groups.positions[code]
        header = min(0.42, 26 / max(1, self.strip_height or 0))
        count = self.panel.lanes
        if count == 1:
            return max(header, 0.30), 0.85
        top = max(header, 0.14)
        step = (0.98 - top) / count
        return top + step * (lane + 0.08), top + step * (lane + 0.94)

    def edges_at(self, row):
        groups = self.track.groups
        return self.edges(groups.codes[row] if groups else None)

    def _paint(self):
        bands = self.data
        groups = self.track.groups
        mapping = self.owner.interval_colors
        if mapping.indices is None:
            bounds, codes = bands.paint, bands.paint_codes
            indices = codes
        else:
            # Keep colors indexed by original row, even with a clipped first interval.
            bounds, codes = bands.bounds, bands.codes
            indices = mapping.indices[bands.first : bands.first + len(bounds)]
            if bands.samples is not None:
                rows = bands.samples
                bounds, indices = bounds[rows], indices[rows]
                if codes is not None:
                    codes = codes[rows]
                bounds[:, 1] = np.minimum(
                    bands.window.span / 2,
                    np.maximum(bounds[:, 1], bounds[:, 0] + bands.window.pixel),
                )
        if groups:
            shown = groups.shown[codes]
            bounds, codes, indices = bounds[shown], codes[shown], indices[shown]
        if indices is None:
            table = mesh_colors([self.color])
        else:
            table = mapping.fills(self.panel.colors, strip=self.strip)
            table = table[indices % len(table)]
        return bounds, codes, table

    def plot(self):
        self.strip_height = self.panel.subplot.viewport.rect[3]
        bounds, codes, ink = self._paint()
        top, bottom = self.edges(codes)
        rows = max(1, len(self.panel.labels))
        low, high = 0.5 - rows * bottom, 0.5 - rows * top
        strip = self.strip
        self.graphic = _quads(self.panel.subplot, self.graphic, bounds, low, high, ink)
        if self.graphic is not None:
            blend = not strip and self.panel.track.kind != "intervals" and self.panel.lanes > 1
            mesh = self.graphic.world_object
            mesh.render_order = 1 if strip else -1
            material = mesh.material
            material.depth_test = not strip
            opacity = 0.72 if blend else 1.0
            if material.opacity != opacity:
                material.opacity = opacity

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

    def active(self, offset):
        if self.data is None:
            return None
        i = self.data.active(offset)
        if i is not None and not self.track.interval_visible(self.data.first + i):
            return None
        return i

    def shade_epoch(self, row, panels, center, span):
        """Tint the pointed epoch across every visible time plot, including its own."""
        start, stop = self.track.support[row]
        a = max(0, 0.5 + (start - center) / span)
        b = min(1, 0.5 + (stop - center) / span)
        if b <= a:
            return
        draw = imgui.get_background_draw_list()
        alpha = 0.10 if self.panel.colors is PALETTES["dark"] else 0.18
        ink = u32(self.color_at(row), alpha)
        for panel in panels:
            left, top, width, height = panel.subplot.viewport.rect
            draw.add_rect_filled((left + a * width, top), (left + b * width, top + height), ink)

    def draw_details(self, draw, rect, offset, span):
        bands = self.data
        if bands is None:
            return
        left, top, width, height = rect
        mid, scale = left + width / 2, width / span
        active = self.active(offset)
        candidates = bands.labels
        if active is not None and active not in candidates:
            candidates = (*candidates, active)
        ink = u32(self.panel.colors.bright)
        for i in candidates:
            code = None if bands.codes is None else bands.codes[i]
            if code is not None and not self.track.groups.shown[code]:
                continue
            x0, x1 = mid + (bands.bounds[i] - offset) * scale
            if x1 < left or x0 > left + width:
                continue
            y0, y1 = (top + edge * height for edge in self.edges(code))
            row = bands.first + i
            if x1 - x0 >= 2 and y1 - y0 > 4:
                draw.add_rect_filled((x0, y0), (x1, y0 + 3), u32(self.color_at(row)))
            if i == active:
                draw.add_rect((x0, y0), (max(x1, x0 + 1), y1), u32(self.panel.colors.accent))
            a, b = max(left, x0), min(left + width, x1)
            if code is not None and self.show_labels and b - a >= 16 and y1 - y0 >= 14:
                text = self.track.groups.names[code]
                size = imgui.calc_text_size(text)
                if b - a >= size.x + 16 and y1 - y0 >= size.y + 7:
                    draw.add_text((a + 8, (y0 + 3 + y1 - size.y) / 2), ink, text)
