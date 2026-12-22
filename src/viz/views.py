"""Persistent fastplotlib graphics and their screen-space overlays."""

import math
from functools import partial
from itertools import pairwise
from time import perf_counter
from typing import NamedTuple

import numpy as np
from imgui_bundle import imgui

from .scales import TraceScale, duration, nice_distance, number, ticks
from .theme import (
    PALETTES,
    HeatmapColors,
    IntervalColors,
    RowColors,
    mesh_colors,
    rgba,
    row_mode,
    u32,
)

GRACE = 0.4  # seconds a view may trail the cursor before it is marked, as in Rerun
LABEL = 10, 7  # where a view's name starts, from its top-left corner
PLATE = 0.95  # opacity behind a label. At 0.8 white video turned the plate mid grey
TICK = 0.85  # height of an event tick, as a fraction of its row
TIME_BAR = 34  # room the time scale takes above the bottom of the last plot


def configure(subplot):
    subplot.toolbar = False
    # fastplotlib's own hover box reports vertices relative to the window, not session time.
    subplot.tooltip.enabled = False
    # Zero-width docks can still receive pointer moves on a dragged divider.
    for dock in subplot.docks.values():
        dock.tooltip.enabled = False
    subplot.title = ""
    subplot.title.font_size = 1
    subplot.frame.resize_handle.visible = False
    # The viewer owns the layout. Don't highlight or move the frame on pointer input.
    subplot.frame.plane.material.pick_write = False
    # The plot fills its frame except for one divider pixel along the bottom.
    subplot.frame.spacing.update(
        x0=0, sides=0, title_flanks=-1, resize_handle_space=0, bottom=0
    )
    subplot.frame.reset_viewport()


def _upload(graphic, xy):
    """Grow the vertex buffer only when needed and draw just the live prefix."""
    count = len(xy)
    graphic.visible = count > 0
    if count > graphic.data.buffer.nitems:
        capacity = 1 << (count - 1).bit_length()
        graphic.data = np.zeros((capacity, 3), dtype=np.float32)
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
        capacity = 1 << (count - 1).bit_length()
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


def wrapped_text(draw, position, color, text, wrap):
    """Match the size that calc_text_size gives for the same wrap width."""
    font = imgui.get_font(), imgui.get_font_size()
    draw.add_text(*font, position, u32(color), text, wrap_width=wrap)


def _centered(draw, rect, color, text):
    left, top, width, height = rect
    size = imgui.calc_text_size(text)
    draw.add_text((left + (width - size.x) / 2, top + (height - size.y) / 2), color, text)


def _plate(draw, x, y, size, colors):
    """Keep small in-plot labels legible where they cross the data."""
    low, high = (x - 5, y - 3), (x + size.x + 5, y + size.y + 3)
    draw.add_rect_filled(low, high, u32(colors.surface, PLATE), 4)


def _scale_bar(draw, start, end, colors):
    """The line of a scale bar. A thin casing hides less of the data than a plate."""
    (x0, y0), (x1, y1) = start, end
    draw.add_rect_filled((x0 - 2, y0 - 2), (x1 + 3, y1 + 3), u32(colors.surface, PLATE))
    draw.add_line(start, end, u32(colors.bright), 1.5)


def _marker(draw, point, colors, radius=5):
    draw.add_circle_filled(point, radius + 2, u32(colors.surface))
    draw.add_circle_filled(point, radius, u32(colors.accent))


def _line_distance(points, mouse):
    """Squared distance to the closest displayed segment, including sparse lines."""
    relative = points - mouse
    delta = np.diff(points, axis=0)
    norm = np.sum(delta * delta, axis=1)
    along = -np.sum(relative[:-1] * delta, axis=1) / np.maximum(norm, 1e-20)
    nearest = relative[:-1] + np.clip(along, 0, 1)[:, None] * delta
    d2 = np.sum(nearest * nearest, axis=1)
    # Singletons and samples either side of a gap may have no valid segment.
    point_d2 = np.sum(relative * relative, axis=1)
    return min(np.nanmin(d2, initial=np.inf), np.nanmin(point_d2, initial=np.inf))


def _tick_label(draw, colors, text, x, y, align=0):
    """Small, backed labels inside the viewport. Never change the camera or docks."""
    size = imgui.calc_text_size(text)
    x, y = round(x - align * size.x), round(y - size.y / 2)
    # A highlighted trace can cross a one-letter channel ID.
    draw.add_rect_filled(
        (x - 3, y - 1), (x + size.x + 3, y + size.y + 1), u32(colors.surface), 3
    )
    draw.add_text((x, y), u32(colors.text), text)


def _box(draw, panel, center, span, *, time=False, labels=True):
    """Frame the existing plot and put inward ticks on its data axes."""
    left, top, width, height = panel.subplot.viewport.rect
    if width < 8 or height < 8:
        return
    right, bottom = left + width, top + height
    colors = panel.colors
    ink = u32(colors.muted)
    draw.push_clip_rect((left, top), (right, bottom))
    draw.add_rect((left, top), (right, bottom), ink)
    suffix = " s" if time else ""
    last = left + 4
    for dx, label in ticks(center, span, width, 76):
        x = left + dx
        if not 3 <= dx <= width - 3:
            continue
        draw.add_line((x, bottom - 6), (x, bottom), ink)
        text = label + suffix
        half = imgui.calc_text_size(text).x / 2
        if labels and height >= 48 and last < x - half and x + half < right - 4:
            _tick_label(draw, colors, text, x, bottom - 15, 0.5)
            last = x + half + 14

    unit = ""
    if not time:
        low, high = panel.subplot.y_range
        marks = ticks((low + high) / 2, high - low, height, 40)
    elif panel.has_trace and len(panel.labels) == 1:
        scale = panel.scale.row(panel.data_order[0])
        marks = ticks(scale.center, scale.spacing, height, 40)
        unit = panel.value_unit
    elif panel.primary.enabled and (
        panel.has_trace or panel.heatmap or panel.track.kind == "events"
    ):
        # Row offsets identify channels. Amplitudes may have independent fits.
        row_height = height / len(panel.labels)
        stride = max(1, math.ceil(32 / row_height))
        marks = (
            (
                height - (i + 0.5) * row_height,
                panel.track.column_names[panel.order[i]]
                if panel.track.is_frame
                else str(panel.labels[i]),
            )
            for i in range(0, len(panel.labels), stride)
        )
    else:
        marks = ()
    for dy, label in marks:
        y = bottom - dy
        if not 3 <= dy <= height - 3:
            continue
        draw.add_line((left, y), (left + 6, y), ink)
        if unit:
            label += f" {unit}"
        if top + 33 < y < bottom - (32 if labels else 10) and (
            imgui.calc_text_size(label).x < width / 4
        ):
            _tick_label(draw, colors, label, left + 9, y)
    draw.pop_clip_rect()


class View:
    """A named subplot. The viewer lays out the visible ones and skips the rest."""

    def __init__(self, subplot, name, type_name, colors):
        configure(subplot)
        self.subplot = subplot
        self.name = str(name)
        self.type_name = type_name  # the source type stays fixed across view changes
        self.shown = self.visible = True  # requested and effective visibility during maximize
        self.set_theme(colors)

    @property
    def view_type(self):
        return self.type_name

    def set_theme(self, colors):
        self.colors = colors
        self.subplot.frame.plane.material.color = colors.divider
        self.subplot.background_color = (colors.surface,)

    def set_visible(self, visible):
        self.visible = visible
        self.subplot.scene.visible = self.subplot.frame.plane.visible = visible

    def title(self, draw, hovered):
        left, top, width, height = self.subplot.viewport.rect
        x, y = left + LABEL[0], top + LABEL[1]
        size = imgui.calc_text_size(self.name)
        color = self.colors.bright if hovered else self.colors.text
        draw.push_clip_rect((left, top), (left + width, top + height))
        _plate(draw, x, y, size, self.colors)
        draw.add_text((x, y), u32(color), self.name)
        draw.pop_clip_rect()
        return x, min(x + size.x, left + width), y

    def show_problem(self, draw, text, waiting):
        """Say why a read failed, below the name and legend or beside the name in a slim row."""
        left, top, width, height = self.subplot.viewport.rect
        slim = height < 56  # too low for two lines below the name
        side = LABEL[0] + (imgui.calc_text_size(self.name).x + 16 if slim else 0)
        wrap = max(40, width - 2 * side)
        size = imgui.calc_text_size(text, wrap_width=wrap)
        x = left + max(LABEL[0], (width - size.x) / 2)
        y = top + max(LABEL[1] if slim else 28, (height - size.y) / 2)
        if waiting > GRACE:
            text += "\nTrying again…"  # below, so that the message stays where it is
            size = imgui.calc_text_size(text, wrap_width=wrap)
        draw.push_clip_rect((left, top), (left + width, top + height))
        _plate(draw, x, y, size, self.colors)
        wrapped_text(draw, (x, y), self.colors.error, text, wrap)
        draw.pop_clip_rect()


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
        _upload(self.graphic, xy.reshape(-1, 2))
        # Dots mark samples, so the vertices of a reduced line never get one.
        if len(self.data.times) <= max(1, self.panel.subplot.viewport.rect[2] / 22):
            _upload(self.samples, xy[:, self.data.dots].reshape(-1, 2))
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
        return -self.data[:, 1].astype(np.intp)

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
        if len(self.data) > self.graphic.data.buffer.nitems:
            self._ticks(1 << (len(self.data) - 1).bit_length())
        _upload(self.graphic, self.data)
        if not len(self.data):
            return
        rows = self._source_rows()
        if self.panel.positions is not None:
            self.graphic.data[: len(rows), 1] = -self.panel.positions[rows]
        self._color_rows(rows)

    def over_cursor(self, draw, offset, x):
        """Draw events at exactly the cursor's time over its line, which would hide them."""
        if self.data is None:
            return
        times = self.data[:, 0]
        now = np.float32(offset)  # rounded like the events, so a jump finds its own
        _, top, _, height = self.panel.subplot.viewport.rect
        half = self.tick / 2 + 1
        for i in range(times.searchsorted(now), times.searchsorted(now, "right")):
            y = top + (0.5 - self.graphic.data.value[i, 1]) * height / len(self.panel.labels)
            ends = max(top, y - half), min(top + height, y + half)
            _rule(draw, *ends, x - 1, u32(self.graphic.edge_colors.buffer.data[i]), width=3)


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
        height = max(1, self.strip_height or 0)
        if self.panel.track.kind != "intervals":
            if not self.strip:
                return 0, 1
            step = min(5 / height, 0.1 / self.panel.lanes)
            return 1 - (lane + 1) * step, 1 - lane * step
        groups = self.track.groups
        if groups and groups.separate:
            lane = lane + groups.positions[code]
        header = min(0.42, 26 / height)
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
        groups = self.track.groups
        for i in self.data.first + self.data.near(t - self.data.window.center):
            if groups and not groups.shown[groups.codes[i]]:
                continue
            top, bottom = self.edges_at(i)
            if y is None or top <= y <= bottom:
                return int(i)
        return None

    def active(self, offset):
        if self.data is None:
            return None
        i = self.data.active(offset)
        if (
            i is not None
            and self.track.groups
            and not self.track.groups.shown[self.data.codes[i]]
        ):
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


class StateSpace:
    """A fixed reference, a moving path and a cursor in one spatial camera."""

    def __init__(self, panel):
        self.panel = panel
        self.subplot = panel.subplot
        self._time_camera = self.subplot.camera.get_state()
        self.reader = None
        self.data = self.cloud = None
        initial = np.zeros((2, 2), dtype=np.float32)
        self.reference = self.subplot.add_scatter(initial, mode="simple", sizes=2)
        self.reference.world_object.material.opacity = 0.4
        self.graphic = self.subplot.add_line(initial, thickness=2)
        # Single samples between gaps have no line segment of their own.
        self.samples = self.subplot.add_scatter(initial, mode="simple", sizes=3)
        self.marker = self.subplot.add_scatter(initial, sizes=13, edge_width=2)
        self.graphics = self.reference, self.graphic, self.samples, self.marker
        for i, graphic in enumerate(self.graphics):
            graphic.visible = False
            graphic.world_object.render_order = i
            graphic.world_object.material.aa = True
        self.set_theme(panel.colors)

    def configure(self, reader, equal_aspect):
        # Changing the trail alone should preserve the user's camera.
        if (
            self.reader is None
            or self.reader.indices != reader.indices
            or self.reader.reference_key != reader.reference_key
            or self.subplot.camera.maintain_aspect != equal_aspect
        ):
            self._fit_pending = True
        self.reader = reader
        self.subplot.camera.maintain_aspect = equal_aspect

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
        self.reference.colors = colors.muted
        self.graphic.colors = self.samples.colors = colors.trace
        self.marker.colors = colors.accent
        self.marker.edge_colors = colors.surface

    def remove(self):
        self.subplot.controller.enabled = False
        self.subplot.camera.set_state(self._time_camera)
        for graphic in self.graphics:
            self.subplot.delete_graphic(graphic)

    def present(self, results):
        cloud = results.get(self.reader.reference_key)
        data = results.get(self.reader.read_key)
        if cloud is not self.cloud:
            self.cloud = cloud
            _upload(self.reference, cloud.xy if cloud is not None else ())
        if data is not self.data:
            self.data = data
            xy = data.xy if data is not None else ()
            _upload(self.graphic, xy)
            _upload(self.samples, xy)
            current = data.current if data is not None else None
            _upload(self.marker, [current[1:]] if current is not None else ())
        if self._fit_pending and data is not None:
            self.refit()

    def refit(self):
        """Fit once, waiting for the first finite pair if the window is empty."""
        self._fit_pending = True
        if self.reader.reference is not None and self.cloud is None:
            return
        bounds = [d.bounds for d in (self.cloud, self.data) if d is not None and d.bounds]
        if not bounds:
            return
        low = np.minimum.reduce([b[0] for b in bounds], dtype=float)
        high = np.maximum.reduce([b[1] for b in bounds], dtype=float)
        x, y = (low + high) / 2
        width, height = (high - low) * 1.16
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

    def describe(self):
        x, y = (self.reader.track.column_names[i] for i in self.reader.indices)
        if self.data is None or self.data.current is None:
            return f"{x} × {y}  ·  No current point"
        t, a, b = self.data.current
        return f"{t:.6f} s\nX  ·  {x}   {number(a)}\nY  ·  {y}   {number(b)}"

    def overlay(self, hovered, waiting, problem, axes):
        draw = imgui.get_background_draw_list()
        area = self.subplot.viewport
        if axes:
            low, high = self.subplot.x_range
            _box(draw, self.panel, (low + high) / 2, high - low)
        ink = u32(self.panel.colors.hint)
        if problem:
            self.panel.show_problem(draw, problem, waiting)
        elif waiting > GRACE:
            _centered(draw, area.rect, ink, "Loading…")
        elif self.data is not None and self.data.bounds is None:
            _centered(draw, area.rect, ink, "No data in view")
        io = imgui.get_io()
        if hovered and io.key_shift and not io.want_capture_mouse:
            if self.data is not None and self.data.current is not None:
                _, x, y = self.data.current
                point = self.subplot.map_world_to_screen((x, y, 0))
                left, top, width, height = area.rect
                draw.push_clip_rect((left, top), (left + width, top + height))
                _marker(draw, point, self.panel.colors, 9)
                draw.pop_clip_rect()
            imgui.set_tooltip(self.describe())


class Hover(NamedTuple):
    """One pointer position with the image indices, if any, for this draw."""

    time: float
    row: int
    cell: tuple[int, int] | None


class Panel(View):
    """Keep source identities and placements when changing views."""

    def __init__(self, subplot, track, colors, unit):
        self.track = track
        self.labels = track.labels
        self.order = track.row_order(None)
        self.columns = track.column_indices(None) if track.is_frame else None
        self.column_set = frozenset(self.columns or ())
        self.data_order = self.order
        self.positions = None
        self.sort_field = None
        self.descending = False
        self.mapping = None
        self._palettes = {}
        self._ranges = {}
        self.row_colors = None
        self.unit = unit
        self.scale = TraceScale()
        self.layers = {}
        if track.kind == "intervals":
            self.interval_colors = IntervalColors()
        self.state = None
        self.trajectory_options = {}
        self.image_options = {}
        self.selected = None
        self._fitted = ()
        # Pynapple reads the units of a file into a private subclass of TsGroup.
        names = (cls.__name__ for cls in type(track.source).__mro__)
        public = next(name for name in names if not name.startswith("_"))
        super().__init__(subplot, track.name, public, colors)
        subplot.controller.enabled = False
        subplot.camera.maintain_aspect = False
        subplot.y_range = (0.5 - len(self.labels), 0.5)
        self._original = self.place(track)

    @property
    def value_unit(self):
        """Use a display fallback without making unknown units constrain overlays."""
        return self.unit or "a.u."

    @property
    def primary(self):
        return self.layers[self.name]

    @property
    def view_type(self):
        if self.state is not None:
            return "Trajectory"
        if self.heatmap is not None:
            return "Image"
        return "Traces" if self.track.kind == "trace" else self.track.kind.capitalize()

    @property
    def can_adjust_gain(self):
        """A visible line accepts gain even while its first window is loading."""
        return self.state is None and any(
            isinstance(layer, TraceLayer) and layer.enabled for layer in self.time_layers
        )

    @property
    def heatmap(self):
        return self.primary if isinstance(self.primary, HeatmapLayer) else None

    def place(self, track, slot=0, *, owner=None):
        if track.kind == "events":
            layer = EventLayer(self, track)
        elif track.kind == "trace":
            layer = TraceLayer(self, track, slot)
        else:
            layer = BandLayer(self, track, slot, owner or self)
        self.layers[track.name] = layer
        return layer

    def detach(self, name):
        self.layers.pop(name).remove()
        if self.selected == name:
            self.selected = None

    @property
    def time_layers(self):
        """Comparison lines wait for the single-trace view to return."""
        layers = self.layers.values()
        if self.heatmap is None:
            return tuple(layers)
        return tuple(layer for layer in layers if not isinstance(layer, TraceLayer))

    @property
    def graphic(self):
        return (self.state or self.primary).graphic

    @property
    def bands(self):
        return self.primary.data if self.track.kind == "intervals" else None

    @property
    def interval_layers(self):
        """Keep filtered layers available so their categories can be restored."""
        return tuple(layer for layer in self.layers.values() if isinstance(layer, BandLayer))

    @property
    def shade(self):
        """First interval mesh behind the data, if present."""
        return next(
            (layer.graphic for layer in self.interval_layers if layer is not self.primary), None
        )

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
    def strips(self):
        """Pixels at the bottom of the plot that interval strips take."""
        layers = [layer for layer in self.interval_layers if layer.enabled and layer.strip]
        lanes = max((layer.lane + 1 for layer in layers), default=0)
        return lanes * min(5, 0.1 * self.subplot.viewport.rect[3] / self.lanes)

    def set_theme(self, colors):
        super().set_theme(colors)
        if self.state is not None:
            self.state.set_theme(colors)
        if self.mapping is not None:
            self.row_colors = self.mapping.table(colors)
        for layer in self.layers.values():
            if layer is not self.heatmap:
                layer.recolor()

    def set_visible(self, visible):
        super().set_visible(visible)
        self.subplot.controller.enabled = visible and self.state is not None

    def set_state(self, reader, *, equal_aspect=True):
        if self.state is None:
            self.set_traces()
            for layer in self.layers.values():
                layer.clear()
            self.state = StateSpace(self)
            self.subplot.controller.enabled = self.visible
        self.state.configure(reader, equal_aspect)

    def set_traces(self):
        # Remember only settings for the menu. The inactive view releases its
        # graphics and reads, and explicit Python calls still use their own defaults.
        if self.state is not None:
            self.trajectory_options = self.state.options
            self.state.remove()
            self.state = None
            self.subplot.y_range = (0.5 - max(1, len(self.labels)), 0.5)
        if (heat := self.heatmap) is not None:
            self.image_options = {
                "statistic": heat.statistic,
                "palette": heat.mapping.palette,
                "limits": heat.mapping.manual_limits,
            }
            heat.remove()
            self._original.visible = heat.visible
            self.layers[self.name] = self._original

    def set_heatmap(self, columns, reader, mapping):
        """Install the requested image reader and report any change in selected rows."""
        heat = self.heatmap
        if heat is None:
            self.set_traces()
            for layer in self.layers.values():
                if isinstance(layer, TraceLayer):
                    layer.clear()
            heat = HeatmapLayer(self, self.track)
            heat.visible = self.primary.visible
            self.layers[self.name] = heat
        else:
            heat.clear()
        heat.reader = reader
        heat.mapping = mapping
        return self._update_rows(columns)

    def set_rows(self, columns):
        """Change the selection while retaining the active view and its settings."""
        changed = self._update_rows(columns)
        heat = self.heatmap
        if changed and heat is not None:
            heat.reader = self.track.frame_reader(columns, heat.statistic)
        return changed

    def _update_rows(self, columns):
        """Return whether the source rows changed. A reorder only affects the display."""
        if columns == self.columns:
            return False
        before, self.columns = self.columns, columns
        self.column_set = frozenset(columns)
        reader = self.track.row_reader(columns)
        changed = reader.read_key != self._original.reader.read_key
        if changed:
            self._original.reader = reader
            self.primary.clear()
            if self.scale.independent or not self.scale.locked:
                self.scale = self.scale.select(before, columns)
            if self.state is None:
                self.subplot.y_range = (0.5 - max(1, len(columns)), 0.5)
        self.sort_by(self.sort_field, self.descending)
        return changed

    def readers(self, *, enabled_only=True):
        """The active view determines which sources to schedule."""
        if self.state is not None:
            return self.state.reader.readers()
        return {
            layer.reader.read_key: layer.reader.read
            for layer in self.time_layers
            if not enabled_only or layer.enabled
        }

    def refit(self):
        view = self.state or self.heatmap
        if view is not None:
            view.refit()
        else:
            self.amplitude(0)

    def refit_range(self):
        """Fit the traces again with the present gain, unless their range is locked."""
        self._plot_traces(self._loaded_traces, refit=True)

    def sort_by(self, field, descending):
        self.order = self.track.row_order(field, descending, self.columns)
        # Readers return selected columns in source order. Metadata and labels
        # still use the original positions, even for a reordered subset.
        self.data_order = self.order
        if len(self.order) < len(self.track.labels):
            self.data_order = np.searchsorted(np.sort(self.columns), self.order)
        if self.track.kind == "events":
            # Event data carries original positions, even for noncontiguous subsets.
            self.positions = None
            if field is not None or len(self.order) < len(self.track.labels):
                self.positions = np.full(len(self.track.labels), -1, dtype=np.intp)
                self.positions[self.order] = np.arange(len(self.order))
        self.labels = np.asarray(self.track.labels)[self.order]
        self.sort_field, self.descending = field, descending
        if self.primary.data is not None:
            if self.track.kind == "events" or self.heatmap:
                self.primary.plot()
            else:
                self.primary.plot(self.scale, reordered=True)

    def row_palette(self, field):
        default = "viridis" if field in self.track.numeric_fields else "viz"
        return self._palettes.get(field, default)

    def row_limits(self, field, palette):
        # An angular period and clipped linear limits are independent settings.
        return self._ranges.get((field, row_mode(palette)))

    def color_by(self, field, palette=None, limits=None):
        if field is None:
            self.mapping = self.row_colors = None
        else:
            values = self.track.color_values(field, row_mode(palette) == "categorical")
            mapping = RowColors(field, values, palette, limits)
            self.row_colors = mapping.table(self.colors)
            self.mapping = mapping
            self._palettes[field] = palette
            self._ranges[field, mapping.mode] = (
                mapping.limits if mapping.fixed or mapping.mode == "cyclic" else None
            )
        self.primary.recolor()

    def set_scale(self, mode, locked, limits):
        # An isolated column can retain and lock the stack's independent fit.
        if mode == "independent" and len(self.track.labels) > 1 and limits is None:
            independent = True
        elif mode == "shared":
            independent = False
        else:
            raise ValueError("Use shared limits or independent fits for a trace stack")
        if limits is not None:
            self.scale = TraceScale.fixed(*limits)
        else:
            if independent != self.scale.independent:
                self.scale = TraceScale(independent=independent)
            self.scale.locked = locked
        self._plot_traces(self._loaded_traces)

    def present(self, results, failures, refresh=False):
        """Resolve live placements against one window, including after a late read."""
        if self.state is not None:
            self.state.present(results if self.visible else {})
            return
        changed = False
        lane = 0
        for layer in self.time_layers:
            if refresh and isinstance(layer, BandLayer):
                layer.lane = lane
                lane += layer.lanes
            data = (
                results.get(layer.reader.read_key) if self.visible and layer.enabled else None
            )
            if data is layer.data:
                if refresh and isinstance(layer, BandLayer) and data is not None:
                    layer.plot()
                continue
            if data is None:
                layer.clear()
            else:
                layer.data = data
                if not isinstance(layer, TraceLayer):
                    layer.plot()
            changed |= isinstance(layer, TraceLayer)
        if self.visible and self.track.kind == "trace" and self.heatmap is None:
            # Changing contributors refits the union, while panning only expands it.
            # A trace that could not be read keeps its share, or the others would jump.
            traces = [layer for layer in self.time_layers if isinstance(layer, TraceLayer)]
            failed = {t.name for t in traces if t.enabled and t.reader.read_key in failures}
            names = tuple(t.name for t in traces if t.data is not None or t.name in failed)
            if changed or names != self._fitted:
                self._plot_traces(self._loaded_traces, refit=names != self._fitted)
                self._fitted = names

    def resize_bands(self):
        """Keep strip heights and header clearance in logical pixels."""
        height = self.subplot.viewport.rect[3]
        for layer in self.interval_layers:
            if layer.data is not None and height != layer.strip_height:
                layer.plot()

    def amplitude(self, direction):
        """Adjust this panel from the displayed samples without another read."""
        if direction:
            self.scale.gain = min(32, max(1 / 32, self.scale.gain * 2**direction))
        else:
            self.scale = TraceScale(independent=self.scale.independent)
        self._plot_traces(self._loaded_traces, refit=not direction)

    @property
    def _loaded_traces(self):
        return [
            layer
            for layer in self.layers.values()
            if isinstance(layer, TraceLayer) and layer.data is not None
        ]

    def _plot_traces(self, layers, *, refit=False):
        self.scale.fit([layer.data for layer in layers], len(self.labels) > 1, refit=refit)
        for layer in layers:
            layer.plot(self.scale)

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

    def _amplitude_bar(self, draw, rect, lift, row=None):
        """Keep the shared bar in the corner. Only Shift brings it to a channel."""
        left, top, width, height = rect
        count = len(self.labels)
        if row is None and count > 1 and self.scale.independent:
            return  # There is no common amplitude across independently fitted channels.
        scale = self.scale.row(self.data_order[0 if row is None else row])
        row_height = height / count
        limit = min(80, 0.3 * height, max(24, 0.75 * row_height))
        if row is None:
            limit = min(limit, height - 31 - lift)
        if limit < 12 or not scale._fitted:
            return
        distance, length = scale.bar(row_height, limit)
        text = f"{distance:g} {self.value_unit}"
        size = imgui.calc_text_size(text)
        if size.x + 42 > width:
            return
        x = math.floor(left + width - max(46, size.x + 26))
        y = top + height - 19 - lift
        if row is not None:
            mid = top + (row + 0.5) * row_height
            y = min(top + height - 10, max(top + length + 10, mid + length / 2))
            # Move sideways to clear the corner tools and time bar. Keep the
            # vertical position tied to the channel, even at the bottom edge.
            if y - length < top + 30:
                x -= 100
            elif lift and y > top + height - lift - 10:
                x -= min(200, 0.15 * width) + 24
            x = max(left + 10, x)
        _scale_bar(draw, (x, y - length), (x, y), self.colors)
        x, y = x + 8, y - (length + size.y) / 2
        _plate(draw, x, y, size, self.colors)
        draw.add_text((x, y), u32(self.colors.bright), text)

    def _samples(self, t, row):
        return {
            layer: sample
            for layer in self._loaded_traces
            if layer.graphic.visible
            and (sample := layer.track.sample_at(layer.data, t, self.data_order[row]))
            is not None
        }

    def hover_at(self, t, row):
        heat = self.heatmap
        return Hover(t, row, heat.cell_at(t, row) if heat else None)

    def describe(self, t, row):
        """One time and value per trace, plus the original metadata and bands."""
        return self._describe(self.hover_at(t, row), self._samples(t, row))

    def _describe(self, hover, samples, focus=None, event=None):
        t, row, cell = hover
        info = []
        if self.primary.enabled and self.primary not in samples:
            reading = self.heatmap.describe(cell) if cell is not None else None
            time = t if event is None else event
            info.append(self.track.describe(time, self.order[row], reading))
        for layer, (time, value) in samples.items():
            source = self.order[row] if layer is self.primary else 0
            reading = f"{time:.5f} s  ·  {number(value)} {self.value_unit}"
            text = layer.track.describe(time, source, reading)
            if layer is focus and len(samples) > 1:
                info.insert(0, f"• {text}")
            else:
                info.append(text)
        if not info:
            info.append(f"{t:.5f} s")
        for layer in self.interval_layers:
            if not layer.enabled or layer is self.primary:
                continue
            details = layer.track.interval_details(layer.near(t))
            if details is not None:
                info.append(f"{layer.name} {details}")
        return "\n".join(info)

    @property
    def has_trace(self):
        return any(
            isinstance(layer, TraceLayer) and layer.graphic.visible
            for layer in self.layers.values()
        )

    def highlight_rows(self, mask):
        """Show the same probe contact on other panels without touching their data."""
        left, top, width, height = self.subplot.viewport.rect
        draw = imgui.get_background_draw_list()
        dy = height / len(self.labels)
        draw.push_clip_rect((left, top), (left + width, top + height))
        for row in np.flatnonzero(mask):
            y = top + row * dy
            draw.add_rect_filled(
                (left, y), (left + width, y + max(2, dy)), u32(self.colors.accent, 0.20)
            )
            draw.add_rect_filled((left, y), (left + 4, y + max(2, dy)), u32(self.colors.accent))
        draw.pop_clip_rect()

    def inspect(self, hover, window, loaded, hit=None):
        """Transient inspection graphics share the displayed window and row order."""
        t, row, cell = hover
        draw = imgui.get_background_draw_list()
        left, top, width, height = self.subplot.viewport.rect
        dy = height / len(self.labels)
        mid = top + (row + 0.5) * dy
        mouse = imgui.get_io().mouse_pos
        ink = u32(self.colors.accent)

        def x(time):
            return left + width * (0.5 + (time - window.center) / window.span)

        draw.push_clip_rect((left, top), (left + width, top + height))
        if self.track.kind == "intervals":
            if hit:
                layer, i = hit
                a, b = layer.edges_at(i)
                x0, x1 = map(x, layer.track.support[i])
                draw.add_rect(
                    (x0, top + a * height),
                    (max(x0 + 2, x1), top + b * height),
                    u32(self.colors.bright),
                    thickness=2,
                )
                details = layer.track.interval_details(i)
                imgui.set_tooltip(f"{layer.name}  ·  {t:.5f} s\n{details}")
            draw.pop_clip_rect()
            return
        samples = self._samples(t, row)
        focus = event = None
        if samples:
            lines = {layer: layer.screen_row(row, window) for layer in samples}
            focus = next(iter(lines))
            if len(lines) > 1:
                focus = min(lines, key=lambda line: _line_distance(lines[line], tuple(mouse)))
            if len(self.labels) > 1 or len(lines) > 1:
                veil = u32(self.colors.surface, self.colors.veil)
                draw.add_rect_filled((left, top), (left + width, top + height), veil)
            focus.highlight(draw, row, lines[focus])
            time, value = samples[focus]
            scale = self.scale.row(self.data_order[row])
            _marker(draw, (x(time), scale.screen_y(value, mid, dy)), self.colors)
        elif self.primary.enabled and (self.heatmap or self.track.kind == "events"):
            y0, y1 = mid - dy / 2, mid + dy / 2
            draw.add_rect_filled((left, y0), (left + width, y1), u32(self.colors.accent, 0.06))
            if cell is not None:
                i, _ = cell
                x0, x1 = map(x, self.heatmap.data.bounds[i])
                # Frame the cell from outside, so that a narrow one still shows its color.
                x1 = max(x0 + 1, x1)
                y0, y1 = max(top + 1, y0 - 1), min(top + height - 1, y1 + 1)
                draw.add_rect((x0 - 2, y0), (x1 + 2, y1), ink, thickness=2)
            elif self.track.kind == "events" and loaded and self.primary.data is not None:
                bounds = (
                    max(loaded.bounds[0], window.bounds[0]),
                    min(loaded.bounds[1], window.bounds[1]),
                )
                event = self.track.event_at(t, self.order[row], bounds, 6 * window.pixel)
                if event is not None:
                    half = self.primary.tick / 2 + 3
                    draw.add_line((x(event), mid - half), (x(event), mid + half), ink, 5)
        draw.pop_clip_rect()
        imgui.set_tooltip(self._describe(hover, samples, focus, event))

    def overlay(self, offset, span, waiting, problem, guides, lift, inspected_row):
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
                layer.draw_details(draw, rect, offset, span)
            draw.pop_clip_rect()
        ink = u32(self.colors.hint)
        if not len(self.labels):
            kind = "units" if self.track.is_group else "channels"
            if problem:
                self.show_problem(draw, problem, waiting)
            else:
                _centered(draw, rect, ink, f"No {kind} selected")
            return
        if problem:
            self.show_problem(draw, problem, waiting)
        elif waiting > GRACE:
            _centered(draw, rect, ink, "Loading…")
        else:
            loaded = [
                layer
                for layer in self.layers.values()
                if layer.track.kind == self.track.kind and layer.data is not None
            ]
            if loaded and not any(
                layer.graphic is not None and layer.graphic.visible for layer in loaded
            ):
                _centered(draw, rect, ink, "No data in view")
        if self.track.kind == "events":
            # Ticks nearly fill their rows, whatever the height of the plot. A square is shaded
            # for each, so more than 5,000 in view get shorter, down to 24 pixels.
            count = max(1, self.graphic.data.buffer.draw_range[1])
            limit = min(64, max(24, 4500 / math.sqrt(count)))
            tick = max(3, round(min(limit, TICK * height / len(self.labels))))
            if tick != self.primary.tick:
                self.primary.tick = self.graphic.sizes = tick
        if guides != "axes" and self.has_trace:
            if len(self.labels) > 1 and inspected_row is not None:
                self._amplitude_bar(draw, rect, lift, inspected_row)
            elif guides == "bars":
                self._amplitude_bar(draw, rect, lift)


def time_bar_host(panels, scales):
    """Use the lowest data plot, falling back to the last interval panel."""
    if not scales or not panels:
        return None
    host = next((p for p in reversed(panels) if p.track.kind != "intervals"), panels[-1])
    _, _, width, height = host.subplot.viewport.rect
    return host if 0.15 * width >= 24 and height >= 44 else None


def _time_bar(draw, rect, span, colors):
    """A horizontal bar of a round duration in the bottom-right corner."""
    left, top, width, height = rect
    limit = min(200, 0.15 * width)
    seconds = nice_distance(span * limit / width)
    length = seconds / span * width
    text = duration(seconds)
    size = imgui.calc_text_size(text)
    x1 = math.floor(left + width - 18)
    x0 = x1 - length
    y = math.floor(top + height - 29)
    label = min((x0 + x1 - size.x) / 2, x1 - size.x)
    _scale_bar(draw, (x0, y), (x1, y), colors)
    _plate(draw, label, y + 6, size, colors)
    draw.add_text((label, y + 6), u32(colors.bright), text)


def _rule(draw, top, bottom, x, color, width=1):
    """A filled pixel column, which stays crisp at any display scale."""
    draw.add_rect_filled((x, top), (x + width, bottom), color)


def timeline(panels, offset, center, span, loop, host, pointer, axes):
    """Align the cursor, loop, pointer and time scale across the visible time plots."""
    if not panels:
        return
    draw = imgui.get_background_draw_list()
    colors = panels[0].colors
    for panel in panels:
        left, top, width, height = panel.subplot.viewport.rect
        if width <= 0 or height <= 4:
            continue
        mid = math.floor(left + width / 2)
        rule = partial(_rule, draw, top + 2, top + height - 2)
        for bound in loop or ():
            x = math.floor(left + width / 2 + (bound - center) * width / span)
            if left <= x <= left + width:
                rule(x, u32(colors.accent, 0.5))
        if pointer is not None:
            rule(math.floor(pointer), u32(colors.muted, 0.6))
        if panel.heatmap is not None:
            # Set the cursor off from pale cells. On lines, events and bands this edge would
            # hide a spike or a short epoch.
            bottom = top + height - max(2, panel.strips)
            _rule(draw, top + 2, bottom, mid - 1, u32(colors.surface), width=3)
        rule(mid, u32(colors.accent))
        if panel.track.kind == "events":
            panel.primary.over_cursor(draw, offset, mid)
        if axes:
            _box(draw, panel, center, span, time=True, labels=panel is panels[-1])
    if host is not None:
        left, top, width, height = host.subplot.viewport.rect
        _time_bar(draw, (left, top, width, height - host.strips), span, colors)


class Camera(View):
    """One image with independent pan and zoom. Keep only its last texture."""

    def __init__(self, subplot, name, video, colors):
        self.points = self.connections = None
        self.show_points = self.show_connections = True
        if video.pose is not None:
            initial = np.zeros((2, 2), dtype=np.float32)
            self.points = subplot.add_scatter(initial, sizes=9, edge_width=1.5)
            if video.connections:
                self.connections = subplot.add_line(initial, thickness=2)
            for order, graphic in enumerate((self.connections, self.points), start=1):
                if graphic is not None:
                    graphic.world_object.render_order = order
                    graphic.world_object.material.depth_test = False
                    graphic.world_object.material.aa = True
                    graphic.visible = False
        super().__init__(subplot, name, "Video", colors)
        self.video = video
        self.graphic = None
        self.index = None
        self.wanted = None
        self.caught_up = perf_counter()

    def set_theme(self, colors):
        super().set_theme(colors)
        if self.points is not None:
            self.points.colors = colors.accent
            self.points.edge_colors = colors.surface
        if self.connections is not None:
            self.connections.colors = colors.comparisons[0]

    def set_visible(self, visible):
        super().set_visible(visible)
        # A hidden image must not pan or zoom under the views that took its place.
        self.subplot.controller.enabled = visible
        # Its frame is not decoded while hidden. Count the grace from its return.
        self.caught_up = perf_counter()

    def reset(self):
        if self.graphic is not None and self.graphic.visible:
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
            # Images arrive after Figure.show(), which normally flips the y-axis.
            self.subplot.camera.local.scale_y = -1
            self.reset()
        if pose is not None:
            points, lines = pose
            _upload(self.points, points)
            if self.connections is not None:
                _upload(self.connections, lines)
        self.index = index

    def sync(self, center):
        self.wanted = self.video.index_at(center)
        if self.wanted in (None, self.index):
            self.caught_up = perf_counter()
        if self.graphic is None:
            return
        # Keep the previous frame and its pose together while the next decodes.
        visible = self.wanted is not None
        if visible != self.graphic.visible:
            self.graphic.visible = visible
        if self.points is None:
            return
        for graphic, enabled in (
            (self.points, self.show_points),
            (self.connections, self.show_connections),
        ):
            if graphic is not None:
                show = visible and enabled and graphic.data.buffer.draw_range[1] > 0
                if show != graphic.visible:
                    graphic.visible = show

    def overlay(self, hovered, waiting, problem):
        area = self.subplot.viewport
        left, top, width, height = area.rect
        draw = imgui.get_background_draw_list()
        late = perf_counter() - self.caught_up > GRACE
        if problem:
            self.show_problem(draw, problem, waiting)
        elif self.wanted is None or (late and self.graphic is None):
            status = "Outside recording" if self.wanted is None else "Loading frame…"
            _centered(draw, area.rect, u32(self.colors.hint), status)
        elif late:
            # A thin accent edge marks a frame that has trailed the cursor for a while.
            edge = (left + 1, top + 1), (left + width - 1, top + height - 1)
            draw.add_rect(*edge, u32(self.colors.accent, 0.75), thickness=2.0)
        if self.wanted is None or self.graphic is None:
            return
        io = imgui.get_io()
        if hovered and io.key_shift:
            t = self.video.t[self.index]
            imgui.set_tooltip(f"{self.name}  ·  frame {self.index}  ·  {t:.5f} s")
