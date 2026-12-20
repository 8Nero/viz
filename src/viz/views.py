"""Persistent fastplotlib graphics and their screen-space overlays."""

import math
from functools import partial
from time import perf_counter

import numpy as np
from imgui_bundle import imgui

from .scales import TraceScale, duration, nice_distance
from .theme import RowColors, mesh_colors, rgba, u32

GRACE = 0.4  # seconds a view may trail the cursor before it is marked, as in Rerun
LABEL = 10, 7  # where a view's name starts, from its top-left corner
BAND = 0.42, 0.86  # an interval row's band, as fractions of the row from its top
TICK = 0.85  # height of an event tick, as a fraction of its row
TIME_BAR = 34  # room the time scale takes above the bottom of the last plot


def configure(subplot):
    subplot.toolbar = False
    # fastplotlib's own hover box reports vertices relative to the window, not session time.
    subplot.tooltip.enabled = False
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


def _centered(draw, rect, color, text):
    left, top, width, height = rect
    size = imgui.calc_text_size(text)
    draw.add_text((left + (width - size.x) / 2, top + (height - size.y) / 2), color, text)


def _plate(draw, low, high, colors):
    """Dim the data behind a scale bar and its label."""
    draw.add_rect_filled(low, high, u32(colors.surface, 0.8), 4)


class View:
    """A named subplot. The viewer lays out the visible ones and skips the rest."""

    def __init__(self, subplot, name, type_name, colors):
        configure(subplot)
        self.subplot = subplot
        self.name = str(name)
        self.type_name = type_name  # of the source, as listed in the menu
        self.visible = True
        self.set_theme(colors)

    def set_theme(self, colors):
        self.colors = colors
        self.subplot.frame.plane.material.color = colors.divider
        self.subplot.background_color = (colors.surface,)

    def set_visible(self, visible):
        self.visible = visible
        self.subplot.scene.visible = self.subplot.frame.plane.visible = visible

    def title(self, draw, hovered):
        left, top, _, _ = self.subplot.viewport.rect
        color = self.colors.bright if hovered else self.colors.muted
        draw.add_text((left + LABEL[0], top + LABEL[1]), u32(color), self.name)


class Layer:
    """One placement. Only the immutable worker result is shared between panels."""

    def __init__(self, panel, track, slot=0):
        self.panel = panel
        self.track = track
        self.name = track.name
        self.slot = slot
        self.visible = True
        self.data = None
        self.graphic = None
        self.samples = None
        self.custom_color = None

    @property
    def enabled(self):
        groups = self.track.groups
        return self.visible and (groups is None or groups.shown.any())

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
        for graphic in (self.graphic, self.samples):
            if graphic is not None:
                graphic.colors = self.color


class TraceLayer(Layer):
    """A line and, when zoomed in, its individual samples."""

    def __init__(self, panel, track, slot=0):
        super().__init__(panel, track, slot)
        single = len(track.labels) == 1
        self._colored = None
        initial = np.zeros((2, 2), dtype=np.float32)
        self.graphic = panel.subplot.add_line(
            initial, colors=self.color, thickness=4 if single else 1
        )
        self.samples = panel.subplot.add_scatter(
            initial, colors=self.color, sizes=8 if single else 5, mode="simple"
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

    def recolor(self):
        # A stack is one contiguous line buffer, including its row separators.
        table = self.panel.row_colors
        self._colored = None
        if self.graphic.visible:
            self._colored = self.graphic.data.buffer.draw_range[1], self.samples.visible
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
                rows = graphic.colors.buffer.data[:count].reshape(len(table), -1, 4)
                rows[:] = table[self.panel.order, None]
                graphic.colors.buffer.update_range(0, count)

    def plot(self, scale, *, reordered=False):
        if self.data.low > self.data.high:
            self.graphic.visible = self.samples.visible = False
            return
        # One NaN separator per row lets a single line draw the whole stack.
        xy = scale.project(self.data.xy, self.panel.order)
        _upload(self.graphic, xy.reshape(-1, 2))
        if self.data.xy.shape[1] <= max(1, self.panel.subplot.viewport.rect[2] / 22):
            _upload(self.samples, xy[:, :-1].reshape(-1, 2))
        else:
            self.samples.visible = False
        if reordered or self._colored != (
            self.graphic.data.buffer.draw_range[1],
            self.samples.visible,
        ):
            self.recolor()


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
            edge_width=3,
            edge_colors=np.zeros((capacity, 4), dtype=np.float32),
        )
        self.graphic.world_object.material.aa = True
        self.graphic.visible = False

    def recolor(self):
        count = self.graphic.data.buffer.draw_range[1]
        if not self.graphic.visible or not count:
            return
        rows = -self.data[:, 1].astype(np.intp)
        table = self.panel.row_colors
        if table is None:
            table = rgba(self.panel.colors.events)
        buffer = self.graphic.edge_colors.buffer
        buffer.data[:count] = table[rows % len(table)]
        buffer.update_range(0, count)

    def plot(self):
        if len(self.data) > self.graphic.data.buffer.nitems:
            self._ticks(1 << (len(self.data) - 1).bit_length())
        _upload(self.graphic, self.data)
        if self.panel.sort_field is not None and len(self.data):
            rows = -self.data[:, 1].astype(np.intp)
            self.graphic.data[: len(rows), 1] = -self.panel.positions[rows]
        self.recolor()


class BandLayer(Layer):
    """The same selection can fill a panel or form a numbered interval row."""

    lane = 0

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
        split = groups and groups.separate and self.panel.track.kind == "intervals"
        return int(groups.shown.sum()) if split else 1

    def category_color(self, code):
        palette = (self.panel.colors.interval, *self.panel.colors.bands)
        return palette[(self.slot + code) % len(palette)]

    def edges(self, codes):
        """Top and bottom fractions within a dedicated interval panel."""
        lane = self.lane
        groups = self.track.groups
        if groups and groups.separate:
            lane = lane + groups.positions[codes]
        return (lane + BAND[0]) / self.panel.lanes, (lane + BAND[1]) / self.panel.lanes

    def recolor(self):
        if self.data is not None:
            self.plot()

    def plot(self):
        bounds = self.data.paint
        codes = self.data.paint_codes
        groups = self.track.groups
        colors = self.panel.colors
        if groups:
            shown = groups.shown[codes]
            bounds, codes = bounds[shown], codes[shown]
            palette = mesh_colors((colors.interval, *colors.bands))
            ink = palette[(self.slot + codes) % len(palette)]
        else:
            ink = mesh_colors([self.color])
        if self.panel.track.kind == "intervals":
            top, bottom = self.edges(codes)
            low, high = 0.5 - bottom, 0.5 - top
        else:
            low, high = 0.5 - len(self.panel.labels), 0.5
        self.graphic = _quads(self.panel.subplot, self.graphic, bounds, low, high, ink)
        if self.graphic is not None:
            blend = self.panel.track.kind != "intervals" and self.panel.lanes > 1
            material = self.graphic.world_object.material
            opacity = 0.72 if blend else 1.0
            if material.opacity != opacity:
                material.opacity = opacity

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
        x, y = self.reader.columns
        if self.data is None or self.data.current is None:
            return f"{x} × {y}  ·  No current state"
        t, a, b = self.data.current
        return f"{t:.6f} s\nX  ·  {x}   {a:.6g}\nY  ·  {y}   {b:.6g}"

    def overlay(self, hovered, waiting):
        draw = imgui.get_background_draw_list()
        area = self.subplot.viewport
        self.panel.title(draw, hovered)
        ink = u32(self.panel.colors.muted)
        if waiting > GRACE:
            _centered(draw, area.rect, ink, "Loading…")
        elif self.data is not None and self.data.bounds is None:
            _centered(draw, area.rect, ink, "No data in view")
        io = imgui.get_io()
        if hovered and io.key_shift and not io.want_capture_mouse:
            imgui.set_tooltip(self.describe())


class Panel(View):
    """A time panel can temporarily display a pair of its columns in space."""

    def __init__(self, subplot, track, colors, unit):
        self.track = track
        self.labels = track.labels
        self.order = track.row_order(None)
        self.positions = self.order
        self.sort_field = None
        self.descending = False
        self.mapping = None
        self.row_colors = None
        self.unit = unit
        self.scale = TraceScale()
        self.layers = {}
        self.state = None
        self.selected = None
        self._fitted = ()
        super().__init__(subplot, track.name, type(track.source).__name__, colors)
        subplot.controller.enabled = False
        subplot.camera.maintain_aspect = False
        subplot.y_range = (0.5 - len(self.labels), 0.5)
        self.primary = self.place(track)

    def place(self, track, slot=0):
        if track.kind == "events":
            layer = EventLayer(self, track)
        elif track.kind == "trace":
            layer = TraceLayer(self, track, slot)
        else:
            layer = BandLayer(self, track, slot)
        self.layers[track.name] = layer
        return layer

    def detach(self, name):
        self.layers.pop(name).remove()
        if self.selected == name:
            self.selected = None

    @property
    def graphic(self):
        return (self.state or self.primary).graphic

    @property
    def bands(self):
        return self.primary.data if self.track.kind == "intervals" else None

    @property
    def shade(self):
        """First interval mesh behind the data, if present."""
        return next(
            (
                layer.graphic
                for layer in self.layers.values()
                if layer is not self.primary and isinstance(layer, BandLayer)
            ),
            None,
        )

    @property
    def interval(self):
        """Selected visible interval track, defaulting to the first one."""
        active = [
            layer
            for layer in self.layers.values()
            if layer.enabled and isinstance(layer, BandLayer)
        ]
        if active:
            selected = self.layers.get(self.selected)
            return (selected if selected in active else active[0]).track
        return None

    @property
    def lanes(self):
        return max(
            1,
            sum(layer.lanes for layer in self.layers.values() if isinstance(layer, BandLayer)),
        )

    def set_theme(self, colors):
        super().set_theme(colors)
        if self.state is not None:
            self.state.set_theme(colors)
        if self.mapping is not None:
            self.row_colors = self.mapping.table(colors)
        for layer in self.layers.values():
            layer.recolor()

    def set_visible(self, visible):
        super().set_visible(visible)
        self.subplot.controller.enabled = visible and self.state is not None

    def set_state(self, reader, *, equal_aspect=True):
        if reader is None:
            self.state.remove()
            self.state = None
            return
        if self.state is None:
            for layer in self.layers.values():
                layer.clear()
            self.state = StateSpace(self)
            self.subplot.controller.enabled = self.visible
        self.state.configure(reader, equal_aspect)

    def readers(self, *, enabled_only=True):
        """The active representation determines which sources to schedule."""
        if self.state is not None:
            return self.state.reader.readers()
        return {
            layer.track.read_key: layer.track.read
            for layer in self.layers.values()
            if not enabled_only or layer.enabled
        }

    def refit(self):
        if self.state is not None:
            self.state.refit()
        else:
            self.amplitude(0)

    def sort_by(self, field, descending):
        self.order = self.track.row_order(field, descending)
        self.positions = self.order.argsort()
        self.labels = np.asarray(self.track.labels)[self.order]
        self.sort_field, self.descending = field, descending
        if self.primary.data is not None:
            if self.track.kind == "events":
                self.primary.plot()
            else:
                self.primary.plot(self.scale, reordered=True)

    def color_by(self, field, mode, limits):
        if field is None:
            self.mapping = self.row_colors = None
        else:
            values = self.track.color_values(field, mode == "categorical")
            self.mapping = RowColors(field, values, mode, limits)
            self.row_colors = self.mapping.table(self.colors)
        self.primary.recolor()

    def set_scale(self, mode, locked, limits):
        if mode == "independent" and len(self.labels) > 1 and limits is None:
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
        self._plot_traces(refit=False)

    def present(self, results, refresh=False):
        """Resolve live placements against one window, including after a late read."""
        if self.state is not None:
            self.state.present(results if self.visible else {})
            return
        changed = False
        lane = 0
        for layer in self.layers.values():
            if refresh and isinstance(layer, BandLayer):
                layer.lane = lane
                lane += layer.lanes
            data = results.get(layer.track.read_key) if self.visible and layer.enabled else None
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
        if self.visible and self.track.kind == "trace":
            # Changing contributors refits the union, while panning only expands it.
            names = tuple(
                name
                for name, layer in self.layers.items()
                if isinstance(layer, TraceLayer) and layer.data is not None
            )
            if changed or names != self._fitted:
                self._plot_traces(refit=names != self._fitted)
                self._fitted = names

    def amplitude(self, direction):
        """Adjust this panel from the displayed samples without another read."""
        if direction:
            self.scale.gain = min(32, max(1 / 32, self.scale.gain * 2**direction))
        else:
            self.scale = TraceScale(independent=self.scale.independent)
        self._plot_traces(refit=not direction)

    def _plot_traces(self, refit):
        layers = [
            layer
            for layer in self.layers.values()
            if isinstance(layer, TraceLayer) and layer.data is not None
        ]
        self.scale.fit([layer.data for layer in layers], len(self.labels) > 1, refit=refit)
        for layer in layers:
            layer.plot(self.scale)

    def _draw_bands(self, draw, rect, offset, span):
        """Only the active intervals and wide label candidates need an ImGui pass."""
        left, top, width, height = rect
        mid = left + width / 2
        factor = width / span
        ink = u32(self.colors.interval_label)
        draw.push_clip_rect((left, top), (left + width, top + height))
        for layer in self.layers.values():
            bands = layer.data
            if bands is None:
                continue
            active = layer.active(offset)
            candidates = bands.labels
            if active is not None and active not in candidates:
                candidates = (*candidates, active)
            for i in candidates:
                code = None if bands.codes is None else bands.codes[i]
                if code is not None and not layer.track.groups.shown[code]:
                    continue
                x0, x1 = mid + (bands.bounds[i] - offset) * factor
                if x1 < left or x0 > left + width:
                    continue
                y0, y1 = (top + edge * height for edge in layer.edges(code))
                if i == active:
                    draw.add_rect_filled(
                        (x0, y0), (max(x1, x0 + 1), y1), u32(self.colors.interval_active, 0.65)
                    )
                    if x1 - x0 < 24:
                        continue
                text = f"#{bands.ids[i]}"
                size = imgui.calc_text_size(text)
                if x1 - x0 > size.x + 16 and size.y < y1 - y0:
                    draw.add_text((x0 + 8, (y0 + y1 - size.y) / 2), ink, text)
        draw.pop_clip_rect()

    def _amplitude_bar(self, draw, rect, lift):
        """A vertical bar of a round amplitude near the right edge, as in proto01."""
        left, top, width, height = rect
        limit = min(80, 0.3 * height, height - 31 - lift)
        if limit < 12:
            return
        scale = self.scale
        label = ""
        if scale.independent:
            mouse = imgui.get_io().mouse_pos
            if not self.subplot.viewport.is_inside(*mouse):
                return
            row = min(len(self.labels) - 1, int((mouse.y - top) / height * len(self.labels)))
            scale = scale.row(self.order[row])
            label = f"{self.labels[row]}  ·  "
        distance, length = scale.bar(height / len(self.labels), limit)
        text = f"{label}{distance:g} {self.unit}".strip()
        size = imgui.calc_text_size(text)
        x = math.floor(left + width - max(46, size.x + 26))
        y = top + height - 19 - lift
        _plate(draw, (x - 8, y - length - 6), (x + size.x + 16, y + 6), self.colors)
        ink = u32(self.colors.bright)
        draw.add_line((x, y - length), (x, y), ink, 1.5)
        draw.add_text((x + 8, y - (length + size.y) / 2), ink, text)

    def describe(self, t, row):
        """Describe every visible contributor at the pointer's session time."""
        row = self.order[row]
        info = [self.track.describe(t, row) if self.primary.enabled else f"{t:.5f} s"]
        for layer in self.layers.values():
            if not layer.visible:
                continue
            track = layer.track
            if isinstance(layer, TraceLayer) and layer.data is not None:
                sample = track.sample_at(layer.data, t, row)
                if sample is not None:
                    time, value = sample
                    info.append(
                        f"{layer.name}  ·  {time:.5f} s  ·  {value:.6g} {self.unit}".strip()
                    )
            elif layer is not self.primary and track.interval_at(t) is not None:
                details = track.describe(t, 0).split("\n", 1)[1]
                info.append(f"{layer.name} {details}")
        return "\n".join(info)

    @property
    def has_trace(self):
        return any(
            isinstance(layer, TraceLayer) and layer.graphic.visible
            for layer in self.layers.values()
        )

    def inspect(self, t, row, mouse_y):
        info = self.describe(t, row)
        if self.has_trace:
            left, top, width, height = self.subplot.viewport.rect
            dy = height / len(self.labels)
            scale = self.scale.row(self.order[row])
            value = scale.center + (row + 0.5 - (mouse_y - top) / dy) * scale.spacing
            draw = imgui.get_background_draw_list()
            draw.add_line((left, mouse_y), (left + width, mouse_y), u32(self.colors.muted, 0.5))
            info += f"\ny = {value:.6g} {self.unit}"
        imgui.set_tooltip(info)

    def overlay(self, offset, span, waiting, scales, lift):
        # The ImGui background sits above the plots and below hover tooltips.
        draw = imgui.get_background_draw_list()
        rect = self.subplot.viewport.rect
        _, _, width, height = rect
        if width <= 0 or height <= 0:
            return
        if self.track.kind == "intervals":
            self._draw_bands(draw, rect, offset, span)
        muted = u32(self.colors.muted)
        if waiting > GRACE:
            _centered(draw, rect, muted, "Loading…")
        else:
            loaded = [
                layer
                for layer in self.layers.values()
                if layer.track.kind == self.track.kind and layer.data is not None
            ]
            if loaded and not any(
                layer.graphic is not None and layer.graphic.visible for layer in loaded
            ):
                _centered(draw, rect, muted, "No data in view")
        if self.track.kind == "events":
            # Ticks nearly fill their rows, whatever the height of the plot.
            tick = min(24, max(3, round(TICK * height / len(self.labels))))
            if tick != self.primary.tick:
                self.primary.tick = self.graphic.sizes = tick
        if scales and self.has_trace:
            self._amplitude_bar(draw, rect, lift)


def time_bar_fits(rect):
    _, _, width, height = rect
    return min(200, 0.15 * width) >= 24 and height >= 44


def _time_bar(draw, rect, span, colors):
    """A horizontal bar of a round duration in the bottom-right corner."""
    left, top, width, height = rect
    if not time_bar_fits(rect):
        return
    limit = min(200, 0.15 * width)
    seconds = nice_distance(span * limit / width)
    length = seconds / span * width
    text = duration(seconds)
    size = imgui.calc_text_size(text)
    x1 = math.floor(left + width - 18)
    x0 = x1 - length
    y = math.floor(top + height - 29)
    label = min((x0 + x1 - size.x) / 2, x1 - size.x)
    _plate(draw, (min(x0, label) - 8, y - 8), (x1 + 8, y + size.y + 10), colors)
    ink = u32(colors.bright)
    draw.add_line((x0, y), (x1, y), ink, 1.5)
    draw.add_text((label, y + 6), ink, text)


def _rule(draw, top, bottom, x, color):
    """A filled pixel column, which stays crisp at any display scale."""
    draw.add_rect_filled((x, top), (x + 1, bottom), color)


def time_bar_host(panels):
    """The lowest plot of traces or events, else the lowest plot."""
    data = [panel for panel in panels if panel.track.kind != "intervals"]
    return (data or panels)[-1]


def timeline(panels, center, span, loop, scales, pointer):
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
        rule(mid, u32(colors.accent))
    if scales:
        _time_bar(draw, time_bar_host(panels).subplot.viewport.rect, span, colors)


class Camera(View):
    """One image with independent pan and zoom. Keep only its last texture."""

    def __init__(self, subplot, name, video, colors):
        super().__init__(subplot, name, "Video", colors)
        self.video = video
        self.graphic = None
        self.index = None
        self.wanted = None
        self.caught_up = perf_counter()

    def set_visible(self, visible):
        super().set_visible(visible)
        # A hidden image must not pan or zoom under the views that took its place.
        self.subplot.controller.enabled = visible
        # Its frame is not decoded while hidden. Count the grace from its return.
        self.caught_up = perf_counter()

    def reset(self):
        if self.graphic is not None and self.graphic.visible:
            self.subplot.auto_scale(maintain_aspect=True, zoom=1.0)

    def update(self, index, pixels):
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
            self.subplot.auto_scale(maintain_aspect=True, zoom=1.0)
        self.index = index

    def sync(self, center):
        self.wanted = self.video.index_at(center)
        if self.wanted in (None, self.index):
            self.caught_up = perf_counter()
        if self.graphic is not None:
            # Keep the previous frame while the next decodes. Hide only outside coverage.
            visible = self.wanted is not None
            if visible != self.graphic.visible:
                self.graphic.visible = visible

    def overlay(self, hovered):
        area = self.subplot.viewport
        left, top, width, height = area.rect
        draw = imgui.get_background_draw_list()
        late = perf_counter() - self.caught_up > GRACE
        if self.wanted is None or (late and self.graphic is None):
            status = "Outside recording" if self.wanted is None else "Loading frame…"
            _centered(draw, area.rect, u32(self.colors.muted), status)
        elif late:
            # A thin accent edge marks a frame that has trailed the cursor for a while.
            edge = (left + 1, top + 1), (left + width - 1, top + height - 1)
            draw.add_rect(*edge, u32(self.colors.accent, 0.75), thickness=2.0)
        self.title(draw, hovered)
        if self.wanted is None or self.graphic is None:
            return
        io = imgui.get_io()
        if io.key_shift and area.is_inside(*io.mouse_pos):
            t = self.video.t[self.index]
            imgui.set_tooltip(f"{self.name}  ·  frame {self.index}  ·  {t:.5f} s")
