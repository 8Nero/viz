"""Panels, spatial cameras and their active layers."""

import math
from time import perf_counter
from typing import NamedTuple

import numpy as np
from imgui_bundle import imgui

from . import overlays
from .layers import BandLayer, EventLayer, HeatmapLayer, TraceLayer, upload
from .scales import TraceScale, number
from .theme import IntervalColors, RowColors, row_mode, u32

GRACE = 0.4  # seconds a view may trail the cursor before it is marked, as in Rerun
TICK = 0.85  # height of an event tick, as a fraction of its row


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
        x, y = left + overlays.LABEL[0], top + overlays.LABEL[1]
        size = imgui.calc_text_size(self.name)
        color = self.colors.bright if hovered else self.colors.text
        draw.push_clip_rect((left, top), (left + width, top + height))
        overlays.plate(draw, x, y, size, self.colors)
        draw.add_text((x, y), u32(color), self.name)
        draw.pop_clip_rect()
        return x, min(x + size.x, left + width), y

    def show_problem(self, draw, text, waiting):
        """Say why a read failed, below the name and legend or beside the name in a slim row."""
        left, top, width, height = self.subplot.viewport.rect
        slim = height < 56  # too low for two lines below the name
        side = overlays.LABEL[0] + (imgui.calc_text_size(self.name).x + 16 if slim else 0)
        wrap = max(40, width - 2 * side)
        size = imgui.calc_text_size(text, wrap_width=wrap)
        x = left + max(overlays.LABEL[0], (width - size.x) / 2)
        y = top + max(overlays.LABEL[1] if slim else 28, (height - size.y) / 2)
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
            upload(self.reference, cloud.xy if cloud is not None else ())
        if data is not self.data:
            self.data = data
            xy = data.xy if data is not None else ()
            upload(self.graphic, xy)
            upload(self.samples, xy)
            current = data.current if data is not None else None
            upload(self.marker, [current[1:]] if current is not None else ())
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
            overlays.box(draw, self.panel, (low + high) / 2, high - low)
        self.panel.show_status(draw, waiting, problem)
        io = imgui.get_io()
        if hovered and io.key_shift and not io.want_capture_mouse:
            if self.data is not None and self.data.current is not None:
                _, x, y = self.data.current
                point = self.subplot.map_world_to_screen((x, y, 0))
                left, top, width, height = area.rect
                draw.push_clip_rect((left, top), (left + width, top + height))
                overlays.marker(draw, point, self.panel.colors, 9)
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
        self._fitted = []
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
        self._plot_traces(refit=True)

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
        self._plot_traces()

    def clear(self):
        """Hide any partial uploads after a failed presentation."""
        if self.state is not None:
            self.state.present({})
        else:
            for layer in self.layers.values():
                layer.clear()

    def present(self, results, failures, refresh=False):
        """Resolve live placements against one window, including after a late read."""
        if self.state is not None:
            self.state.present(results if self.visible else {})
            return
        changed = False
        traces = []
        lane = 0
        for layer in self.time_layers:
            if refresh and isinstance(layer, BandLayer):
                layer.lane = lane
                lane += layer.lanes
            key = layer.reader.read_key
            active = self.visible and layer.enabled
            data = results.get(key) if active else None
            # A failed trace keeps its share of the fit so the others don't jump.
            trace = isinstance(layer, TraceLayer)
            if trace and active and (data is not None or key in failures):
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
        if self.visible and self.track.kind == "trace" and self.heatmap is None:
            # Changing contributors refits the union, while panning only expands it.
            refit = traces != self._fitted
            if changed or refit:
                self._plot_traces(refit=refit)
                self._fitted = traces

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
        self._plot_traces(refit=not direction)

    @property
    def _loaded_traces(self):
        return [
            layer
            for layer in self.layers.values()
            if isinstance(layer, TraceLayer) and layer.data is not None
        ]

    def _plot_traces(self, *, refit=False):
        layers = self._loaded_traces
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

    def samples_at(self, t, row):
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
        return self.describe_hover(self.hover_at(t, row), self.samples_at(t, row))

    def describe_hover(self, hover, samples, focus=None, event=None):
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

    def show_status(self, draw, waiting, problem):
        """A read error takes priority over loading and empty-window messages."""
        if problem:
            self.show_problem(draw, problem, waiting)
            return
        if self.state is None and not len(self.labels):
            kind = "units" if self.track.is_group else "channels"
            text = f"No {kind} selected"
        elif waiting > GRACE:
            text = "Loading…"
        elif self._empty_window():
            text = "No data in view"
        else:
            return
        overlays.centered(draw, self.subplot.viewport.rect, u32(self.colors.hint), text)

    def _empty_window(self):
        if self.state:
            return self.state.data is not None and self.state.data.bounds is None
        loaded = False
        for layer in self.layers.values():
            if layer.track.kind == self.track.kind and layer.data is not None:
                if layer.graphic is not None and layer.graphic.visible:
                    return False
                loaded = True
        return loaded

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
        self.show_status(draw, waiting, problem)
        if not len(self.labels):
            return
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
                overlays.amplitude_bar(self, draw, rect, lift, inspected_row)
            elif guides == "bars":
                overlays.amplitude_bar(self, draw, rect, lift)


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
        self.key = name  # The decoder uses the original mapping key, even for non-text IDs.
        self.video = video
        self.graphic = None
        self._fit_pending = True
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
            # Images arrive after Figure.show(), which normally flips the y-axis.
            self.subplot.camera.local.scale_y = -1
        if pose is not None:
            points, lines = pose
            upload(self.points, points)
            if self.connections is not None:
                upload(self.connections, lines)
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
        if visible and self._fit_pending:
            self.reset()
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
            overlays.centered(draw, area.rect, u32(self.colors.hint), status)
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
