"""Persistent fastplotlib graphics and their screen-space overlays."""

import math
from functools import partial
from time import perf_counter

import numpy as np
from imgui_bundle import imgui

from .scales import TraceScale, duration, nice_distance
from .theme import rgba, u32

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
        if graphic is not None:
            subplot.delete_graphic(graphic)
        capacity = 1 << (count - 1).bit_length()
        vertices = np.zeros((4 * capacity, 3), dtype=np.float32)
        vertices[:, 1] = np.tile([low, low, high, high], capacity)
        quads = np.arange(4 * capacity, dtype=np.int32).reshape(-1, 4)
        graphic = subplot.add_mesh(vertices, quads, mode="basic", colors=color)
        # A mesh that had to grow was added after the data. Keep it behind.
        graphic.world_object.render_order = -1
    graphic.positions[: 4 * count, 0] = bounds[:, [0, 1, 1, 0]].ravel()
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


class Panel(View):
    """A time plot. The viewer is the only writer of its horizontal range."""

    def __init__(self, subplot, track, colors, unit):
        self.track = track
        self.labels = track.labels
        self.unit = unit
        self.scale = TraceScale()
        self.trace = None
        self.bands = None
        self.graphic = None
        self.samples = None
        self.shade = None  # the session's only interval set, behind the top plot
        self.stale = True  # nothing read since this plot was created or shown again
        self._tick = 12
        super().__init__(subplot, track.name, type(track.source).__name__, colors)
        subplot.controller.enabled = False
        subplot.camera.maintain_aspect = False
        subplot.y_range = (0.5 - len(self.labels), 0.5)

        initial = np.zeros((2, 2), dtype=np.float32)
        if track.kind == "events":
            self._ticks(2)
        elif track.kind == "trace":
            single = len(self.labels) == 1
            self.graphic = subplot.add_line(
                initial, colors=self._ink, thickness=4 if single else 1
            )
            self.samples = subplot.add_scatter(
                initial, colors=self._ink, sizes=8 if single else 5, mode="simple"
            )
            self.samples.world_object.material.aa = True
            self.samples.visible = False
            # Smooth only the trace edges, without supersampling the canvas.
            self.graphic.world_object.material.aa = True
            self.graphic.visible = False

    @property
    def _ink(self):
        return self.colors.trace if len(self.labels) == 1 else self.colors.stack

    def _ticks(self, capacity):
        """A scatter with room for this many events, each in the color of its row."""
        if self.graphic is not None:
            self.subplot.delete_graphic(self.graphic)
        self.graphic = self.subplot.add_scatter(
            np.zeros((capacity, 3), dtype=np.float32),
            markers="tick",
            sizes=self._tick,
            edge_width=3,
            edge_colors=np.zeros((capacity, 4), dtype=np.float32),
        )
        self.graphic.world_object.material.aa = True
        self.graphic.visible = False

    def _color_events(self):
        count = self.graphic.data.buffer.draw_range[1]
        if not self.graphic.visible or not count:
            return
        rows = -self.graphic.data.value[:count, 1]
        table = rgba(self.colors.events)
        buffer = self.graphic.edge_colors.buffer
        buffer.data[:count] = table[rows.astype(np.intp) % len(table)]
        buffer.update_range(0, count)

    def set_theme(self, colors):
        super().set_theme(colors)
        kind = self.track.kind if self.graphic is not None else None
        if kind == "trace":
            self.graphic.colors = self.samples.colors = self._ink
        elif kind == "events":
            self._color_events()
        elif kind == "intervals":
            self.graphic.colors = colors.interval
        if self.shade is not None:
            self.shade.colors = colors.interval

    def set_visible(self, visible):
        super().set_visible(visible)
        # What was drawn belongs to another window by the time this plot returns.
        self.stale = True
        self.trace = self.bands = None
        for graphic in (self.graphic, self.samples, self.shade):
            if graphic is not None:
                graphic.visible = False

    def clear_shade(self):
        if self.shade is not None:
            self.shade.visible = False

    def update(self, data, shade):
        """Draw one read, over the bands of an interval set if this plot carries them."""
        self.stale = False
        kind = self.track.kind
        bounds = () if shade is None or kind == "intervals" else shade.bounds
        low = 0.5 - len(self.labels)
        self.shade = _quads(self.subplot, self.shade, bounds, low, 0.5, self.colors.interval)
        if kind == "intervals":
            self.bands = data
            low, high = (0.5 - edge for edge in BAND[::-1])
            self.graphic = _quads(
                self.subplot, self.graphic, data.bounds, low, high, self.colors.interval
            )
        elif kind == "events":
            if len(data) > self.graphic.data.buffer.nitems:
                self._ticks(1 << (len(data) - 1).bit_length())
            _upload(self.graphic, data)
            self._color_events()
        else:
            self.trace = data
            self.scale.include(data.low, data.high, len(self.labels) > 1)
            self._plot_trace()

    def amplitude(self, direction):
        """Adjust this plot from the displayed samples without re-reading its source."""
        if direction:
            self.scale.gain = min(32, max(1 / 32, self.scale.gain * 2**direction))
        else:
            self.scale = TraceScale()
            if self.trace is not None:
                self.scale.include(self.trace.low, self.trace.high, len(self.labels) > 1)
        if self.trace is not None:
            self._plot_trace()

    def _plot_trace(self):
        # One NaN separator per row lets a single line draw the whole stack.
        data = self.trace.xy
        if self.trace.low > self.trace.high:
            self.graphic.visible = self.samples.visible = False
            return
        xy = np.pad(data, ((0, 0), (0, 1), (0, 0)), constant_values=np.nan)
        y = xy[:, :, 1]
        y -= self.scale.center
        y /= self.scale.spacing
        y -= np.arange(len(self.labels))[:, None]
        _upload(self.graphic, xy.reshape(-1, 2))
        # At high zoom a single sample must still be visible.
        if data.shape[1] <= max(1, self.subplot.viewport.rect[2] / 22):
            _upload(self.samples, xy[:, :-1].reshape(-1, 2))
        else:
            self.samples.visible = False

    def _draw_bands(self, draw, rect, offset, span):
        """Brighten the interval under the cursor and number the ones with room."""
        left, top, width, height = rect
        mid = left + width / 2
        y0, y1 = (top + edge * height for edge in BAND)
        ends = mid + (self.bands.bounds - offset) * (width / span)
        fill = u32(self.colors.interval_active)
        ink = u32(self.colors.interval_label)
        draw.push_clip_rect((left, top), (left + width, top + height))
        for label, (x0, x1) in zip(self.bands.ids, ends):
            if x1 < left or x0 > left + width:
                continue
            active = x0 <= mid <= x1
            x1 = max(x0 + 1, x1)
            if active or x1 - x0 <= 1:
                draw.add_rect_filled((x0, y0), (x1, y1), fill)
            if x1 - x0 < 24:
                continue
            text = f"#{label}"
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
        distance, length = self.scale.bar(height / len(self.labels), limit)
        text = f"{distance:g} {self.unit}".strip()
        size = imgui.calc_text_size(text)
        x = math.floor(left + width - max(46, size.x + 26))
        y = top + height - 19 - lift
        _plate(draw, (x - 8, y - length - 6), (x + size.x + 16, y + 6), self.colors)
        ink = u32(self.colors.bright)
        draw.add_line((x, y - length), (x, y), ink, 1.5)
        draw.add_text((x + 8, y - (length + size.y) / 2), ink, text)

    def inspect(self, t, row, mouse_y, extra=None):
        info = self.track.describe(t, row)
        if extra:
            info += f"\n{extra}"
        if self.trace is not None and self.graphic.visible:
            left, top, width, height = self.subplot.viewport.rect
            dy = height / len(self.labels)
            value = self.scale.center + (row + 0.5 - (mouse_y - top) / dy) * self.scale.spacing
            draw = imgui.get_background_draw_list()
            draw.add_line((left, mouse_y), (left + width, mouse_y), u32(self.colors.muted, 0.5))
            info += f"\ny = {value:.6g} {self.unit}"
        imgui.set_tooltip(info)

    def overlay(self, offset, span, waiting, scales, hovered, lift):
        # The ImGui background sits above the plots and below hover tooltips.
        draw = imgui.get_background_draw_list()
        rect = self.subplot.viewport.rect
        _, _, width, height = rect
        if width <= 0 or height <= 0:
            return
        if self.bands is not None:
            self._draw_bands(draw, rect, offset, span)
        muted = u32(self.colors.muted)
        if waiting > GRACE:
            _centered(draw, rect, muted, "Loading…")
        elif not self.stale and (self.graphic is None or not self.graphic.visible):
            _centered(draw, rect, muted, "No data in view")
        if self.track.kind == "events":
            # Ticks nearly fill their rows, whatever the height of the plot.
            tick = min(24, max(3, round(TICK * height / len(self.labels))))
            if tick != self._tick:
                self._tick = self.graphic.sizes = tick
        self.title(draw, hovered)
        if scales and self.trace is not None and self.graphic.visible:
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
