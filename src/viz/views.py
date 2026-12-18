"""Persistent fastplotlib graphics and their screen-space overlays."""

import math
from time import perf_counter

import numpy as np
from imgui_bundle import imgui

from . import theme
from .theme import u32

GRACE = 0.4  # seconds a view may trail the cursor before it is marked, as in Rerun


def configure(subplot):
    subplot.toolbar = False
    # fastplotlib's own hover box reports vertices relative to the window, not session time.
    subplot.tooltip.enabled = False
    subplot.title = ""
    subplot.title.font_size = 1
    subplot.frame.resize_handle.visible = False
    subplot.frame.spacing.update(title_flanks=2, resize_handle_space=2, bottom=3)
    subplot.background_color = (theme.SURFACE,)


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


class Panel:
    """A time plot. The viewer is the only writer of its horizontal range."""

    def __init__(self, subplot, track, gutter):
        configure(subplot)
        self.subplot = subplot
        self.track = track
        self.labels = track.labels
        self.spacing = 0.0
        self.bands = None
        self.graphic = None
        subplot.docks["left"].background_color = (theme.RAISED,)
        subplot.docks["left"].size = gutter
        subplot.controller.enabled = False
        subplot.camera.maintain_aspect = False
        subplot.y_range = (0.5 - len(self.labels), 0.5)

        initial = np.zeros((2, 2), dtype=np.float32)
        if track.kind == "events":
            self.graphic = subplot.add_scatter(
                initial,
                markers="tick",
                sizes=16 if len(self.labels) == 1 else 12,
                edge_width=1.5,
                edge_colors=theme.EVENT,
            )
        elif track.kind == "trace":
            self.graphic = subplot.add_line(initial, colors=theme.TRACE, thickness=1.3)
            self.samples = subplot.add_scatter(
                initial, colors=theme.TRACE, sizes=5, mode="simple"
            )
            self.samples.visible = False
        if self.graphic is not None:
            self.graphic.visible = False

    def update(self, data):
        if self.track.kind == "intervals":
            self.bands = data
            self._update_bands()
            return
        if self.track.kind == "events":
            _upload(self.graphic, data)
            return
        xy = data
        # Expand the shared range only when a peak would cross into another row.
        y = xy[:, :, 1]
        peak = float(np.max(np.abs(y), where=np.isfinite(y), initial=0.0))
        if 2 * peak > self.spacing:
            self.spacing = 2.2 * peak
        y /= self.spacing or 1.0
        y -= np.arange(len(self.labels))[:, None]
        # At high zoom a single sample must still be visible.
        if xy.shape[1] <= max(1, self.subplot.viewport.rect[2] / 22):
            _upload(self.samples, xy.reshape(-1, 2))
        else:
            self.samples.visible = False
        # A NaN between rows lets one line graphic draw the whole stack.
        if xy.shape[1]:
            xy = np.pad(xy, ((0, 0), (0, 1), (0, 0)), constant_values=np.nan)
        _upload(self.graphic, xy.reshape(-1, 2))

    def _update_bands(self):
        """One mesh with a quad per visible interval, including in Figure exports."""
        count = len(self.bands.ids)
        if not count:
            if self.graphic is not None:
                self.graphic.visible = False
            return
        if self.graphic is None or count > self.graphic.indices.buffer.nitems:
            if self.graphic is not None:
                self.subplot.delete_graphic(self.graphic)
            capacity = 1 << (count - 1).bit_length()
            vertices = np.zeros((4 * capacity, 3), dtype=np.float32)
            vertices[:, 1] = np.tile([-0.2, -0.2, 0.2, 0.2], capacity)
            quads = np.arange(4 * capacity, dtype=np.int32).reshape(-1, 4)
            self.graphic = self.subplot.add_mesh(
                vertices, quads, mode="basic", colors=theme.INTERVAL
            )
        self.graphic.positions[: 4 * count, 0] = self.bands.bounds[:, [0, 1, 1, 0]].ravel()
        self.graphic.indices.buffer.draw_range = 0, count
        self.graphic.visible = True

    def _draw_bands(self, draw, rect, bands, offset, span, *, tint):
        """Use the same local origin and visible range as the line vertices."""
        left, top, width, height = rect
        mid = left + width / 2
        box_height = height * 0.4
        y0 = top + (height - box_height) / 2
        y1 = y0 + box_height
        ends = mid + (bands.bounds - offset) * (width / span)
        fill = u32(theme.INTERVAL_TINT, 0.05) if tint else u32(theme.INTERVAL_ACTIVE)
        ink = u32(theme.INTERVAL_LABEL)
        draw.push_clip_rect((left, top), (left + width, top + height))
        for label, (x0, x1) in zip(bands.ids, ends):
            if x1 < left or x0 > left + width:
                continue
            active = x0 <= mid <= x1
            x1 = max(x0 + 1, x1)
            if tint:
                draw.add_rect_filled((x0, top), (x1, top + height), fill)
                continue
            if active or x1 - x0 <= 1:
                draw.add_rect_filled((x0, y0), (x1, y1), fill)
            if x1 - x0 < 24:
                continue
            text = f"#{label}"
            size = imgui.calc_text_size(text)
            if x1 - x0 > size.x + 16 and size.y < box_height:
                draw.add_text((x0 + 8, (y0 + y1 - size.y) / 2), ink, text)
        draw.pop_clip_rect()

    def overlay(self, offset, span, tint, waiting):
        # The ImGui background sits above the plots and below hover tooltips.
        draw = imgui.get_background_draw_list()
        rect = self.subplot.viewport.rect
        left, top, width, height = rect
        if width <= 0 or height <= 0:
            return
        if self.bands is not None:
            self._draw_bands(draw, rect, self.bands, offset, span, tint=False)
        elif tint is not None and self.graphic is not None:
            self._draw_bands(draw, rect, tint, offset, span, tint=True)
        mid = left + width / 2
        draw.add_line((mid, top), (mid, top + height), u32(theme.TEXT, 0.6), 1.0)
        muted = u32(theme.MUTED)
        if waiting > GRACE:
            draw.add_text((left + 12, top + 10), muted, "Loading…")
        elif self.graphic is None or not self.graphic.visible:
            draw.add_text((left + 12, top + 10), muted, "No data in view")
        dy = height / len(self.labels)
        for row in range(0, len(self.labels), max(1, math.ceil(15 / dy))):
            label = str(self.labels[row])[:18]
            size = imgui.calc_text_size(label)
            y = top + (row + 0.5) * dy
            draw.add_text((left - 10 - size.x, y - size.y / 2), muted, label)


class Camera:
    """One image with independent pan and zoom. Keep only its last texture."""

    def __init__(self, subplot, name, video):
        configure(subplot)
        self.subplot = subplot
        self.name = name
        self.video = video
        self.graphic = None
        self.index = None
        self.wanted = None
        self.caught_up = perf_counter()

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

    def overlay(self):
        area = self.subplot.viewport
        left, top, width, height = area.rect
        draw = imgui.get_background_draw_list()
        late = perf_counter() - self.caught_up > GRACE
        if self.wanted is None or (late and self.graphic is None):
            status = "Outside recording" if self.wanted is None else "Loading frame…"
            label = f"{self.name}  ·  {status}"
            size = imgui.calc_text_size(label)
            point = (left + (width - size.x) / 2, top + (height - size.y) / 2)
            draw.add_text(point, u32(theme.MUTED), label)
        elif late:
            # A thin amber edge marks a frame that has trailed the cursor for a while.
            edge = (left + 1, top + 1), (left + width - 1, top + height - 1)
            draw.add_rect(*edge, u32(theme.WARNING, 0.75), thickness=2.0)
        if self.wanted is None or self.graphic is None:
            return
        io = imgui.get_io()
        if io.key_shift and area.is_inside(*io.mouse_pos):
            t = self.video.t[self.index]
            imgui.set_tooltip(f"{self.name}  ·  frame {self.index}  ·  {t:.5f} s")
