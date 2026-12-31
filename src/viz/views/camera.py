"""A video as a view: its last frame, and the body parts on it."""

import math
from time import perf_counter

import numpy as np
from imgui_bundle import imgui

from ..style import overlays
from ..style.coloring import EACH, Paint
from ..style.colormaps import colormap
from ..style.theme import PALETTES, u32
from .base import GRACE, Hover, View
from .buffers import tint, upload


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
        self._fit_pending = True  # whether the camera waits for a picture to fit
        self.index = None  # of the frame on display
        self.wanted = None  # index of the frame at the cursor, None outside the recording
        self.caught_up = perf_counter()  # the last time that no frame was missing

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

    def write_live(self, value, i):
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
        self.index = None  # until all of it is there, or a failure would leave a mixture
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

    def accepts(self, index, time):
        """Whether a frame that has arrived is closer to this time than the one on display.

        A late one, as after a pause, would only flash up before the right one returns.
        """
        wanted = self.video.index_at(time)
        if wanted is None or self.index is None:
            return True
        return abs(index - wanted) < abs(self.index - wanted)

    def sync(self, time):
        self.wanted = self.video.index_at(time)
        if self.wanted in (None, self.index):
            self.caught_up = perf_counter()
        if self.graphic is None:
            return
        # Keep the previous frame and its pose together while the next decodes.
        visible = self.wanted is not None and self.index is not None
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
        left, _, width, _ = self.subplot.viewport.rect
        size = imgui.calc_text_size(name)
        # A name that would pass the right edge goes to the other side, if that has more room.
        turned = x + 21 + size.x > left + width and x > left + width / 2
        x, y = x - 16 - size.x if turned else x + 16, y - size.y / 2
        overlays.plate(draw, x, y, size, colors)
        draw.add_text((x, y), u32(colors.bright), name)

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
