"""A path: two columns against each other, with a reference and the current point."""

import numpy as np
from imgui_bundle import imgui

from ..data.adapters import PathSpikes
from ..style import overlays
from ..style.coloring import ONE, TIME, Paint, ValueColors
from .base import Hover
from .buffers import tint, upload


class StateSpace:
    """A fixed reference, a moving path and a cursor in one spatial camera."""

    dimensions = 2
    axis = None  # of a path in 3D, with its name under the pointer
    turning = False
    whole = None  # the corners of what the last fit saw and what came since
    follows = False  # whether a closer view moves along with the current point

    def __init__(self, panel):
        self.panel = panel
        self.subplot = panel.subplot
        self._time_camera = self.subplot.camera.get_state()
        self.reader = None
        self.data = self.cloud = None
        self.current = None  # original time and place of the sample at the cursor
        self.origin = np.zeros(self.dimensions)  # the place that is drawn at zero
        self.ends = None  # what the trace behind the colors of a trail spans in the window
        self._late = False  # whether the path on screen belongs to an earlier choice
        self._fit_pending = True  # whether the camera waits for samples to fit
        self.paints = {}  # the colors of each source, with the limits that fit it
        self.unit = self._places = None  # the reader of a selected unit, and what it has read
        self.graphics = self._create(np.zeros((2, 2), dtype=np.float32))
        for i, graphic in enumerate(self.graphics):
            graphic.visible = False
            graphic.world_object.render_order = i
            graphic.world_object.material.aa = True
        self.resize()
        self.set_theme(panel.colors)

    def _create(self, initial):
        """The graphics, from the one at the back to the one in front."""
        self.reference = self.subplot.add_scatter(initial, mode="simple", sizes=1.4)
        self.graphic = self.subplot.add_line(initial)
        # Single samples between gaps have no line segment of their own.
        self.samples = self.subplot.add_scatter(initial, mode="simple")
        self.spikes = self.subplot.add_scatter(initial, mode="simple", sizes=6)
        self.marker = self.subplot.add_scatter(initial, sizes=13, edge_width=2)
        return self.reference, self.graphic, self.samples, self.spikes, self.marker

    def resize(self):
        marks = self.panel.marks
        self.graphic.thickness, self.samples.sizes = 2.2 * marks.width, 3 * marks.width
        self.graphic.alpha = self.samples.alpha = marks.opacity

    def configure(self, reader, equal_aspect, angle=None, follow=False):
        # Changing the trail or its color alone should preserve the user's camera and the path.
        same = self.reader is not None and self.reader.indices == reader.indices
        self._late = same and (self._late or reader.read_key != self.reader.read_key)
        if (
            not same
            or self.reader.reference_key != reader.reference_key
            or self.equal_aspect != equal_aspect
        ):
            self._fit_pending = True
        self.reader = reader
        self.equal_aspect = self.subplot.camera.maintain_aspect = equal_aspect
        starts, self.follows = follow and not self.follows, follow
        if starts:
            self._keep_up()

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
            color = tuple(raster.primary.lit_color(raster.picked).tolist())
            if self.spikes.colors != color:
                self.spikes.colors = color

    def _show_spikes(self, places):
        if places is not self._places:
            self._places = places
            upload(self.spikes, self._local(places))
            if places is not None and len(places):
                self._grow(places.min(axis=0), places.max(axis=0))

    def recolor(self, reader):
        """Follow a new choice. The path stays while the values behind its colors load."""
        self._late |= reader is not self.reader
        self.reader = reader
        self.repaint()

    @property
    def options(self):
        return {
            **dict(zip("xyz", self.reader.columns)),
            "trail": self.reader.trail,
            "reference": self.reader.reference,
            "equal_aspect": self.equal_aspect,
            "follow": self.follows,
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
            upload(self.reference, self._local(cloud and cloud.xy))
        ends = results.get(self.reader.ends_key)
        changed, self.ends = ends != self.ends, ends
        waits = data is None and self._late and patient
        # A choice can bring back the very same data, which another view of this path has kept.
        if (self._late or data is not self.data) and not waits:
            self.data = data
            self._late = False
            self._draw(self._local(data and data.xy))
            changed = True
        if changed:  # also one color, since a longer path has a longer buffer to fill
            self._recolor()
        self._show_spikes(self.unit and results.get(self.unit.read_key))
        # The point depends on the cursor alone. It moves without another upload of the path.
        current = results.get(self.reader.point_key)
        if current is not self.current:
            self.current = current
            self._mark()
        if self._fit_pending and data is not None:
            around = self.reader.around
            self.refit(around and results.get(around.read_key))

    def _draw(self, xy):
        upload(self.graphic, xy)
        upload(self.samples, xy)
        if self.data is not None and self.data.bounds:
            self._grow(*self.data.bounds)

    def _mark(self):
        upload(self.marker, self._local(self.current and [self.current[1:]]))
        if self.current is not None:
            self._grow(self.current[1:], self.current[1:])
            if self.follows:
                self._keep_up()

    def _grow(self, low, high):
        """Count what lies outside to the whole, as if the last fit had seen it."""
        if not self._fit_pending:
            first, last = self.whole
            self.whole = np.minimum(first, low), np.maximum(last, high)

    @property
    def _frame(self):
        """The low and the high corner of what is on show, without the margin of a fit."""
        low, high = self.ranges.T
        half = (high - low) / 2 * self._share
        return (low + high) / 2 - half, (low + high) / 2 + half

    def _keep_up(self):
        """Move just so far that the current point is in the middle half of what is on show.

        It stops at the end of the whole. So a fitted picture stays, as does a closer one while
        the point is around its middle.
        """
        if self._fit_pending or self.current is None:
            return
        (low, high), (first, last) = self._frame, self.whole
        point, edge = np.array(self.current[1:], dtype=float), (high - low) / 4
        shift = point - np.clip(point, low + edge, high - edge)
        shift = np.clip(shift, np.minimum(0, first - low), np.maximum(0, last - high))
        if shift.any():
            self._shift(shift)

    def _shift(self, shift):
        self.subplot.controller.shift(shift)

    def look_as_usual(self):
        """A path in 3D turns back. A flat one has no angle."""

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
        # A path that is small for its distance from zero, as in meters on a map, needs more
        # digits than float32 has. Up to this distance they resolve a hundredth of a pixel.
        self._draw_from(np.where(abs(low) > 100 * (high - low), low, 0))
        # Cancel any remaining pan/zoom motion before applying the fit.
        with self.subplot.controller.pause():
            self.subplot.camera.set_state(self._around(low, high))
        self._fit_pending = False

    def settle(self):
        """Before each frame. A flat picture holds its place, whatever the size of the view."""

    @property
    def _share(self):
        """The part of the width and the height of the plot that a fit fills.

        Clear of the name line above, and as much on the other sides.
        """
        room = self.subplot.viewport.rect[2:]
        pad = 34 if min(room) >= 220 else 14
        return np.array([1 - 2 * pad / max(size, 4 * pad) for size in room])

    def _around(self, low, high):
        """The camera that sees everything from the low to the high corner."""
        self.whole = low, high
        x, y = self._local((low + high) / 2)
        width, height = (high - low) / self._share
        return {
            "x": x,
            "y": y,
            "width": width or height or 1,
            "height": height or width or 1,
            "zoom": 1,
        }

    def on_screen(self, points):
        """Where the points of the path lie on the canvas."""
        return overlays.on_screen(self, points)

    def _local(self, places):
        """Where these places are drawn, if there are any."""
        return () if places is None or not len(places) else places - self.origin

    def _draw_from(self, origin):
        """Put this place at zero and move everything on screen with it."""
        if (origin == self.origin).all():
            return
        self.origin = origin
        upload(self.reference, self._local(self.cloud and self.cloud.xy))
        for graphic in self.graphic, self.samples:
            upload(graphic, self._local(self.data and self.data.xy))
        upload(self.spikes, self._local(self._places))
        upload(self.marker, self._local(self.current and [self.current[1:]]))

    @property
    def ranges(self):
        """The lowest and the highest value in sight, of x and of y."""
        ends = np.array((self.subplot.x_range, self.subplot.y_range))
        return ends + self.origin[:, None]

    @property
    def axes(self):
        """The name of each axis."""
        return [self.panel.track.row_names[i] for i in self.reader.indices]

    @property
    def spans(self):
        """What each axis shows, which tells how finely to write its values."""
        return np.ptp(self.ranges, axis=1)

    def _holds(self, points):
        """Which of these points a pointer can mean."""
        return np.ones(len(points), dtype=bool)

    def _nearest(self, away, points):
        """Which of these points is meant, by how far they are from the pointer."""
        return int(away.argmin())

    def _closest(self, x, y):
        """The drawn sample closest to a place on the canvas, on the path and then around it.

        Each comes with its part and how many pixels it is away.
        """

        def search(some):
            points = part.xy[rows[some]]
            away = np.hypot(*(self.on_screen(points) - (x, y)).T)
            away[~np.isfinite(away)] = np.inf
            i = self._nearest(away, points)
            return range(len(rows))[some][i], away[i]

        for part in (self.data, self.cloud):
            if part is None or not part.bounds:
                continue
            rows = np.flatnonzero(self._holds(part.xy))
            if not len(rows):
                continue
            # A long session stays quick with some of its samples, and then all beside the best.
            every = max(1, len(rows) // 100_000)
            i, away = search(slice(None, None, every))
            if every > 1:
                i, away = search(slice(max(0, i - every), i + every))
            yield part, int(rows[i]), away

    def hover_at(self, x, y):
        """The drawn sample within 14 px of a place on the canvas."""
        for part, i, away in self._closest(x, y):
            if away <= 14:
                t = float(part.times[i])
                return Hover(t, None, tuple(part.xy[i].tolist()), snap=t)
        return Hover(None, None)

    @property
    def suffix(self):
        """The unit after the values of every axis, if one was given."""
        panel = self.panel
        return f" {panel.unit}" if panel.unit and not panel.track.shares else ""

    def _guide(self, draw, hover):
        """The values along both axes."""
        if self.panel.guides or hover is not None:
            overlays.path_axes(draw, self.panel)

    def overlay(self, hover, waiting, problem):
        draw = imgui.get_background_draw_list()
        self._guide(draw, hover)
        self.panel.show_status(draw, waiting, problem)
        if hover is not None and hover.cell is not None:
            left, top, width, height = self.subplot.viewport.rect
            colors, (point,) = self.panel.colors, self.on_screen([hover.cell])
            draw.push_clip_rect((left, top), (left + width, top + height))
            overlays.marker(draw, tuple(point), colors.bright, colors.surface)
            draw.pop_clip_rect()
