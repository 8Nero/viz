"""A path of three columns: in a box that turns, with its shadow on the floor."""

import math

import numpy as np

from ..style import overlays
from ..style.theme import mix
from .layers import upload
from .state_space import StateSpace

ANGLE = -60.0, 25.0  # azimuth and elevation of the camera in degrees, until someone turns it


def rotation(azimuth, elevation):
    """The quaternion of a camera that looks from this angle in degrees, with the third axis up.

    From -90 and 90 it looks straight down, with the first axis to the right as in a flat plot.
    """
    turn, tilt = math.radians(azimuth + 90) / 2, math.radians(90 - elevation) / 2
    side, up = math.sin(tilt), math.cos(tilt)
    return (
        math.cos(turn) * side,
        math.sin(turn) * side,
        math.sin(turn) * up,
        math.cos(turn) * up,
    )


class StateSpace3D(StateSpace):
    """The path in a faint box around all that was fitted and what came later, from any angle.

    The camera has no perspective. So a length along an axis looks the same anywhere, the wheel
    zooms at the pointer at any depth, and the view from above is the path of two columns. The
    depth shows in what covers what, in the shadow on the floor and in a turn.
    """

    def __init__(self, panel):
        self.angle = ANGLE
        self.low, self.high = np.zeros(3), np.zeros(3)  # opposite corners of the box
        # The last fit put its middle at the origin, and gave its longest side a length of 1.
        self.middle, self.size, self.scale = np.zeros(3), np.zeros(3), np.ones(3)
        self._width = 0.0  # of the camera after a fit, which a zoom changes
        super().__init__(panel)
        self.subplot.controller.solid = self

    def _create(self, initial):
        self.box, self.shadow, self.stem = (
            self.subplot.add_line(initial, thickness=1) for _ in range(3)
        )
        cloud, *path = super()._create(initial)
        for graphic in (self.box, cloud, self.shadow, self.stem):
            graphic.world_object.material.depth_write = False  # the path covers all of these
        for graphic in (self.spikes, self.marker):
            graphic.world_object.material.depth_test = False  # and never hides these
        return self.box, cloud, self.shadow, self.stem, *path

    def set_theme(self, colors):
        self.box.colors, self.stem.colors = colors.divider, colors.muted
        # Quieter than the path, which may be long, and still apart from what lies behind it.
        self.shadow.colors = mix(colors.surface, colors.muted, 0.7)
        super().set_theme(colors)

    def configure(self, reader, equal_aspect, angle=None):
        super().configure(reader, equal_aspect)
        self.subplot.camera.maintain_aspect = True  # the box itself has the scale of each axis
        camera, controller = self.subplot.camera, self.subplot.controller
        with controller.pause():
            camera.set_state(self.turned(camera.get_state(), *(angle or ANGLE)))

    def remove(self):
        self.subplot.controller.solid = None
        super().remove()

    @property
    def options(self):
        angle = tuple(round(a, 1) + 0.0 for a in self.angle)
        return {**super().options, "angle": None if angle == ANGLE else angle}

    # The camera.

    def turned(self, state, azimuth, elevation):
        """What changes in the state of the camera to look from another angle."""
        self.angle = (azimuth + 180) % 360 - 180, min(90.0, max(-90.0, elevation))
        self._draw_box()
        new = {"rotation": rotation(*self.angle)}
        if math.isclose(state["width"], self._width):
            # Until someone zooms, the whole box stays in view however far it tilts.
            _, new["height"] = self._room
        return new

    @property
    def _toward(self):
        """The direction from the box to the viewer."""
        azimuth, elevation = np.radians(self.angle)
        level = math.cos(elevation)
        return np.array(
            [level * math.cos(azimuth), level * math.sin(azimuth), math.sin(elevation)]
        )

    @property
    def _room(self):
        """The width and height that show the box from this elevation and any azimuth."""
        size, elevation = self.size * self.scale, math.radians(self.angle[1])
        across = math.hypot(*size[:2])
        height = across * abs(math.sin(elevation)) + size[2] * math.cos(elevation)
        # A flat path has no height from the side, and an upright one no width.
        return np.maximum([across, height], 0.1) / self._share

    def _around(self, low, high):
        size = high - low
        if not size.any():
            low, high, size = low - 0.5, high + 0.5, np.ones(3)
        self.low, self.high, self.middle, self.size = low, high, (low + high) / 2, size
        fits = size if not self.equal_aspect else np.zeros(3)
        self.scale = 1 / np.where(fits, fits, size.max())
        for graphic in self.graphics:
            graphic.scale, graphic.offset = self.scale, -self.middle * self.scale
        self._furnish()
        self._width, height = self._room
        return {
            "position": (0, 0, 0),
            "rotation": rotation(*self.angle),
            "width": self._width,
            "height": height,
            "depth": 1,
            "zoom": 1,
        }

    # What stands around the path.

    def _furnish(self):
        self._draw_box()
        self._cast()
        self._drop()

    def _grow(self, low, high):
        """Make room for what lies outside after a seek, so that the floor stays below the path.

        The camera holds its place until the next fit.
        """
        outside = np.less(low, self.low) | np.greater(high, self.high)
        if self._width and outside.any():
            self.low, self.high = np.minimum(self.low, low), np.maximum(self.high, high)
            self._furnish()

    @property
    def _sides(self):
        """The corner of the box at the back and the opposite one in front.

        Seen straight on, two sides are as far away. The axes then keep apart from each other,
        and from above they are at the left and at the bottom, as in a flat plot.
        """
        azimuth, elevation = self.angle
        beside = math.radians(azimuth + (0.01 if abs(elevation) < 90 else -0.01))
        front = math.cos(beside) > 0, math.sin(beside) > 0, elevation >= 0
        return np.where(front, self.low, self.high), np.where(front, self.high, self.low)

    def _edge(self, axis, *others):
        """Both ends of an edge along an axis, from the places that it has on the other two."""
        ends = np.array([self.low, self.high])
        ends[:, (axis + 1) % 3], ends[:, (axis + 2) % 3] = others
        return ends

    def _draw_box(self):
        """Only the faces behind the path, whichever they are from this angle."""
        back, front = self._sides
        lines = []
        for axis in range(3):
            i, k = (axis + 1) % 3, (axis + 2) % 3
            for others in (back[i], back[k]), (back[i], front[k]), (front[i], back[k]):
                lines += [*self._edge(axis, *others), np.full(3, np.nan)]
        fitted = (self.high > self.low).any()
        upload(self.box, np.float32(lines) if fitted else ())
        self._light()

    def _light(self):
        """From below, the floor would lie in front of the path."""
        above = self.angle[1] > 0
        self.shadow.visible = above and self.data is not None and bool(len(self.data.xy))
        self.stem.visible = above and self.current is not None

    def _fallen(self, points):
        """These points on the floor. A gap stays a gap."""
        return points * np.float32([1, 1, 0]) + np.float32([0, 0, self.low[2]])

    def _cast(self):
        """The shadow of the path."""
        upload(self.shadow, () if self.data is None else self._fallen(self.data.xy))
        self._light()

    def _drop(self):
        """A line from the marker down to its shadow."""
        point = None if self.current is None else np.float32(self.current[1:])
        upload(self.stem, () if point is None else np.array([point, self._fallen(point)]))
        self._light()

    def _draw(self, xy):
        super()._draw(xy)
        self._cast()
        if self.data is not None and self.data.bounds:
            self._grow(*self.data.bounds)

    def _mark(self):
        super()._mark()
        self._drop()
        if self.current is not None:
            self._grow(self.current[1:], self.current[1:])

    # What the pointer finds.

    def _placed(self, points):
        """Where the camera finds these points."""
        return (np.asarray(points, dtype=float) - self.middle) * self.scale

    def on_screen(self, points):
        left, top, width, height = self.subplot.viewport.rect
        matrix = self.subplot.camera.camera_matrix
        x, y = matrix[:2, :3] @ self._placed(points).T + matrix[:2, 3:]
        return np.column_stack((left + (1 + x) / 2 * width, top + (1 - y) / 2 * height))

    def reach(self, position, x, y):
        """Bring the camera to the depth of the sample under the pointer. It sees the same."""
        cell, toward = self.hover_at(x, y).cell, self._toward
        away = 0 if cell is None else (self._placed(cell) - position) @ toward
        return position + away * toward

    @property
    def spans(self):
        return min(self.subplot.camera.width, self.subplot.camera.height) / self.scale

    def _nearest(self, away, points):
        """The one in front among those that are about as close to the pointer."""
        close = np.flatnonzero(away <= away.min() + 2)
        return int(close[(points[close] * self.scale @ self._toward).argmax()])

    def _guide(self, draw, hover, guides):
        """Name the axes for a pointer. A line below a pointed sample tells its height."""
        if hover is None and guides == "none":
            return
        (x0, y0, level), (x1, y1, _) = self._sides
        # Two axes along the rim in front, and one up the edge at the left. Of two edges in one
        # place it is the one whose end is higher on the canvas.
        uprights = [self.on_screen(self._edge(2, *k)) for k in ((x0, y0), (x0, y1), (x1, y0))]
        upright = min(uprights, key=lambda ends: tuple(ends[1].round()))
        rims = (
            self.on_screen(self._edge(0, y1, level)),
            self.on_screen(self._edge(1, level, x1)),
        )
        names = (self.panel.track.row_names[i] for i in self.reader.indices)
        (middle,) = self.on_screen([(self.low + self.high) / 2])
        edges = zip(names, zip(self.low, self.high), (*rims, upright))
        overlays.box_axes(draw, self.panel, edges, middle, guides == "axes")
        if hover is not None and hover.cell is not None and self.angle[1] > 0:
            point = np.array(hover.cell)
            overlays.stem(draw, self.panel, *self.on_screen([point, self._fallen(point)]))
