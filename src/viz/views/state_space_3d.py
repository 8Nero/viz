"""A path of three columns: in a box that turns, with its shadow on the floor."""

import math
from time import perf_counter

import numpy as np

from ..style import overlays
from ..style.scales import multiples, tick_step
from ..style.theme import mix
from .base import Hover
from .layers import upload
from .state_space import StateSpace

ANGLE = -60.0, 25.0  # azimuth and elevation of the camera in degrees, until someone turns it
ALONG = (0.0, 0.0), (-90.0, 0.0), (-90.0, 90.0)  # each axis, the others as in a flat plot
SPEED = 0.4  # degrees per pixel of a drag, half a turn in 450 pixels
LIFT = 50  # how many times its height the shadow may keep along the line of sight
NEAR = 20  # degrees from a view along an axis, where the box begins to fill the plot
GAP = np.full(3, np.nan)  # between two lines of one graphic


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
    """The path in a faint box, from any angle.

    The box is to this path what the frame of the plot is to a flat one. A fit puts everything
    into it, and it makes room for what comes later. A zoom and a move choose a part of this.
    Then the walls cut the rest, and outside a thin line shows where the path goes on. The
    camera only turns. It always shows the whole box.

    There is no perspective. So a length along an axis looks the same anywhere, the wheel zooms
    at the pointer at any depth, and the view from above is the path of two columns. The depth
    shows in what covers what, in the shadow on the floor and in a turn.
    """

    def __init__(self, panel):
        self.angle = ANGLE
        self.low, self.high = np.zeros(3), np.zeros(3)  # opposite corners of what the box holds
        self.scale = np.ones(3)  # makes the longest side 1 long, around the origin
        self.whole = self.low, self.high  # what the last fit saw and what came since
        self.cuts = False  # whether it holds only a part of this
        self._turn = None  # since when, from which angle and to which it turns by itself
        self._before = ANGLE  # from where it looked before it was along an axis
        self._names = {}  # where on the canvas the name of each axis is
        self._room = 0  # pixels for the box if its walls have a grid
        self._seen = None  # the size of the view that this belongs to
        self._fall = np.eye(4)  # what lays the shadow on the floor
        self.steps = None  # from one line of the grid to the next, along each axis
        super().__init__(panel)
        self.subplot.controller.solid = self

    def _create(self, initial):
        self.grid, self.box, self.beyond, self.shadow, self.stem = (
            self.subplot.add_line(initial, thickness=1) for _ in range(5)
        )
        cloud, *path = super()._create(initial)
        for graphic in (self.grid, self.box, self.beyond, cloud, self.shadow, self.stem):
            graphic.world_object.material.depth_write = False  # the path covers all of these
        for graphic in (self.spikes, self.marker):
            graphic.world_object.material.depth_test = False  # and never hides these
        # The path outside of the box and the shadow have the same samples.
        for graphic in (self.beyond, self.shadow):
            graphic.world_object.geometry = self.graphic.world_object.geometry
        self.beyond.world_object.material.clipping_mode = "ALL"  # only where the path is cut
        graphics = self.grid, self.box, self.beyond, cloud, self.shadow, self.stem, *path
        for graphic in graphics:
            graphic.world_object.local.state_basis = "matrix"
        return graphics

    def set_theme(self, colors):
        self.box.colors, self.stem.colors = colors.divider, colors.muted
        self.beyond.colors = colors.rail  # apart from the box and from what lies in it
        self.grid.colors = mix(colors.surface, colors.bright, 0.08)
        # Quieter than the path, which may be long, and still apart from what lies behind it.
        self.shadow.colors = mix(colors.surface, colors.muted, 0.7)
        super().set_theme(colors)

    def resize(self):
        super().resize()
        if self._seen:
            self._cut()  # just outside of a wall, by the width of the path

    def configure(self, reader, equal_aspect, angle=None):
        super().configure(reader, equal_aspect)
        self.subplot.camera.maintain_aspect = True  # the box itself has the scale of each axis
        with self.subplot.controller.pause():
            self.look(*(angle or ANGLE))
            self.subplot.camera.set_state(self.view)

    def remove(self):
        self.panel.angle, self.subplot.controller.solid = self.options["angle"], None
        super().remove()

    @property
    def options(self):
        angle = tuple(round(a, 1) + 0.0 for a in self.angle)
        return {**super().options, "angle": None if angle == ANGLE else angle}

    # The camera.

    @property
    def view(self):
        """The state of the camera, which always sees the whole box.

        There is room for any azimuth, so that the box keeps its size in a turn. Only when it
        comes close to a view along an axis, one side of the box fills the plot, up to the names
        and the numbers beside it.
        """
        (x, y, high), (azimuth, elevation) = self._size, np.radians(self.angle)
        sine, cosine = abs(math.sin(azimuth)), abs(math.cos(azimuth))
        away = max(abs((a + 45) % 90 - 45) for a in self.angle)  # degrees from such a view
        near, whole = max(0, 1 - away / NEAR), math.hypot(x, y)
        across = whole + near * (sine * x + cosine * y - whole)
        deep = whole + near * (cosine * x + sine * y - whole)
        high = deep * abs(math.sin(elevation)) + high * math.cos(elevation)
        share = 1 - (1 - self._share) * (1 + 0.35 * near)
        # A flat path has no height from the side, and an upright one no width.
        width, height = np.maximum([across, high], max(across, high) / 10 or 1) / share
        return {
            "position": (0, 0, 0),
            "rotation": rotation(*self.angle),
            "width": width,
            "height": height,
            "depth": 1,
            "zoom": 1,
        }

    def settle(self, guides):
        """Follow the size of the view, and put a grid on the walls if they have numbers."""
        if self.turning:
            since, start, goal = self._turn
            around, up = (goal[0] - start[0] + 180) % 360 - 180, goal[1] - start[1]
            lasts = min(0.5, max(0.3, math.hypot(around, up) / 300))
            part = (perf_counter() - since) / lasts
            if part < 1:
                part *= part * (3 - 2 * part)
                self._look(start[0] + part * around, start[1] + part * up)
            else:
                self.look(*goal)
        self.subplot.camera.set_state(self.view)
        size = self.subplot.viewport.rect[2:]
        seen = *size, guides == "axes"
        if seen != self._seen:
            self._seen, self._room = seen, min(size * self._share) if guides == "axes" else 0
            self._draw_box()
            self._cut()

    @property
    def _directions(self):
        """To the right and up on the canvas, and out of it to the viewer."""
        azimuth, elevation = np.radians(self.angle)
        right = np.array([-math.sin(azimuth), math.cos(azimuth), 0])
        level = math.cos(elevation)
        toward = np.array(
            [level * math.cos(azimuth), level * math.sin(azimuth), math.sin(elevation)]
        )
        return right, np.cross(toward, right), toward

    @property
    def _pixel(self):
        """How long one is where the longest side of the box is 1."""
        view, (width, height) = self.view, self.subplot.viewport.rect[2:]
        return max(view["width"] / max(1, width), view["height"] / max(1, height))

    @property
    def _facing(self):
        """Which axis points straight at the viewer, if one does. The path then looks flat."""
        return abs(self._directions[2]) > 1 - 1e-6

    # What a click, a drag and the wheel do.

    @property
    def turning(self):
        """Whether it is on the way to another angle by itself."""
        return self._turn is not None

    def look(self, azimuth, elevation):
        """From another angle, with the third axis up."""
        self._turn = None
        self._look(azimuth, elevation)

    def _look(self, azimuth, elevation):
        self.angle = float((azimuth + 180) % 360 - 180), float(min(90, max(-90, elevation)))
        self._draw_box()
        self._cast()

    def looks_along(self, axis):
        """Whether this axis points at the viewer, with the other two as in a flat plot."""
        return self.angle == ALONG[axis]

    @property
    def tip(self):
        """What a click on the name under the pointer does."""
        if self.looks_along(self.axis):
            return "Click to turn back"
        across, up = (name for axis, name in enumerate(self.titles) if axis != self.axis)
        return f"Click to see {up} against {across}"

    def look_along(self, axis):
        """Turn until this axis points at the viewer, or back if it does already."""
        if self.angle not in ALONG:
            self._before = self.angle
        goal = self._before if self.looks_along(axis) else ALONG[axis]
        self._turn = perf_counter(), self.angle, goal

    def turn(self, dx, dy):
        """As if the pointer held the front of the box."""
        azimuth, elevation = self.angle
        self.look(azimuth - SPEED * dx, elevation + SPEED * dy)

    def move(self, dx, dy):
        """Take what is in the box along with the pointer, up to an end of the whole."""
        shift = self._across(dx, dy)
        self._choose(self.low - shift, self.high - shift)

    def zoom(self, factor, pointer=None):
        """Hold less, or more up to the whole. What the pointer means stays where it is."""
        spot = self._middle if pointer is None else self._meant(*pointer)
        less = self._shorter(factor)
        low, high = self.low + less * (spot - self.low), self.high + less * (spot - self.high)
        # The samples are 32-bit numbers, and in a smaller box they would lie on steps.
        least = 1e-5 * np.abs(self.whole).max()
        if factor < 1 or (high - low)[~self._facing].max() > least:
            self._choose(low, high)

    def _shorter(self, factor):
        """The share that a zoom takes from each side of the box.

        A closer look along an axis keeps what lies in front and behind. Nobody would see why it
        disappears, and from above it is the zoom of a flat path. From another angle such a box
        is a tower, and there the side that shows most of the whole gets shorter first.
        """
        if factor < 1:
            return np.full(3, 1 - 1 / factor)
        (first, last), seen = self.whole, ~self._facing
        size = last - first
        part = np.divide(self.high - self.low, size, np.zeros(3), where=size > 0)
        most = part[seen].max() / factor
        return seen * (1 - most / np.maximum(part, most or 1))

    def _meant(self, x, y):
        """The current point if the pointer is on it, or else the closest sample in the box.

        A zoom at a place beside the path would soon leave the box empty. Only where the path
        looks flat it is this place, as in the frame of a flat one.
        """
        left, top, width, height = self.subplot.viewport.rect
        place = self._middle + self._across(x - left - width / 2, y - top - height / 2)
        place, best = np.clip(place, self.low, self.high), math.inf
        if self._facing.any():
            return place
        if self.current is not None:
            point = np.array(self.current[1:], dtype=float)
            if self._holds(point) and math.dist(self.on_screen([point])[0], (x, y)) <= 8:
                return point
        for part, i, away in self._closest(x, y):
            away += 14 * (part is self.cloud)  # the path counts first, unless it is far away
            if away < best:
                best, place = away, part.xy[i].astype(float)
        return place

    def _across(self, dx, dy):
        """How far this many pixels on the canvas lead, in what the axes show."""
        right, up, _ = self._directions
        return (right * dx - up * dy) * self._pixel / self.scale

    # What the box holds.

    @property
    def _middle(self):
        return (self.low + self.high) / 2

    @property
    def _size(self):
        """The sides of the box, of which the longest is 1."""
        return (self.high - self.low) * self.scale

    def _around(self, low, high):
        if not (high > low).any():
            low, high = low - 0.5, high + 0.5
        self.whole, self.cuts = (low, high), False
        self._hold(low, high)
        return self.view

    def _choose(self, low, high):
        """Hold this part of the whole. As large as the whole it is the whole again."""
        if self._fit_pending:
            return
        (first, last), size = self.whole, high - low
        full = size >= (1 - 1e-6) * (last - first)
        if self.cuts or not full.all():
            self.cuts = not full.all()
            low, high = np.clip(low, first, last - size), np.clip(high, first + size, last)
            self._hold(np.where(full, first, low), np.where(full, last, high))

    def _grow(self, low, high):
        """Make room for what lies outside, as if the last fit had seen it.

        A side that a zoom has cut stays as it is, until it is whole again. The others go on to
        hold all, such as the one along the line of sight and that of a column without a change.
        """
        (first, last), (low, high) = self.whole, np.float32((low, high))  # as they are drawn
        if not self._fit_pending and (np.less(low, first) | np.greater(high, last)).any():
            grows = (self.low == first) & (self.high == last)
            first, last = self.whole = np.minimum(first, low), np.maximum(last, high)
            if grows.any():
                self._hold(np.where(grows, first, self.low), np.where(grows, last, self.high))

    def _hold(self, low, high):
        """Put what lies between two corners into the box."""
        size, self.low, self.high = high - low, low, high
        self.scale = 1 / np.where(size * (not self.equal_aspect), size, size.max())
        placed = np.diag([*self.scale, 1.0])
        placed[:3, 3] = -self._middle * self.scale
        for graphic in self.graphics:
            graphic.world_object.local.matrix = placed
        self._draw_box()
        self._cast()
        self._drop()

    def _cut(self):
        """Let the walls cut what the box does not hold, and the thin line what it does.

        They stand outside of the box by half the width of a line or a dot, or they would halve
        what runs along a wall. While the box holds the whole they are far away and cut nothing.
        The first plane ever would take the time of a new shader.
        """
        half, pixel = self._size / 2, self._pixel if self.cuts else 1e6
        walls = np.column_stack((np.r_[np.eye(3), -np.eye(3)], np.r_[half, half]))
        fallen = walls @ np.linalg.inv(self._fall)
        fallen /= np.linalg.norm(fallen[:, :3], axis=1, keepdims=True)
        walls, fallen, path = walls.tolist(), fallen.tolist(), self.graphic.thickness
        for graphic, planes, width in (
            (self.reference, walls, self.reference.sizes),
            (self.graphic, walls, path),
            (self.beyond, walls, path),
            (self.samples, walls, self.samples.sizes),
            (self.spikes, walls, self.spikes.sizes),
            (self.shadow, fallen, 1),
        ):
            k, beside = -1 if graphic is self.beyond else 1, (width + 1) / 2 * pixel
            graphic.world_object.material.clipping_planes = [
                (k * a, k * b, k * c, -k * (d + beside)) for a, b, c, d in planes
            ]

    def _holds(self, points):
        """Which of these points are in the box."""
        # In 32 bits, as they are drawn. A wall can be the same number with more digits.
        points, low, high = (np.asarray(q, np.float32) for q in (points, self.low, self.high))
        inside = np.ones(points.shape[:-1], dtype=bool)
        for i in range(3) if self.cuts else ():  # much faster than all at once
            inside &= (points[..., i] >= low[i]) & (points[..., i] <= high[i])
        return inside

    # What stands around the path.

    @property
    def titles(self):
        """The names of the axes. A number alone would look like one of their values."""
        return [f"column {name}" if name.isdigit() else name for name in self.axes]

    @property
    def _sides(self):
        """The corner of the box at the back and the opposite one in front.

        Seen straight on, two sides are as far away. The axes then keep apart from each other,
        and from above they are at the left and at the bottom, as in a flat plot.
        """
        azimuth, elevation = self.angle
        beside = math.radians(azimuth + (0.01 if abs(elevation) < 89.99 else -0.01))
        front = math.cos(beside) > 0, math.sin(beside) > 0, elevation >= 0
        return np.where(front, self.low, self.high), np.where(front, self.high, self.low)

    def _edge(self, axis, *others):
        """Both ends of an edge along an axis, from the places that it has on the other two."""
        ends = np.array([self.low, self.high])
        ends[:, (axis + 1) % 3], ends[:, (axis + 2) % 3] = others
        return ends

    @staticmethod
    def _even_step(low, high, size, room):
        """From one line of the grid to the next, along a side of the box of so many pixels.

        The cells are cubes, unless a short side would have less than two lines. Then it has
        some more, and if it is only few pixels long they stand closer together.
        """
        for lines, apart in (7 * size, 24), (5, 24), (5, 8):
            step = tick_step(high - low, min(lines, room / apart), 1)
            if len(multiples(step, low, high)) > 1:
                break
        return step

    def _draw_box(self):
        """The edges of the faces behind the path, and the grid on these faces."""
        back, front = self._sides
        size, flat = self._size, ~self._facing
        # Pixels of what is 1 long, at least at any angle. So a turn does not change the grid.
        # Only where the path looks flat, one side fills the plot.
        scale = self._room / max(1, math.hypot(*size))
        rooms = (scale if flat.all() or not self._room else 1 / self._pixel) * size
        shares = np.minimum(1, size / max(size[flat].max(), 1e-9))
        sides = zip(self.low, self.high, shares, rooms)
        self.steps = tuple(self._even_step(*side) if side[3] else None for side in sides)
        edges, lines = [], []
        for axis, step in enumerate(self.steps):
            i, k = (axis + 1) % 3, (axis + 2) % 3
            for others in (back[i], back[k]), (back[i], front[k]), (front[i], back[k]):
                edges += *self._edge(axis, *others), GAP
            if step is None:
                continue
            low, high = self.low[axis], self.high[axis]
            beside = 8 * (high - low) / rooms[axis]  # there it would look like another edge
            for at in multiples(step, low + beside, high - beside):
                # From the front over the one wall, the edge behind and the other wall.
                line = np.tile(back, (3, 1))
                line[:, axis], line[0, i], line[2, k] = at, front[i], front[k]
                lines += *line, GAP
        upload(self.box, np.float32(edges) if (self.high > self.low).any() else ())
        upload(self.grid, np.float32(lines) if lines else ())

    def _light(self):
        """Show what there is to see of this part from this angle."""
        path, point = self.data is not None and len(self.data.xy) > 0, self.current is not None
        above = self.angle[1] > 0  # from below, the floor would lie in front of the path
        inside = point and bool(self._holds(self.current[1:]))
        self.beyond.visible, self.shadow.visible = path and self.cuts, path and above
        self.marker.visible, self.stem.visible = point, inside and above
        size = 7 if point and not inside else 13
        if self.marker.sizes != size:
            self.marker.sizes = size

    def _cast(self):
        """Lay the shadow on the floor.

        Along the line of sight nothing moves on the canvas. In that direction the shadow keeps
        the height of what casts it, so that the walls can cut both alike.
        """
        floor, self._fall = -self._size[2] / 2, np.eye(4)
        if self.angle[1] > 0:
            # Just so much, as values far from zero have few digits left for it.
            toward = self._directions[2]
            self._fall[:3, 2] = min(LIFT, 1 / toward[2]) * toward
            self._fall[:3, 3] = (0, 0, floor) - floor * self._fall[:3, 2]
        path = self.graphic.world_object.local.matrix
        self.shadow.world_object.local.matrix = self._fall @ path
        self._cut()
        self._light()

    def _fallen(self, point):
        """This point on the floor."""
        return np.array([*point[:2], self.low[2]])

    def _drop(self):
        """A line from the marker down to its shadow."""
        point = self.current and np.array(self.current[1:])
        upload(self.stem, () if point is None else np.array([point, self._fallen(point)]))
        self._light()

    def _draw(self, xy):
        super()._draw(xy)
        if self.data is not None and self.data.bounds:
            self._grow(*self.data.bounds)
        self._light()

    def _mark(self):
        super()._mark()
        if self.current is not None:
            self._grow(self.current[1:], self.current[1:])
        self._drop()

    def _show_spikes(self, places):
        super()._show_spikes(places)
        if places is not None and len(places):
            self._grow(places.min(axis=0), places.max(axis=0))

    # What the pointer finds.

    def on_screen(self, points):
        left, top, width, height = self.subplot.viewport.rect
        path = self.graphic.world_object.local.matrix
        matrix = self.subplot.camera.camera_matrix @ path
        x, y = matrix[:2, :3] @ np.transpose(points) + matrix[:2, 3:]
        return np.column_stack((left + (1 + x) / 2 * width, top + (1 - y) / 2 * height))

    @property
    def spans(self):
        return 1 / self.scale

    def _nearest(self, away, points):
        """The one in front among those that are about as close to the pointer."""
        close = np.flatnonzero(away <= away.min() + 2)
        return int(close[(points[close] * self.scale @ self._directions[2]).argmax()])

    def hover_at(self, x, y):
        """The name of an axis comes before a sample behind it."""
        self.axis = None
        for axis, ((left, top), (right, bottom)) in self._names.items():
            if left < x < right and top < y < bottom:
                self.axis = axis
        return super().hover_at(x, y) if self.axis is None else Hover(None, None)

    def _guide(self, draw, hover, guides):
        """Name the axes for a pointer. A line below a pointed sample tells its height."""
        self._names = {}
        if not self.box.visible or hover is None and guides == "none":
            return
        (x0, y0, level), (x1, y1, _) = self._sides
        # Two axes along the rim in front, and an upright edge. From the places inside a line of
        # the grid leads to the start of each of them.
        edges = self._edge(0, y1, level), self._edge(1, level, x1)
        uprights = [self._edge(2, *beside) for beside in ((x0, y0), (x0, y1), (x1, y0))]
        inside = (self.low[0], y0, level), (x0, self.low[1], level), (x0, y0, self.low[2])
        points = self.on_screen(np.concatenate((*edges, *uprights, inside, [self._middle])))
        x, y, *uprights = points[:10].reshape(5, 2, 2)
        # The one at the left. Of two in one place it is the one whose end is higher.
        upright = min(uprights, key=lambda ends: tuple(ends[1].round()))
        edges = zip(self.titles, zip(self.low, self.high), (x, y, upright), points[10:13])
        steps = self.steps if self._room else None
        lit = None if hover is None else self.axis
        self._names = overlays.box_axes(draw, self.panel, edges, points[13], steps, lit)
        if hover is not None and hover.cell is not None and self.angle[1] > 0:
            point = hover.cell
            overlays.stem(draw, self.panel, *self.on_screen([point, self._fallen(point)]))
