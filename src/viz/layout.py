"""Where each view lies: rows and columns of views, their pixels, and a layout as code."""

import copy
import json
import math
import re
from collections import namedtuple
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Real

HEAD, FOOT = 28, 4  # pixels that rows leave free for the name of their view, and below
LOW = 100  # a lower view cannot spare them
RULER = 22  # below the last time view of each column
EVENTS = 36  # height of a single Ts
LEAST, MOST = 20, 400  # pixels a person can give a view of fixed size
SMALL = 64  # a lower view has no room for more than two places to drop
SIDES = "left", "right", "top", "bottom"
LOOKS = "traces", "image", "areas", "path"
LENGTH = 320  # of a probe that is turned against its place, along the depth

Placed = namedtuple("Placed", "views rulers borders")  # rectangles are x, y, width, height
Drop = namedtuple("Drop", "target side rect")  # no target is the whole window


def band_height(rows=1):
    """Height of an interval set with a row for each label, or for each set that lies on it."""
    height = 22 * max(1, rows) + 4
    return min(height + (HEAD if height >= LOW else 0), MOST)  # with room for the name


def probe_width(shanks):
    """Width of a probe that stands, with its depth scale."""
    return min(52 * shanks + 52, 320)


def probe_height(shanks):
    """Height of a probe that lies on its side, with its name above and the scale below."""
    return min(36 * shanks + 58, 320)


def probe_shape(shanks, follows=(), orientation="auto", units=False):
    """The size of a probe beside other views, and above or below them.

    By itself it stands beside them and lies above or below them, and needs little room in both.
    One that is always the same way up needs more where it would turn. Bars for `units` need
    room between the shanks.
    """
    width = LENGTH if orientation == "sideways" else probe_width(shanks)
    height = LENGTH if orientation == "upright" else probe_height(shanks)
    if units:
        width, height = (min(size + 14 * shanks, LENGTH) for size in (width, height))
    return Shape("probe", width=width, height=height, follows=follows)


@dataclass
class Shape:
    """All that the layout knows about a view. Change it when the view changes.

    A probe has its width beside other views and its height above or below them: `probe_shape`.
    """

    kind: str  # "time", "picture" or "probe"
    height: int | None = None
    width: int | None = None
    follows: tuple = ()  # the time views of a probe

    @property
    def fixed(self):
        return self.height is not None or self.width is not None


class Split:
    """Views and splits in order. Without shares, the sizes are automatic."""

    # Known once a visible one is placed: the split around it, the pixels of each member (None
    # if they are fixed) and its least, and the views that got fewer pixels than they ask for.
    above = sizes = least = tight = None

    def __init__(self, kids, shares=None, source=None, places=None):
        self.kids, self.shares = kids, shares
        # The visible part of a split knows where its members are in the whole one.
        self.source, self.places = source, places


class Row(Split):
    across = True


class Column(Split):
    across = False


@dataclass
class Plan:
    """A parsed layout. Looks and views on top are for the viewer to apply."""

    root: object = None
    pixels: dict = field(default_factory=dict)
    looks: dict = field(default_factory=dict)
    over: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Border:
    """A line between two neighbors, with the sizes from which a drag starts."""

    key: tuple  # the views before and after it, which no other border shares
    across: bool  # whether it moves left and right
    rect: tuple
    reach: tuple  # how far it can move, in pixels
    sides: tuple  # what gives way before and after it: `Tree._edge`


def leaves(node):
    """Names in reading order."""
    if isinstance(node, str):
        yield node
    elif node is not None:
        for kid in node.kids:
            yield from leaves(kid)


def _splits(node):
    if isinstance(node, Split):
        yield node
        for kid in node.kids:
            yield from _splits(kid)


def _stacked(column):
    """Members of a column. One inside another has the same time axis."""
    for kid in column.kids:
        if isinstance(kid, Column):
            yield from _stacked(kid)
        else:
            yield kid


def _facing(node, across, last):
    """The views of a group that touch the border after it, or before it."""
    if isinstance(node, str):
        return [node]
    kids = [node.kids[-1 if last else 0]] if node.across == across else node.kids
    return [name for kid in kids for name in _facing(kid, across, last)]


def _neat(share):
    """Five digits, so that a layout written as code gives the same pixels."""
    return float(f"{share:.5g}")


def _join(kind, kids):
    kids = [kid for kid in kids if kid is not None]
    return kind(kids) if len(kids) > 1 else next(iter(kids), None)


def _without(node, name):
    """Take a view out and close the gap, in a new split."""
    if not isinstance(node, Split):
        return None if node == name else node
    kids = [_without(kid, name) for kid in node.kids]
    left = [i for i, kid in enumerate(kids) if kid is not None]
    if len(left) < 2:
        return kids[left[0]]
    return type(node)([kids[i] for i in left], node.shares and [node.shares[i] for i in left])


def _allot(room, fixed, least, feet, shares):
    """Divide pixels: fixed sizes first, then by share, and no less than the least.

    The feet are the rulers below, which come on top of a share.
    """
    low = sum(least)
    if room <= low:
        return [room * size / low for size in least]
    free = [i for i, size in enumerate(fixed) if size is None]
    sizes = [least[i] if size is None else size for i, size in enumerate(fixed)]
    if (over := sum(sizes) - room) > 0:
        # Each gives up the same part of what it has above its least.
        slack = sum(sizes) - low
        sizes = [size - over * (size - m) / slack for size, m in zip(sizes, least)]
    rest = room - sum(size for i, size in enumerate(sizes) if i not in free)
    while free:
        unit = (rest - sum(feet[i] for i in free)) / sum(shares[i] for i in free)
        wants = {i: feet[i] + unit * shares[i] for i in free}
        # What would get less than its least takes that first, and the others share again.
        given = {i: least[i] for i in free if wants[i] < least[i]} or wants
        for i, size in given.items():
            sizes[i] = size
            rest -= size
        free = [i for i in free if i not in given]
    return sizes


class Tree:
    """The present arrangement. Hidden views keep their place in it."""

    automatic = False  # whether this is still the default arrangement
    ruled = True  # whether columns of time views have a ruler below them

    def __init__(self, views):
        self.views = views  # shapes by name
        self.size = 0, 0
        self.arrange(views)

    def arrange(self, names):
        """The default: pictures beside or above the time views, probes directly left of them."""
        times, pictures, probes = (
            [name for name in names if self.views[name].kind == kind]
            for kind in ("time", "picture", "probe")
        )
        time, probe = _join(Column, times), _join(Column, probes)
        if time is None:
            root = _join(Row, [probe, *pictures])
        elif len(pictures) < 3:
            root = _join(Row, [_join(Column, pictures), probe, time])
        elif probe is None:
            root = Column([Row(pictures), *times])
        else:
            root = Column([Row(pictures), Row([probe, time])])
        self.set(Plan(root))
        self.automatic = True

    def check(self, plan):
        """Raise ValueError if a parsed layout gives pixels to a view that shares the space."""
        for name in plan.pixels:
            if not self.views[name].fixed:
                raise ValueError(
                    f"{name} has no size in pixels. A number before it sets its share: "
                    f"[2, {json.dumps(name, ensure_ascii=False)}, ...]"
                )

    def set(self, plan):
        """Adopt a parsed layout. Views that it does not name are hidden."""
        self.check(plan)
        self.root, self.hidden = plan.root, set()
        # What a person has chosen, by name. A probe that moves finds its other size again.
        self.pixels, self.widths = {}, {}
        stands = self._stands(plan.root)
        for name, size in plan.pixels.items():
            self._chosen(stands[name])[name] = size
        self.maximized = None
        self.automatic = False

    def follow(self, shapes):
        """Take the shapes of views that look different now, with their automatic sizes.

        The default arrangement also gives a new kind of view another place.
        """
        changed = [name for name, shape in shapes.items() if shape != self.views[name]]
        moved = any(shapes[name].kind != self.views[name].kind for name in changed)
        self.views.update(shapes)
        for name in changed:
            self.pixels.pop(name, None)
            self.widths.pop(name, None)
        if moved and self.automatic:
            hidden, maximized = self.hidden, self.maximized
            self.arrange(self.views)
            self.hidden, self.maximized = hidden, maximized

    # ------------------------------------------------------------ what is visible

    @property
    def shown(self):
        """Names of the visible views in reading order, also while one fills the window."""
        return list(leaves(self._seen(self.root)))

    def _seen(self, node):
        """The part of a node without its hidden views, or None."""
        if not isinstance(node, Split):
            return None if node in self.hidden else node
        places, kids = self._visible(node)
        if len(kids) < 2:
            return kids[0] if kids else None
        shares = node.shares and [node.shares[i] for i in places]
        return type(node)(kids, shares or self._usual_shares(kids, node.across), node, places)

    def _visible(self, split):
        """Places of the visible members, and the visible part of each."""
        seen = [(i, self._seen(kid)) for i, kid in enumerate(split.kids)]
        seen = [(i, kid) for i, kid in seen if kid is not None]
        return [i for i, _ in seen], [kid for _, kid in seen]

    def _free(self, kids, across):
        """Which of them share the space that fixed pixels leave."""
        return [self._fixed(kid, across) is None for kid in kids]

    def _usual_shares(self, kids, across):
        """Even ones, but pictures take a set part of what they share with time views."""
        kinds = [{self.views[name].kind for name in leaves(kid)} for kid in kids]
        pictures = ["picture" in k and "time" not in k for k in kinds]
        if not any(pictures) or not any("time" in k for k in kinds):
            return [1 / len(kids)] * len(kids)
        part, n = 0.38 if across else 0.4, sum(pictures)
        # What has fixed pixels takes nothing of either part.
        others = max(1, sum("time" in k and f for k, f in zip(kinds, self._free(kids, across))))
        return [part / n if picture else (1 - part) / others for picture in pictures]

    def _automatic(self, split):
        """Shares of all members, hidden ones too, that leave the visible ones as they are."""
        shares = self._usual_shares(split.kids, split.across)
        places, kids = self._visible(split)
        if kids:
            now = self._usual_shares(kids, split.across)
            scale = sum(shares[i] for i in places) / sum(now)
            for i, share in zip(places, now):
                shares[i] = share * scale
        return [_neat(share) for share in shares]

    def _settle(self, split):
        """Write automatic shares down before one of them changes."""
        if split.shares is None:
            split.shares = self._automatic(split)

    # ------------------------------------------------------------ pixels

    def _fixed(self, node, across, ruled=()):
        """Pixels that a node asks for in one direction, or None to share the space.

        Probes in a row stand, as high as the row is, so they ask for no height there.
        """
        if isinstance(node, str):
            size = self.views[node].width if across else self.views[node].height
            if size is None:
                return None
            return self._chosen(across).get(node, size) + self._foot(node, across, ruled)
        sizes = [self._fixed(kid, across, ruled) for kid in node.kids]
        standing = node.across and any(self._fixed(kid, True) is not None for kid in node.kids)
        if None in sizes or (standing and not across):
            return None
        return sum(sizes) + len(sizes) - 1 if node.across == across else max(sizes)

    def _chosen(self, across):
        return self.widths if across else self.pixels

    def _beside(self, split, beside):
        """Whether the members of a split stand if they are probes. Those of a column do if it
        is in a row and has nothing but probes. They share its height."""
        return split.across or (beside and self._fixed(split, True) is not None)

    def _stands(self, node, beside=False):
        """Of each view whether its width counts and not its height, as for a probe that stands."""
        if not isinstance(node, Split):
            return {node: beside and self.views[node].width is not None} if node else {}
        beside = self._beside(node, beside)
        return {k: v for kid in node.kids for k, v in self._stands(kid, beside).items()}

    def _standing(self, name):
        return self._stands(self._seen(self.root)).get(name, False)

    def _least(self, node, across, ruled):
        if isinstance(node, str):
            return LEAST + self._foot(node, across, ruled)
        sizes = [self._least(kid, across, ruled) for kid in node.kids]
        return sum(sizes) + len(sizes) - 1 if node.across == across else max(sizes)

    def _foot(self, node, across, ruled):
        return RULER if not across and node in ruled else 0

    def _ruled(self, node):
        """The last time view of each column."""
        if not self.ruled:
            return []
        if isinstance(node, str):
            return [node] if self.views[node].kind == "time" else []
        if node.across:
            return [name for kid in node.kids for name in self._ruled(kid)]
        views, rows = [], []
        for kid in _stacked(node):
            (views if isinstance(kid, str) else rows).extend(self._ruled(kid))
        return views[-1:] + rows

    def rects(self, width, height):
        """Rectangles of the visible views, the ruler below some of them, and the borders."""
        self.size = width, height
        placed = Placed({}, {}, [])
        node = self.maximized or self._seen(self.root)
        if node is not None:
            self._place(node, (0, 0, width, height), set(self._ruled(node)), placed)
        return placed

    def _place(self, node, rect, ruled, placed, beside=False):
        x, y, w, h = rect
        if isinstance(node, str):
            foot = min(h, self._foot(node, False, ruled))
            placed.views[node] = x, y, w, h - foot
            if node in ruled:
                placed.rulers[node] = x, y + h - foot, w, foot
            return
        across, n = node.across, len(node.kids)
        beside = self._beside(node, beside)
        for kid in node.kids:
            if isinstance(kid, Split):
                kid.above = node
        room = max(0, (w if across else h) - (n - 1))
        fixed = [self._fixed(kid, across, ruled) for kid in node.kids]
        least = [self._least(kid, across, ruled) for kid in node.kids]
        feet = [self._foot(kid, across, ruled) for kid in node.kids]
        if (beside and not across) or (None not in fixed and room > sum(fixed)):
            fixed = [None] * n  # nothing else would fill the space
        sizes = _allot(room, fixed, least, feet, node.shares)
        # Round the edges, not the sizes, so that nothing is lost.
        ends = [math.floor(round(sum(sizes[: i + 1]), 6) + 0.5) for i in range(n - 1)]
        starts, ends = [0, *ends], [*ends, room]
        sizes = [stop - start for start, stop in zip(starts, ends)]
        for i, (kid, start, size) in enumerate(zip(node.kids, starts, sizes)):
            at = start + i
            part = (x + at, y, size, h) if across else (x, y + at, w, size)
            self._place(kid, part, ruled, placed, beside)
        # Without rulers from here on, and None for what has pixels of its own.
        node.sizes = [None if f is not None else s - b for f, s, b in zip(fixed, sizes, feet)]
        node.least = [size - foot for size, foot in zip(least, feet)]
        tight = [kid for kid, f, s in zip(node.kids, fixed, sizes) if f is not None and s < f]
        node.tight = self._drawn(tight, across, placed.views)
        for i in range(n - 1):
            before, low, high = self._edge(node, i, True, placed.views)
            after, shrink, grow = self._edge(node, i + 1, False, placed.views)
            # What one side gains, the other one loses.
            low, high = max(low, -grow), min(high, -shrink)
            key = list(leaves(node.kids[i]))[-1], next(leaves(node.kids[i + 1]))
            at = ends[i] + i
            line = (x + at, y, 1, h) if across else (x, y + at, w, 1)
            reach = min(low, 0), max(high, 0)
            placed.borders.append(Border(key, across, line, reach, (before, after)))

    def _drawn(self, nodes, across, views):
        return {name: views[name][2 if across else 3] for kid in nodes for name in leaves(kid)}

    def _edge(self, split, i, last, views):
        """What changes on one side of a border: members of splits, pixels of fixed views and
        the names of those that touch it. Then by how much that side can shrink and grow."""
        kid = split.kids[i]
        if split.sizes[i] is None:
            pixels = self._drawn([kid], split.across, views)
            names = _facing(kid, split.across, last)
            sizes = [pixels[name] for name in names]
            return ([(split, i)], pixels, names), LEAST - min(sizes), MOST - max(sizes)
        if isinstance(kid, Split) and kid.across == split.across:
            # Only the neighbor gives way, not the whole group that it is in.
            (members, pixels, names), low, high = self._edge(
                kid, len(kid.kids) - 1 if last else 0, last, views
            )
            return ([(split, i), *members], pixels, names), low, high
        return ([(split, i)], {}, []), split.least[i] - split.sizes[i], math.inf

    def resize(self, border, delta):
        """Move a border by pixels from where it was when `rects` returned it."""
        low, high = border.reach
        if low == high:
            return
        self.automatic = False
        delta = min(max(delta, low), high)
        changed, pixels = {}, {}
        for sign, (members, drawn, names) in zip((1, -1), border.sides):
            pixels |= drawn | {name: round(drawn[name] + sign * delta) for name in names}
            for split, i in members:
                sizes = changed.setdefault(split, split.sizes.copy())
                if sizes[i] is not None:
                    sizes[i] += sign * delta
        # What had too little room keeps what it got, or it would take more now.
        around = list(changed)
        for split in around:
            if split.across == border.across:
                pixels = split.tight | pixels
            if split.above and split.above not in around:
                around.append(split.above)
        for name, size in pixels.items():
            shape, chosen = self.views[name], self._chosen(border.across)
            if size == (shape.width if border.across else shape.height):
                chosen.pop(name, None)
            else:
                chosen[name] = min(size, MOST)
        for split, sizes in changed.items():
            sizes = {i: size for i, size in enumerate(sizes) if size is not None}
            if len(sizes) > 1:
                self._settle(split.source)
                shares, places = split.source.shares, split.places
                unit = sum(shares[places[i]] for i in sizes) / sum(sizes.values())
                for i, size in sizes.items():
                    shares[places[i]] = _neat(size * unit)

    # ------------------------------------------------------------ changes

    def remove(self, name):
        """Hide a view and close its gap. It keeps its place among its neighbors."""
        self.hidden.add(name)
        if self.maximized == name:
            self.maximized = None

    def show(self, name):
        """Bring a view back to its place, or find one near the views of its kind."""
        self.maximized = None
        self.hidden.discard(name)
        if name in leaves(self.root):
            return
        shape = self.views[name]
        peers = [other for other in self.shown if self.views[other].kind == shape.kind]
        if peers:
            self._put(name, peers[-1], "bottom")
        elif shape.kind == "probe":
            self._put(name, self._followers(self.root, shape.follows) or self.root, "left")
        else:
            self._put(name, self.root, "right" if shape.kind == "time" else "left")

    def _followers(self, node, names):
        """The largest group of nothing but time views with one of these among them."""
        seen = set(leaves(self._seen(node)))
        if not seen & set(names):
            return None
        kids = [] if isinstance(node, str) else [k for k in node.kids if self._seen(k)]
        if len(kids) != 1 and all(self.views[name].kind == "time" for name in seen):
            return node
        return next(filter(None, (self._followers(kid, names) for kid in kids)), None)

    def insert(self, name, target, side):
        """Move a view to one side of another, or of the whole window without a target."""
        self.automatic = False
        self.root = _without(self.root, name)
        self.hidden.discard(name)
        self.maximized = None
        with self._steady():
            self._put(name, target or self.root, side, 0.5 if target else 0.34)

    @contextmanager
    def _steady(self):
        """Keep automatic shares around a change that only mixes pictures and time views, not
        around one that changes which members have fixed pixels."""
        before = [
            (split, self._automatic(split), self._free(split.kids, split.across))
            for split in _splits(self.root)
            if split.shares is None
        ]
        yield
        for split, shares, free in before:
            alike = free == self._free(split.kids, split.across)
            if split.shares is None and alike and shares != self._automatic(split):
                split.shares = shares

    def _spot(self, node):
        """The split around a node and its place there."""
        around = (s for s in _splits(self.root) if node in s.kids)
        split = next(around, None)
        return split, split.kids.index(node) if split else 0

    def _put(self, name, node, side, share=None):
        """Add a view beside a node with a share of its space, or else an even one."""
        if self.root is None:
            self.root = name
            return
        kind = Row if side in ("left", "right") else Column
        first = side in ("left", "top")
        split, i = self._spot(node)
        if isinstance(node, kind):
            split, at = node, 0 if first else len(node.kids)
        elif isinstance(split, kind):
            at = i if first else i + 1
        else:
            shares = share and ([share, 1 - share] if first else [1 - share, share])
            pair = kind([name, node] if first else [node, name], shares)
            if split:
                split.kids[i] = pair
            else:
                self.root = pair
            return
        places, kids = self._visible(split)
        sharing = [k for k, free in zip(places, self._free(kids, kind.across)) if free]
        # Fixed pixels leave the shares of the others alone.
        fixed = self._fixed(name, kind.across) is not None
        if self._joins(name, node, kind.across):
            sharing, fixed = places, False
        even = share is None or fixed or (split is not node and i not in sharing)
        if not (even and split.shares is None):  # else they stay automatic
            self._settle(split)
            shares = split.shares
            if even or not sharing:  # as much as the others have on average
                some = [shares[k] for k in sharing] or shares
                new = sum(some) / len(some)
            elif split is node:  # this share of the group with the new view in it
                new = sum(shares[k] for k in sharing) * share / (1 - share)
            else:  # this share of what the neighbor has
                new = shares[i] * share
                shares[i] = _neat(shares[i] - new)
            shares.insert(at, _neat(new))
        split.kids.insert(at, name)

    def _joins(self, name, node, across):
        """Whether a probe comes above or below one that stands, so that they share the height."""
        probes = all(k in self.views and self.views[k].kind == "probe" for k in (name, node))
        return probes and not across and self._standing(node)

    def swap(self, a, b):
        """Exchange two views. The sizes stay with the places."""
        self.automatic = False
        (one, i), (two, j) = self._spot(a), self._spot(b)
        with self._steady():
            one.kids[i], two.kids[j] = b, a

    def drop(self, x, y, moving, *, middle=True):
        """Where a view dragged to this point would go, or None.

        Its side may be "middle", unless that is no place for this view.
        """
        width, height = self.size
        if not (0 <= x < width and 0 <= y < height):
            return None
        views, rulers, _ = self.rects(width, height)
        area = 0, 0, width, height
        if not views:
            return Drop(None, "left", area)
        edges = dict(zip(SIDES, (x, width - x, y, height - y)))
        side = min(edges, key=edges.get)
        if edges[side] < 12 and len(views) > 1:
            return Drop(None, side, self._part(area, side, 0.34, moving, None))
        for name, rect in views.items():
            left, top, w, h = rect
            foot = rulers[name][3] if name in rulers else 0
            # The border after a view belongs to it.
            if not (left <= x <= left + w and top <= y <= top + h + foot):
                continue
            if name == moving:
                return None
            fx, fy = (x - left) / max(w, 1), min((y - top) / max(h, 1), 1)
            if h < SMALL:
                side = "top" if fy < 0.5 else "bottom"
                return Drop(name, side, (left, top if side == "top" else top + h - 4, w, 4))
            edges = dict(zip(SIDES, (fx, 1 - fx, fy, 1 - fy)))
            side = min(edges, key=edges.get)
            if middle and edges[side] > 0.27:
                return Drop(name, "middle", rect)
            return Drop(name, side, self._part(rect, side, 0.5, moving, name))
        return None

    def _part(self, rect, side, share, moving, target):
        """The strip of a rectangle along one side that a view would take."""
        if self.views[moving].kind == "probe":  # it may turn there, and others with it
            after = copy.deepcopy(self)
            after.insert(moving, target, side)
            return after.rects(*self.size).views[moving]
        x, y, w, h = rect
        if side in ("left", "right"):
            part = min(w, self._fixed(moving, True) or round(w * share))
            return (x if side == "left" else x + w - part), y, part, h
        part = min(h, self._fixed(moving, False) or round(h * share))
        return x, (y if side == "top" else y + h - part), w, part

    # ------------------------------------------------------------ code

    def format(self, over=()):
        """The visible arrangement as Python that `parse` reads."""
        node = self._seen(self.root)
        return "[]" if node is None else self._write(node, dict(over))

    def _write(self, node, over, beside=False):
        if isinstance(node, str):
            chosen = self._chosen(self._standing(node)) if self.views[node].fixed else {}
            text = f"{node}:{chosen[node]}" if node in chosen else node
            return json.dumps(" + ".join([text, *over.get(node, ())]), ensure_ascii=False)
        beside = self._beside(node, beside)
        kids = [self._write(kid, over, beside) for kid in node.kids]
        sharing = [i for i, free in enumerate(self._free(node.kids, node.across)) if free]
        if (beside and not node.across) or not sharing:
            sharing = range(len(kids))
        usual = self._usual_shares(node.kids, node.across)
        ratios = [node.shares[i] / usual[i] for i in sharing]
        if not math.isclose(min(ratios), max(ratios)):
            for i in sharing:
                kids[i] = f"{node.shares[i]:g}, {kids[i]}"
        return f"({', '.join(kids)})" if node.across else f"[{', '.join(kids)}]"


def parse(spec, names):
    """Read a layout. A list stacks, a tuple sits side by side and a string is a view.

    `"position:path"` chooses a look, `"trials:60"` the pixels of a view of fixed size, and
    `"units + speed"` puts speed on top of units. A number sets the share of what follows it.
    """
    plan = Plan()
    plan.root = _parse(spec, [str(name) for name in names], plan, set()) if spec != [] else None
    return plan


def _parse(spec, names, plan, used):
    if isinstance(spec, str):
        return _view(spec, names, plan, used)
    if not isinstance(spec, list | tuple):
        raise TypeError(f"A layout is made of names, lists and tuples, not {spec!r}")
    kids, shares, share = [], [], None
    for item in spec:
        if not isinstance(item, Real):
            kids.append(_parse(item, names, plan, used))
            shares.append(share)
            share = None
        elif share is not None or not 0 < item < math.inf:
            raise ValueError(f"Put one positive number before a view or group, not {item!r}")
        else:
            share = _neat(item)
    if share is not None:
        raise ValueError(f"The share {share:g} needs a view or group after it")
    if not kids:
        raise ValueError("A list or tuple inside a layout needs a view")
    if len(kids) == 1:
        return kids[0]
    given = any(s is not None for s in shares)
    kind = Column if isinstance(spec, list) else Row
    return kind(kids, [1.0 if s is None else s for s in shares] if given else None)


def reads_back(joined, names):
    """Whether `parse` finds these names again in one string, and not another view "a + b"."""
    return [name for name, _ in _named(" + ".join(joined), names)] == list(joined)


def _view(text, names, plan, used):
    (name, words), *tops = _named(text, names)
    if name in used:
        raise ValueError(f"The layout names {name} twice. A view has one place")
    used.add(name)
    for word in words:
        if word in LOOKS:
            plan.looks[name] = word
        elif not word.isdecimal():
            choices = ", ".join(LOOKS)
            raise ValueError(
                f"{name} has no look {word!r}. Choose from {choices}, or give pixels"
            )
        elif not LEAST <= int(word) <= MOST:
            raise ValueError(f"{name} can have {LEAST} to {MOST} pixels, not {word}")
        else:
            plan.pixels[name] = int(word)
    for i, (top, words) in enumerate(tops):
        if words:
            raise ValueError(f"{top} has no look of its own on top of {name}")
        if top == name or top in [other for other, _ in tops[:i]]:
            raise ValueError(f"{text!r} names {top} twice")
    if tops:
        plan.over[name] = [top for top, _ in tops]
    return name


def _named(text, names):
    """Names in a string with the words after their colons. A name may hold : or + itself."""
    rest, found = text.strip(), []
    while True:
        fits = [
            n
            for n in names
            if rest.startswith(n.strip())
            and rest[len(n.strip()) :].lstrip()[:1] in ("", ":", "+")
        ]
        if not fits:
            name = re.split("[:+]", rest)[0].strip()
            raise ValueError(f"No view is called {name!r}. Choose from {', '.join(names)}")
        name = max(fits, key=len)
        words, plus, rest = rest[len(name.strip()) :].partition("+")
        found.append((name, [word.strip() for word in words.split(":")[1:]]))
        if not plus:
            return found
        rest = rest.lstrip()
