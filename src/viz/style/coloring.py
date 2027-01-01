"""What a color follows, and the color of every row, interval, point or value."""

import math
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from .colormaps import EVEN, HAIR, automatic, colormap, spread
from .theme import rgba

# What colors can follow besides a metadata field. Along a path that can also be another trace,
# and on a probe the rows of the input that it shows.
ONE, EACH, VALUE, TIME, ROWS = "one color", "each", "value", "time", "rows"
CYCLES = 1.0, math.tau, 360.0  # full turns as shares, in radians and in degrees


def _put(settings, key, value):
    """A copy with one setting changed, or without it for None."""
    rest = {k: v for k, v in settings.items() if k != key}
    return rest if value is None else {**rest, key: value}


@dataclass(frozen=True)
class ColorRule:
    """What the user chose for one look of an input. None leaves the choice to viz.

    A change makes a new rule, so a preview can be dropped by keeping the old one.
    """

    by: str | None = None
    color: str | None = None  # of everything that follows nothing
    maps: dict = field(default_factory=dict)  # everything to follow keeps its own map
    limits: dict = field(default_factory=dict)
    own: dict = field(default_factory=dict)  # (None, position) or (field, label code) to color

    def with_map(self, by, value):
        return replace(self, maps=_put(self.maps, by, value))

    def with_limits(self, by, value):
        return replace(self, limits=_put(self.limits, by, value))

    def with_own(self, field, index, color):
        return replace(self, own=_put(self.own, (field, index), color))


AUTOMATIC = ColorRule()


def _turn(low, high):
    """The full turn that these values fill at least half of, or None."""
    most = max(-low, high)
    turn = next((turn for turn in CYCLES if most <= 1.01 * turn), None)
    return turn if turn and high - low >= turn / 2 else None


def _around(cmap, turn):
    """The ends of a map for a full turn. A diverging one has zero in the middle."""
    return (-turn / 2, turn / 2) if cmap.kind == "diverging" else (0.0, turn)


def full_turn(paint):
    """Whether a cyclic map spans a full turn, so that it has no ends to move."""
    return paint.map.kind == "cyclic" and paint.limits in [(0.0, turn) for turn in CYCLES]


def _endless(cmap, limits, turn):
    """Whether a map starts over at its ends, so that every value has a place on it."""
    return cmap.kind == "cyclic" or (bool(turn) and math.isclose(limits[1] - limits[0], turn))


def _bent(cmap, limits):
    """Whether limits lie unevenly around zero, which keeps the middle of a diverging map."""
    low, high = limits
    return cmap.kind == "diverging" and low < 0 < high and -low != high


def _fraction(cmap, values, limits, turn):
    """Where values lie along a map, from 0 to 1."""
    low, high = limits
    if _endless(cmap, limits, turn):
        return (values - low) / (high - low) % 1
    if _bent(cmap, limits):
        return (0.5 + 0.5 * values / np.where(values < 0, -low, high)).clip(0, 1)
    return ((values - low) / (high - low)).clip(0, 1)


def _colors(cmap, values, limits, turn, missing):
    valid = np.isfinite(values)
    table = np.repeat(missing, len(values), axis=0)
    if valid.any():  # else nothing has given the limits yet
        table[valid] = cmap.at(_fraction(cmap, values[valid], limits, turn))
    return table


class Paint:
    """The color of every source position, and what a legend needs to explain it."""

    def __init__(self, rule, by, count, base, palette, field=None):
        self.by = by
        self.field = field
        self.count = count
        self.map = None
        self.suits = self.automatic = None  # what the map stands for, and the one viz takes
        self.limits = None  # the values at the ends of a map that is not taken label by label
        self.swatches = None  # one color per label of the field, then one for a missing label
        self._own = {i: color for (owner, i), color in rule.own.items() if owner is None}
        self.plain = (rule.color or base) if by == ONE else None  # of rows without their own
        self.color = None if self._own else self.plain  # of all rows, if they share one
        if count == 1:
            self.color = self._own.get(0, self.plain)  # which may be its own
        if by != ONE:
            self._follow(rule, palette)

    @cached_property
    def table(self):
        """The color of every source position. A preview in a list can do without."""
        if self.plain is not None:
            table = np.repeat(rgba([self.plain]), self.count, axis=0)
        elif self.swatches is not None:
            table = self.swatches[self.field.codes]  # -1 is the last one
        elif self.field is None:
            table = self.map.each(self.count)
        else:
            values = self.field.values.to_numpy(dtype=float, na_value=np.nan)
            table = _colors(self.map, values, self.limits, self.field.turn, self._missing)
        for i, color in self._own.items():
            table[i] = rgba([color])
        return table

    @property
    def keyed(self):
        """Whether the colors stand for something that a legend can name."""
        return self.field is not None

    def _follow(self, rule, palette):
        field, by = self.field, self.by
        numeric = field is not None and field.numeric
        labels = not numeric or field.kind == "label"
        if field is None:
            self.suits, count = "row", self.count
        elif labels:
            self.suits, count = "label", len(field.names)
        else:
            self.suits, count = ("number" if field.kind == "id" else field.kind), 0
        self.automatic = automatic(self.suits, palette, count, field and field.cmap)
        chosen = rule.maps.get(by)
        cmap = self.automatic if chosen is None else colormap(chosen, palette)
        # Rows and texts always count as labels. Numbers do with a map that is made for labels,
        # and those that look like labels also with one that has single colors.
        by_label = not numeric or cmap.kind == "labels" or (labels and cmap.colors is not None)
        if by_label:
            cmap = spread(cmap, self.count if field is None else len(field.names))
        self.map = cmap = cmap.clear_of(palette.surface)
        self._missing = missing = rgba([palette.muted])
        if not by_label:
            # A full turn gives an angle the same color, whatever the others are.
            turn = field.turn or (cmap.kind == "cyclic" and _turn(*field.limits))
            usual = _around(cmap, turn) if turn else field.limits
            self.limits = rule.limits.get(by, usual)
            return
        if field is None:
            return
        self.swatches = np.concatenate((cmap.each(len(field.names)), missing))
        for (owner, code), color in rule.own.items():
            if owner == by:
                self.swatches[code] = rgba([color])


def check_paint(paint, rule, limits):
    """Raise ValueError if the rule behind a paint, with these new limits, cannot color rows."""
    # Limits from before stay in the rule without an error, for when another map takes them.
    if limits is not None and paint.limits is None:
        numeric = paint.field is not None and paint.field.numeric
        needs = "a map that is not made for labels" if numeric else f"numbers, not {paint.by!r}"
        raise ValueError(f"Color limits need {needs}")
    if paint.swatches is None and any(owner == paint.by for owner, _ in rule.own):
        raise ValueError(f"{paint.by} is a number on a scale. Its colors come from cmap")


class ValueColors:
    """Values through one map. Limits that nobody chose fit those of the whole session.

    As long as these are not known they fit the first finite values. Those of an image then grow
    with later values and those of a line stay, except that a cyclic map on values without a unit
    takes a guess, which later ones can prove wrong. The first ones also choose the map, so that
    it never changes on the way.
    """

    color = field = swatches = None  # as for a paint that has none of them
    keyed = True

    def __init__(self, kind=None, turn=None, by=VALUE):
        self.by = by
        self.kind = kind  # "angle" or "density", else the sign of the values decides
        self.turn = turn
        self.first = None  # the lowest and highest value that chose the automatic map
        self.span = None  # the same that the limits fit
        self.seen = None  # the same of every window that a cyclic map or an image has colored
        self.limits = None
        self.fitted = None  # the limits that viz takes for this span

    def choose(self, palette, cmap=None, limits=None, *, clear=False):
        """Take the user's choice. Lines leave out the ends of a map that would vanish."""
        self._choice = palette, cmap, limits, clear
        self._resolve()

    def fit(self, span, *, grow=False):
        """Take in the lowest and the highest value of a window.

        After the first one the limits only `grow`, or the guess of a cyclic map changes.
        """
        if self.span is None:
            self.first = self.span = self.seen = span
        elif self.turn or (not grow and self.map.kind != "cyclic"):
            return
        else:
            known, turn = self.seen, _turn(*self.seen)
            self.seen = min(span[0], known[0]), max(span[1], known[1])
            if self.seen == known or (not grow and turn and turn == _turn(*self.seen)):
                return
            if grow:
                self.span = self.seen
        self._resolve()

    def hold(self, span):
        """Fit the lowest and the highest value of the session, whatever a window has shown."""
        if not self.first == self.span == self.seen == span:
            self.first = self.span = self.seen = span
            self._resolve()

    def suited(self, span):
        """The limits that viz takes for the values of one window."""
        paint = copy(self)
        palette, cmap, _, clear = self._choice
        paint.choose(palette, cmap, None, clear=clear)
        paint.hold(span)
        return paint.fitted

    def refit(self):
        """Let the next window decide again."""
        self.span = None

    def trial(self, span, *choice):
        """What another choice would give a line, before the first values if need be."""
        paint = copy(self)
        paint.choose(*choice, clear=True)
        if span is not None:
            paint.fit(span)
        return paint

    def _resolve(self):
        palette, chosen, limits, clear = self._choice
        low, high = limits or self.first or (0.0, 1.0)
        self.suits = self.kind or ("signed" if low < 0 < high else "number")
        self.automatic = automatic(self.suits, palette)
        cmap = self.automatic if chosen is None else colormap(chosen, palette)
        self.map = cmap.clear_of(palette.surface) if clear else cmap
        self.missing = rgba([palette.muted])
        self._ramp = None
        span = self.seen if cmap.kind == "cyclic" else self.span
        self.fitted = None if self.span is None else self._fitted(cmap, *span)
        self.limits = limits or self.fitted
        self.line_map = self.map
        if self.limits and _bent(self.map, self.limits) and not self.endless:
            # A line passes its values evenly, so its map has the bend.
            steps = self.at(np.linspace(*self.limits, len(EVEN)))
            self.line_map = replace(self.map, _load=lambda: (steps, None))

    def _fitted(self, cmap, low, high):
        """Limits for values in this span, with zero where a map has a place for it."""
        if turn := self.turn or (cmap.kind == "cyclic" and _turn(low, high)):
            return _around(cmap, turn)
        if self.kind == "density":
            return 0.0, high or 1.0
        if low < 0 < high:
            return -max(-low, high), max(-low, high)
        if low == high:
            return (low, 0.0) if low < 0 else (0.0, high or 1.0)
        return low, high

    def at(self, values):
        return _colors(self.map, values, self.limits, self.turn, self.missing)

    @property
    def endless(self):
        """Whether the map starts over at its ends."""
        return _endless(self.map, self.limits, self.turn)

    def fraction(self, values):
        """Where values lie along the map, from 0 to 1."""
        return _fraction(self.map, values, self.limits, self.turn)

    def places(self, values):
        """Where the vertices of a line lie along its map, also beyond the ends.

        Cut off at the ends, the color would begin to change at a vertex and not where the
        line passes a limit.
        """
        low, high = self.limits
        places = (values - low) / (high - low) + HAIR
        if self.endless:
            places -= np.floor(np.fmin.reduce(places))  # small numbers for the graphics
        return places

    def image(self, data, loaded):
        """RGBA pixels of the loaded cells. Alpha zero is reserved for missing data."""
        if self._ramp is None:
            # The extra last row, for -1, is transparent, independently of the color for zero.
            table = np.pad(self.map.table, ((0, 1), (0, 0)))
            self._ramp = np.rint(255 * table).astype(np.uint8)
        # Resample palette indices before expanding them to four color channels.
        indices = self.map.rows(self.fraction(np.where(data.valid, data.values, 0)))
        indices[~data.valid] = -1
        if data.pixels is not None:
            indices = indices[data.pixels]
            indices[data.pixels < 0] = -1
        return np.take(self._ramp, indices.T[loaded], axis=0)
