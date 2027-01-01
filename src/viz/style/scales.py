"""Ticks, scale bars and the axes of rows, and how numbers and times are written."""

import math
from dataclasses import dataclass, field, replace
from numbers import Real

import numpy as np

TURNS = {"rad": math.tau, "radians": math.tau, "deg": 360.0, "degrees": 360.0, "°": 360.0}


def _order(value):
    """The power of ten that a number begins with, or 0 for zero and what is not finite."""
    return math.floor(math.log10(abs(value))) if value and math.isfinite(value) else 0


def nice_distance(limit):
    """Largest multiple of a power of ten that fits, using factors of 1, 2 or 5."""
    base = 10.0 ** _order(limit)
    return max(k * base for k in (1, 2, 5) if k * base <= limit * (1 + 1e-12))


def tick_step(span, pixels, separation):
    """The smallest round step that is at least `separation` pixels wide."""
    # The most steps per unit that fit, as a round number. One divided by it is round as well.
    return 1 / nice_distance(pixels / (separation * span))


def multiples(step, low, high):
    """The whole multiples of a step from a low to a high value."""
    return [i * step for i in range(math.ceil(low / step), math.floor(high / step) + 1)]


def tick_label(value, step):
    """A multiple of a step, as finely as this tells it from the next one."""
    label = f"{value:.{max(0, -_order(step))}f}"
    if len(label) > 12 and value:
        shorter = f"{value:.{max(0, _order(value) - _order(step))}e}"
        if len(shorter) < len(label):
            label = shorter
    return label


def ticks(center, span, pixels, separation):
    """Round ticks at least `separation` pixels apart, anchored at data zero.

    Return offsets from the low edge and tick labels. Keep absolute session
    seconds in double precision, including at submillisecond zoom.
    """
    if pixels < separation or span <= 0:
        return
    step = tick_step(span, pixels, separation)
    for value in multiples(step, center - span / 2, center + span / 2):
        yield (0.5 + (value - center) / span) * pixels, tick_label(value, step)


@dataclass(frozen=True)
class Axis:
    """A value scale. After a `turn` the same angle returns."""

    low: float
    high: float
    unit: str = ""
    turn: float | None = None  # 2π or 360 for angles
    margin: float = 0.0  # share of the height below the scale, for rows without a value
    flipped: bool = False  # the lowest value on top, such as a depth below the surface

    def along(self, values):
        """Values on this scale. An angle beyond one end goes on at the other end."""
        if self.turn is None:
            return values
        inside = (self.low <= values) & (values <= self.high)
        return np.where(inside, values, self.low + (values - self.low) % self.turn)

    def fraction(self, values):
        """Height of values, from the margin at the bottom to 1 at the top."""
        share = (self.along(values) - self.low) / (self.high - self.low)
        share = 1 - share if self.flipped else share
        return self.margin + (1 - self.margin) * share

    def ticks(self, pixels):
        """Values and labels: parts of a turn, or round numbers with room between them."""
        # Look a little beyond both ends. Rounding can put a mark such as 0 or 2π outside.
        wide = 1 + 1e-6
        center, span = (self.low + self.high) / 2, (self.high - self.low) * wide
        if self.turn is None:
            # One mark alone gives no scale. Steps of a fifth of what the corner tools and the
            # lower edge leave free show at least two, but a label needs 18 pixels.
            least = max(18, min(40, (pixels - 42) / 5))
            marks = ticks(center, span, pixels * wide, least)
            return [(float(label), label) for _, label in marks]
        parts = 8 if pixels >= 260 else 4 if pixels >= 90 else 2
        step = self.turn / parts
        first = math.ceil((center - span / 2) / step)
        last = math.floor((center + span / 2) / step)
        return [
            (k * step, _times_pi(2 * k / parts) if self.turn == math.tau else f"{k * step:g}")
            for k in range(first, last + 1)
        ]


def _times_pi(share):
    """Halves and quarters of π as they are written by hand, such as -3π/4."""
    top, bottom = share.as_integer_ratio()
    text = {-1: "-π", 0: "0", 1: "π"}.get(top, f"{top}π")
    return text if bottom == 1 else f"{text}/{bottom}"


def column_axis(labels, unit="", *, asked=False):
    """The scale that the columns are even steps along, such as bins of a decoder, or None.

    Whole numbers that count up from 0 or 1 are names, unless the user asked for a scale or
    they are degrees of a full turn.
    """
    numeric = all(isinstance(q, Real) and not isinstance(q, bool) for q in labels)
    if len(labels) < 3 or not numeric:
        return None
    values = np.asarray(labels, dtype=float)
    steps = np.diff(values)
    step = steps.mean()
    if not (abs(steps - step) < 1e-3 * abs(step)).all():
        return None
    low, high = sorted((values[0] - step / 2, values[-1] + step / 2))
    turn = TURNS.get(unit)
    if turn and abs(high - low - turn) > turn / 100:
        turn = None
    if not asked and turn is None and values[0] in (0, 1) and (steps == 1).all():
        return None
    return Axis(low, high, unit, turn)


def field_axis(field, flipped=False):
    """The scale of a metadata field: the full turn of an angle, or just beyond its range."""
    values = field.values.to_numpy(dtype=float, na_value=math.nan)
    margin = 0.0 if np.isfinite(values).all() else 0.06
    if field.turn:
        low = -field.turn / 2 if field.low < 0 else 0.0
        return Axis(low, low + field.turn, field.unit, field.turn, margin, flipped)
    pad = 0.04 * (field.high - field.low) or 0.5
    return Axis(field.low - pad, field.high + pad, field.unit, None, margin, flipped)


def number(value, digits=6):
    """Integers in full, floats with six digits, or nine from 100,000 on."""
    if isinstance(value, (int, np.integer)):
        return f"{value}"
    exact = float(value)
    if isinstance(value, np.float32) and not exact.is_integer():
        exact = float(str(value))  # the shortest decimal, so 0.1 and not 0.100000001
    return f"{exact:.{digits if abs(exact) < 1e5 else 9}g}"


def grouped(value):
    """A number in full, with thin spaces between the thousands."""
    text = f"{value:,}" if isinstance(value, (int, np.integer)) else f"{value:,.15g}"
    return text.replace(",", "\u2009")


def counted(count, noun):
    """How many there are of something, such as 1 unit or 12 units."""
    return f"{grouped(count)} {noun}{'s' * (count != 1)}"


def within(value, span):
    """A value with the decimals that tell hundredths of a span apart."""
    if span == 0:
        return number(value)
    if 1e-4 <= span < 1e7:
        return f"{value:z.{max(0, 2 - _order(span))}f}"
    # Three digits, and more for one that is much larger than the span, such as a membrane
    # potential in volts, but none that only show how a computer rounds.
    return f"{value:z.{min(12, 3 + max(0, _order(value) - _order(span)))}g}"


def between(limits):
    """The two ends of a range, as finely as `within` tells values between them apart."""
    low, high = limits
    return f"{within(low, high - low)} to {within(high, high - low)}"


def short_names(labels):
    """Labels as text. Long decimals keep only the digits that tell neighbors apart."""
    names = [str(label) for label in labels]
    values = np.asarray(labels)
    if values.dtype.kind != "f" or max(map(len, names)) < 7:
        return names
    steps = np.diff(np.unique(values[np.isfinite(values)]))
    if not len(steps):
        return names
    return [within(value, 10 * steps.min()) for value in values]


def decimals(resolution):
    """Digits after the point that tell apart times a resolution in seconds from each other."""
    return min(6, max(0, math.ceil(-math.log10(resolution))))


def lasting(seconds):
    """How long an interval is, with two decimals or as many as leave a short one two digits."""
    digits = max(2, 1 - _order(seconds))
    return f"{seconds:.{digits}f} s"


def visible_time(span):
    """Three digits for the bar, in hours from 2 h, in minutes from 2 min, else in s, ms or µs."""
    span = float(f"{span:.3g}")
    for unit, size in (("h", 3600), ("min", 60)):
        if span >= 2 * size:
            return f"{float(f'{span / size:.3g}'):g} {unit}"  # 1390 h, not 1.39e+03 h
    for unit, size in (("s", 1), ("ms", 1e-3)):
        if span >= size:
            return f"{span / size:g} {unit}"
    return f"{span / 1e-6:g} µs"


def seconds(text):
    """What a typed length of time means, such as 12, 250 ms or 5 min."""
    text = text.strip().replace("μ", "µ").replace("us", "µs")
    units = {"ms": 1e-3, "µs": 1e-6, "min": 60, "h": 3600, "s": 1}
    unit = next((unit for unit in units if text.endswith(unit)), "s")
    return float(text.removesuffix(unit)) * units[unit]


def bounded(value, held, low, high):
    """Keep a dragged number between two ends, or where it was if that is beyond them."""
    low, high = min(held, low), max(held, high)
    return min(high, max(low, value))


def increasing(limits):
    """The ends of a range as floats. Anything else than low and high raises ValueError."""
    try:
        low, high = map(float, limits)
    except (TypeError, ValueError):
        low = high = math.nan
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f"Limits must be two finite numbers, the lower one first: {limits!r}")
    return low, high


def _far_from_zero(low, high):
    """Whether rows with these ends would move by less than a quarter of a range around zero.

    None as long as they all stand still, which tells nothing but where they are.
    """
    seen = low <= high
    if not seen.any():
        return None
    low, high = low[seen].astype(float), high[seen].astype(float)
    peak, reach = max(abs(low).max(), abs(high).max()), (high - low).max() / 2
    return bool(reach < peak / 4) if reach > 1e-6 * peak else None  # less is only rounding


@dataclass
class TraceScale:
    """The raw value at a row's midpoint and the range one row represents.

    The rows of a stack share a zero baseline. Where that would leave nothing but flat lines, as
    for channels at 1000 ± 1, they are `centered`: each on its own middle, still with one range.
    """

    center: float = 0.0
    span: float = 0.0
    gain: float = 1.0
    independent: bool = False
    locked: bool = False
    axis: Axis | None = None  # of the image below a line, whose rows it crosses
    known: bool = False  # whether a value or the user has given the range
    fitted: bool = False  # whether it was fitted to one window, and holds since then
    centered: bool | None = None  # whether rows with one range have a middle of their own
    _rows: list = field(default_factory=list)  # one scale per loaded column if they differ

    @property
    def spacing(self):
        return (self.span or 1.0) / self.gain

    def include(self, low, high, stacked):
        """Take in these values. Stacks share a zero baseline and one gain."""
        if low > high or (self.locked and self.known):  # inf and -inf without any value
            return
        self.known = True
        if stacked:
            # Unlocking manual limits can leave a nonzero row midpoint.
            peak = max(abs(low - self.center), abs(high - self.center))
            if 2 * peak > self.span:
                self.span = 2.2 * peak
        else:
            if self.span:
                half = self.span / 2
                if self.center - half <= low and high <= self.center + half:
                    return
                # Leave out the margins of the last fit, or they add up while a signal drifts.
                half /= 1.1
                low, high = min(low, self.center - half), max(high, self.center + half)
            self.center = (low + high) / 2
            self.span = 1.1 * (high - low)

    @classmethod
    def over(cls, axis, rows):
        """The scale of a line on an image whose rows are even steps along an axis."""
        step = (axis.high - axis.low) / rows
        return cls(axis.high - step / 2, step, locked=True, axis=axis, known=True)

    def across(self, rows):
        """The same range over the whole height of a plot with many rows."""
        step = self.spacing / rows
        return TraceScale(self.center + step * (rows - 1) / 2, step, locked=True, known=True)

    @classmethod
    def fixed(cls, low, high):
        return cls((low + high) / 2, high - low, locked=True, known=True)

    def select(self, before, after):
        """A new scale for other columns. A locked stack keeps the rows that stay."""
        rows = dict(zip(sorted(before), self._rows)) if self.locked else {}
        held = bool(self.locked and self.centered)
        return TraceScale(
            span=self.span if held else 0.0,
            gain=self.gain,
            independent=self.independent,
            locked=self.locked,
            known=held and self.known,
            fitted=self.fitted,
            centered=held or None,
            _rows=[rows.get(i) or TraceScale() for i in sorted(after)] if rows else [],
        )

    def row(self, loaded):
        """The scale of a column of the loaded data, wherever its row is on show."""
        if not self._rows:
            return self
        row = self._rows[loaded]
        return replace(row, span=self.span, known=self.known) if self.centered else row

    def screen_y(self, value, midpoint, row_height):
        """Position a stored value using the same transform as the line vertices."""
        value = self.axis.along(float(value)) if self.axis else float(value)
        return midpoint - (value - self.center) * row_height / self.spacing

    def fit(self, extents, stacked, *, refit=False):
        """Fit the union once so layer order and sampling rates cannot bias the scale.

        Every trace brings the lowest and the highest value of its rows.
        """
        if refit and not self.locked:
            self.center = self.span = 0.0
            self._rows.clear()
            self.known, self.centered = False, None
        if not extents:
            return
        holds = self.locked and self.known
        if stacked and self.centered is None and not self.independent and not holds:
            self.centered = _far_from_zero(*extents[0])
        if self.independent or self.centered:
            # Only a stack can request per-channel ranges. It has one source.
            rows = list(zip(*extents[0]))
            if not self._rows:
                self._rows = [TraceScale() for _ in rows]
            for row, (low, high) in zip(self._rows, rows):
                row.gain = self.gain
                row.locked = self.locked
                row.include(float(low), float(high), stacked=False)
            if self.centered and not holds:
                self.span = max(row.span for row in self._rows)
                self.known = True
        else:
            low = min(float(low.min()) for low, _ in extents)
            self.include(low, max(float(high.max()) for _, high in extents), stacked)

    def project(self, data, loaded):
        """Put the vertices of a shared trace, which stay as they are, into the rows.

        `loaded` is the column of the data that each row shows, from the top.
        """
        xy = np.empty((len(data), data.shape[1] + 1, 2), dtype=np.float32)
        xy[:, -1] = np.nan
        xy[:, :-1, 0] = data[loaded, :, 0]
        # A midpoint can fall between adjacent float32 values. Center in
        # float64 on the copy made by indexing, then pack the result for the GPU.
        y = data[loaded, :, 1].astype(np.float64, copy=False)
        if self._rows:
            rows = [self._rows[i] for i in loaded]
            y -= np.array([row.center for row in rows])[:, None]
            own = np.array([row.spacing for row in rows])[:, None]
            y /= self.spacing if self.centered else own
        else:
            y -= self.center
            y /= self.spacing
        y -= np.arange(len(data))[:, None]
        xy[:, :-1, 1] = y
        return xy

    def bar(self, row_height, max_height):
        """Value and corresponding pixel length of the vertical scale bar."""
        distance = nice_distance(max_height * self.spacing / row_height)
        return distance, row_height * distance / self.spacing
