"""Tick, scale bar and amplitude calculations in data units and logical pixels."""

import math
from dataclasses import dataclass, field

import numpy as np


def nice_distance(limit):
    """Largest multiple of a power of ten that fits, using factors of 1, 2 or 5."""
    base = 10.0 ** math.floor(math.log10(limit))
    return max(k * base for k in (1, 2, 5) if k * base <= limit * (1 + 1e-12))


def ticks(center, span, pixels, separation):
    """Round ticks at least `separation` pixels apart, anchored at data zero.

    Return offsets from the low edge and tick labels. Keep absolute session
    seconds in double precision, including at submillisecond zoom.
    """
    if pixels < separation or span <= 0:
        return
    step = 1 / nice_distance(pixels / (separation * span))
    first = math.ceil((center - span / 2) / step)
    last = math.floor((center + span / 2) / step)
    digits = max(0, -math.floor(math.log10(step)))
    for i in range(first, last + 1):
        value = i * step
        offset = (0.5 + (value - center) / span) * pixels
        label = f"{value:.{digits}f}"
        if len(label) > 12 and value:
            precision = max(
                0, math.floor(math.log10(abs(value))) - math.floor(math.log10(step))
            )
            shorter = f"{value:.{precision}e}"
            if len(shorter) < len(label):
                label = shorter
        yield offset, label


def number(value, digits=6):
    """Integers in full, floats with six digits, or nine from 100,000 on."""
    if isinstance(value, (int, np.integer)):
        return f"{value}"
    exact = float(value)
    if isinstance(value, np.float32) and not exact.is_integer():
        exact = float(str(value))  # the shortest decimal, so 0.1 and not 0.100000001
    return f"{exact:.{digits if abs(exact) < 1e5 else 9}g}"


def duration(seconds):
    """A span of time in the largest of s, ms and µs that keeps its number at least one."""
    if seconds >= 1000:  # six digits would drop the milliseconds
        return f"{round(seconds, 3):.12g} s"
    for unit, size in (("s", 1.0), ("ms", 1e-3)):
        if seconds >= size * (1 - 1e-9):
            return f"{seconds / size:g} {unit}"
    return f"{seconds / 1e-6:g} µs"


def visible_time(span):
    """Three digits for the bar, in minutes from 2 min and in hours from 2 h."""
    span = float(f"{span:.3g}")
    for unit, size in (("h", 3600), ("min", 60)):
        if span >= 2 * size:
            return f"{float(f'{span / size:.3g}'):g} {unit}"  # 1390 h, not 1.39e+03 h
    return duration(span)


@dataclass
class TraceScale:
    """The raw value at a row's midpoint and the range one row represents."""

    center: float = 0.0
    span: float = 0.0
    gain: float = 1.0
    independent: bool = False
    locked: bool = False
    _fitted: bool = False
    _rows: list = field(default_factory=list)

    @property
    def spacing(self):
        return (self.span or 1.0) / self.gain

    def include(self, low, high, stacked):
        """Grow only when needed. Stacks share a zero baseline and one gain."""
        if low > high or (self.locked and self._fitted):
            return
        self._fitted = True
        if stacked:
            # Unlocking manual limits can leave a nonzero row midpoint.
            peak = max(abs(low - self.center), abs(high - self.center))
            if 2 * peak > self.span:
                self.span = 2.2 * peak
        else:
            if self.span:
                bottom, top = self.center - self.span / 2, self.center + self.span / 2
                if bottom <= low and high <= top:
                    return
                low, high = min(low, bottom), max(high, top)
            self.center = (low + high) / 2
            self.span = 1.1 * (high - low)

    @classmethod
    def fixed(cls, low, high):
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("Limits must be finite and increasing")
        return cls((low + high) / 2, high - low, locked=True, _fitted=True)

    def select(self, before, after):
        """A new scale for other columns. A locked stack keeps the rows that stay."""
        rows = dict(zip(sorted(before), self._rows)) if self.locked else {}
        return TraceScale(
            gain=self.gain,
            independent=self.independent,
            locked=self.locked,
            _rows=[rows.get(i) or TraceScale() for i in sorted(after)] if rows else [],
        )

    def row(self, source_index):
        """Independent ranges follow source IDs when the display order changes."""
        return self._rows[source_index] if self._rows else self

    def screen_y(self, value, midpoint, row_height):
        """Position a stored value using the same transform as the line vertices."""
        return midpoint - (float(value) - self.center) * row_height / self.spacing

    def fit(self, traces, stacked, *, refit=False):
        """Fit the union once so layer order and sampling rates cannot bias the scale."""
        if refit and not self.locked:
            self.center = self.span = 0.0
            self._rows.clear()
            self._fitted = False
        if not traces:
            return
        if self.independent:
            # Only a stack can request per-channel ranges. It has one source.
            data = traces[0]
            if not self._rows:
                self._rows = [TraceScale() for _ in data.row_low]
            for row, low, high in zip(self._rows, data.row_low, data.row_high):
                row.gain = self.gain
                row.locked = self.locked
                row.include(float(low), float(high), stacked=False)
        else:
            self.include(min(t.low for t in traces), max(t.high for t in traces), stacked)

    def project(self, data, order):
        """Transform a shared, unmodified trace to this panel's row coordinates."""
        xy = np.empty((len(data), data.shape[1] + 1, 2), dtype=np.float32)
        xy[:, -1] = np.nan
        xy[:, :-1, 0] = data[order, :, 0]
        # A midpoint can fall between adjacent float32 values. Center in
        # float64 on the copy made by indexing, then pack the result for the GPU.
        y = data[order, :, 1].astype(np.float64, copy=False)
        if self.independent:
            y -= np.array([self.row(i).center for i in order])[:, None]
            y /= np.array([self.row(i).spacing for i in order])[:, None]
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
