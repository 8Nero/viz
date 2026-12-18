"""Scale bar and amplitude calculations in data units and logical pixels."""

import math
from dataclasses import dataclass


def nice_distance(limit):
    """Largest 1, 2 or 5 times a power of ten that fits, as in proto01."""
    base = 10.0 ** math.floor(math.log10(limit))
    return max(k * base for k in (1, 2, 5) if k * base <= limit * (1 + 1e-12))


def duration(seconds):
    """A span of time in the largest of s, ms and µs that keeps its number at least one."""
    for unit, size in (("s", 1.0), ("ms", 1e-3)):
        if seconds >= size * (1 - 1e-9):
            return f"{seconds / size:g} {unit}"
    return f"{seconds / 1e-6:g} µs"


@dataclass
class TraceScale:
    """The raw value at a row's midpoint and the range one row represents."""

    center: float = 0.0
    span: float = 0.0
    gain: float = 1.0

    @property
    def spacing(self):
        return (self.span or 1.0) / self.gain

    def include(self, low, high, stacked):
        """Grow only when needed. Stacks share a zero baseline and one gain."""
        if low > high:  # no finite samples
            return
        if stacked:
            peak = max(abs(low), abs(high))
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

    def bar(self, row_height, max_height):
        """Value and corresponding pixel length of the vertical scale bar."""
        distance = nice_distance(max_height * self.spacing / row_height)
        return distance, row_height * distance / self.spacing
