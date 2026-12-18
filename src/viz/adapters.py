"""Windowed Pynapple reads. No graphical objects or playback state."""

import math
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import numpy as np
import pynapple as nap


@dataclass(frozen=True)
class Window:
    center: float
    span: float
    pixels: int

    @property
    def bounds(self):
        return self.center - self.span / 2, self.center + self.span / 2


def _trace_segment(t, values, window):
    """Pack one continuous segment as (channel, point, xy) in local seconds."""
    channels = values.shape[1]
    if len(t) <= 2 * window.pixels:
        xy = np.empty((channels, len(t), 2), dtype=np.float32)
        xy[:, :, 0] = t - window.center
        xy[:, :, 1] = values.T
        return xy

    # Bins sit at whole multiples of their width in session time, not at the window
    # edges. Panning then never moves a bin edge, so the envelope does not shimmer.
    width = window.span / window.pixels
    lo, hi = window.bounds
    edges = width * np.arange(math.floor(lo / width) + 1, math.floor(hi / width) + 1)
    cuts = np.unique([0, *np.searchsorted(t, edges), len(t)])
    indices = np.empty((len(cuts) - 1, 2, channels), dtype=np.intp)
    for pair, start, stop in zip(indices, cuts, cuts[1:]):
        block = values[start:stop]
        pair[0] = start + block.argmin(axis=0)
        pair[1] = start + block.argmax(axis=0)
    indices.sort(axis=1)  # each channel can peak before or after its trough
    rows = indices.reshape(-1, channels)
    xy = np.empty((channels, len(rows), 2), dtype=np.float32)
    xy[:, :, 0] = (t[rows] - window.center).T
    xy[:, :, 1] = values[rows, np.arange(channels)].T
    return xy


def trace_window(frame, window):
    """Slice the source before reading values. Break the lines at support gaps."""
    sl = frame.get_slice(*window.bounds)
    t = frame.t[sl]
    values = np.asarray(frame.d[sl])
    if values.ndim == 1:
        values = values[:, None]
    if len(frame.time_support) <= 1 or not len(t):
        return _trace_segment(t, values, window)

    starts = frame.time_support.start
    first = starts.searchsorted(t[0], side="right")
    last = starts.searchsorted(t[-1], side="right")
    breaks = np.searchsorted(t, starts[first:last])
    cuts = np.unique([0, *breaks, len(t)])
    gap = np.full((values.shape[1], 1, 2), np.nan, dtype=np.float32)
    pieces = []
    for start, stop in pairwise(cuts):
        if pieces:
            pieces.append(gap)
        pieces.append(_trace_segment(t[start:stop], values[start:stop], window))
    return np.concatenate(pieces, axis=1)


@dataclass(frozen=True)
class Trace:
    """Visible points and their finite range, computed together on the worker."""

    xy: np.ndarray
    low: float
    high: float


def _read_trace(frame, window):
    xy = trace_window(frame, window)
    y = xy[:, :, 1]
    finite = np.isfinite(y)
    low = float(np.min(y, where=finite, initial=np.inf))
    high = float(np.max(y, where=finite, initial=-np.inf))
    return Trace(xy, low, high)


def spike_window(group, window):
    """Use group.index for the rows and keep every visible event, including duplicates."""
    if isinstance(group, nap.Ts):
        times = group.t[group.get_slice(*window.bounds)]
        xy = np.zeros((len(times), 2), dtype=np.float32)
        xy[:, 0] = times - window.center
        return xy
    # Pynapple 0.12 can slice the merged times once for the entire group.
    events = group.get(*window.bounds).to_tsd(-np.arange(len(group)))
    xy = np.empty((len(events), 2), dtype=np.float32)
    xy[:, 0] = events.t - window.center
    xy[:, 1] = events.d
    return xy


@dataclass(frozen=True)
class Bands:
    """Original row numbers and clipped endpoints relative to the window center."""

    ids: np.ndarray
    bounds: np.ndarray


def interval_window(epochs, window):
    # A long epoch can cover the entire viewport with neither endpoint inside it.
    lo, hi = window.bounds
    first = epochs.end.searchsorted(lo, side="left")
    stop = epochs.start.searchsorted(hi, side="right")
    bounds = np.clip(epochs.values[first:stop], lo, hi) - window.center
    return Bands(epochs.index[first:stop], bounds)


def neighbor(times, t, forward):
    """The first time after t, or the last one before it, in a sorted array.

    The result is an element of the array, so stepping by event or frame is exact.
    """
    i = times.searchsorted(t, side="right") if forward else times.searchsorted(t) - 1
    return float(times[i]) if 0 <= i < len(times) else None


def union(spans):
    """Merge lists of (start, end) rows into sorted rows that do not overlap."""
    rows = np.concatenate([np.reshape(span, (-1, 2)) for span in spans])
    if not len(rows):
        return rows
    rows = rows[rows[:, 0].argsort(kind="stable")]
    ends = np.maximum.accumulate(rows[:, 1])
    first = np.r_[True, rows[1:, 0] > ends[:-1]]
    return np.column_stack([rows[first, 0], ends[np.r_[first[1:], True]]])


def runs(spans, lo, hi, pixels):
    """Runs of the pixel columns between lo and hi that any (start, end) row touches."""
    columns = (np.reshape(spans, (-1, 2)) - lo) * (pixels / (hi - lo))
    first, last = np.clip(columns, 0, pixels - 1).astype(int).T
    count = partial(np.bincount, minlength=pixels + 1)
    covered = np.cumsum(count(first) - count(last + 1))[:-1] > 0
    return np.flatnonzero(np.diff(covered, prepend=False, append=False)).reshape(-1, 2)


class Track:
    """Bind one supported object to its row labels, support and window reader."""

    def __init__(self, name, obj):
        self.name = str(name)
        self.source = obj
        if isinstance(obj, (nap.Tsd, nap.TsdFrame)):
            self.kind = "trace"
            self.labels = obj.columns if isinstance(obj, nap.TsdFrame) else [self.name]
            self.read = partial(_read_trace, obj)
        elif isinstance(obj, (nap.Ts, nap.TsGroup)):
            self.kind = "events"
            self.labels = obj.index if isinstance(obj, nap.TsGroup) else [self.name]
            self.read = partial(spike_window, obj)
        elif isinstance(obj, nap.IntervalSet):
            self.kind = "intervals"
            self.labels = [self.name]
            self.read = partial(interval_window, obj)
        else:
            raise TypeError(
                f"{name} must be a Tsd, TsdFrame, Ts, TsGroup, IntervalSet or Video"
            )
        if not len(self.labels):
            raise ValueError(f"{name} needs a channel or unit")
        support = obj if self.kind == "intervals" else obj.time_support
        self.support = support.values  # one (start, end) row per epoch
        self.bounds = None
        if len(support):
            self.bounds = support.start[0], support.end[-1]
        elif isinstance(obj, (nap.Ts, nap.Tsd, nap.TsdFrame)) and len(obj):
            # A single timestamp has no duration and hence no IntervalSet row.
            self.bounds = obj.t[0], obj.t[-1]

    def _epoch(self, t):
        """Row of the support epoch that contains t, or None."""
        i = self.support[:, 0].searchsorted(t, side="right") - 1
        return i if i >= 0 and t <= self.support[i, 1] else None

    def interval_at(self, t):
        """Original bounds of the interval that contains t, or None."""
        i = self._epoch(t) if self.kind == "intervals" else None
        return None if i is None else tuple(self.support[i])

    def neighbor(self, t, forward, row=0):
        """Time of the next or previous interval start or event of a row, or None."""
        if self.kind == "intervals":
            return neighbor(self.support[:, 0], t, forward)
        if self.kind == "events":
            group = isinstance(self.source, nap.TsGroup)
            train = self.source[self.labels[row]] if group else self.source
            return neighbor(train.t, t, forward)
        return None

    def describe(self, t, row):
        """Hover details, with the original boundaries even for clipped epochs."""
        label = str(self.labels[row])
        heading = self.name if label == self.name else f"{self.name} {label}"
        info = f"{heading}  ·  {t:.5f} s"
        if self.kind != "intervals":
            return info

        ep = self.source
        i = self._epoch(t)
        if i is None:
            return info
        info += f"\n#{ep.index[i]}   {ep.start[i]:.5f} – {ep.end[i]:.5f} s"
        for key, value in ep[i].metadata.iloc[0].items():
            if isinstance(value, (float, np.floating)):
                if np.isnan(value):
                    continue
                value = f"{value:.9g}"
            info += f"\n{key}   {value}"
        return info
