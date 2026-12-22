"""Windowed trace and image reductions in session seconds and source column order."""

import math
from dataclasses import dataclass, field
from itertools import pairwise
from threading import Event

import numpy as np
import pynapple as nap

# Bound temporary buffers for reductions on long or disk-backed recordings.
_BLOCK_VALUES = 1 << 20


class Abandoned(Exception):
    """A newer seek no longer needs this read."""


@dataclass(frozen=True)
class Window:
    center: float
    span: float
    pixels: int
    abandoned: Event | None = field(default=None, compare=False, repr=False)

    def check(self):
        """Stop a long read as soon as nobody waits for it."""
        if self.abandoned is not None and self.abandoned.is_set():
            raise Abandoned

    @property
    def bounds(self):
        return self.center - self.span / 2, self.center + self.span / 2

    def interval(self):
        return nap.IntervalSet(*self.bounds)

    @property
    def pixel(self):
        return self.span / self.pixels

    def bin_edges(self):
        """Whole multiples of a pixel in session seconds, including both partial bins."""
        first = math.floor(self.bounds[0] / self.pixel)
        return self.pixel * (first + np.arange(self.pixels + 2))


def _trace_segment(t, values, window, dense):
    """Pack one continuous segment as (channel, point, xy) in local seconds."""
    # Keep small differences on a large baseline until the panel subtracts its
    # fit. Integer and float32 recordings usually need no wider storage.
    dtype = np.result_type(values.dtype, np.float32)
    channels = values.shape[1]
    if not dense:
        xy = np.empty((channels, len(t), 2), dtype=dtype)
        xy[:, :, 0] = t - window.center
        xy[:, :, 1] = values.T
        xy[:, :, 1][~np.isfinite(xy[:, :, 1])] = np.nan
        return xy

    edges = window.bin_edges()[1:-1]
    # Only the edges inside this epoch, so many short epochs stay cheap.
    first, last = edges.searchsorted(t[[0, -1]], side="right")
    edges = edges[first : last + 1]  # one more: 0.3 is just below 3 * 0.1
    cuts = np.unique(np.r_[0, _bin_starts(t, edges), len(t)])
    indices = np.empty((len(cuts) - 1, 2, channels), dtype=np.intp)
    # Keep the fast path for integer recordings and finite floating point data.
    finite = None if values.dtype.kind in "iub" else np.isfinite(values)
    if finite is not None and finite.all():
        finite = None
    for pair, start, stop in zip(indices, cuts, cuts[1:]):
        window.check()
        block = values[start:stop]
        if finite is None:
            pair[0] = start + block.argmin(axis=0)
            pair[1] = start + block.argmax(axis=0)
        else:
            valid = finite[start:stop]
            pair[0] = start + np.where(valid, block, np.inf).argmin(axis=0)
            pair[1] = start + np.where(valid, block, -np.inf).argmax(axis=0)
    indices.sort(axis=1)  # each channel can peak before or after its trough
    rows = indices.reshape(-1, channels)
    xy = np.empty((channels, len(rows), 2), dtype=dtype)
    xy[:, :, 0] = (t[rows] - window.center).T
    xy[:, :, 1] = values[rows, np.arange(channels)].T
    if finite is not None:
        xy[:, :, 1][~np.isfinite(xy[:, :, 1])] = np.nan
    return xy


def support_breaks(t, support):
    """Indices of the first samples after gaps, including across empty epochs."""
    if len(support) <= 1 or not len(t):
        return ()
    starts = support.start
    first = starts.searchsorted(t[0], side="right")
    last = starts.searchsorted(t[-1], side="right")
    return np.unique(np.searchsorted(t, starts[first:last]))


def _segments(t, values, support, window):
    breaks = support_breaks(t, support)
    dense = len(t) > 2 * window.pixels  # one choice for the window, however short its epochs
    if not len(breaks):
        return _trace_segment(t, values, window, dense)
    gap = np.full((values.shape[1], 1, 2), np.nan, dtype=np.float32)
    pieces = []
    for start, stop in pairwise([0, *breaks, len(t)]):
        if pieces:
            pieces.append(gap)
        search = dense and stop - start > 10  # a few samples are cheaper to copy
        pieces.append(_trace_segment(t[start:stop], values[start:stop], window, search))
    return np.concatenate(pieces, axis=1)


@dataclass(frozen=True)
class Trace:
    """Graphics and the original window slice for inspection without another read."""

    xy: np.ndarray
    low: float
    high: float
    times: np.ndarray
    values: np.ndarray
    row_low: np.ndarray
    row_high: np.ndarray
    window: Window
    dots: slice  # vertices that are samples, without the crossings at the window edges


def values_for(frame, rows, indices):
    """Select in source order, including on disk-backed arrays with sorted-index I/O."""
    if indices is not None:
        return np.asarray(frame.d[rows, list(indices)])
    return np.asarray(frame.d[rows])


def _crossing(t, values, i, edge, support, window):
    """The line at a window edge, if samples i - 1 and i of one epoch lie on either side."""
    if not 0 < i < len(t) or not t[i - 1] < edge < t[i]:
        return []
    if len(support_breaks(t[i - 1 : i + 1], support)):
        return []
    pair = values[i - 1 : i + 1].astype(float)
    a, b = np.where(np.isfinite(pair), pair, np.nan)
    # An interpolated crossing can lie between adjacent float32 samples.
    vertex = np.empty((len(a), 1, 2), dtype=np.float64)
    vertex[:, 0, 0] = edge - window.center
    vertex[:, 0, 1] = a + (b - a) * ((edge - t[i - 1]) / (t[i] - t[i - 1]))
    return [vertex]


def read_trace(frame, window, indices=None):
    lo, hi = window.bounds
    sl = frame.get_slice(lo, hi)
    # One more sample on each side shows where the line enters and leaves the window.
    start, stop = max(0, sl.start - 1), min(len(frame), sl.stop + 1)
    t = frame.t[start:stop]
    values = values_for(frame, slice(start, stop), indices)
    if values.ndim == 1:
        values = values[:, None]
    support = frame.time_support
    first, last = sl.start - start, sl.stop - start
    before = _crossing(t, values, first, lo, support, window)
    after = _crossing(t, values, last, hi, support, window)
    t, values = t[first:last], values[first:last]
    xy = _segments(t, values, support, window)
    dots = slice(len(before), len(before) + xy.shape[1])
    if before or after:
        xy = np.concatenate([*before, xy, *after], axis=1)
    y = xy[:, :, 1]
    finite = np.isfinite(y)
    low = np.min(y, axis=1, where=finite, initial=np.inf)
    high = np.max(y, axis=1, where=finite, initial=-np.inf)
    return Trace(xy, float(low.min()), float(high.max()), t, values, low, high, window, dots)


@dataclass(frozen=True)
class HeatmapData:
    """Cells in session seconds. Only the texture coordinates are relative to the clock."""

    window: Window
    bounds: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    limits: tuple | None
    origin: float  # center of texture column zero relative to the window center
    times: np.ndarray | None = None  # native sample times, absent for aggregates
    pixels: np.ndarray | None = None  # texture column to native cell, -1 in gaps

    def cell_at(self, t, row):
        i = self.bounds[:, 0].searchsorted(np.nextafter(t, np.inf), side="right") - 1
        if i >= 0 and t <= self.bounds[i, 1] and self.valid[i, row]:
            return i
        return None


def _bin_starts(times, edges):
    # A decimal timestamp such as 0.3 can be one float below 3 * 0.1.
    return times.searchsorted(np.nextafter(edges, -np.inf))


def _native_cells(frame, window, first, stop):
    """Use centered cells only when most time steps within epochs are regular and resolved."""
    if stop - first > window.pixels + 1:
        return None
    # Look beyond both edges. A cell can fill a zoomed-in window even when its timestamp is
    # off screen, and the few steps in such a window do not show how a clock usually ticks.
    start = max(0, first - 100)
    times = frame.t[start : stop + 100]
    support = frame.time_support
    steps = np.diff(times)
    if len(support) > 1:
        # Never infer a period across support gaps.
        steps[np.asarray(support_breaks(times, support), dtype=int) - 1] = np.inf
    near = steps[max(0, first - start - 2) : stop - start + 1]
    near = near[np.isfinite(near)]
    if not len(near) or near.min() <= 0:
        return None
    step = near.mean()
    tolerance = max(step * 1e-6, 2 * np.spacing(abs(window.center)))
    if np.any(abs(near - step) > tolerance):
        # A recorded clock jitters and can drop frames. The median step ignores both.
        usual = steps[np.isfinite(steps)]
        step = np.median(usual)
        if np.mean(abs(usual - step) <= step / 2) < 0.5:
            return None
    lo, hi = window.bounds
    # Neighbors share the midpoint between them. A longer step leaves a gap.
    reach = np.where(steps <= 1.5 * step, steps, step) / 2
    left, right = times - np.r_[step / 2, reach], times + np.r_[reach, step / 2]
    width = right - left
    if len(support):
        epochs = support.start.searchsorted(times, side="right") - 1
        left = np.maximum(left, support.start[epochs])
        right = np.minimum(right, support.end[epochs])
    a = right.searchsorted(lo, side="right")
    b = left.searchsorted(hi)
    # A cell narrower than a pixel can fall between two pixels and disappear.
    if a >= b or width[a:b].min() + tolerance < window.pixel:
        return None
    bounds = np.column_stack((left[a:b].clip(min=lo), right[a:b].clip(max=hi)))
    return slice(start + a, start + b), bounds


def _bin_values(frame, indices, edges, first, stop, statistic, window):
    """Accumulate sums and finite counts, even when a read ends partway through a bin."""
    channels = len(indices) if indices is not None else len(frame.columns)
    cuts = _bin_starts(frame.t, edges).clip(first, stop)
    cuts[0], cuts[-1] = first, stop
    sums = np.zeros((len(edges) - 1, channels), dtype=np.float64)
    counts = np.broadcast_to(np.diff(cuts)[:, None], sums.shape).copy()
    step = max(1, _BLOCK_VALUES // channels)
    for start in range(first, stop, step):
        window.check()
        end = min(start + step, stop)
        values = values_for(frame, slice(start, end), indices)
        local = cuts.clip(start, end)
        bins = np.flatnonzero(np.diff(local))
        starts = local[bins] - start
        if values.dtype.kind not in "iub":
            finite = np.isfinite(values)
            if not finite.all():
                counts[bins] -= np.add.reduceat(~finite, starts, axis=0)
                values = np.where(finite, values, 0)
        if statistic == "rms":
            values = np.square(values, dtype=np.float64)
        sums[bins] += np.add.reduceat(values, starts, axis=0, dtype=np.float64)
    sums[counts == 0] = np.nan
    np.divide(sums, counts, out=sums, where=counts > 0)
    if statistic == "rms":
        np.sqrt(sums, out=sums)
    return sums


def read_heatmap(frame, window, indices, statistic):
    lo, hi = window.bounds
    first = frame.t.searchsorted(lo)
    stop = frame.t.searchsorted(hi, side="right")
    native = _native_cells(frame, window, first, stop)
    if native is not None:
        rows, bounds = native
        times = frame.t[rows]
        values = values_for(frame, rows, indices).astype(float, copy=False)
        if statistic == "rms":
            values = np.abs(values)
        # Rasterize clipped cell edges at logical pixel centers. This keeps a
        # single fixed-size texture even across disjoint epochs and zoom levels.
        centers = lo + (np.arange(window.pixels + 1) + 0.5) * window.pixel
        # Resolve exact half-cell ties consistently even far into a recording.
        rounding = 2 * np.spacing(abs(window.center) + window.span)
        pixels = bounds[:, 0].searchsorted(centers + rounding, side="right") - 1
        pixels[centers > bounds[pixels, 1] + rounding] = -1
        origin = (window.pixel - window.span) / 2
    else:
        edges = window.bin_edges()
        values = _bin_values(frame, indices, edges, first, stop, statistic, window)
        bounds = np.column_stack((edges[:-1], edges[1:])).clip(lo, hi)
        origin = edges[0] - window.center + window.pixel / 2
        times = pixels = None
    valid = np.isfinite(values)
    limits = None
    if valid.any():
        limits = (
            values.min(where=valid, initial=np.inf),
            values.max(where=valid, initial=-np.inf),
        )
    return HeatmapData(window, bounds, values, valid, limits, origin, times, pixels)
