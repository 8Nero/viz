"""Windowed trace, image and area reductions in session seconds and source column order."""

import math
from dataclasses import dataclass, field, replace
from functools import cached_property
from threading import Event

import numpy as np
import pynapple as nap
from numba import njit

# Bound temporary buffers for reductions on long or disk-backed recordings.
BLOCK_VALUES = 1 << 20
COMPILED_VALUES = 1 << 16  # fewer are reduced before a loop for them could be compiled
LANES = 64  # values that a compiled loop compares side by side, if there are fewer channels
COMPILED_TYPES = "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f4", "f8"
CHUNK_VALUES = 1 << 26  # the same for a file whose chunks are larger than such a block


class Abandoned(Exception):
    """A newer seek no longer needs this read."""


@dataclass(frozen=True)
class Window:
    """What the time plots show, and the cursor, which can lie outside of it."""

    center: float
    span: float
    pixels: int
    abandoned: Event | None = field(default=None, compare=False, repr=False)
    time: float | None = None  # of the cursor, in the middle unless given

    def __post_init__(self):
        if self.time is None:
            object.__setattr__(self, "time", self.center)

    @property
    def view(self):
        """All but the cursor."""
        return self.center, self.span, self.pixels

    @property
    def in_view(self):
        """Whether the cursor is in the window. A zoom can round one at an edge to just outside."""
        return abs(self.time - self.center) <= 0.501 * self.span

    def holds(self, t):
        """Whether the cursor can go to a time without taking the window along."""
        return abs(t - self.center) <= 0.48 * self.span  # as the clock has it with its MARGIN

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

    @property
    def first_bin(self):
        """The number of the bin at the left edge, counted from session time zero."""
        return math.floor(self.bounds[0] / self.pixel)

    def bin_edges(self):
        """Whole multiples of a pixel in session seconds, including both partial bins."""
        return self.pixel * (self.first_bin + np.arange(self.pixels + 2))


def finite_mask(values):
    """Skip masking for integer recordings and finite floating point blocks."""
    if values.dtype.kind in "iub":
        return None
    finite = np.isfinite(values)
    return None if finite.all() else finite


@dataclass(frozen=True)
class Extremes:
    """Which samples are the lowest and the highest of each pixel and channel.

    Starts, stops and rows count from the first sample of the recording.
    """

    window: Window
    starts: np.ndarray
    stops: np.ndarray
    rows: np.ndarray  # (cell, 2, channel), the earlier one first


@njit(cache=True, nogil=True)
def _find_extremes(values, starts, stops, rows):
    """The first row with the lowest and with the highest finite value between two cuts.

    Each channel can peak before or after its trough, and the earlier row comes first.
    It looks at all channels of a sample before the next one, as they lie in memory. Without
    branches in the inner loop several values are compared at once. Few channels are too narrow
    for that, so some samples in a row count as one with more channels until the cell is over.
    """
    channels, flat = values.shape[1], values.ravel()
    most = max(1, LANES // channels)
    low, high = np.empty(most * channels, values.dtype), np.empty(most * channels, values.dtype)
    lowest, highest = np.empty(len(low), np.int32), np.empty(len(low), np.int32)
    for cell in range(len(starts)):
        start, count = starts[cell], stops[cell] - starts[cell]
        lanes = min(most, count)
        width = lanes * channels
        for j in range(width):
            value = flat[start * channels + j]
            # Not one expression for both, which would turn large integers into floats.
            if np.isfinite(value):
                low[j] = high[j] = value
            else:
                low[j], high[j] = np.inf, -np.inf
            lowest[j] = highest[j] = 0
        for step in range(1, (count + lanes - 1) // lanes):
            first = start * channels + step * width
            sample, turn = (
                flat[first : min(first + width, stops[cell] * channels)],
                np.int32(step),
            )
            for j in range(len(sample)):
                value = sample[j]
                finite = np.isfinite(value)
                lower, higher = finite and value < low[j], finite and value > high[j]
                low[j] = value if lower else low[j]
                lowest[j] = turn if lower else lowest[j]
                high[j] = value if higher else high[j]
                highest[j] = turn if higher else highest[j]
        for j in range(channels):
            a, b = j, j  # where the lowest and the highest value of this channel are
            for k in range(j + channels, width, channels):
                if low[k] < low[a] or (low[k] == low[a] and lowest[k] < lowest[a]):
                    a = k
                if high[k] > high[b] or (high[k] == high[b] and highest[k] < highest[b]):
                    b = k
            a, b = lowest[a] * lanes + a // channels, highest[b] * lanes + b // channels
            rows[cell, 0, j], rows[cell, 1, j] = start + min(a, b), start + max(a, b)


def _compiles(values):
    """Whether numba has loops for these numbers, and they are enough to be worth it.

    It has none for some kinds, such as those of a big-endian file.
    """
    known = values.dtype.isnative and values.dtype.str[1:] in COMPILED_TYPES
    return known and values.size >= COMPILED_VALUES


def _extremes(values, starts, stops, window):
    """The rows of the lowest and the highest sample of each cell, in the order of time."""
    rows = np.empty((len(starts), 2, values.shape[1]), dtype=np.intp)
    if not len(starts):
        return rows
    if _compiles(values[starts[0] : stops[-1]]):
        # Stop between two blocks, each with whole cells, once nobody waits any more.
        block = (stops - starts[0]) * values.shape[1] // BLOCK_VALUES
        for some in np.split(np.arange(len(starts)), np.flatnonzero(np.diff(block)) + 1):
            window.check()
            first, last = starts[some[0]], stops[some[-1]]
            part = np.ascontiguousarray(values[first:last])
            _find_extremes(part, starts[some] - first, stops[some] - first, found := rows[some])
            rows[some] = found + first
    else:
        for pair, start, stop in zip(rows, starts, stops):
            window.check()
            block = values[start:stop]
            finite = finite_mask(block)
            if finite is None:
                pair[:] = block.argmin(axis=0), block.argmax(axis=0)
            else:
                pair[0] = np.where(finite, block, np.inf).argmin(axis=0)
                pair[1] = np.where(finite, block, -np.inf).argmax(axis=0)
            pair += start
        rows.sort(axis=1)  # each channel can peak before or after its trough
    return rows


def _update_extremes(values, first, starts, stops, window, previous):
    """The same, with the cells that the last window already has.

    A cell keeps its extremes for as long as it holds the same samples, which the partial ones
    at the edges rarely do. `first` is the row of the recording that the values begin with.
    """
    fresh = np.ones(len(starts), dtype=bool)
    old = previous and previous.extremes
    if old and len(old.starts) and old.window.pixel == window.pixel:
        there = old.starts.searchsorted(starts + first).clip(max=len(old.starts) - 1)
        fresh = (old.starts[there] != starts + first) | (old.stops[there] != stops + first)
    if fresh.all():
        rows = _extremes(values, starts, stops, window)
    else:
        rows = np.empty((len(starts), 2, values.shape[1]), dtype=np.intp)
        rows[~fresh] = old.rows[there[~fresh]] - first
        rows[fresh] = _extremes(values, starts[fresh], stops[fresh], window)
    return rows, Extremes(window, starts + first, stops + first, rows + first)


def _thinned(t, values, breaks, first, window, previous):
    """Which samples to draw in a dense window, a row per vertex and a column per channel.

    Return also where the gaps between epochs come and what the next window can take over. An
    epoch with a few samples keeps them all, so many short ones stay cheap.
    """
    ends = np.r_[0, np.asarray(breaks, dtype=np.intp), len(t)]
    cuts = np.unique(np.r_[ends, bin_starts(t, window.bin_edges()[1:-1])])
    starts, stops = cuts[:-1], cuts[1:]
    short = (np.diff(ends) <= 10) & (len(breaks) > 0)
    whole = short[ends.searchsorted(starts, side="right") - 1]  # cells to keep as they are
    sizes = np.where(whole, stops - starts, 2)
    rows = np.empty((sizes.sum(), values.shape[1]), dtype=np.intp)
    pairs, extremes = _update_extremes(
        values, first, starts[~whole], stops[~whole], window, previous
    )
    kept = np.repeat(whole, sizes)
    rows[~kept] = pairs.reshape(-1, values.shape[1])
    rows[kept] = np.flatnonzero(np.repeat(whole, stops - starts))[:, None]
    gaps = np.r_[0, sizes.cumsum()][cuts.searchsorted(ends[1:-1])]
    return rows, gaps, extremes


def _short_way(step, turn):
    """The step from one angle to another, which is never more than half a turn."""
    return step - turn * np.rint(step / turn)


def _set_back(step, turn):
    """Whether numbers that count turns start over, which takes them back by more than one."""
    return abs(step) > turn * (1 + 1e-6)  # one turn of float32 numbers can be a little longer


def _through_turns(values, turn, window):
    """Follow angles from sample to sample, beyond where their numbers start over.

    Return also the same paths with the steps of numbers that are set back.
    """
    paths = np.where(np.isfinite(values), values, np.nan).astype(float, copy=False)
    kept = {}
    for i, path in enumerate(paths.T):
        window.check()
        known = np.isfinite(path)
        step = np.diff(path[known])
        turns = np.rint(step / turn)  # more or less than the short way
        path[known] -= turn * np.append(0, turns.cumsum())
        if (back := _set_back(step, turn)).any():
            kept[i] = known, turn * np.append(0, np.where(back, turns, 0).cumsum())
    counts = paths.copy() if kept else paths
    for i, (known, steps) in kept.items():
        counts[known, i] += steps
    return paths, counts


def turn_ends(values, turn):
    """Where the angles of each column start over.

    Usually after a turn, or after half a turn if some are negative. Numbers that do not fit
    in there tell by their lowest one.
    """
    known = np.where(np.isfinite(values), values, np.nan)
    low, high = (f.reduce(known, axis=0, initial=np.nan) for f in (np.fmin, np.fmax))
    usual, rounding = np.where(low < 0, turn / 2, turn), 1e-6 * turn
    odd = (low < usual - turn - rounding) | (high > usual + rounding)
    return np.where(odd, low + turn, usual)


def _seam(a, b, usual, turn):
    """Where angles start over on the short way from a to b, as close to the usual place."""
    return np.clip(usual, np.maximum(a, b), np.minimum(a, b) + turn)


def _around(line, course, turn, end):
    """Lead the line of an angle over the ends of its scale, the short way between samples.

    Its vertices are times, heights on the scale and values. The line leaves at one end and
    comes in at the other at the same time. Where only the values start over, as numbers with
    other ends than the scale do, it goes on in two pieces, each with values on its own side.
    """
    step = np.diff(line[:, 1])
    way = _short_way(step, turn)
    if course is not None:  # many samples can lie between two vertices
        followed = np.diff(course)
        way = np.where(np.isfinite(followed), followed, way)
    over = np.nan_to_num(np.rint((way - step) / turn))  # ends passed, positive upward
    jumps = np.nan_to_num(np.rint((way - np.diff(line[:, 2])) / turn))
    cuts = np.flatnonzero((over != 0) | (jumps != 0))
    step, way, over, a, b = step[cuts], way[cuts], over[cuts], line[cuts], line[cuts + 1]
    top = _seam(a[:, 1], b[:, 1], end, turn)
    out, enter = np.where(over > 0, (top, top - turn), (top - turn, top))
    rise, rest = out - a[:, 1], b[:, 1] - enter
    rise[over == 0] = rest[over == 0] = way[over == 0] / 2
    back = _set_back(step, turn)  # nothing joins these numbers
    rise[back] = rest[back] = 0

    def part(height):
        share = np.divide(height, way, out=np.full(len(way), 0.5), where=way != 0)
        return np.stack((share * (b - a)[:, 0], height, height), axis=1)

    first, last = a + part(rise), b - part(rest)
    gap = last.copy()  # or the end of a stroke all around, if it did so once more
    gap[:, 2] = first[:, 2] - np.sign(over) * turn
    gap[back | (abs(over) < 2), 1] = np.nan
    between = np.stack((first, gap, last), axis=1).reshape(-1, 3)
    return np.insert(line, np.repeat(cuts + 1, 3), between, axis=0)


def support_breaks(t, support):
    """Indices of the first samples after gaps, including across empty epochs."""
    if len(support) <= 1 or not len(t):
        return ()
    starts = support.start
    first = starts.searchsorted(t[0], side="right")
    last = starts.searchsorted(t[-1], side="right")
    return np.unique(np.searchsorted(t, starts[first:last]))


def _vertices(t, values, support, window, reduced, turn, first, previous):
    """Vertices as (channel, point, xy) in local seconds, with a gap between epochs.

    Return also where an angle is on its way through the turns, if these are the extremes of
    each pixel: at the vertices and at all samples. Last come the extremes themselves.
    """
    channels = values.shape[1]
    breaks = support_breaks(t, support)
    rows = course = paths = extremes = None
    if reduced:
        # Around the end of its numbers an angle has the lowest and the highest in every pixel.
        # Its path starts in this window, so the last one has nothing to take over.
        paths, picked = _through_turns(values, turn, window) if turn else (None, values)
        last = None if turn else previous
        rows, breaks, extremes = _thinned(t, picked, breaks, first, window, last)
    # Keep small differences on a large baseline until the panel subtracts its
    # fit. Integer and float32 recordings usually need no wider storage.
    dtype = np.result_type(values.dtype, np.float32)
    xy = np.empty((channels, len(t) if rows is None else len(rows), 2), dtype=dtype)
    if rows is None:
        xy[:, :, 0] = t - window.center
        xy[:, :, 1] = values.T
    else:
        xy[:, :, 0] = (t[rows] - window.center).T
        xy[:, :, 1] = values[rows, np.arange(channels)].T
        if turn:
            course = paths[rows, np.arange(channels)].T
    xy[:, :, 1][~np.isfinite(xy[:, :, 1])] = np.nan
    if len(breaks):
        xy = np.insert(xy, breaks, np.nan, axis=1)
        course = None if course is None else np.insert(course, breaks, np.nan, axis=1)
    return xy, course, paths, extremes


class Ranges:
    """What each row of a window spans, from the lowest and the highest value in `extent`."""

    @property
    def low(self):
        return float(self.extent[0].min())

    @property
    def high(self):
        return float(self.extent[1].max())

    @cached_property
    def spans(self):
        """For each row the range that tells how many decimals its values need.

        Rows that are much alike share that of the middle one, so that their numbers look alike
        too. A row far from it, such as a likelihood beside pixels, has its own.
        """
        low, high = self.extent
        own = high - low
        usual = np.median(own[own > 0]) if (own > 0).any() else 0.0
        size = np.where(own == 0, abs(low), own)  # one that stays the same goes by its value
        far = (size != 0) & ((5 * size < usual) | (size > 5 * usual))
        return np.where(far, own, usual)


@dataclass(frozen=True)
class Trace(Ranges):
    """Graphics and the original window slice for inspection without another read."""

    xy: np.ndarray
    times: np.ndarray
    near: tuple  # times and values with one more sample on each side of the window
    window: Window
    dots: slice  # vertices that are samples, without the crossings at the window edges
    held: tuple  # vertex of each crossing, with the values of the samples before it
    reduced: bool  # whether the vertices are the lowest and highest sample of each pixel
    turn: float | None  # of angles
    ends: np.ndarray | None  # where the angles of each row start over
    course: np.ndarray | None  # reduced angles on their way through the turns, per vertex
    extremes: Extremes | None = None  # of each pixel, for the next window
    extent: tuple = ()  # the lowest and the highest value on the line of each row

    @cached_property
    def steps(self):
        """Vertices that hold each value until the next sample. A gap stays a gap."""
        xy = self.xy.copy()
        for i, values in self.held:
            xy[:, i, 1] = values
        held = np.repeat(xy, 2, axis=1)[:, :-1]
        held[:, 1::2, 0] = xy[:, 1:, 0]
        return held

    def placed(self, axis=None, stepped=False):
        """Vertices as (channel, point, (time, value)), or (time, height, value) of angles.

        The height is the place on the scale, which all numbers for one angle share.
        """
        xy = self.steps if stepped else self.xy
        if self.turn is None:
            return xy
        values = xy[:, :, 1]
        heights = axis.along(values) if axis else values
        return np.stack((xy[:, :, 0], heights, values), axis=2)

    def line(self, axis=None, stepped=False):
        """The same for a line. Angles leave the scale at one end and come in at the other."""
        placed = self.placed(axis, stepped)
        if self.turn is None:
            return placed
        rows = []
        for i, line in enumerate(placed):
            end = axis.high if axis else self.ends[i]
            course = None if self.course is None else self.course[i]
            rows.append(_around(line, course, self.turn, end))
        lines = np.full((len(rows), max(map(len, rows)), 3), np.nan)
        for line, row in zip(lines, rows):
            line[: len(row)] = row
        return lines

    def reach(self, stepped=False):
        """The lowest and the highest value that each row draws, or infinite ones for none.

        An angle can go on to where it starts over, and steps hold a value from before.
        """
        y = self.line(stepped=stepped)[:, :, 1]
        low = np.fmin.reduce(y, axis=1, initial=np.inf)
        return low, np.fmax.reduce(y, axis=1, initial=-np.inf)


def values_for(frame, rows, indices):
    """Select in source order, including on disk-backed arrays with sorted-index I/O."""
    if indices is None:
        return np.asarray(frame.d[rows])
    if isinstance(frame.d, np.ndarray) and isinstance(rows, slice):
        block = frame.d[rows]
        if block.flags.c_contiguous:  # else this would copy all columns first
            return np.asarray(block.take(indices, axis=-1))
    first, last = indices[0], indices[-1]
    if isinstance(frame.d, np.ndarray) or last - first >= 8 * len(indices):
        return np.asarray(frame.d[rows, list(indices)])
    # HDF5 picks columns one by one, which takes much longer than reading all in between.
    between = np.asarray(frame.d[rows, first : last + 1])
    # A list in the brackets takes much longer. A pose reads a single row.
    return between.take(np.subtract(indices, first), axis=-1)


def read_blocks(frame, rows, indices, window, whole=False):
    """Read rows in blocks of (first row, values), for as long as somebody waits for them.

    A compressed file decodes all of a chunk for any part of it, so each one is read once.
    Only one with more than CHUNK_VALUES is divided, unless `whole` is true.
    """
    columns = len(indices) if indices is not None else math.prod(frame.shape[1:])
    most = max(1, BLOCK_VALUES // columns)
    chunks = getattr(frame.d, "chunks", None)
    chunk = chunks[0] if chunks and isinstance(chunks[0], int) else 1  # Dask has tuples there
    # As many whole chunks as fit in a block, or a larger one by itself.
    step = max(chunk, most - most % chunk)
    if not whole:
        step = min(step, max(most, CHUNK_VALUES // columns))
    for start in range(rows.start - rows.start % step, rows.stop, step):
        window.check()
        first = max(start, rows.start)
        values = values_for(frame, slice(first, min(start + step, rows.stop)), indices)
        for i in range(0, len(values), most):
            window.check()
            yield first + i, values[i : i + most]


def _values_of(frame, rows, indices, window):
    """All values of some rows. A newer seek can stop a long read from a file."""
    if indices is None and isinstance(frame.d, np.ndarray):
        return values_for(frame, rows, None)  # a view, which reads nothing yet
    columns = frame.shape[1:] if indices is None else (len(indices),)
    values = np.empty((rows.stop - rows.start, *columns), dtype=frame.dtype)
    # They are all kept, so a large chunk takes no more memory than they do.
    for first, block in read_blocks(frame, rows, indices, window, whole=True):
        values[first - rows.start :][: len(block)] = block
    return values


def adds_up(frame):
    """Whether every row holds shares of one, such as the states of a decoder.

    A compressed file decodes a chunk for each block of rows, so look at a few blocks and
    stop at the first that does not fit. Rows with a missing value are left out. Larger blocks
    follow if there is nothing else, as in a decoder that only ran during short events.
    """
    columns = len(frame.columns)
    if np.dtype(frame.dtype).kind != "f" or columns < 2:
        return False
    # Shares that were saved with two or three decimals add up only roughly.
    most = min(0.1, max(0.02, 0.005 * columns)) + 1e-6
    for size in (8, 4096):
        last = max(0, len(frame) - size)
        complete = False
        for start in (last // 2, *np.linspace(0, last, 6, dtype=int)):
            rows = values_for(frame, slice(start, start + size), None).astype(float)
            rows = rows[np.isfinite(rows).all(axis=1)]
            if (rows < -1e-6).any() or (abs(rows.sum(axis=1) - 1) > most).any():
                return False
            complete |= len(rows) > 0
        if complete:
            return True
    return False


def row_at(bounds, t):
    """The row of sorted (start, end) bounds that contains t, or None."""
    i = bounds[:, 0].searchsorted(t, side="right") - 1
    return i if i >= 0 and t <= bounds[i, 1] else None


def nearest(times, support, t, reach, stepped=False):
    """Index of the time next to t in the same epoch, never across a gap, or None.

    A step holds the value that it begins with, so there it is the last time up to t.
    """
    here = row_at(support, t)
    if here is None and len(support):
        return None
    i = times.searchsorted(t, side="right" if stepped else "left")
    beside = (i - 1,) if stepped and len(support) else (i - 1, i)
    near = [j for j in beside if 0 <= j < len(times) and row_at(support, times[j]) == here]
    if not near:
        return None
    j = min(near, key=lambda j: abs(times[j] - t))
    # A single time has no support of its own, so accept it from a few pixels away.
    return j if here is not None or abs(times[j] - t) <= reach else None


def _crossing(t, values, i, edge, support, window, turn, ends):
    """The line at a window edge, if samples i - 1 and i of one epoch lie on either side.

    Return its vertex and the values before it.
    """
    if not 0 < i < len(t) or not t[i - 1] < edge < t[i]:
        return None
    if len(support_breaks(t[i - 1 : i + 1], support)):
        return None
    pair = values[i - 1 : i + 1].astype(float)
    a, b = np.where(np.isfinite(pair), pair, np.nan)
    way = _short_way(b - a, turn) if turn else b - a
    y = a + way * ((edge - t[i - 1]) / (t[i] - t[i - 1]))
    if turn:  # like the samples, start over at the end of the numbers
        top, over = _seam(a, b, ends, turn), way != b - a
        y[over & (y > top)] -= turn
        y[over & (y < top - turn)] += turn
        y[_set_back(b - a, turn)] = np.nan
    # An interpolated crossing can lie between adjacent float32 samples.
    vertex = np.empty((len(a), 1, 2), dtype=np.float64)
    vertex[:, 0, 0] = edge - window.center
    vertex[:, 0, 1] = y
    return vertex, a


def read_trace(frame, window, indices=None, turn=None, previous=None):
    """Every sample in the window, or the lowest and the highest of each pixel if they crowd.

    A `previous` trace of the same columns spares the search in the pixels that they share.
    """
    lo, hi = window.bounds
    rows = frame.get_slice(lo, hi)
    # One more sample on each side shows where the line enters and leaves the window.
    start, stop = max(0, rows.start - 1), min(len(frame), rows.stop + 1)
    t = frame.t[start:stop]
    values = _values_of(frame, slice(start, stop), indices, window)
    if values.ndim == 1:
        values = values[:, None]
    support = frame.time_support
    inside = slice(rows.start - start, rows.stop - start)
    ends = turn_ends(values, turn) if turn else None
    before = _crossing(t, values, inside.start, lo, support, window, turn, ends)
    after = _crossing(t, values, inside.stop, hi, support, window, turn, ends)
    near = t, values
    t, values = t[inside], values[inside]
    reduced = len(t) > 2 * window.pixels  # one choice for the window, however short its epochs
    xy, course, paths, extremes = _vertices(
        t, values, support, window, reduced, turn, rows.start, previous
    )
    dots = slice(bool(before), bool(before) + xy.shape[1])
    held = tuple((i, edge[1]) for i, edge in ((0, before), (-1, after)) if edge)
    if held:
        parts = [before and before[0], xy, after and after[0]]
        xy = np.concatenate([part for part in parts if part is not None], axis=1)
        if course is not None:
            # From an edge to the next extreme an angle can go more than half a turn, but not to
            # the sample beside it.
            course = np.pad(course, ((0, 0), (bool(before), bool(after))))
            if before:
                course[:, 0] = paths[0] - _short_way(values[0] - xy[:, 0, 1], turn)
            if after:
                course[:, -1] = paths[-1] - _short_way(values[-1] - xy[:, -1, 1], turn)
    trace = Trace(xy, t, near, window, dots, held, reduced, turn, ends, course, extremes)
    return replace(trace, extent=trace.reach())


@dataclass(frozen=True)
class HeatmapData(Ranges):
    """Cells in session seconds. Only the texture coordinates are relative to the clock."""

    window: Window
    bounds: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    extent: tuple  # the lowest and the highest value of each row, infinite ones for none
    limits: tuple | None  # the ends of a map for all cells, or None if there is no value
    origin: float  # center of texture column zero relative to the window center
    times: np.ndarray | None = None  # native sample times, absent for aggregates
    pixels: np.ndarray | None = None  # texture column to native cell, -1 in gaps
    edges: np.ndarray | None = None  # native values at both ends of the window, NaN if unknown
    counts: np.ndarray | None = None  # finite samples behind each cell, absent if it is one
    cuts: np.ndarray | None = None  # first sample of each bin and the end of the last one

    def mean(self):
        """The mean of all samples in the window for each row, NaN without any.

        Each sample counts the same, however many of them share a cell. So it does not depend on
        the width of the plot.
        """
        counts = np.where(self.valid, 1 if self.counts is None else self.counts, 0)
        total = (np.where(self.valid, self.values, 0) * counts).sum(axis=0)
        count = counts.sum(axis=0)
        return np.where(count, total, np.nan) / np.maximum(count, 1)

    def index_at(self, t):
        """The cell that covers a session time, or None."""
        # As in bin_starts, 0.3 belongs to the cell that starts at 3 * 0.1.
        i = self.bounds[:, 0].searchsorted(np.nextafter(t, np.inf), side="right") - 1
        return i if i >= 0 and t <= self.bounds[i, 1] else None

    def cell_at(self, t, row):
        i = self.index_at(t)
        return i if i is not None and self.valid[i, row] else None


def bin_starts(times, edges):
    # A decimal timestamp such as 0.3 can be one float below 3 * 0.1.
    return times.searchsorted(np.nextafter(edges, -np.inf))


def _native_cells(frame, window, first, stop):
    """Use centered cells only when most time steps within epochs are regular and resolved.

    Return their samples, their bounds and how many more samples to read on each side, or None.
    """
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
    # The steps between the samples in the window, and two more on each side.
    near = steps[max(0, first - start - 2) : stop - start + 1]
    # Samples with one timestamp share the cell of a single one.
    near = near[np.isfinite(near) & (near > 0)]
    if not len(near):
        return None
    step = near.mean()
    tolerance = max(step * 1e-6, 2 * np.spacing(abs(window.center)))
    if np.any(abs(near - step) > tolerance):
        # A recorded clock jitters and can drop frames. The median step ignores both. Steps
        # of zero between samples with one timestamp say nothing about the clock.
        usual = steps[np.isfinite(steps) & (steps > 0)]
        step = np.median(usual)
        if np.mean(abs(usual - step) <= step / 2) <= 0.5:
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
    # The cells from a up to b reach into the window.
    a = right.searchsorted(lo, side="right")
    b = left.searchsorted(hi)
    # A cell narrower than a pixel can fall between two pixels and disappear. Of three samples
    # with one timestamp the second has no width at all.
    width = width[a:b]
    if a >= b or width[width > 0].min(initial=np.inf) + tolerance < window.pixel:
        return None
    bounds = np.column_stack((left[a:b].clip(min=lo), right[a:b].clip(max=hi)))
    # One more sample where an edge of the window lies between two that belong together.
    before = int(a > 0 and steps[a - 1] <= 1.5 * step and times[a] > lo)
    after = int(b < len(times) and steps[b - 1] <= 1.5 * step and times[b - 1] < hi)
    return slice(start + a, start + b), bounds, before, after


@njit(cache=True, nogil=True)
def _add_up(values, bins, starts, square, sums):
    """Add the rows from each start up to the next one to a bin, in one pass over the samples."""
    for i in range(len(bins)):
        total = sums[bins[i]]
        for row in range(starts[i], starts[i + 1]):
            if square:
                for j in range(len(total)):
                    value = np.float64(values[row, j])
                    total[j] += value * value
            else:
                for j in range(len(total)):
                    total[j] += np.float64(values[row, j])


def _bin_values(frame, indices, cuts, statistic, window, turn):
    """The statistic and the number of finite samples between each two cuts."""
    channels = len(indices) if indices is not None else len(frame.columns)
    # The mean of angles has the direction of the sum of their vectors.
    circular = turn and statistic == "mean"
    kind = np.complex128 if circular else np.float64
    lowest = 0.0  # angle of each column, or zero if none is negative
    sums = np.zeros((len(cuts) - 1, channels), dtype=kind)
    counts = np.broadcast_to(np.diff(cuts)[:, None], sums.shape).copy()
    for start, values in read_blocks(frame, slice(cuts[0], cuts[-1]), indices, window):
        local = cuts.clip(start, start + len(values))
        bins = np.flatnonzero(np.diff(local))
        starts = local[bins] - start
        finite = finite_mask(values)
        if finite is not None:
            counts[bins] -= np.add.reduceat(~finite, starts, axis=0)
            values = np.where(finite, values, 0)
        if _compiles(values) and not circular:
            ends = np.r_[starts, len(values)]
            _add_up(np.ascontiguousarray(values), bins, ends, statistic == "rms", sums)
            continue
        if statistic == "rms":
            values = np.square(values, dtype=np.float64)
        elif circular:
            lowest = np.minimum(lowest, values.min(axis=0))
            values = np.exp(values * (2j * np.pi / turn))
            if finite is not None:
                values[~finite] = 0
        sums[bins] += np.add.reduceat(values, starts, axis=0, dtype=kind)
    if circular:
        # Between the same ends as the column: from zero, or from half a turn below it.
        sums = np.angle(sums) * (turn / (2 * np.pi))
        sums = np.where(lowest < 0, sums, sums % turn)
        sums[counts == 0] = np.nan
        return sums, counts
    sums[counts == 0] = np.nan
    np.divide(sums, counts, out=sums, where=counts > 0)
    if statistic == "rms":
        np.sqrt(sums, out=sums)
    return sums, counts


def _chunk_rows(frame):
    """The most rows that a file decodes at once, or 1 if it can read each by itself."""
    chunks = getattr(frame.d, "chunks", None)
    return int(np.max(chunks[0])) if chunks else 1  # Dask has a tuple for each axis


def _update_bins(frame, indices, cuts, statistic, window, turn, previous):
    """The same as `_bin_values`, with the bins that an earlier image already has.

    A bin has the same number in all windows with pixels of one length. It keeps its value for
    as long as it holds the same samples, which the partial bins at the edges rarely do.
    """
    old, count = previous, len(cuts) - 1
    # The side on which angles start over depends on the lowest one of the whole window.
    usable = old is not None and old.cuts is not None and not (turn and statistic == "mean")
    if usable and (old.window.span, old.window.pixels) == (window.span, window.pixels):
        shift = window.first_bin - old.window.first_bin
    else:
        shift = count
    if abs(shift) >= count:
        return _bin_values(frame, indices, cuts, statistic, window, turn)
    here = slice(max(0, -shift), min(count, count - shift))
    there = slice(here.start + shift, here.stop + shift)
    starts, stops = cuts[:-1], cuts[1:]
    fresh = np.ones(count, dtype=bool)
    fresh[here] = (starts[here] != old.cuts[:-1][there]) | (stops[here] != old.cuts[1:][there])
    # The render thread still draws the earlier image, so never write to its arrays.
    values = np.empty((count, old.values.shape[1]))
    counts = np.empty_like(old.counts)
    values[here], counts[here] = old.values[there], old.counts[there]
    # Runs of bins to read. Two of them in one chunk of a file would decode it twice.
    runs, chunk = [], _chunk_rows(frame)
    for a, b in np.flatnonzero(np.diff(fresh, prepend=False, append=False)).reshape(-1, 2):
        if runs and cuts[a] - cuts[runs[-1][1]] < chunk:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    for a, b in runs:
        values[a:b], counts[a:b] = _bin_values(
            frame, indices, cuts[a : b + 1], statistic, window, turn
        )
    return values, counts


def read_now(frame, window, indices):
    """The time of the cursor and the sample next to it, or None in a gap."""
    here = nearest(frame.t, frame.time_support.values, window.time, 0)
    if here is None:
        return None
    return window.time, values_for(frame, slice(here, here + 1), indices)[0].astype(float)


def _between(times, values, t):
    """The values at a time on the line from one sample to the next."""
    share = (t - times[0]) / (times[1] - times[0])
    with np.errstate(invalid="ignore"):  # between two infinite samples
        return values[0] + share * (values[1] - values[0])


def odd_step(step, columns):
    """About this step through the cells of all columns, with a turn for every one of them."""
    step = max(1, step)
    while math.gcd(step, columns) > 1:
        step += 1
    return step


def usual_limits(values, valid, low, high):
    """The lowest and the highest value, or None without any.

    An end that lies far beyond 99% of all values is that of an artifact, which would leave one
    color for the rest. It then goes to where the rarest half percent begins.
    """
    if low > high:
        return None
    step = odd_step(values.size // 100_000, values.shape[1])  # a part tells as much
    values = values.ravel()[::step][valid.ravel()[::step]]
    if not len(values):
        return low, high
    first, last = map(float, np.percentile(values, (0.5, 99.5)))
    far = 2 * (last - first)
    if not far:
        return low, high  # most are the same, and only the rare ones tell anything
    return first if first - low > far else low, last if high - last > far else high


def read_heatmap(frame, window, indices, statistic, turn=None, previous=None):
    """A cell for each sample where they are regular and resolved, else one for each pixel.

    An image of the same columns and statistic from before, as `previous`, saves reading the
    pixels that both windows have in common.
    """
    lo, hi = window.bounds
    first = frame.t.searchsorted(lo)
    stop = frame.t.searchsorted(hi, side="right")
    native = _native_cells(frame, window, first, stop)
    if native is not None:
        rows, bounds, before, after = native
        wider = slice(rows.start - before, rows.stop + after)
        times = frame.t[wider]
        values = values_for(frame, wider, indices).astype(float, copy=False)
        if statistic == "rms":
            values = np.abs(values)
        edges = np.full((2, values.shape[1]), np.nan)
        if before:
            edges[0] = _between(times[:2], values[:2], lo)
        if after:
            edges[1] = _between(times[-2:], values[-2:], hi)
        times, values = (a[before : len(a) - after] for a in (times, values))
        # Rasterize clipped cell edges at logical pixel centers. This keeps a
        # single fixed-size texture even across disjoint epochs and zoom levels.
        centers = lo + (np.arange(window.pixels + 1) + 0.5) * window.pixel
        # Resolve exact half-cell ties consistently even far into a recording.
        rounding = 2 * np.spacing(abs(window.center) + window.span)
        pixels = bounds[:, 0].searchsorted(centers + rounding, side="right") - 1
        pixels[centers > bounds[pixels, 1] + rounding] = -1
        origin = (window.pixel - window.span) / 2
        counts = cuts = None
    else:
        bins = window.bin_edges()
        cuts = bin_starts(frame.t, bins).clip(first, stop)
        cuts[0], cuts[-1] = first, stop
        values, counts = _update_bins(frame, indices, cuts, statistic, window, turn, previous)
        bounds = np.column_stack((bins[:-1], bins[1:])).clip(lo, hi)
        origin = bins[0] - window.center + window.pixel / 2
        times = pixels = edges = None
    valid = np.isfinite(values)
    extent = (
        values.min(axis=0, where=valid, initial=np.inf),
        values.max(axis=0, where=valid, initial=-np.inf),
    )
    low, high = extent[0].min(initial=np.inf), extent[1].max(initial=-np.inf)
    limits = usual_limits(values, valid, float(low), float(high))
    return HeatmapData(
        window,
        bounds,
        values,
        valid,
        extent,
        limits,
        origin,
        times,
        pixels,
        edges,
        counts,
        cuts,
    )


@dataclass(frozen=True)
class Areas:
    """Outlines of stacked columns, for the mesh and for the value under the pointer."""

    x: np.ndarray  # local seconds
    heights: np.ndarray  # one row per point, from zero at the bottom up to the total
    starts: np.ndarray  # points that are joined to the next one

    def at(self, x):
        """Heights at a local time, linear between two points, or None in a gap."""
        x = np.float32(x)  # rounded like the points, so that both ends of a run belong to it
        i = self.x.searchsorted(x, side="right") - 1
        if i in self.starts:
            return _between(self.x[i : i + 2], self.heights[i : i + 2], x)
        return self.heights[i] if i >= 0 and x == self.x[i] else None


def stack(data, order):
    """Stack columns, the first on top, in every cell where all of them have a value.

    A run of touching cells joins their centers and ends at the outer bounds, so that a lone
    cell is a rectangle and a gap stays empty.
    """
    cells = np.flatnonzero(data.valid[:, order].all(axis=1))
    center = data.window.center
    low, high = data.bounds[cells].T - center
    if data.times is None:
        x = data.origin + cells * data.window.pixel
    else:
        x = data.times[cells] - center
    # The start, center and end of each cell. Where the window cuts off a center, reach out
    # to it, so that the line between two samples stays in place while the window moves.
    points = np.column_stack((np.minimum(low, x), x, np.maximum(high, x)))
    # Cells that meet are joined at their centers. Their bounds are rounded like the times they
    # come from, which can lie far outside a narrow window.
    rounding = 4 * np.spacing(abs(center) + abs(points).max(initial=0))
    kept = np.ones_like(points, dtype=bool)
    kept[1:, 0] = kept[:-1, 2] = low[1:] - high[:-1] > rounding
    cell, side = np.nonzero(kept)

    def totals(values):
        return np.pad(values[:, order[::-1]], ((0, 0), (1, 0))).cumsum(axis=1)

    heights = totals(data.values)[cells[cell]]
    if data.edges is not None and len(cells):
        # The outlines go on to the samples just outside the window.
        for point, outer, ends in zip((0, -1), (0, len(data.valid) - 1), totals(data.edges)):
            if cells[point] == outer and np.isfinite(ends).all():
                heights[point] = ends
    return Areas(
        points[kept].astype(np.float32), heights.astype(np.float32), np.flatnonzero(side < 2)
    )
