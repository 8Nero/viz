"""Windowed Pynapple reads. No graphical objects or playback state."""

import math
from dataclasses import dataclass
from functools import cached_property, partial
from itertools import combinations

import numpy as np
import pandas as pd
import pynapple as nap

from ..style.scales import short_names
from .fields import Field, fields_of
from .filters import Filters, carried
from .reductions import (
    BLOCK_VALUES,
    Window,
    adds_up,
    bin_starts,
    nearest,
    read_heatmap,
    read_now,
    read_trace,
    row_at,
    support_breaks,
    values_for,
)

FEW_LABELS = 12  # that a field can have to label intervals without being asked for
FINE = 4  # events per pixel and unit from which on a burst draws one tick per pixel
PEAK = 3  # times the rate of the fastest unit at which its ticks are brightest


@dataclass(frozen=True)
class ReadKey:
    """Identify a selection shared by placements, independently of display style.

    A result depends on the window, on the cursor, on both or, as a reference, on neither.
    One that keeps every sample does not depend on the width of the window in pixels.
    """

    source: int
    kind: str
    settings: object = None
    window: bool = True
    cursor: bool = False
    pixels: bool = True

    @property
    def continues(self):
        """Whether a read takes over what the last result has in common with its window."""
        return self.kind in ("trace", "heatmap")

    def holds(self, old, new):
        """Whether what was read for one window is still right for another."""
        if self.cursor and old.time != new.time:
            return False
        if self.window and self.pixels:
            return old.view == new.view
        return not self.window or old.bounds == new.bounds


@dataclass(frozen=True)
class FrameReader:
    """Snapshot the selected columns and reduction independently of display order."""

    frame: nap.Tsd | nap.TsdFrame
    indices: tuple | None = None
    statistic: str | None = None
    turn: float | None = None  # of angles, whose mean and line go around

    @property
    def read_key(self):
        kind = "heatmap" if self.statistic else "trace"
        return ReadKey(id(self.frame), kind, (self.indices, self.statistic, self.turn))

    @property
    def now_key(self):
        return ReadKey(id(self.frame), "now", self.indices, window=False, cursor=True)

    def read(self, window, previous=None):
        if self.statistic is None:
            return read_trace(self.frame, window, self.indices, self.turn, previous)
        return read_heatmap(
            self.frame, window, self.indices, self.statistic, self.turn, previous
        )

    def read_now(self, window):
        """The sample at the cursor, whatever a cell of an image stands for."""
        return read_now(self.frame, window, self.indices)


@dataclass(frozen=True)
class StateData:
    """Paired vertices and finite extents."""

    xy: np.ndarray
    times: np.ndarray  # of each vertex, NaN between two epochs
    bounds: tuple | None
    ages: np.ndarray | None = None  # from 0 for the oldest vertex up to 1 for the newest
    shade: np.ndarray | None = None  # the value of another trace at each vertex
    span: tuple | None = None  # what this trace spans here

    @classmethod
    def from_points(cls, xy, times, ages=None, shade=None, span=None):
        bounds = (np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)) if len(xy) else None
        return cls(xy, times, bounds, ages, shade, span)


def in_memory(source):
    """Whether the samples of a trace can be read at once, and not from a file."""
    values = source.d
    mapped = any(isinstance(v, np.memmap) for v in (values, getattr(values, "base", None)))
    return isinstance(values, np.ndarray) and not mapped


def _ends(values):
    """The lowest and the highest finite value, or None."""
    known = values[np.isfinite(values)]
    # As floats, because the difference of two int16 can be too large for another one.
    return (float(known.min()), float(known.max())) if known.size else None


def values_at(trace, times, read=None, *, stepped=False):
    """The nearest sample in the same epoch at each time, or NaN where the trace has a gap.

    For steps it is the one that is held there. `read` takes rows and returns their values, such
    as a pair of columns.
    """
    if not len(trace) or not len(trace.time_support):  # one sample alone has no support
        return np.full(len(times), np.nan)
    rows = trace.get_slice(times[0], times[-1])
    # The nearest sample can lie outside, on either side.
    rows = slice(max(0, rows.start - 1), rows.stop + 1)
    t = trace.t[rows]
    i = t.searchsorted(times, side="right" if stepped else "left")
    left, right = (i - 1).clip(min=0), i.clip(max=len(t) - 1)
    starts, ends = trace.time_support.start, trace.time_support.end
    # The epoch of each time, and that of each sample.
    epochs = starts.searchsorted(times, side="right") - 1
    own = starts.searchsorted(t, side="right") - 1
    before = (i > 0) & (own[left] == epochs)
    after = (own[right] == epochs) & (not stepped)
    closer = times - t[left] <= t[right] - times
    i = np.where(before & (closer | ~after), left, right)
    values = np.asarray(trace.d[rows] if read is None else read(rows)).astype(float)[i]
    values[~(before | after) | (epochs < 0) | (times > ends[epochs])] = np.nan
    return values


class PoseReader:
    """Resolve named body parts once, then read one row per decoded video frame."""

    def __init__(self, pose, times, connections):
        if not isinstance(pose, nap.TsdFrame):
            raise TypeError("Video pose must be a TsdFrame")
        if len(pose) != len(times) or not np.allclose(pose.t, times, rtol=0, atol=1e-9):
            raise ValueError("Pose needs one row per video frame with matching timestamps")
        if not pose.columns.is_unique:
            raise ValueError("Pose column names must be unique")
        self.indices = [
            i
            for i, key in enumerate(pose.columns)
            if isinstance(key, str) and key.endswith(("_x", "_y"))
        ]
        # Read in source order, then pair by name. Ignore likelihoods and other data.
        columns = {pose.columns[i]: j for j, i in enumerate(self.indices)}
        parts = dict.fromkeys(key[:-2] for key in columns)
        if not parts or "" in parts or len(columns) != 2 * len(parts):
            raise ValueError("Pose needs matching <name>_x and <name>_y columns")
        self.frame = pose
        self.pairs = np.array([[columns[f"{p}_x"], columns[f"{p}_y"]] for p in parts])
        numbers = {name: i for i, name in enumerate(parts)}
        edges = []
        for pair in connections:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Each connection needs a pair of body part names")
            a, b = pair
            if a not in numbers or b not in numbers or a == b:
                raise ValueError(f"Expected two distinct pose parts, got {pair!r}")
            edges.append((numbers[a], numbers[b]))
        self.edges = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
        self.parts = tuple(parts)

    def read(self, index, shape):
        """Discard bad points and only their incident edges before packing vertices.

        Return the points that stay, their positions among the parts, and the edges.
        """
        height, width = shape
        xy = values_for(self.frame, index, self.indices)[self.pairs]
        valid = ((xy >= 0) & (xy < (width, height))).all(axis=1)
        edges = self.edges[valid[self.edges].all(axis=1)]
        # A NaN breaks the line between independent pairs, even at branch points.
        lines = np.full((len(edges), 3, 2), np.nan, dtype=np.float32)
        lines[:, :2] = xy[edges]
        return xy[valid], np.flatnonzero(valid), lines.reshape(-1, 2)


class StateReader:
    """Two or three original TsdFrame columns, independent of trace order and bins.

    Shade is the Tsd whose values color the path, or None. It can be drawn as steps.
    """

    def __init__(self, track, *columns, trail=None, reference=None, shade=None, stepped=False):
        frame = track.source
        if not isinstance(frame, nap.TsdFrame):
            raise TypeError("A path needs a TsdFrame")
        count = {2: "two", 3: "three"}[len(columns)]
        if any(a == b for a, b in combinations(columns, 2)):
            raise ValueError(f"A path needs {count} different columns")
        indices = track.column_indices(columns)
        if trail is not None and (not math.isfinite(trail) or trail < 0):
            raise ValueError("The trail duration must be finite and nonnegative")
        if reference is not None and not isinstance(reference, nap.IntervalSet):
            raise TypeError("The reference must be a Pynapple IntervalSet or None")
        self.track = track
        self.frame = frame
        self.support = frame.time_support
        self.indices = indices
        self.columns = tuple(frame.columns[i] for i in self.indices)
        self.trail = None if trail is None else float(trail)
        self.reference = reference
        self.shade, self.stepped = shade, stepped
        shaded = None if shade is None else (id(shade), stepped)
        trails = trail is not None  # up to the cursor
        settings = self.indices, self.trail, shaded
        self.read_key = ReadKey(
            id(frame), "state", settings, window=not trails, cursor=trails, pixels=False
        )
        self.point_key = ReadKey(id(frame), "point", self.indices, window=False, cursor=True)
        # A trail holds too few values for the ends of a map, so they come from the window.
        self.ends_key = None
        if trails and shade is not None:
            self.ends_key = ReadKey(id(frame), "ends", shaded, pixels=False)
        self.reference_key = None
        if reference is not None:
            self.reference_key = ReadKey(
                id(frame), "reference", (self.indices, id(reference)), window=False
            )

    @cached_property
    def around(self):
        """The path of the whole window, which the camera of a trail holds, or None.

        A reference holds the camera instead.
        """
        if self.trail is None or self.reference is not None:
            return None
        return StateReader(self.track, *self.columns)

    def with_shade(self, shade, stepped):
        """The same path, with other values behind its colors."""
        settings = {"trail": self.trail, "reference": self.reference, "stepped": stepped}
        return StateReader(self.track, *self.columns, shade=shade, **settings)

    def readers(self):
        reads = {self.read_key: self.read, self.point_key: self.read_point}
        if self.reference_key is not None:
            reads[self.reference_key] = self.read_reference
        if self.ends_key is not None:
            reads[self.ends_key] = self.read_ends
        return reads

    def _pairs(self, rows):
        """The values that belong together, a row for each sample, in the order of the axes."""
        if rows.start == rows.stop:
            return np.empty((0, len(self.indices)), dtype=np.float32)
        # Disk-backed arrays can require increasing column indices.
        rising = sorted(self.indices)
        values = values_for(self.frame, rows, rising)
        if rising == list(self.indices):
            return values
        return values[:, [rising.index(i) for i in self.indices]]

    def read_point(self, window):
        """Original time and place of the last finite sample up to the cursor, or None.

        Search backwards only as far as needed within the cursor's epoch.
        """
        times, now = self.frame.t, window.time
        epoch = self.track._epoch(now)
        if epoch is None:
            # A singleton has no duration. It is valid only at its own timestamp.
            if len(self.support):
                return None
            start = now
        else:
            start = self.support.start[epoch]
        lower = times.searchsorted(start)
        stop = times.searchsorted(now, side="right")
        block = 1
        while lower < stop:
            window.check()
            first = max(lower, stop - block)
            pairs = self._pairs(slice(first, stop))
            valid = np.flatnonzero(np.isfinite(pairs).all(axis=1))
            if len(valid):
                return (times[first + valid[-1]], *pairs[valid[-1]])
            stop, block = first, min(4096, block * 64)
        return None

    def read(self, window):
        now = window.time
        lo, hi = window.bounds if self.trail is None else (now - self.trail, now)
        rows = self.frame.get_slice(lo, hi)
        if self.trail == 0:
            rows = slice(rows.stop, rows.stop)
        pairs = self._pairs(rows)
        valid = np.isfinite(pairs).all(axis=1)
        if not valid.any():
            return StateData.from_points(pairs[:0], np.empty(0))
        xy = np.where(valid[:, None], pairs, np.nan)
        times = self.frame.t[rows]
        ages = (times - lo) / (hi - lo)
        shade = span = None
        if self.shade is not None:
            shade = values_at(self.shade, times, stepped=self.stepped)
            span = _ends(shade)
        breaks = support_breaks(times, self.support)
        if len(breaks):
            xy = np.insert(xy, breaks, np.nan, axis=0)
            times = np.insert(times, breaks, np.nan)
            ages = np.insert(ages, breaks, np.nan)
            if shade is not None:
                shade = np.insert(shade, breaks, np.nan)
        return StateData.from_points(xy, times, ages, shade, span)

    def read_ends(self, window):
        """What the trace behind the colors spans in the whole window, or None."""
        return _ends(np.asarray(self.shade.d[self.shade.get_slice(*window.bounds)]))

    def read_reference(self, window):
        """Read only the requested epochs, once for these columns."""
        nothing = np.empty((0, len(self.indices)), dtype=np.float32)
        pieces, times = [nothing], [np.empty(0)]
        for start, end in self.reference.values:
            rows = self.frame.get_slice(start, end)
            pairs = self._pairs(rows)
            valid = np.isfinite(pairs).all(axis=1)
            pieces.append(pairs[valid])
            times.append(self.frame.t[rows][valid])
        return StateData.from_points(np.concatenate(pieces), np.concatenate(times))


@dataclass(frozen=True)
class PathSpikes:
    """Where a path was at each spike of one unit in the window."""

    path: StateReader
    track: "Track"
    unit: int  # source position

    @property
    def read_key(self):
        settings = self.path.indices, id(self.track.source), self.unit
        return ReadKey(id(self.path.frame), "spikes", settings, pixels=False)

    @cached_property
    def times(self):
        return self.track._event_times(self.unit)

    def read(self, window):
        frame, (lo, hi) = self.path.frame, window.bounds
        first, last = self.times.searchsorted(lo), self.times.searchsorted(hi, side="right")
        if first == last or not len(frame) or not len(frame.time_support):
            return ()
        xy = values_at(frame, self.times[first:last], self.path._pairs)
        return xy[np.isfinite(xy).all(axis=1)]


@dataclass(frozen=True)
class EventReader:
    """Keep original unit positions even when a probe limits the raster."""

    group: nap.TsGroup
    indices: tuple

    @property
    def read_key(self):
        return ReadKey(id(self.group), "events", self.indices)

    def read(self, window):
        return spike_window(self.group, window, self.indices)


@dataclass(frozen=True)
class Events:
    """Original timestamps for lookup, plus local float32 vertices for drawing."""

    window: Window
    times: np.ndarray
    xy: np.ndarray  # y is minus the source position of the unit, so the first lies on top
    drawn: np.ndarray | slice = slice(None)  # which of them get a tick
    crowd: np.ndarray | None = None  # how many events each tick stands for, if they crowd
    full: float = 1.0  # how many of them make a tick as bright as it gets
    pixels: np.ndarray | None = None  # the middle of the pixel of each tick, in local seconds

    def row_times(self, row, bounds=None):
        """Select an original row, optionally clipped to the visible part of the slice."""
        times, rows = self.times, self.xy[:, 1]
        if bounds is not None:
            lo, hi = bounds
            visible = slice(times.searchsorted(lo), times.searchsorted(hi, side="right"))
            times, rows = times[visible], rows[visible]
        return times[rows == -row]


def _thin(times, y, window):
    """The first event of each row in each pixel of the window, and how many it stands for.

    Return also the middle of these pixels. They are anchored to session time zero.

    They keep the order of the last events there, as where rows overlap the latest is on top.
    """
    rows = 1 - int(y.min())  # y is minus the row
    cuts = np.r_[0, bin_starts(times, window.bin_edges()[1:-1]), len(times)]
    # Neither the events nor the rows of a block of columns take much memory.
    step = max(1, BLOCK_VALUES // max(rows, len(times) // len(cuts)))
    drawn, crowd, columns = [], [], []
    for i in range(0, len(cuts) - 1, step):
        window.check()
        edges = cuts[i : i + step + 1]
        start, stop = edges[0], edges[-1]
        # The cell of each event, numbered row by row within each column.
        cell = np.repeat(rows * np.arange(len(edges) - 1), np.diff(edges))
        cell -= y[start:stop].astype(np.intp)
        count = np.bincount(cell)
        places = np.arange(stop - start)
        first, last = np.empty((2, len(count)), dtype=np.intp)
        # Of several values for one cell the last one stays.
        last[cell] = places
        first[cell[::-1]] = places[::-1]
        filled = cell[np.sort(last[count > 0])]
        drawn.append(start + first[filled])
        crowd.append(count[filled])
        columns.append(i + filled // rows)
    middles = window.pixel * (window.first_bin + np.concatenate(columns) + 0.5)
    return np.concatenate(drawn), np.concatenate(crowd), middles - window.center


def _full(group, indices, window):
    """How many events in a pixel are as bright as it gets.

    It follows from the rates in the whole session, so that one brightness means one rate
    wherever the window is. Up to one event the ticks of a unit hardly ever overlap.
    """
    if isinstance(group, nap.Ts):
        rates = np.array([len(group) / max(group.time_support.tot_length(), window.pixel)])
    else:
        rates = np.asarray(group.rates, dtype=float)
        rates = rates if indices is None else rates[list(indices)]
    rates = rates[np.isfinite(rates)]
    return PEAK * window.pixel * float(rates.max(initial=0.0))


def spike_window(group, window, indices=None):
    """Every visible event, including duplicates, at minus the source position of its unit."""
    if isinstance(group, nap.Ts):
        times = group.t[group.get_slice(*window.bounds)]
        y = np.zeros(len(times))
        count = 1
    else:
        # Pynapple can slice the merged times once for the entire group.
        rows = -np.arange(len(group))
        if indices is not None:
            # Positive y marks excluded units before expanding rows to events.
            rows.fill(1)
            rows[list(indices)] = -np.asarray(indices)
        events = group.get(*window.bounds).to_tsd(rows)
        keep = slice(None) if indices is None else events.d <= 0
        times, y = events.t[keep], events.d[keep]
        count = len(rows) if indices is None else len(indices)
    xy = np.empty((len(times), 2), dtype=np.float32)
    xy[:, 0] = times - window.center
    xy[:, 1] = y
    full = _full(group, indices, window)
    crowded = full > 1 or len(times) > FINE * count * window.pixels
    if not len(times) or not crowded:
        return Events(window, times, xy)
    drawn, crowd, pixels = _thin(times, y, window)
    return Events(window, times, xy, drawn, crowd, max(1.0, full), pixels)


@dataclass(frozen=True)
class Bands:
    """Keep the intervals themselves separate from the pixels that they cover."""

    bounds: np.ndarray  # local seconds, cut off at the window
    wide: np.ndarray  # which of them can have room for a label
    window: Window
    codes: np.ndarray | None  # of their labels
    first: int  # source position of the first visible interval, independent of its ID
    paint: tuple  # what `painted` returns while nothing is filtered out

    def painted(self, keep=None):
        """The rectangles of the intervals to keep, their codes and their positions.

        See `_painted`. Only a filter needs to work them out again.
        """
        if keep is None:
            return self.paint
        rows = np.flatnonzero(keep[self.first : self.first + len(self.bounds)])
        codes = None if self.codes is None else self.codes[rows]
        bounds, codes, samples = _painted(self.bounds[rows], codes, self.window)
        return bounds, codes, rows[samples]

    def active(self, offset):
        """Position of the original interval at a local time, even in dense coverage."""
        return row_at(self.bounds, offset)

    def near(self, offset):
        """Positions of the bands up to 1.5 pixels from a local time, the one on top first."""
        pixel = self.window.pixel
        start, end = self.bounds.T
        first = end.searchsorted(offset - 1.5 * pixel)
        stop = start.searchsorted(offset + 1.5 * pixel, side="right")
        start, end = start[first:stop], end[first:stop]
        gap = np.maximum(start - offset, offset - end).clip(min=0)
        # One shorter than a pixel is drawn a pixel wide, over the neighbors that it touches.
        covered = (end - start >= pixel) | (gap >= pixel)
        # Where two meet, the later one begins.
        return stop - 1 - np.lexsort((gap[::-1], covered[::-1]))


def _tiny_runs(bounds, codes, window):
    """Reduce subpixel coverage separately per category without a scan per value."""
    half = window.span / 2
    pixel = window.pixel
    # Intervals are disjoint and time-sorted. Within each category their right
    # edges are monotone, so adjacent pixel ranges can merge in one pass.
    order = codes.argsort(kind="stable") if codes is not None else np.arange(len(bounds))
    first, last = np.clip((bounds[order] + half) / pixel, 0, window.pixels - 1).astype(int).T
    change = False if codes is None else np.diff(codes[order]) != 0
    starts = np.r_[True, change | (first[1:] > last[:-1] + 1)]
    coverage = np.column_stack([first[starts], last[np.r_[starts[1:], True]] + 1])
    # For a second color field, retain a representative of each occupied pixel
    # per category. A whole run may otherwise take the color of its first epoch.
    samples = order[np.r_[True, change | (first[1:] != first[:-1])]]
    groups = None if codes is None else codes[order[starts]]
    return coverage * pixel - half, groups, samples


def _painted(bounds, codes, window):
    """Merge intervals shorter than a pixel with their neighbors of the same code.

    Return the rectangles, the code of each and the intervals that have to be drawn if each
    has a color of its own. Longer ones always are.
    """
    tiny = bounds[:, 1] - bounds[:, 0] < window.pixel
    if not tiny.any():
        return bounds, codes, np.arange(len(bounds))
    some = None if codes is None else codes[tiny]
    coverage, groups, samples = _tiny_runs(bounds[tiny], some, window)
    if codes is not None:
        codes = np.concatenate((codes[~tiny], groups))
    samples = np.r_[np.flatnonzero(~tiny), np.flatnonzero(tiny)[samples]]
    return np.concatenate((bounds[~tiny], coverage)), codes, samples


def interval_window(epochs, window, *, codes=None):
    # A long epoch can cover the entire viewport with neither endpoint inside it.
    lo, hi = window.bounds
    first = epochs.end.searchsorted(lo, side="left")
    stop = epochs.start.searchsorted(hi, side="right")
    bounds = np.clip(epochs.values[first:stop], lo, hi) - window.center
    if codes is not None:
        codes = codes[first:stop]
    wide = np.flatnonzero(bounds[:, 1] - bounds[:, 0] >= 2 * window.pixel)
    paint = _painted(bounds, codes, window)
    return Bands(bounds, wide, window, codes, first, paint)


@dataclass(frozen=True)
class ThresholdReader:
    """Where a trace or a column lies above or below a value, as Pynapple finds it."""

    source: nap.Tsd | nap.TsdFrame
    column: int | None  # None for a Tsd
    value: float
    method: str  # "above" or "below", as in Tsd.threshold

    @property
    def read_key(self):
        settings = self.column, self.value, self.method
        return ReadKey(id(self.source), "threshold", settings)

    def _find(self, rows, support):
        values = self.source.d[rows if self.column is None else (rows, self.column)]
        trace = nap.Tsd(t=self.source.t[rows], d=np.asarray(values), time_support=support)
        return trace.threshold(self.value, self.method).time_support

    def whole(self):
        """The intervals of the whole recording."""
        return self._find(slice(None), self.source.time_support)

    def read(self, window):
        """Those of a window. A sample more on each side tells where they cross its edges."""
        rows, support = self.source.get_slice(*window.bounds), self.source.time_support
        first, stop = max(0, rows.start - 1), min(len(self.source), rows.stop + 1)
        times = self.source.t[first:stop]
        epochs = support.start.searchsorted(times, side="right") - 1
        # One beyond a gap tells nothing, and Pynapple would join it to the last epoch.
        if len(epochs) > 1 and stop > rows.stop and epochs[-1] != epochs[-2]:
            stop, epochs = stop - 1, epochs[:-1]
        if len(epochs) > 1 and first < rows.start and epochs[0] != epochs[1]:
            first, epochs = first + 1, epochs[1:]
        window.check()
        if len(epochs) < 2 or epochs[0] < 0:
            return interval_window(nap.IntervalSet([], []), window)
        support = support[epochs[0] : epochs[-1] + 1]
        return interval_window(self._find(slice(first, stop), support), window)


class IntervalGroups:
    """One label per interval, and which of the labels are on show."""

    def __init__(self, name, field):
        if not field.plain:
            raise ValueError(f"Choose a field with one value per interval, not {name!r}")
        self.name = name
        self.field = field
        self.codes, self.names = field.groups
        self.shown = np.ones(len(self.names), dtype=bool)
        self.counts = None  # of the intervals with each label that pass the other filters
        self.positions = np.arange(len(self.names))  # row of each label among those on show
        self.n_visible = len(self.names)
        self.separate = False

    def show(self, shown):
        """Show these labels, with the rows in sync."""
        self.shown = shown
        self.positions = np.cumsum(self.shown) - 1
        self.n_visible = int(self.shown.sum())


def closest(tracks, whole, videos=False):
    """The fewest seconds worth a look: ten samples of the fastest trace, or a tenth of the
    `whole` session if it has only a few of them.

    Events, the ends of intervals and frames can lie closer, so those ask for 10 ms or less.
    """
    steps = [np.diff(track.source.t[:10_000]) for track in tracks if track.kind == "trace"]
    spans = [10 * float(np.median(step[step > 0])) for step in steps if (step > 0).any()]
    if not spans:
        return 0.001
    alone = not videos and all(track.kind == "trace" for track in tracks)
    return min(whole / 10 if alone else 0.01, *spans)


def neighbor(times, t, forward):
    """The first time after t, or the last one before it, in a sorted array.

    The result is an element of the array, so stepping by event or frame is exact.
    """
    i = times.searchsorted(t, side="right") if forward else times.searchsorted(t) - 1
    return float(times[i]) if 0 <= i < len(times) else None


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
        self.is_frame = isinstance(obj, nap.TsdFrame)
        self.is_group = isinstance(obj, nap.TsGroup)
        if self.is_frame or isinstance(obj, nap.Tsd):
            self.kind = "trace"
            # A cast to real numbers would draw the real part alone.
            if np.issubdtype(obj.dtype, np.complexfloating):
                raise TypeError(
                    f"{name} holds complex samples. Pass np.abs(...) for the magnitude, "
                    "or a frame with the real part or the angle"
                )
            if np.dtype(obj.dtype).kind not in "biuf":  # Neo gives it as text
                raise TypeError(f"{name} holds {obj.dtype} samples instead of numbers")
            self.labels = obj.columns if self.is_frame else [self.name]
            self.read = FrameReader(obj).read
        elif self.is_group or isinstance(obj, nap.Ts):
            self.kind = "events"
            self.labels = obj.index if self.is_group else [self.name]
            self.read = partial(spike_window, obj)
        elif isinstance(obj, nap.IntervalSet):
            self.kind = "intervals"
            self.labels = [self.name]
        else:
            raise TypeError(
                f"{name} must be a Tsd, TsdFrame, Ts, TsGroup, IntervalSet or Video"
            )
        if not len(self.labels):
            raise ValueError(f"{name} needs a channel or unit")
        self.state_columns = ()
        self.row_names = tuple(map(str, self.labels))
        if self.is_frame:
            # Lists use source positions so labels need not be text or comparable.
            duplicate = obj.columns.duplicated(keep=False)
            self.state_columns = np.flatnonzero(~duplicate).tolist()
            # Format once. Even distinct labels such as 5 and "5" can look alike.
            names = pd.Index(short_names(obj.columns))
            ambiguous = duplicate | names.duplicated(keep=False)
            self.row_names = tuple(
                f"{name}  ·  column {i}" if ambiguous[i] else name
                for i, name in enumerate(names)
            )
        # Aliases and multiple placements of a source use the same window read.
        self.read_key = ReadKey(id(obj), self.kind)
        # Metadata and reader output stay in source order, including silent units.
        self.fields = fields_of(obj)
        support = obj if self.kind == "intervals" else obj.time_support
        self.support = support.values  # one (start, end) row per epoch
        self.groups = self.visible = None
        self.filters = Filters(self)
        if self.kind == "intervals":
            self.group_intervals(self.usual_labels())  # which also sets self.read
        # All timestamps in order, those of a group merged. A subclass reads them from a file,
        # which takes too long here.
        self.times = None
        if type(obj) is nap.TsGroup:
            self.times = obj.to_tsd(np.zeros(len(obj))).t
        elif self.kind != "intervals" and not self.is_group:
            self.times = obj.t
        self.bounds = None
        if len(support):
            self.bounds = support.start[0], support.end[-1]
        elif self.times is not None and len(self.times):
            # A single timestamp has no duration and hence no IntervalSet row.
            self.bounds = self.times[0], self.times[-1]
        # A NaN sorts last, and Pynapple keeps it whatever the support.
        last = () if self.times is None else self.times[-1:]
        if not np.isfinite([*(self.bounds or ()), *last]).all():
            raise ValueError(f"{name} has a time that is NaN or infinite. Leave it out first")

    def column_indices(self, labels):
        """Resolve labels of columns or units before any sorting, selection or reduction.

        None stands for all of them, and an empty list for none.
        """
        if not (self.is_frame or self.is_group):
            raise TypeError(f"{self.name} is not a TsdFrame or TsGroup")
        if labels is None:
            return tuple(range(len(self.labels)))
        indices = tuple(map(self.position, (labels,) if np.isscalar(labels) else labels))
        if len(set(indices)) != len(indices):
            raise ValueError(f"Choose each {self._noun} once")
        return indices

    def position(self, label):
        """Source position of a column or unit by its original label."""
        labels = np.asarray(self.labels)
        if isinstance(label, (bool, np.bool_)) and labels.dtype != bool:
            raise ValueError(f"Pass labels of {self.name}, not a mask, such as labels[mask]")
        rows = np.flatnonzero(labels == label) if np.ndim(label) == 0 else ()
        if len(rows) != 1:
            problem = "Ambiguous" if len(rows) else "Unknown"
            raise ValueError(f"{problem} {self._noun} {label!r} for {self.name}")
        return int(rows[0])

    @property
    def _noun(self):
        return "column" if self.is_frame else "unit"

    def frame_reader(self, indices, statistic=None, turn=None):
        """Share reads for equivalent subsets, including an explicitly selected full frame."""
        if indices is not None:
            indices = tuple(sorted(indices)) if len(indices) < len(self.labels) else None
        if indices is None and statistic is None and turn is None:
            return self
        return FrameReader(self.source, indices, statistic, turn)

    def row_reader(self, indices, turn=None):
        """What a raster or the traces of these rows read. Their order makes no difference."""
        if not self.is_group:
            return self.frame_reader(indices, turn=turn)
        if len(indices) == len(self.labels):
            return self
        return EventReader(self.source, tuple(sorted(indices)))

    @cached_property
    def unit(self):
        """The unit of the values, such as µV, if the metadata gives all columns the same one."""
        units = set()
        for name in ("unit", "units"):
            if name in self.fields and self.fields[name].texts:  # they could be lists too
                units.update(self.fields[name].values)
        unit = units.pop() if len(units) == 1 else ""
        return unit if isinstance(unit, str) else ""

    @cached_property
    def shares_issue(self):
        """Why its columns are no shares of one, such as the states of a decoder, or None.

        A file that cannot be read must not stop the others from opening. Its own view tells
        about it once it is on show.
        """
        if not self.is_frame:
            return f"{self.name} needs to be a TsdFrame"
        if np.dtype(self.source.dtype).kind != "f":
            return f"{self.name} holds {self.source.dtype} and needs floats that add up to one"
        try:
            fits = adds_up(self.source)
        except Exception as exc:  # noqa: BLE001 (a file can fail in any way)
            return f"Could not read {self.name}. {type(exc).__name__}: {exc}"
        return None if fits else f"The rows of {self.name} do not add up to one"

    @property
    def shares(self):
        """Whether each row holds shares of one."""
        return self.shares_issue is None

    @property
    def count(self):
        """How many columns, units or intervals the fields tell about."""
        return len(self.source if self.kind == "intervals" else self.labels)

    def field(self, name):
        if not isinstance(name, str) or name not in self.fields:
            raise ValueError(f"Unknown metadata field {name!r} for {self.name}")
        return self.fields[name]

    def row_order(self, field, descending=False, columns=None):
        """Display row to source position. Equal keys keep their original order."""
        if columns is None:
            columns = np.arange(len(self.labels))
        if field is None:
            order = np.asarray(columns, dtype=np.intp)  # as given, which can be any order
            return order[::-1] if descending else order
        order = self.field(field).order(descending)
        return order[np.isin(order, columns)]

    def usual_labels(self):
        """The field that labels the intervals until the user chooses another, or None."""
        fields = self.fields.items()
        named = [name for name, q in fields if q.defined]
        named += [name for name, q in fields if name in ("label", "category") and q.labels]
        few = [name for name, q in fields if q.texts and 1 < q.values.nunique() <= FEW_LABELS]
        return next(iter(named + few), None)

    def group_intervals(self, field):
        """A new field changes the worker input. Visibility does not."""
        self.groups = None if field is None else IntervalGroups(field, self.field(field))
        codes = None if self.groups is None else self.groups.codes
        # The labels can get another order while a read is under way.
        order = self.groups and self.groups.field.defined and self.groups.field.labels
        self.read_key = ReadKey(id(self.source), self.kind, (field, order or None))
        self.read = partial(interval_window, self.source, codes=codes)
        self._filter()

    def share_labels(self, names):
        """Give fields with no other labels than these their order, and so their colors."""
        for key, field in list(self.fields.items()):
            used = set(field.values.dropna()) if field.texts and not field.defined else ()
            if used and used.issubset(names):
                self.fields[key] = Field(key, field.values, labels=tuple(names))
        if self.groups is not None:
            self.group_intervals(self.groups.name)

    def define(self, name, labels):
        """Give a field these labels in this order. Any others that occur come after them.

        A field that is not there yet has no values. Labels that no interval has wait for one.
        """
        field = self.fields.get(name)
        if field is None:
            field = Field(name, pd.Series([None] * len(self.source), dtype=object))
            self.fields = {name: field, **self.fields}
        elif field.own or not field.plain:
            raise ValueError(f"The values of {name!r} cannot be labels")
        others = Field(name, field.values).labels
        labels = tuple(dict.fromkeys((*labels, *others)))
        self.fields[name] = Field(name, field.values, labels=labels, defined=True)

    def follow(self, old, keep=False):
        """Take over what was chosen for the intervals that these replace, by name and label.

        A label that viz took itself it chooses again if these have no such field. One that is
        gone leaves its place, as if the figure had opened with these intervals. To `keep` all
        labels in their order is for edits by hand, where no row should jump or lose its color.
        """
        for name, field in old.fields.items():
            kept = field.defined or (keep and field.kind == "label")
            new = self.fields.get(name)
            if kept and new and new.plain and not new.defined:
                self.define(name, field.labels)
        if not len(self.source):
            # A detector that finds nothing has no labels to give. Keep them for the next ones.
            for name, field in old.fields.items():
                labels = field.labels if field.kind == "label" else None
                if field.own:
                    continue
                if name not in self.fields or not self.fields[name].defined:
                    self.fields[name] = Field(
                        name, field.values.iloc[:0], labels=labels, defined=field.defined
                    )
        groups, usual = old.groups, old.usual_labels()
        name = groups and groups.name
        if name in self.fields:
            self.group_intervals(name)
        elif groups and (name != usual or groups.separate or not groups.shown.all()):
            raise ValueError(f"The labels of {self.name} need the field {name!r}")
        elif not groups and usual is not None:
            self.group_intervals(None)  # they were turned off
        if self.groups and groups and name == self.groups.name:
            self.groups.separate = groups.separate
        for name, kept in old.filters.chosen.items():
            new = self.fields.get(name)
            if new is None or not (new.plain if isinstance(kept, frozenset) else new.numeric):
                raise ValueError(f"The filter of {self.name} needs the field {name!r}")
            self.filters.keep(name, carried(old.fields[name], new, kept))
        self._filter()

    def become(self, new):
        """Hold the data of another track, for all views and layers that refer to this one."""
        self.__dict__ = new.__dict__

    def show_label(self, code, visible):
        """Show or hide the intervals with one label, or all of them with None."""
        shown = self.groups.shown.copy()
        shown[slice(None) if code is None else code] = visible
        kept = None if shown.all() else frozenset(np.flatnonzero(shown).tolist())
        self.filter(self.groups.name, kept)

    def filter(self, name, kept):
        """Keep only these intervals in every plot. None lets go of the filter of a field."""
        self.filters.keep(name, kept)
        self._filter()

    @property
    def lengths(self):
        """The name of the field with the lengths of the intervals."""
        return next(name for name, field in self.fields.items() if field.lasting)

    def _filter(self):
        """Work out once which intervals are left, for drawing, navigation and the table."""
        groups, filters, starts = self.groups, self.filters, self.support[:, 0]
        if groups is not None:
            codes = groups.codes[filters.passing(but=groups.name)]  # also of a hidden label
            groups.counts = np.bincount(codes, minlength=len(groups.names))
            groups.show(filters.labels(groups.name))
        self.visible = filters.passing() if filters.chosen else None
        self.starts = starts if self.visible is None else starts[self.visible]

    @property
    def has_visible_intervals(self):
        return self.visible is None or len(self.starts) > 0

    def interval_visible(self, row):
        """Whether the filters leave the interval at a source position."""
        return self.visible is None or self.visible[row]

    def _epoch(self, t):
        """Row of the epoch, or of the interval on show, that contains t, or None."""
        i = row_at(self.support, t)
        return i if i is not None and self.interval_visible(i) else None

    def interval_at(self, t):
        """Original bounds of the interval on show that contains t, or None."""
        i = self._epoch(t) if self.kind == "intervals" else None
        return None if i is None else tuple(self.support[i])

    def position_at(self, t):
        """Position of the event or interval that starts at exactly this time."""
        times = self.support[:, 0] if self.kind == "intervals" else self.source.t
        return int(times.searchsorted(t))

    def nearest_sample(self, data, t, stepped=False):
        """Time and values of the sample next to a time in view, or None in a gap.

        For steps it is the one that is held there. Zoomed in between two samples it lies
        outside of the window.
        """
        lo, hi = data.window.bounds
        if not lo <= t <= hi:
            return None
        times, values = data.near
        i = nearest(times, self.support, t, 6 * data.window.pixel, stepped)
        return None if i is None else (times[i], values[i])

    def sample_at(self, data, t, row, stepped=False):
        """The same for one row, or None if its value is missing."""
        sample = self.nearest_sample(data, t, stepped)
        if sample is None:
            return None
        time, values = sample
        return (time, values[row]) if np.isfinite(values[row]) else None

    def _event_times(self, row):
        if self.is_group:
            return self.source[self.labels[row]].t
        return self.source.t

    def event_at(self, data, t, row, reach):
        """Time of the loaded event next to t, or None if it is further away than `reach`.

        This opens no lazy group on the render thread.
        """
        times = data.row_times(row, (t - reach, t + reach))
        return float(times[abs(times - t).argmin()]) if len(times) else None

    def neighbor(self, t, forward, row=0):
        """Time of the next or previous visible interval start or event."""
        if self.kind == "intervals":
            return neighbor(self.starts, t, forward)
        if self.kind == "events":
            return neighbor(self._event_times(row), t, forward)
        return None
