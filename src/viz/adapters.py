"""Windowed Pynapple reads. No graphical objects or playback state."""

import math
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import numpy as np
import pynapple as nap


@dataclass(frozen=True)
class ReadKey:
    """Identify a selection shared by placements, independently of display style."""

    source: int
    kind: str
    settings: object = None
    fixed: bool = False  # a reference epoch is independent of the moving window


@dataclass(frozen=True)
class Window:
    center: float
    span: float
    pixels: int

    @property
    def bounds(self):
        return self.center - self.span / 2, self.center + self.span / 2

    def interval(self):
        return nap.IntervalSet(*self.bounds)


def _trace_segment(t, values, window):
    """Pack one continuous segment as (channel, point, xy) in local seconds."""
    channels = values.shape[1]
    if len(t) <= 2 * window.pixels:
        xy = np.empty((channels, len(t), 2), dtype=np.float32)
        xy[:, :, 0] = t - window.center
        xy[:, :, 1] = values.T
        xy[:, :, 1][~np.isfinite(xy[:, :, 1])] = np.nan
        return xy

    # Bins sit at whole multiples of their width in session time, not at the window
    # edges. Panning then never moves a bin edge, so the envelope does not shimmer.
    width = window.span / window.pixels
    lo, hi = window.bounds
    edges = width * np.arange(math.floor(lo / width) + 1, math.floor(hi / width) + 1)
    cuts = np.unique([0, *np.searchsorted(t, edges), len(t)])
    indices = np.empty((len(cuts) - 1, 2, channels), dtype=np.intp)
    # Keep the fast path for integer recordings and finite floating point data.
    finite = None if values.dtype.kind in "iub" else np.isfinite(values)
    if finite is not None and finite.all():
        finite = None
    for pair, start, stop in zip(indices, cuts, cuts[1:]):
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
    xy = np.empty((channels, len(rows), 2), dtype=np.float32)
    xy[:, :, 0] = (t[rows] - window.center).T
    xy[:, :, 1] = values[rows, np.arange(channels)].T
    if finite is not None:
        xy[:, :, 1][~np.isfinite(xy[:, :, 1])] = np.nan
    return xy


def trace_window(frame, window):
    """Visible vertices, including breaks between support intervals."""
    return _read_trace(frame, window).xy


def _support_breaks(t, support):
    """Indices of the first samples after gaps, including across empty epochs."""
    if len(support) <= 1 or not len(t):
        return ()
    starts = support.start
    first = starts.searchsorted(t[0], side="right")
    last = starts.searchsorted(t[-1], side="right")
    return np.unique(np.searchsorted(t, starts[first:last]))


def _segments(t, values, support, window):
    breaks = _support_breaks(t, support)
    if not len(breaks):
        return _trace_segment(t, values, window)
    gap = np.full((values.shape[1], 1, 2), np.nan, dtype=np.float32)
    pieces = []
    for start, stop in pairwise([0, *breaks, len(t)]):
        if pieces:
            pieces.append(gap)
        pieces.append(_trace_segment(t[start:stop], values[start:stop], window))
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


def _read_trace(frame, window):
    sl = frame.get_slice(*window.bounds)
    t = frame.t[sl]
    values = np.asarray(frame.d[sl])
    if values.ndim == 1:
        values = values[:, None]
    xy = _segments(t, values, frame.time_support, window)
    y = xy[:, :, 1]
    finite = np.isfinite(y)
    low = np.min(y, axis=1, where=finite, initial=np.inf)
    high = np.max(y, axis=1, where=finite, initial=-np.inf)
    return Trace(xy, float(low.min()), float(high.max()), t, values, low, high, window)


@dataclass(frozen=True)
class StateData:
    """Paired vertices, original (time, x, y) under the cursor and finite extents."""

    xy: np.ndarray
    current: tuple | None
    bounds: tuple | None

    @classmethod
    def from_points(cls, xy, current=None):
        bounds = None
        if len(xy):
            bounds = np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)
        if current is not None:
            point = np.asarray(current[1:], dtype=float)
            if bounds is None:
                bounds = point, point
            else:
                bounds = np.minimum(bounds[0], point), np.maximum(bounds[1], point)
        return cls(xy, current, bounds)


class StateReader:
    """One pair of original TsdFrame columns, independent of trace order and bins."""

    def __init__(self, track, x, y, *, trail=None, reference=None):
        frame = track.source
        if not isinstance(frame, nap.TsdFrame):
            raise TypeError("2D state space needs a TsdFrame")
        try:
            indices = tuple(frame.columns.get_loc(label) for label in (x, y))
        except KeyError as exc:
            raise ValueError(f"Unknown column {exc.args[0]!r} for {track.name}") from exc
        if not all(np.isscalar(i) for i in indices) or indices[0] == indices[1]:
            raise ValueError("Choose two distinct, unambiguous column labels")
        if trail is not None and (not math.isfinite(trail) or trail < 0):
            raise ValueError("The trail duration must be finite and nonnegative")
        if reference is not None and not isinstance(reference, nap.IntervalSet):
            raise TypeError("The reference must be a Pynapple IntervalSet or None")
        self.track = track
        self.frame = frame
        self.support = frame.time_support
        self.indices = tuple(map(int, indices))
        self.columns = tuple(frame.columns[i] for i in self.indices)
        self.trail = None if trail is None else float(trail)
        self.reference = reference
        self.read_key = ReadKey(id(frame), "state", (self.indices, self.trail))
        self.reference_key = None
        if reference is not None:
            self.reference_key = ReadKey(
                id(frame), "reference", (self.indices, id(reference)), fixed=True
            )

    def readers(self):
        reads = {self.read_key: self.read}
        if self.reference_key is not None:
            reads[self.reference_key] = self.read_reference
        return reads

    def _pairs(self, rows):
        # Disk-backed arrays can require increasing column indices.
        if rows.start == rows.stop:
            return np.empty((0, 2), dtype=np.float32)
        x, y = self.indices
        values = np.asarray(self.frame.d[rows, sorted(self.indices)])
        return values if x < y else values[:, ::-1]

    def _current(self, center, first, pairs, valid):
        """Search backwards only as far as needed within the cursor's epoch."""
        times = self.frame.t
        epoch = self.track._epoch(center)
        if epoch is None:
            # A singleton has no duration. It is valid only at its own timestamp.
            if len(self.support):
                return None
            start = center
        else:
            start = self.support.start[epoch]
        lower = times.searchsorted(start)
        stop = times.searchsorted(center, side="right")
        block = 1
        while lower < stop:
            if stop <= first:
                # Sparse sampling or invalid pairs can put the state before the window.
                first = max(lower, stop - block)
                pairs = self._pairs(slice(first, stop))
                valid = np.isfinite(pairs).all(axis=1)
                block = min(4096, block * 64)
            candidates = valid[max(0, lower - first) : stop - first]
            if candidates.any():
                i = stop - 1 - candidates[::-1].argmax()
                return (times[i], *pairs[i - first])
            stop = first
        return None

    def read(self, window):
        center = window.center
        lo, hi = window.bounds if self.trail is None else (center - self.trail, center)
        rows = self.frame.get_slice(lo, hi)
        if self.trail == 0:
            rows = slice(rows.stop, rows.stop)
        pairs = self._pairs(rows)
        valid = np.isfinite(pairs).all(axis=1)
        current = self._current(center, rows.start, pairs, valid)
        if not valid.any():
            return StateData.from_points(np.empty((0, 2), dtype=np.float32), current)
        xy = pairs.astype(np.float32)
        xy[~valid] = np.nan
        breaks = _support_breaks(self.frame.t[rows], self.support)
        if len(breaks):
            xy = np.insert(xy, breaks, np.nan, axis=0)
        return StateData.from_points(xy, current)

    def read_reference(self, window):
        """Read only the requested epochs, once for this pair of columns."""
        pieces = []
        for start, end in self.reference.values:
            pairs = self._pairs(self.frame.get_slice(start, end))
            pieces.append(pairs[np.isfinite(pairs).all(axis=1)])
        xy = (
            np.concatenate(pieces, dtype=np.float32) if pieces else np.empty((0, 2), np.float32)
        )
        return StateData.from_points(xy)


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
    """Keep exact matches separate from pixel coverage and potential labels."""

    ids: np.ndarray
    bounds: np.ndarray
    paint: np.ndarray
    labels: np.ndarray
    codes: np.ndarray | None = None
    paint_codes: np.ndarray | None = None

    def active(self, offset):
        """Position of the original interval at a local time, even in dense coverage."""
        i = self.bounds[:, 0].searchsorted(offset, side="right") - 1
        return i if i >= 0 and offset <= self.bounds[i, 1] else None


def _tiny_runs(bounds, codes, window):
    """Reduce subpixel coverage separately per category without a scan per value."""
    half = window.span / 2
    pixel = window.span / window.pixels
    if codes is None:
        coverage = runs(bounds, -half, half, window.pixels)
        return coverage * pixel - half, None
    # Intervals are disjoint and time-sorted. Within each category their right
    # edges are monotone, so adjacent pixel ranges can merge in one pass.
    order = codes.argsort(kind="stable")
    codes = codes[order]
    first, last = np.clip((bounds[order] + half) / pixel, 0, window.pixels - 1).astype(int).T
    starts = np.r_[True, (codes[1:] != codes[:-1]) | (first[1:] > last[:-1] + 1)]
    coverage = np.column_stack([first[starts], last[np.r_[starts[1:], True]] + 1])
    return coverage * pixel - half, codes[starts]


def interval_window(epochs, window, *, codes=None):
    # A long epoch can cover the entire viewport with neither endpoint inside it.
    lo, hi = window.bounds
    first = epochs.end.searchsorted(lo, side="left")
    stop = epochs.start.searchsorted(hi, side="right")
    bounds = np.clip(epochs.values[first:stop], lo, hi) - window.center
    pixel = window.span / window.pixels
    widths = bounds[:, 1] - bounds[:, 0]
    tiny = widths < pixel
    if codes is not None:
        codes = codes[first:stop]
    paint, paint_codes = bounds, codes
    if tiny.any():
        coverage, groups = _tiny_runs(
            bounds[tiny], None if codes is None else codes[tiny], window
        )
        paint = np.concatenate((bounds[~tiny], coverage))
        if codes is not None:
            paint_codes = np.concatenate((codes[~tiny], groups))
    labels = np.flatnonzero(widths >= 24 * pixel)
    return Bands(epochs.index[first:stop], bounds, paint, labels, codes, paint_codes)


class IntervalGroups:
    """One stable code per original interval. Only codes go to the worker."""

    def __init__(self, epochs, field):
        if field not in epochs.metadata_columns:
            raise ValueError(f"Unknown interval metadata field {field!r}")
        self.field = field
        values = epochs.get_info(field)
        self.codes, unique = values.factorize(use_na_sentinel=False)
        self.values = unique
        self.names = tuple(
            "Missing" if missing else str(value)
            for value, missing in zip(unique, unique.isna())
        )
        self.shown = np.ones(len(unique), dtype=bool)
        self.positions = np.arange(len(unique))
        self.separate = False
        self.starts = epochs.start

    def show(self, starts, category=None, visible=True):
        if category is None:
            self.shown[:] = visible
        else:
            index = (
                self.values.get_loc(category)
                if category in self.values
                else self.names.index(str(category))
            )
            self.shown[index] = visible
        self.positions = np.cumsum(self.shown) - 1
        self.starts = starts[self.shown[self.codes]]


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
            self.interval_fields = obj.metadata_columns
        else:
            raise TypeError(
                f"{name} must be a Tsd, TsdFrame, Ts, TsGroup, IntervalSet or Video"
            )
        if not len(self.labels):
            raise ValueError(f"{name} needs a channel or unit")
        self.state_columns = ()
        if isinstance(obj, nap.TsdFrame):
            # Menu entries use source positions so labels need not be text or comparable.
            self.state_columns = np.flatnonzero(~obj.columns.duplicated(keep=False)).tolist()
        # Aliases and multiple placements of a source use the same window read.
        self.read_key = ReadKey(id(obj), self.kind)
        self.groups = None
        # Metadata and reader output stay in source order, including silent units.
        self.fields = {}
        if isinstance(obj, (nap.TsdFrame, nap.TsGroup)):
            for key, series in obj.metadata.items():
                if series.dtype.kind in "biuf" or all(
                    isinstance(v, str) for v in series.dropna()
                ):
                    self.fields[key] = series.reset_index(drop=True)
        support = obj if self.kind == "intervals" else obj.time_support
        self.support = support.values  # one (start, end) row per epoch
        self.bounds = None
        if len(support):
            self.bounds = support.start[0], support.end[-1]
        elif isinstance(obj, (nap.Ts, nap.Tsd, nap.TsdFrame)) and len(obj):
            # A single timestamp has no duration and hence no IntervalSet row.
            self.bounds = obj.t[0], obj.t[-1]

    @property
    def unit(self):
        """Infer only a single unambiguous unit label for the full frame."""
        names = set()
        for field in ("unit", "units"):
            if field in self.fields:
                names.update(self.fields[field])
        if len(names) == 1:
            value = names.pop()
            if isinstance(value, str):
                return value
        return ""

    def row_order(self, field, descending=False):
        """Display row to source position. Equal keys keep their original order."""
        if field is None:
            return np.arange(len(self.labels))
        if field not in self.fields:
            raise ValueError(f"Unknown metadata field {field!r} for {self.name}")
        sorted_values = self.fields[field].sort_values(
            kind="stable", ascending=not descending, na_position="last"
        )
        return sorted_values.index.to_numpy()

    def color_values(self, field, categorical):
        """Category codes or measurements, always indexed by the original position."""
        if field not in self.fields:
            raise ValueError(f"Unknown metadata field {field!r} for {self.name}")
        values = self.fields[field]
        if categorical:
            return values.factorize()[0]  # -1 is missing
        if values.dtype.kind not in "iuf":
            raise ValueError("Continuous colors need a numeric metadata field")
        return values.to_numpy(dtype=float)

    def group_intervals(self, field):
        """A new field changes the worker input. Visibility and row layout do not."""
        self.groups = None if field is None else IntervalGroups(self.source, field)
        codes = None if self.groups is None else self.groups.codes
        self.read_key = ReadKey(id(self.source), self.kind, field)
        self.read = partial(interval_window, self.source, codes=codes)

    def _epoch(self, t):
        """Row of the support epoch that contains t, or None."""
        i = self.support[:, 0].searchsorted(t, side="right") - 1
        if self.groups is not None and i >= 0 and not self.groups.shown[self.groups.codes[i]]:
            return None
        return i if i >= 0 and t <= self.support[i, 1] else None

    def interval_at(self, t):
        """Original bounds of the interval that contains t, or None."""
        i = self._epoch(t) if self.kind == "intervals" else None
        return None if i is None else tuple(self.support[i])

    def sample_at(self, data, t, row):
        """Nearest original sample in this support interval, never across a gap."""
        lo, hi = data.window.bounds
        if not lo <= t <= hi:
            return None
        epoch = self._epoch(t)
        if epoch is None and len(self.support):
            return None
        times = data.times
        i = times.searchsorted(t)
        candidates = [
            j for j in (i - 1, i) if 0 <= j < len(times) and self._epoch(times[j]) == epoch
        ]
        if not candidates:
            return None
        j = min(candidates, key=lambda j: abs(times[j] - t))
        value = data.values[j, row]
        if np.isfinite(value) and (epoch is not None or t == times[j]):
            return times[j], value
        return None

    def neighbor(self, t, forward, row=0):
        """Time of the next or previous interval start or event of a row, or None."""
        if self.kind == "intervals":
            starts = self.groups.starts if self.groups is not None else self.support[:, 0]
            return neighbor(starts, t, forward)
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
            fields = ((key, values.iat[row]) for key, values in self.fields.items())
            return info + _metadata_text(fields)

        ep = self.source
        i = self._epoch(t)
        if i is None:
            return info
        info += f"\n#{ep.index[i]}   {ep.start[i]:.5f} – {ep.end[i]:.5f} s"
        return info + _metadata_text(ep[i].metadata.iloc[0].items())


def _metadata_text(fields):
    text = ""
    for key, value in fields:
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                continue
            value = f"{value:.9g}"
        text += f"\n{key}   {value}"
    return text
