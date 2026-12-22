"""Windowed Pynapple reads. No graphical objects or playback state."""

import math
from dataclasses import dataclass
from functools import cached_property, partial

import numpy as np
import pynapple as nap

from .reductions import Window, read_heatmap, read_trace, support_breaks, values_for
from .scales import duration, number


@dataclass(frozen=True)
class ReadKey:
    """Identify a selection shared by placements, independently of display style."""

    source: int
    kind: str
    settings: object = None
    fixed: bool = False  # a reference epoch is independent of the moving window


@dataclass(frozen=True)
class FrameReader:
    """Snapshot the selected columns and reduction independently of display order."""

    frame: nap.TsdFrame
    indices: tuple | None
    statistic: str | None

    @property
    def read_key(self):
        kind = "heatmap" if self.statistic else "trace"
        return ReadKey(id(self.frame), kind, (self.indices, self.statistic))

    def read(self, window):
        if self.statistic is None:
            return read_trace(self.frame, window, self.indices)
        return read_heatmap(self.frame, window, self.indices, self.statistic)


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
        indices = {name: i for i, name in enumerate(parts)}
        edges = []
        for pair in connections:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Each connection needs a pair of body part names")
            a, b = pair
            if a not in indices or b not in indices or a == b:
                raise ValueError(f"Expected two distinct pose parts, got {pair!r}")
            edges.append((indices[a], indices[b]))
        self.edges = np.asarray(edges, dtype=np.intp).reshape(-1, 2)

    def read(self, index, shape):
        """Discard bad points and only their incident edges before packing vertices."""
        height, width = shape
        xy = values_for(self.frame, index, self.indices)[self.pairs]
        valid = ((xy >= 0) & (xy < (width, height))).all(axis=1)
        edges = self.edges[valid[self.edges].all(axis=1)]
        # A NaN breaks the line between independent pairs, even at branch points.
        lines = np.full((len(edges), 3, 2), np.nan, dtype=np.float32)
        lines[:, :2] = xy[edges]
        return xy[valid], lines.reshape(-1, 2)


class StateReader:
    """One pair of original TsdFrame columns, independent of trace order and bins."""

    def __init__(self, track, x, y, *, trail=None, reference=None):
        frame = track.source
        if not isinstance(frame, nap.TsdFrame):
            raise TypeError("Trajectory view needs a TsdFrame")
        indices = track.column_indices((x, y))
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
        values = values_for(self.frame, rows, sorted(self.indices))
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
        breaks = support_breaks(self.frame.t[rows], self.support)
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
    xy: np.ndarray

    def row_times(self, row, bounds=None):
        """Select an original row, optionally clipped to the visible part of the slice."""
        times, rows = self.times, self.xy[:, 1]
        if bounds is not None:
            lo, hi = bounds
            visible = slice(times.searchsorted(lo), times.searchsorted(hi, side="right"))
            times, rows = times[visible], rows[visible]
        return times[rows == -row]


def spike_window(group, window, indices=None):
    """Use group.index for the rows and keep every visible event, including duplicates."""
    if isinstance(group, nap.Ts):
        times = group.t[group.get_slice(*window.bounds)]
        y = 0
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
    xy = np.empty((len(times), 2), dtype=np.float32)
    xy[:, 0] = times - window.center
    xy[:, 1] = y
    return Events(window, times, xy)


@dataclass(frozen=True)
class Bands:
    """Keep exact matches separate from pixel coverage and potential labels."""

    ids: np.ndarray
    bounds: np.ndarray
    paint: np.ndarray
    labels: np.ndarray
    window: Window
    codes: np.ndarray | None = None
    paint_codes: np.ndarray | None = None
    first: int = 0  # source position of the first visible interval, independent of its ID
    samples: np.ndarray | None = None

    def active(self, offset):
        """Position of the original interval at a local time, even in dense coverage."""
        i = self.bounds[:, 0].searchsorted(offset, side="right") - 1
        return i if i >= 0 and offset <= self.bounds[i, 1] else None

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


def interval_window(epochs, window, *, codes=None):
    # A long epoch can cover the entire viewport with neither endpoint inside it.
    lo, hi = window.bounds
    first = epochs.end.searchsorted(lo, side="left")
    stop = epochs.start.searchsorted(hi, side="right")
    bounds = np.clip(epochs.values[first:stop], lo, hi) - window.center
    pixel = window.pixel
    widths = bounds[:, 1] - bounds[:, 0]
    tiny = widths < pixel
    if codes is not None:
        codes = codes[first:stop]
    paint, paint_codes = bounds, codes
    samples = None
    if tiny.any():
        coverage, groups, representatives = _tiny_runs(
            bounds[tiny], None if codes is None else codes[tiny], window
        )
        samples = np.r_[np.flatnonzero(~tiny), np.flatnonzero(tiny)[representatives]]
        paint = np.concatenate((bounds[~tiny], coverage))
        if codes is not None:
            paint_codes = np.concatenate((codes[~tiny], groups))
    labels = np.flatnonzero(widths >= 2 * pixel)
    return Bands(
        epochs.index[first:stop],
        bounds,
        paint,
        labels,
        window,
        codes,
        paint_codes,
        first,
        samples,
    )


class Categories:
    """One stable code and an unambiguous name per distinct metadata value."""

    def __init__(self, epochs, field):
        if field not in epochs.metadata_columns:
            raise ValueError(f"Unknown interval metadata field {field!r}")
        self.field = field
        try:
            self.codes, self.values = epochs.get_info(field).factorize(use_na_sentinel=False)
        except TypeError as exc:
            raise ValueError("Choose a scalar metadata field") from exc
        # A literal "Missing" and a null (or 1 and "1") can share their text.
        missing = "Missing (null)" if "Missing" in self.values else "Missing"
        names, used = [], set()
        for code, is_null in enumerate(self.values.isna()):
            name = missing if is_null else str(self.values[code])
            while name in used:
                name += f" · {code}"
            names.append(name)
            used.add(name)
        self.names = tuple(names)


class IntervalGroups(Categories):
    """Filtering and navigation share the same original positions."""

    def __init__(self, epochs, field):
        super().__init__(epochs, field)
        self.shown = np.ones(len(self.names), dtype=bool)
        self.positions = np.arange(len(self.names))
        self.n_visible = len(self.names)
        self.separate = False
        self._all_starts = self.starts = epochs.start

    def code_for(self, category):
        """Resolve a Python value or display name. None selects all categories."""
        if category is None:
            return None
        if category in self.values:
            return self.values.get_loc(category)
        return self.names.index(str(category))

    def set_visible(self, code, visible):
        """Keep row positions and jump times in sync with the category filter."""
        if code is None:
            self.shown[:] = visible
        else:
            self.shown[code] = visible
        self.positions = np.cumsum(self.shown) - 1
        self.n_visible = int(self.shown.sum())
        self.starts = self._all_starts[self.shown[self.codes]]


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


def _display_fields(obj):
    """Offer numeric, boolean and text metadata in row and interval menus."""
    for key, series in obj.metadata.items():
        if series.dtype.kind in "biuf" or all(isinstance(v, str) for v in series.dropna()):
            yield key, series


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
            self.labels = obj.columns if self.is_frame else [self.name]
            self.read = partial(read_trace, obj)
        elif self.is_group or isinstance(obj, nap.Ts):
            self.kind = "events"
            self.labels = obj.index if self.is_group else [self.name]
            self.read = partial(spike_window, obj)
        elif isinstance(obj, nap.IntervalSet):
            self.kind = "intervals"
            self.labels = [self.name]
            self.read = partial(interval_window, obj)
            self._interval_fields = tuple(key for key, _ in _display_fields(obj))
        else:
            raise TypeError(
                f"{name} must be a Tsd, TsdFrame, Ts, TsGroup, IntervalSet or Video"
            )
        if not len(self.labels):
            raise ValueError(f"{name} needs a channel or unit")
        self.state_columns = ()
        if self.is_frame:
            # Menu entries use source positions so labels need not be text or comparable.
            duplicate = obj.columns.duplicated(keep=False)
            self.state_columns = np.flatnonzero(~duplicate).tolist()
            # Format once. Even distinct labels such as 5 and "5" can look alike.
            names = obj.columns.map(str)
            ambiguous = duplicate | names.duplicated(keep=False)
            self.column_names = tuple(
                f"{name}  ·  column {i}" if ambiguous[i] else name
                for i, name in enumerate(names)
            )
        # Aliases and multiple placements of a source use the same window read.
        self.read_key = ReadKey(id(obj), self.kind)
        self.groups = None
        if self.kind == "intervals":
            labels = [k for k in self._interval_fields if k in ("category", "label")]
            if len(labels) == 1:
                self.group_intervals(labels[0])
        # Metadata and reader output stay in source order, including silent units.
        self.fields = {}
        self.category_codes = {}  # shared probe categories override local first-seen order
        if self.is_frame or self.is_group:
            for key, series in _display_fields(obj):
                self.fields[key] = series.reset_index(drop=True)
        support = obj if self.kind == "intervals" else obj.time_support
        self.support = support.values  # one (start, end) row per epoch
        self.bounds = None
        if len(support):
            self.bounds = support.start[0], support.end[-1]
        elif isinstance(obj, (nap.Ts, nap.Tsd, nap.TsdFrame)) and len(obj):
            # A single timestamp has no duration and hence no IntervalSet row.
            self.bounds = obj.t[0], obj.t[-1]

    def column_indices(self, labels):
        """Resolve original frame labels before any sorting, selection or reduction."""
        if not self.is_frame:
            raise TypeError("Column selection needs a TsdFrame")
        if labels is None:
            return tuple(range(len(self.labels)))
        if np.isscalar(labels):
            labels = (labels,)
        try:
            indices = tuple(self.labels.get_loc(label) for label in labels)
        except KeyError as exc:
            raise ValueError(f"Unknown column {exc.args[0]!r} for {self.name}") from exc
        if (
            not indices
            or not all(np.isscalar(i) for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Choose distinct, unambiguous column labels")
        return tuple(map(int, indices))

    def frame_reader(self, indices, statistic=None):
        """Share reads for equivalent subsets, including an explicitly selected full frame."""
        if not self.is_frame:
            raise TypeError("Image view needs a TsdFrame")
        if indices is not None:
            indices = tuple(sorted(indices)) if len(indices) < len(self.labels) else None
        if indices is None and statistic is None:
            return self
        return FrameReader(self.source, indices, statistic)

    def row_reader(self, indices):
        """Use the default reader whenever every source row is selected."""
        if self.is_group:
            if len(indices) == len(self.labels):
                return self
            return EventReader(self.source, indices)
        return self.frame_reader(indices)

    @cached_property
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

    def _field(self, field):
        if field not in self.fields:
            raise ValueError(f"Unknown metadata field {field!r} for {self.name}")
        return self.fields[field]

    @cached_property
    def numeric_fields(self):
        """Include geometry fields added when the track is bound to a probe."""
        return {key for key, values in self.fields.items() if values.dtype.kind in "iuf"}

    def row_order(self, field, descending=False, columns=None):
        """Display row to source position. Equal keys keep their original order."""
        if field is None:
            return (
                np.arange(len(self.labels))
                if columns is None
                else np.asarray(columns, dtype=np.intp)
            )
        values = self._field(field)
        if columns is not None and len(columns) < len(self.labels):
            values = values.iloc[sorted(columns)]
        sorted_values = values.sort_values(
            kind="stable", ascending=not descending, na_position="last"
        )
        return sorted_values.index.to_numpy()

    def color_values(self, field, categorical):
        """Category codes or measurements, always indexed by the original position."""
        values = self._field(field)
        if categorical:
            if field in self.category_codes:
                return self.category_codes[field]
            return values.factorize()[0]  # -1 is missing
        if field not in self.numeric_fields:
            raise ValueError("Continuous colors need a numeric metadata field")
        return values.to_numpy(dtype=float)

    @property
    def interval_fields(self):
        """Include a mixed-type field while it is selected through the Python API."""
        fields = self._interval_fields
        if self.groups and self.groups.field not in fields:
            return (*fields, self.groups.field)
        return fields

    def group_intervals(self, field):
        """A new field changes the worker input. Visibility does not."""
        self.groups = None if field is None else IntervalGroups(self.source, field)
        codes = None if self.groups is None else self.groups.codes
        self.read_key = ReadKey(id(self.source), self.kind, field)
        self.read = partial(interval_window, self.source, codes=codes)

    @property
    def has_visible_categories(self):
        return self.groups is None or len(self.groups.starts) > 0

    def interval_visible(self, row):
        """Apply the category filter at an original interval position."""
        return self.groups is None or self.groups.shown[self.groups.codes[row]]

    def _epoch(self, t):
        """Row of the support epoch that contains t, or None."""
        i = self.support[:, 0].searchsorted(t, side="right") - 1
        return i if i >= 0 and t <= self.support[i, 1] and self.interval_visible(i) else None

    def interval_at(self, t):
        """Original bounds of the interval that contains t, or None."""
        i = self._epoch(t) if self.kind == "intervals" else None
        return None if i is None else tuple(self.support[i])

    def interval_details(self, i):
        """Describe the original, unclipped interval at a source position."""
        if i is None:
            return None
        start, end = self.support[i]
        ep = self.source
        info = f"#{ep.index[i]}   {start:.5f} – {end:.5f} s   ·   {duration(end - start)}"
        # A row of the table would turn whole numbers next to decimals into decimals.
        fields = ((key, values.iat[0]) for key, values in ep[i].metadata.items())
        return info + _metadata_text(fields)

    def _nearest(self, times, t, reach):
        """Nearest index in this support interval, never across a gap."""
        epoch = self._epoch(t)
        if epoch is None and len(self.support):
            return None
        i = times.searchsorted(t)
        candidates = [
            j for j in (i - 1, i) if 0 <= j < len(times) and self._epoch(times[j]) == epoch
        ]
        if not candidates:
            return None
        j = min(candidates, key=lambda j: abs(times[j] - t))
        # A single time has no support of its own, so accept it from a few pixels away.
        return j if epoch is not None or abs(times[j] - t) <= reach else None

    def sample_at(self, data, t, row):
        lo, hi = data.window.bounds
        if not lo <= t <= hi:
            return None
        j = self._nearest(data.times, t, 6 * data.window.pixel)
        if j is None:
            return None
        value = data.values[j, row]
        if np.isfinite(value):
            return data.times[j], value
        return None

    def _event_times(self, row):
        if self.is_group:
            return self.source[self.labels[row]].t
        return self.source.t

    def event_at(self, data, t, row, bounds, reach=0.0):
        """Inspect the loaded slice without opening a lazy group on the render thread."""
        lo, hi = bounds
        start, stop = data.window.bounds
        if not (lo <= t <= hi and start <= t <= stop):
            return None
        times = data.row_times(row, bounds)
        index = self._nearest(times, t, reach)
        return times[index] if index is not None else None

    def neighbor(self, t, forward, row=0):
        """Time of the next or previous visible interval start or event."""
        if self.kind == "intervals":
            starts = self.groups.starts if self.groups is not None else self.support[:, 0]
            return neighbor(starts, t, forward)
        if self.kind == "events":
            return neighbor(self._event_times(row), t, forward)
        return None

    def describe(self, t, row, reading=None):
        """Hover details, with the original boundaries even for clipped epochs."""
        label = self.column_names[row] if self.is_frame else str(self.labels[row])
        heading = self.name if label == self.name else f"{self.name} {label}"
        if reading is None:
            reading = f"{t:.5f} s"
        info = f"{heading}  ·  {reading}"
        if self.kind == "intervals":
            details = self.interval_details(self._epoch(t))
            return info if details is None else f"{info}\n{details}"

        # A common frame unit is already reflected in the value label, which
        # can be overridden. Retain per-channel metadata for mixed units.
        fields = (
            (key, values.iat[row])
            for key, values in self.fields.items()
            if not (self.is_frame and key in ("unit", "units") and self.unit)
        )
        return info + _metadata_text(fields)


def _metadata_text(fields):
    text = ""
    for key, value in fields:
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                continue
            value = number(value, digits=9)  # it can be a time
        text += f"\n{key}   {value}"
    return text
