"""Where the timestamps of each input lie along the whole session."""

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_bipartite_matching

from .adapters import neighbor, runs
from .video import Video

PAUSE = 10  # frame intervals without a frame that count as a gap in a movie
TOUCHING = 1.5e-6  # seconds between two intervals that meet
CACHED = 512  # widths and units to remember


def crowd(times, start, stop, columns):
    """How many of the sorted times lie in each column. The last one includes the stop."""
    cuts = times.searchsorted(np.linspace(start, stop, columns + 1))
    cuts[-1] = times.searchsorted(stop, side="right")
    return np.diff(cuts)


def _filmed(times):
    """Runs of frames, from the first to the last one of each. A single frame has no length."""
    steps = np.diff(times)
    # Frames can share a time, even most of them if a camera reports them in batches.
    usual = np.median(steps[steps > 0]) if steps.any() else 0.0
    pauses = np.flatnonzero(steps > PAUSE * usual)
    return times[np.column_stack([np.r_[0, pauses + 1], np.r_[pauses, len(steps)]])]


class Timestamps:
    """What the session row of one track or video counts, draws and points at.

    A group that keeps its spikes in a file is not `ready` until `read` has run once, on the
    worker of the loader. Only its kind, count and spans are known before.
    Rows and positions are those of the source. What is drawn lies in the `view`, which is a
    part of the session once the timeline is zoomed in. Edges to step to come from all of it.
    """

    def __init__(self, source, start, stop):
        self.start, self.stop = self.view = start, stop
        self._cache = {}
        self._filter = None, None  # the mask and the label codes behind the cached intervals
        self._times = self._units = None
        if isinstance(source, Video):
            self.kind, self.count = "samples", len(source.t)
            self.spans, self._times = _filmed(source.t), source.t
            return
        self.track, data = source, source.source
        self.kind = "samples" if source.kind == "trace" else source.kind
        # What the row tells at its end. The samples of a Tsd are too many to tell anything.
        self.count = None if self.kind == "samples" else len(data)
        if source.is_frame:
            self.count = len(source.labels)
        self.spans = source.support
        if not len(self.spans) and source.bounds is not None:
            self.spans = np.array([source.bounds])  # one timestamp alone has no support
        self._times = source.times  # None for intervals and for a group that is still in a file

    @property
    def ready(self):
        return self.kind == "intervals" or self._times is not None

    def read(self):
        """Keep the timestamps of a group in a file, in order of time and by unit."""
        group = self.track.source
        events = group.to_tsd(np.arange(len(group)))
        if not np.isfinite(events.t).all():
            raise ValueError("One of them is NaN or infinite")
        units = events.d.astype(np.min_scalar_type(len(group)))  # small integers sort fast
        ends = np.cumsum(np.bincount(units, minlength=len(group)))
        self._units = np.split(events.t[units.argsort(kind="stable")], ends[:-1])
        self._times = events.t  # last, because now it is ready

    def look(self, start, stop):
        """Draw another part of the session."""
        if (start, stop) != self.view:
            self.view = start, stop
            # What does not depend on it has a name alone as its key.
            self._cache = {k: v for k, v in self._cache.items() if isinstance(k, str)}

    def _within(self, bounds):
        """The slice of sorted (start, end) rows that touch the view."""
        low, high = self.view
        first = bounds[:, 1].searchsorted(low)
        return slice(first, max(first, bounds[:, 0].searchsorted(high, side="right")))

    def times_in_view(self, row=None):
        times, (low, high) = self.times(row), self.view
        return times[times.searchsorted(low) : times.searchsorted(high, side="right")]

    def times(self, row=None):
        """All timestamps in order, or those of one unit."""
        if row is None:
            return self._times
        if self._units is not None:
            return self._units[row]
        return self.track.source[self.track.labels[row]].t

    def _cached(self, key, call, *args):
        if key not in self._cache:
            if len(self._cache) == CACHED:
                self._cache.clear()
            self._cache[key] = call(*args)
        return self._cache[key]

    def columns(self, n, row=None):
        """Counts of n columns, of all units or one, and the highest or 1 to divide by."""
        return self._cached((n, row), self._columns, n, row)

    def _columns(self, n, row):
        counts = crowd(self.times(row), *self.view, n)
        return counts, max(1, int(counts.max()))

    def few(self, n, row=None, room=3):
        """Whether n columns, `room` for each, are enough to draw every timestamp by itself."""
        counts, top = self.columns(n, row)
        return top <= 2 and counts.sum() * room < n

    def rates(self, n):
        """Samples per second in n columns, and 0 in those that no epoch touches."""
        return self._cached(("rates", n), self._rates, n)

    def _rates(self, n):
        times, spans, rates = self._times, self.spans, np.zeros(n)
        if not len(times) or not len(spans):
            return rates
        edges = np.linspace(*self.view, n + 1)
        for first, stop in runs(spans[self._within(spans)], *self.view, n):
            rates[first:stop] = 1.0
        # The steps between the samples around a column tell its rate. Their number in it would
        # go up and down where it holds only a few. Those of another epoch are left out.
        epoch = np.maximum(spans[:, 0].searchsorted(edges[1:]) - 1, 0)
        start, end = spans[epoch].T
        first = np.maximum(
            times.searchsorted(edges[:-1], side="right") - 1, times.searchsorted(start)
        )
        last = np.minimum(
            times.searchsorted(edges[1:]), times.searchsorted(end, side="right") - 1
        )
        found = last > first
        steps, taken = (last - first)[found], times[last[found]] - times[first[found]]
        # Samples that share one time have no rate, nor has one alone in its epoch.
        slow = np.full(n, 1 / (self.stop - self.start))
        slow[found] = np.divide(steps, taken, out=slow[found], where=taken > 0)
        return rates * slow

    def edge(self, t, forward):
        """The start or end of an epoch or visible interval that comes next, or before t.

        With it comes the position of the interval, or None for an epoch. Where two intervals
        meet, it is that of the later one.
        """
        if self.kind == "intervals":
            self._shown()  # first, because it notices a change of the filter
        times, rows = self._cached("edges", self._edges)
        found = neighbor(times, t, forward)
        if found is None:
            return None
        return found, None if rows is None else int(rows[times.searchsorted(found)])

    def _edges(self):
        intervals = self.kind == "intervals"
        rows, bounds = self._shown()[:2] if intervals else (None, self.spans)
        times = np.clip(bounds.T.ravel(), self.start, self.stop)
        order = np.argsort(times, kind="stable")  # all starts come before the ends
        # Pynapple ends an interval 1 µs before one that follows at once. That is one place.
        start = order < len(bounds)
        joined = np.diff(times[order], append=np.inf) < TOUCHING
        order = order[~(joined & ~start & np.append(start[1:], False))]
        return times[order], np.tile(rows, 2)[order] if intervals else None

    def nearest(self, t, reach):
        """Position and time of the event or visible interval next to t, or None.

        Only what lies in the view counts. Within an interval the time is t itself, except close
        to its start.
        """
        low, high = self.view
        if self.kind == "events" and not self.track.is_group:
            times = self._times
            i = times.searchsorted(t)
            near = [j for j in (i, i - 1) if 0 <= j < len(times) and low <= times[j] <= high]
            found = min(near, key=lambda j: abs(times[j] - t), default=None)
            if found is None or abs(times[found] - t) > reach:
                return None
            time = times[found]
            return int(times.searchsorted(time)), float(time)  # the first of equal ones
        if self.kind != "intervals":
            return None
        rows, bounds, _ = self._shown()
        # Where two meet, the later one begins.
        i = bounds[:, 1].searchsorted(t, side="right")
        near = [j for j in (i, i - 1) if 0 <= j < len(rows)]
        near = [j for j in near if bounds[j, 0] <= high and bounds[j, 1] >= low]
        found = min(
            near, key=lambda j: max(bounds[j, 0] - t, t - bounds[j, 1], 0), default=None
        )
        if found is None:
            return None
        start, end = bounds[found]
        if not start - reach <= t <= end + reach:
            return None
        close = abs(t - start) <= reach and start >= low
        return int(rows[found]), float(start if close else min(t, end))

    def _shown(self):
        """Positions, bounds and label codes of the intervals that are not filtered out."""
        groups = self.track.groups
        codes = None if groups is None else groups.codes
        chosen = self.track.visible, codes
        if any(a is not b for a, b in zip(chosen, self._filter)):
            self._filter = chosen
            self._cache.clear()
        return self._cached("shown", self._select, *chosen)

    def _select(self, visible, codes):
        bounds = self.track.support
        rows = np.arange(len(bounds)) if visible is None else np.flatnonzero(visible)
        codes = np.zeros(len(rows), dtype=int) if codes is None else codes[rows]
        return rows, bounds[rows], codes

    def interval_blocks(self, n):
        """What to draw on n pixels: (start, end) rows that do not overlap and their positions.

        Each block has the position of an interval to take the color from. One of two pixels or
        more is a block of its own. The others fill the pixels they touch, also at the ends of
        a longer one. There the label with the most time wins, but every label gets a pixel
        somewhere if there are enough.
        """
        shown = self._shown()  # first, because it notices a change of the filter
        return self._cached(n, self._blocks, n, *shown)

    def _blocks(self, n, rows, bounds, codes):
        low, high = self.view
        pixel, seen = (high - low) / n, self._within(bounds)
        rows, codes, bounds = rows[seen], codes[seen], np.clip(bounds[seen], low, high)
        # One of two pixels or more covers a whole one, so nothing can hide it.
        short = bounds[:, 1] - bounds[:, 0] < 2 * pixel
        own = np.bincount(codes[~short], minlength=codes.max(initial=0) + 1)
        columns, best = _share(bounds[short] - low, codes[short], pixel, n, own)
        edges = np.linspace(low, high, n + 1)
        filled = np.zeros(n, dtype=bool)
        filled[columns] = True
        long = bounds[~short]
        first, last = _pixels(long - low, pixel, n)
        start = np.where(filled[first], edges[first + 1], long[:, 0])
        end = np.where(filled[last], edges[last], long[:, 1])
        return (
            np.column_stack([np.r_[start, edges[columns]], np.r_[end, edges[columns + 1]]]),
            np.r_[rows[~short], rows[short][best]],
        )


def _pixels(bounds, pixel, n):
    """The first and the last pixel that each interval touches."""
    start, end = bounds.T / pixel
    # An interval that ends where a pixel begins does not touch it, whatever the last digit.
    first = np.clip(start + 1e-6, 0, n - 1).astype(int)
    return first, np.clip(np.ceil(end - 1e-6) - 1, first, n - 1).astype(int)


def _share(bounds, codes, pixel, n, own):
    """The occupied pixels, and for each the longest interval of the label that has it.

    The bounds are shorter than two pixels, and own counts the blocks a label has anyway.
    """
    if not len(bounds):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    first, last = _pixels(bounds, pixel, n)
    # Cut the intervals at the pixels. Less than two of them touch three at most.
    columns = first[:, None] + np.arange(3)
    pieces, part = np.nonzero(columns <= last[:, None])
    columns = columns[pieces, part]
    start, end = bounds[pieces].T
    taken = np.minimum(end, (columns + 1) * pixel) - np.maximum(start, columns * pixel)
    # Add up each label in each pixel, with its longest piece first.
    key = columns * len(own) + codes[pieces]
    order = np.lexsort((-taken, key))
    heads = np.flatnonzero(np.diff(key[order], prepend=-1))
    total = np.add.reduceat(taken[order], heads)
    longest = pieces[order[heads]]
    columns, labels = np.divmod(key[order[heads]], len(own))
    order = np.lexsort((-total, columns))
    winners = order[np.flatnonzero(np.diff(columns[order], prepend=-1))]
    places = columns[winners].searchsorted(columns)
    held = own + np.bincount(labels[winners], minlength=len(own))
    if not held[labels].all():
        # Reserve a pixel for as many labels as possible. A greedy choice would miss some.
        homeless = own[labels] == 0
        # Before version 1.15, SciPy matches only graphs with 32-bit positions.
        pairs = [q[homeless].astype(np.int32) for q in (labels, places)]
        graph = csr_array((np.ones(len(pairs[0])), pairs), shape=(len(own), len(winners)))
        seats = maximum_bipartite_matching(graph, perm_type="column")
        seated = np.flatnonzero(homeless & (seats[labels] == places))
        winners[places[seated]] = seated
    return columns[winners], longest[winners]
