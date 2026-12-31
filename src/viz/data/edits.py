"""New interval sets with one change by hand: an interval added, removed, moved or labeled.

The sets stay as they are, so that an undo can bring them back. Pynapple needs intervals that
neither overlap nor share an end, and those that touch lie a microsecond apart.
"""

import numpy as np
import pynapple as nap

TOUCH = 1e-6  # seconds between two intervals that touch
SHORTEST = 1e-4  # seconds that a drag leaves of an interval


def _metadata(track):
    """What is known about each interval, also the fields that a set without any has lost."""
    known = track.source.metadata.reset_index(drop=True)
    for name, field in track.fields.items():
        if name not in known and not field.own:
            known[name] = None
    return known


def _made(starts, ends, known):
    return nap.IntervalSet(starts, ends, metadata=known if len(known.columns) else None)


def _labeled(known, name, i, label):
    """Set one label. The others keep their type, unless one of them is missing."""
    if name not in known:
        known[name] = None
    kind, values = known[name].dtype, known[name].astype(object)
    values[i] = label
    known[name] = values if values.isna().any() else values.infer_objects()
    if kind != object and not values.isna().any():
        known[name] = values.astype(kind)


def added(track, start, stop, name=None, label=None):
    """The set with another interval, and its position. Neighbors cut off what they cover."""
    starts, ends = track.support.T
    near = (ends > start - TOUCH) & (starts < stop + TOUCH)
    before, after = near & (starts <= start), near & (ends >= stop)
    if (near & ~before & ~after).any():
        raise ValueError("There is an interval within this time already")
    start = max(start, ends[before].max(initial=-np.inf) + TOUCH)
    stop = min(stop, starts[after].min(initial=np.inf) - TOUCH)
    if stop - start < TOUCH:
        raise ValueError("This time belongs to an interval already")
    i = int(starts.searchsorted(start))
    count = len(starts)
    known = _metadata(track).reindex([*range(i), count, *range(i, count)])
    known = known.reset_index(drop=True)
    if label is not None:
        _labeled(known, name, i, label)
    return _made(np.insert(starts, i, start), np.insert(ends, i, stop), known), i


def removed(track, i):
    known = _metadata(track).drop(index=i).reset_index(drop=True)
    return _made(*np.delete(track.support, i, axis=0).T, known)


def labeled(track, i, name, label):
    known = _metadata(track)
    _labeled(known, name, i, label)
    return _made(*track.support.T, known)


def moved(track, i, start, stop):
    """The set with other ends of one interval, which must stay between its neighbors."""
    starts, ends = track.support.T.copy()
    low = ends[i - 1] if i else -np.inf
    high = starts[i + 1] if i + 1 < len(starts) else np.inf
    if not low < start < stop < high:
        raise ValueError(
            f"The interval from {start:g} to {stop:g} s must end after its start and "
            "leave its neighbors alone"
        )
    starts[i], ends[i] = start, stop
    return _made(starts, ends, _metadata(track))


def dragged(source, i, end, t, bounds, together=True):
    """The set with the start (end=0) or the end (end=1) of an interval as close to t as fits.

    `together` moves the end of a neighbor that touches it as well.
    """
    starts, ends = source.values.T.copy()
    j = i + 1 if end else i - 1
    beside = 0 <= j < len(starts)
    low, high = bounds
    if beside:
        near = starts[j] if end else ends[j]
        far = ends[j] if end else starts[j]
        both = together and abs(near - (ends[i] if end else starts[i])) < 2 * TOUCH
        limit = far - SHORTEST if end else far + SHORTEST
        if not both:
            limit = near - TOUCH if end else near + TOUCH
        low, high = (low, min(high, limit)) if end else (max(low, limit), high)
    low, high = (starts[i] + SHORTEST, high) if end else (low, ends[i] - SHORTEST)
    if low > high:
        return source  # too short to give anything
    t = min(high, max(low, t))
    if end:
        ends[i] = t
        if beside and both:
            starts[j] = t + TOUCH
    else:
        starts[i] = t
        if beside and both:
            ends[j] = t - TOUCH
    return _made(starts, ends, source.metadata.reset_index(drop=True))
