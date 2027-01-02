"""New interval sets with one change by hand: an interval added, removed, moved or labeled.

The sets stay as they are, so that an undo can bring them back. Pynapple needs intervals that
neither overlap nor share an end, and those that touch lie a microsecond apart.
"""

import numpy as np
import pynapple as nap
from pandas.api.types import is_bool, is_bool_dtype, is_number, is_numeric_dtype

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


def _as(values, kind):
    """The values with this type, or as they are if it has no room for one of them."""
    try:
        cast = values.astype(kind)
    except (TypeError, ValueError, OverflowError):
        return values
    # Beside text a number becomes text, but no number may turn into another one.
    same = cast.notna() if not is_numeric_dtype(kind) else cast == values
    return cast if same.all() else values


def _check(track, name, label):
    """Refuse a label beside others of another kind, such as a word beside numbers."""
    if label is None or name not in track.source.metadata:
        return
    others = track.source.metadata[name]
    if is_bool_dtype(others.dtype):
        fits, kind = is_bool(label), "true or false"
    else:
        fits = is_number(label) or not is_numeric_dtype(others.dtype) or others.isna().all()
        kind = "numbers"
    if not fits:
        raise ValueError(f"The labels in {name!r} are {kind}, so {label!r} cannot be one")


def _labeled(known, name, i, label):
    """Set one label. The others keep their type if it has room for the new one."""
    if name not in known:
        known[name] = None
    kind, values = known[name].dtype, known[name].astype(object)
    values[i] = label
    if not values.isna().any():
        values = _as(values.infer_objects(), kind)
    known[name] = values


def _typed(known, track):
    """Whole numbers turn into fractions beside a missing value. Take that back without one."""
    for name, kind in track.source.metadata.dtypes.items():
        if known[name].dtype != kind and not known[name].isna().any():
            known[name] = _as(known[name], kind)
    return known


def painted(track, start, stop, name=None, label=None, clear=False):
    """The set with one label from start to stop, whatever was there, and its position.

    An interval that goes beyond is cut, and one that goes beyond on both sides becomes two. A
    neighbor that touches and has the same label joins in and hands on what else is known about
    it, as does an interval that is only labeled anew. To `clear` leaves nothing there.
    """
    if stop - start < SHORTEST:
        raise ValueError(f"The time from {start:g} to {stop:g} s is too short")
    _check(track, name, label)
    starts, ends = track.support.T
    known = _metadata(track)
    over = (ends > start + TOUCH) & (starts < stop - TOUCH)
    if clear and not over.any():
        return track.source, None
    # Too little to see or to take hold of would stay beside a border that was aimed at.
    slim = over & (np.abs(starts - start) < SHORTEST), over & (np.abs(ends - stop) < SHORTEST)
    start = min(start, starts[slim[0]].min(initial=np.inf))
    stop = max(stop, ends[slim[1]].max(initial=-np.inf))
    same = slim[0] & slim[1]
    before, after = over & (starts < start), over & (ends > stop)
    beside = np.zeros(len(starts), bool)
    if not clear and label is not None and name in known:
        alike = (known[name].astype(object) == label).to_numpy(bool)
        low = alike & (np.abs(ends - start) < SHORTEST) | alike & before
        high = alike & (np.abs(starts - stop) < SHORTEST) | alike & after
        start = starts[low].min(initial=start)
        stop = ends[high].max(initial=stop)
        beside = low | high
        before, after = before & ~alike, after & ~alike
    rest = ~over & ~beside
    if not clear:
        start = max(start, ends[rest & (starts < start)].max(initial=-np.inf) + TOUCH)
        stop = min(stop, starts[rest & (ends > stop)].min(initial=np.inf) - TOUCH)
    parts = [(starts[rest], ends[rest], np.flatnonzero(rest))]
    parts.append((starts[before], np.full(before.sum(), start - TOUCH), np.flatnonzero(before)))
    parts.append((np.full(after.sum(), stop + TOUCH), ends[after], np.flatnonzero(after)))
    if not clear:
        heir = np.flatnonzero(beside if beside.any() else same)[:1]
        parts.append(([start], [stop], heir if len(heir) else [len(starts)]))
    starts, ends, rows = map(np.concatenate, zip(*parts))
    order = np.argsort(starts, kind="stable")
    known = known.reindex(rows[order]).reset_index(drop=True)
    i = None if clear else int(np.flatnonzero(order == len(order) - 1)[0])
    if i is not None and name is not None:
        _labeled(known, name, i, label)
    return _made(starts[order], ends[order], _typed(known, track)), i


def added(track, start, stop, name=None, label=None):
    """The set with another interval, and its position. Neighbors cut off what they cover."""
    _check(track, name, label)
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
    known = _typed(known, track)
    return _made(np.insert(starts, i, start), np.insert(ends, i, stop), known), i


def removed(track, i):
    known = _metadata(track).drop(index=i).reset_index(drop=True)
    return _made(*np.delete(track.support, i, axis=0).T, known)


def labeled(track, i, name, label):
    _check(track, name, label)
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
