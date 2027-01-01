"""Which rows of an input the values of their fields leave on show, whatever the rows are."""

import math

import numpy as np

EVERYTHING = -math.inf, math.inf
# A difference of two times is not exact to the last digit, and pynapple cuts a microsecond
# off an interval that touches the next one.
SLACK = 1.5e-6


def wanted(field, low=None, high=None, labels=None):
    """What to keep of a field: two ends, the codes of labels, or None for all of it."""
    if labels is not None:
        if low is not None or high is not None:
            raise ValueError("Filter by labels or by a range, not by both")
        if isinstance(labels, str) or not field.plain:
            raise ValueError(f"Pass a list of labels that {field.name!r} has")
        return frozenset(map(field.code_for, labels))
    if low is None and high is None:
        return None
    if not field.numeric:
        raise ValueError(f"{field.name!r} has no numbers. Pass labels=[...]")
    low, high = (end if q is None else float(q) for q, end in zip((low, high), EVERYTHING))
    if not low <= high:
        raise ValueError("The lowest value must not be above the highest")
    return low, high


def passes(field, kept):
    """Which positions have a value that is kept."""
    if isinstance(kept, frozenset):
        return np.isin(field.groups[0], list(kept))
    low, high = kept
    if field.lasting:
        low, high = low - SLACK, high + SLACK
    values = field.values.to_numpy(float)
    return (values >= low) & (values <= high)  # a missing one never does


def carried(old, new, kept):
    """What to keep of a field whose rows were replaced. None for all of it.

    A label that only the new one has is on show, because nobody has hidden it.
    """
    if not isinstance(kept, frozenset):
        return kept
    hidden = {new.code_of(old, code) for code in range(len(old.groups[1])) if code not in kept}
    every = frozenset(range(len(new.groups[1])))
    return every - hidden if every & hidden else None


class Filters:
    """What is kept of each field, and the rows that these choose from.

    Intervals have only the first, because they are hidden in every plot and never by hand. The
    rows are source positions in the order of the view. Those that were hidden by hand or
    by a probe are not among them, so that they stay hidden when a filter goes.
    """

    def __init__(self, track):
        self.chosen = {}  # by the name of the field
        self._track = track
        self._rows = None

    def rows(self, shown):
        """Those on show or only left out by a filter."""
        return self._rows if self.chosen else shown

    def choose(self, name, kept, shown):
        """Set the filter of one field, or with None let go of it. Return the rows to show.

        Without a name all filters go.
        """
        rows = self.rows(shown)
        self.keep(name, kept)
        return self.among(rows)

    def keep(self, name, kept):
        """Set the filter of one field, or with None let go of it, or without a name of all."""
        chosen = {} if name is None else {k: v for k, v in self.chosen.items() if k != name}
        if kept is not None:
            chosen[name] = kept
        self.chosen = chosen

    def among(self, rows):
        """Choose from these rows from now on. Return those to show."""
        self._rows, found = rows, self.passing()
        return tuple(i for i in rows if found[i])

    def settle(self, new, shown):
        """Follow rows that were chosen by hand. A filter that one of them fails is over."""
        if not self.chosen or new == shown:
            return
        self.chosen = {
            name: kept
            for name, kept in self.chosen.items()
            if new and passes(self._track.field(name), kept)[list(new)].all()
        }
        found, now = self.passing(), set(new)
        rows = tuple(i for i in self._rows if i in now or not found[i])
        if tuple(i for i in rows if i in now) != new:  # others, or in another order
            rows = *new, *(i for i in rows if i not in now)
        self._rows = rows

    def passing(self, but=None):
        """Which source positions pass all filters, or all but that of one field."""
        track = self._track
        count = len(track.support if track.kind == "intervals" else track.labels)
        found = np.ones(count, bool)
        for name, kept in self.chosen.items():
            if name != but:
                found &= passes(track.field(name), kept)
        return found

    def labels(self, name):
        """Which labels of a field its filter leaves, one value per code."""
        field, kept = self._track.field(name), self.chosen.get(name)
        codes, names = field.groups
        shown = np.ones(len(names), bool)
        if isinstance(kept, frozenset):
            shown = np.isin(np.arange(len(names)), list(kept))
        elif kept is not None:
            shown[codes[~passes(field, kept)]] = False
        return shown
