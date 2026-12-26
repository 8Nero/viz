"""Which source row and which loaded column each displayed row stands for."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Rows:
    """The rows on show from the top. Three things are numbered in different ways.

    A frame has the columns a, b and c, and its view shows c above a:

        row on show     0  1
        its label       c  a
        source          2  0    position in the input, for labels, colors and what is picked
        loaded          1  0    column of the data, since a reader returns [a, c]

    Readers keep the order of the source, so that views in another order share the read.
    Events are different, because each one carries the source position of its unit. `places`
    leads from there to a height in rows from the top, or is None if units lie as given.
    """

    source: np.ndarray
    loaded: np.ndarray
    places: np.ndarray | None = None

    def find(self, position):
        """The row that shows a source position, or None if it is left out."""
        rows = np.flatnonzero(self.source == position)
        return int(rows[0]) if len(rows) else None


def arrange(source, count):
    """Show these source positions of an input with so many rows, the first one on top."""
    if len(source) == count:
        return Rows(source, source)
    return Rows(source, np.searchsorted(np.sort(source), source))


def arrange_units(source, count, axis=None, values=None):
    """The same for units, which can also lie at the value that each has on a scale."""
    rows = arrange(source, count)
    if axis is None and np.array_equal(source, np.arange(count)):
        return rows
    places = np.full(count, -1.0)
    places[source] = np.arange(len(source))
    if axis is not None:
        shown = values[source]
        known = np.isfinite(shown)
        # Units without a value stay in sight below the scale.
        heights = np.full(len(source), axis.margin / 2)
        heights[known] = axis.fraction(shown[known])
        places[source] = len(source) * (1 - heights) - 0.5
    return Rows(source, rows.loaded, places)
