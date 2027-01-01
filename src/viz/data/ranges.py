"""What the rows of a trace or an image span over the whole session.

A range that followed the windows visited so far would make one window look different after
every way to it. This one depends on the data alone. Rare values far beyond all others, such as
artifacts, are left out.
"""

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import pynapple as nap

from .adapters import ReadKey, in_memory
from .reductions import (
    Abandoned,
    Window,
    finite_mask,
    odd_step,
    read_blocks,
    read_heatmap,
    turn_ends,
)

WHOLE = 1 << 24  # values in memory that are looked at one and all
SAMPLED = 1 << 24  # values to read at the places of a longer recording
PLACES = 200, 24, 8  # in memory, in a file, and in one whose chunks are decoded as a whole
ROWS = 1 << 16  # at each place, or a file with few columns would take long
CELLS = 64  # of an image at each place
KEPT = 1 << 20  # values that tell how all of them are spread


class RowEnds(NamedTuple):
    """What each row of a trace spans, and some of its values."""

    low: np.ndarray
    high: np.ndarray
    # Rows at even steps through what was read, then the lowest and the highest values of all,
    # which `low` and `high` can leave out. What is missing is NaN.
    samples: np.ndarray


@dataclass(frozen=True)
class RangeReader:
    """Snapshot what an image shows and the seconds of a cell, or read all columns of a trace.

    Hiding a column of a trace then needs no other read. The cells of an image have one range.
    """

    frame: nap.TsdFrame
    indices: tuple | None = None
    statistic: str | None = None
    turn: float | None = None
    cell: float | None = None
    shares: bool = False  # whether the highest value counts, however rare it is

    @property
    def read_key(self):
        settings = self.indices, self.statistic, self.turn, self.cell
        return ReadKey(id(self.frame), "range", settings, window=False)

    def read(self, window):
        """The lowest and the highest value of each row, or the ends of a map for an image."""
        if self.statistic is None:
            return _row_ends(self, window)
        return _image_ends(self, window)


def _columns(reader):
    if reader.indices is not None:
        return len(reader.indices)
    return math.prod(reader.frame.shape[1:])


def _intact(read, parts):
    """What could be read of these parts.

    Damage in one of them is told when somebody goes there, and not in every other window.
    """
    for part in parts:
        try:
            yield from read(part)
        except Abandoned:
            raise
        except Exception:  # noqa: BLE001 (the window that needs the piece tells it)
            continue


def _starts(frame, size):
    """First rows of pieces that are spread evenly over the recording."""
    places = PLACES[0] if in_memory(frame) else PLACES[1]
    if getattr(frame.d, "chunks", None):
        places = PLACES[2]
    return np.unique(np.linspace(0, max(0, len(frame) - size), places, dtype=np.intp))


def _slices(reader):
    """Which rows to read: all of a short recording in memory, else some at even distances."""
    frame, columns = reader.frame, _columns(reader)
    if in_memory(frame) and len(frame) * columns <= WHOLE:
        return [slice(0, len(frame))]
    places = len(_starts(frame, 1))
    size = max(1, min(ROWS, SAMPLED // (places * max(1, columns))))
    return [slice(i, min(len(frame), i + size)) for i in _starts(frame, size)]


def _row_ends(reader, window):
    """The lowest and the highest value of each row, infinite ones for a row without any."""
    columns = _columns(reader)
    low, high = np.full(columns, np.inf), np.full(columns, -np.inf)
    most = max(1, min(20_000, (1 << 22) // max(1, columns)))  # rows that tell what is usual
    slices, parts = _slices(reader), []
    step = math.ceil(max(1, sum(rows.stop - rows.start for rows in slices)) / most)
    for first, block in _intact(
        lambda rows: read_blocks(reader.frame, rows, reader.indices, window), slices
    ):
        block = block.reshape(len(block), -1)
        finite = finite_mask(block)
        if finite is None:
            low, high = np.minimum(low, block.min(axis=0)), np.maximum(high, block.max(axis=0))
        else:
            low = np.minimum(low, block.min(axis=0, where=finite, initial=np.inf))
            high = np.maximum(high, block.max(axis=0, where=finite, initial=-np.inf))
        parts.append(block[-first % step :: step])
    if not parts:
        return RowEnds(low, high, np.empty((0, columns)))
    part = np.concatenate(parts).astype(float)
    part[~np.isfinite(part)] = np.nan
    known = np.isfinite(part).any(axis=0)
    ends = np.stack([low, high])
    ends[~np.isfinite(ends)] = np.nan
    samples = np.concatenate([part[:: max(1, math.ceil(part.size / KEPT))], ends])
    if reader.turn:
        # A line that goes around reaches both ends of its numbers.
        end = turn_ends(part, reader.turn)
        around = known & (high - low > reader.turn / 2)
        low, high = np.where(around, end - reader.turn, low), np.where(around, end, high)
        return RowEnds(low, high, samples)
    if known.any():
        usual = np.nanpercentile(part[:, known], (0.5, 99.5), axis=0)
        low[known], high[known] = _without_rare(low[known], high[known], *usual)
    return RowEnds(low, high, samples)


def _without_rare(low, high, first, last):
    """Move two ends closer if they lie far beyond the middle 99% of all values.

    This leaves half as much room again on either side, which is 5 standard deviations of noise.
    Where most values are the same only the rare ones tell anything, so they all count.
    """
    room = (last - first) / 2
    still = room == 0
    return (
        np.where(still, low, np.maximum(low, first - room)),
        np.where(still, high, np.minimum(high, last + room)),
    )


def _image_ends(reader, window):
    """The ends of a map for cells of this length, or None without any value."""
    frame, columns, cell = reader.frame, _columns(reader), reader.cell
    if not len(frame) or not columns:
        return None
    start, stop = float(frame.t[0]), float(frame.t[-1])
    count = max(1, math.ceil((stop - start) / cell))
    whole = in_memory(frame) and max(len(frame), count) * columns <= WHOLE
    if whole:
        windows = [Window((start + stop) / 2, (count + 1) * cell, count + 1)]
    else:
        places = _starts(frame, 1)
        samples = max(1.0, len(frame) / count)  # of each column in a cell
        fit = SAMPLED / (len(places) * columns * samples)
        cells = int(min(CELLS, max(1, fit)))
        windows = [Window(float(frame.t[i]), cells * cell, cells) for i in places]

    def read(part):
        window.check()
        part = replace(part, abandoned=window.abandoned)
        data = read_heatmap(frame, part, reader.indices, reader.statistic, reader.turn)
        yield data.values, data.valid

    found = [*_intact(read, windows)]
    if not found:
        return None
    values, valid = (np.concatenate(arrays) for arrays in zip(*found))
    low = float(values.min(where=valid, initial=np.inf))
    high = float(values.max(where=valid, initial=-np.inf))
    if low > high:
        return None
    if reader.shares:
        return low, high  # the narrow peak of a decoder is rare as well, but it is what matters
    step = odd_step(values.size // 100_000, columns)
    usual = np.percentile(values.ravel()[::step][valid.ravel()[::step]], (0.5, 99.5))
    return tuple(map(float, _without_rare(low, high, *usual)))
