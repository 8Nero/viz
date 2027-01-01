"""The range of traces in the inspector: where their values lie and which of them fill a row."""

import math
from typing import NamedTuple

import numpy as np

from ..style.scales import within

BARS = 56
COUNTED = 200_000  # values that one histogram counts at most


class Spread(NamedTuple):
    """The values of one row or of all, as the histogram shows them."""

    middle: float  # the value in the middle of a row
    half: float  # from there to its upper end
    counts: np.ndarray | None  # None as long as no value is known
    ends: tuple


class Ranges:
    """The histogram of a trace, with its range as handles and its threshold as a line."""

    def __init__(self, ui):
        self.ui = ui
        self.viewer = ui.viewer
        self._last = None, None, None  # the samples of the last histogram, its settings, counts

    @staticmethod
    def column(view):
        """The column that the histogram is about, or None for all rows."""
        if len(view.track.labels) < 2:
            return 0
        return None if view.picked_row is None else view.picked

    def inspect(self, inspector, view):
        """One range for all rows or one for each, the values, and the numbers of the range."""
        w, viewer, scale = self.ui.widgets, self.viewer, view.scale
        several, column = len(view.track.labels) > 1, self.column(view)
        word = "Range"
        if several:
            x, y, width = inspector._row(word)
            each = w.choice(
                "scale", ("Shared", "Each row"), int(scale.independent), x, y, width
            )
            if each is not None:
                viewer.set_scale(view.name, ("shared", "independent")[each])
                return
            word = "" if column is None else view.track.row_names[column]
        line = None if column is None else view.thresholds.get(column)
        spread = self._spread(view, column, line)
        if spread is not None and spread.counts is not None:
            inspector.at += 6
            x, y, width = inspector._row(word)
            inspector.at += 28
            middle, half, counts, ends = spread
            limits = middle - half, middle + half
            w.rect(x, y + 9, width, 4, self.ui.colors.surface, 0)
            new, value = w.histogram(
                word or "Values",
                "spread",
                counts,
                ends,
                limits,
                x,
                y,
                width,
                middle=middle if several else None,
                lined=column is not None,
                line=line,
                below=view.methods.get(column) == "below",
            )
            size = ends[1] - ends[0]
            if value != line:
                value = None if value is None else float(within(value, size))
                viewer._set_threshold(view, column, value)
            if new is None:
                view.free_range()
            elif new != limits and several:
                self._widen(view, (new[1] - new[0]) / 2, half)
            elif new != limits:
                # An end that was not dragged stays exactly as it is.
                pairs = zip(new, limits)
                new = [a if a == b else float(within(a, size)) for a, b in pairs]
                viewer.set_scale(view.name, limits=new)
            y += 30
        else:
            x, y, width = inspector._row(word)
        self._numbers(view, several, x, y, width)

    def _widen(self, view, half, before):
        """Let the rows of a stack reach so far from their middle instead of `before`."""
        scale = view.scale
        if scale.independent:
            view.set_gain(scale.gain * before / half)
        elif scale.centered:
            # No two limits suit all rows. A gain on the range they have now does the same.
            self.viewer.set_scale(view.name, locked=True, gain=scale.span / 2 / half)
        else:
            limits = scale.center - half, scale.center + half
            self.viewer.set_scale(view.name, limits=limits)

    def _numbers(self, view, several, x, y, width):
        """The ends of a trace, the range that rows share, or the gain on their own ranges."""
        w, scale = self.ui.widgets, view.scale
        half, own = scale.spacing / 2, scale.locked or scale.gain != 1
        known = scale.known  # before a value has loaded, a range can only be typed
        if several and scale.independent:
            changed, new = w.knob(
                "",
                "gain",
                f"{scale.gain:.3g}×",
                scale.gain,
                lambda held, pixels: held * math.exp(pixels / 80),
                x,
                y,
                width,
                own=own,
                about="Gain on the range of each row",
            )
            if changed and new is not None and new > 0:
                view.set_gain(new)
        elif several:
            middle = "" if abs(scale.center) < 1e-3 * half else f"{within(scale.center, half)} "
            text = f"{middle}±{within(half, 2 * half)} {view.value_unit}".rstrip()
            changed, new = w.knob(
                "",
                "range",
                text if known else "auto",
                half,
                lambda held, pixels: held * math.exp(-pixels / 90) if known else held,
                x,
                y,
                width,
                own=own,
            )
            if changed and new is not None and new > 0:
                self._widen(view, new, half)
        else:
            ends = scale.center - half, scale.center + half
            changed, new = w.knobs("range", ends, x, y, width, own=own, known=known)
            if changed and new is not None:
                self.viewer.set_scale(view.name, limits=new)
        if changed and new is None:
            view.free_range()

    def _spread(self, view, column, line):
        """The values of a column, or those of all rows on show around the middle of each.

        Rows that each have their range count in halves of it. None before a range is known.
        """
        scale, rows = view.scale, view.rows
        if not scale.known and not scale.independent:
            return None
        samples = getattr(view.primary.usual, "samples", None)
        if column is not None:
            row = scale.row(rows.loaded[rows.find(column)])
            columns, shifts, sizes = [column], np.zeros(1), np.ones(1)
            middle, half = row.center, row.spacing / 2
        elif scale.independent or scale.centered:
            own = [scale.row(i) for i in rows.loaded]
            columns, shifts = rows.source, np.array([row.center for row in own])
            sizes = np.ones(len(own))
            middle, half = 0.0, scale.spacing / 2
            if scale.independent:
                sizes = np.array([row.span / 2 or 1.0 for row in own])
                half = 1 / scale.gain
        else:
            columns, shifts, sizes = rows.source, np.zeros(1), np.ones(1)
            middle, half = scale.center, scale.spacing / 2
        if samples is None or not len(samples) or not len(columns):
            return Spread(middle, half, None, ())
        key = tuple(columns), shifts.tobytes(), sizes.tobytes()
        if self._last[0] is not samples or self._last[1] != key:
            # The last two rows are the extremes, which have to stay.
            step = math.ceil(len(samples) * len(columns) / COUNTED)
            values = np.concatenate([samples[:-2:step], samples[-2:]])[:, columns]
            values = (values - shifts) / sizes
            values = values[np.isfinite(values)]
            self._last = samples, key, (values, _reach(values), {})
        values, reach, counted = self._last[2]
        if reach is None:
            return Spread(middle, half, None, ())
        marks = middle - half, middle + half, *([] if line is None else [line])
        # The ends stay in place during a drag.
        ends = self.ui.widgets.held_ends("spread") or (
            min(reach[0], *marks),
            max(reach[1], *marks),
        )
        if ends not in counted:
            counted.clear()
            counted[ends], _ = np.histogram(np.clip(values, *ends), BARS, ends)
        return Spread(middle, half, counted[ends], ends)


def _reach(values):
    """Between which values to look for a range, or None if they are all the same.

    This goes beyond the automatic range, which leaves rare values out. Only a few that lie
    still farther away, such as artifacts, share a last bar.
    """
    if not len(values):
        return None
    low, high = float(values.min()), float(values.max())
    first, last = np.percentile(values, (0.5, 99.5)).tolist()
    room = 1.5 * (last - first)
    if room:
        low, high = max(low, first - room), min(high, last + room)
    return (low, high) if low < high else None
