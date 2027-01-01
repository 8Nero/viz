"""What the arrow in the head of a column offers: a filter, the colors and the scale."""

import math
from dataclasses import replace
from functools import partial

import numpy as np
from imgui_bundle import imgui

from ..data.filters import EVERYTHING, passes
from ..style.coloring import ONE
from ..style.scales import counted, grouped, number, within
from .pickers import Item, Popup, search

BARS = 28  # of a histogram of lengths or of a field
SWITCH = 28  # height of a line with a switch


def bars_of(values):
    """Counts of numbers, the ends of their axis and whether it is logarithmic.

    None if there is nothing to tell apart. A few very high ones share the last bar.
    """
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    low, high = float(values.min()), float(np.quantile(values, 0.97))
    least = max(1e-3 * abs(low), 1e-12)
    if values.max() - low <= least:
        return None
    high = max(high, low + least)
    log = low > 0 and high > 8 * low
    if log:
        values, low, high = np.log10(values), math.log10(low), math.log10(high)
    return np.histogram(np.clip(values, low, high), BARS, (low, high))[0], (low, high), log


def filtered(widgets, text, role, bars, now, x, y, width):
    """A histogram whose handles leave out what is beyond them. Return the new ends.

    `now` has the present ones, infinite where nothing is left out. None takes the filter back.
    """
    counts, ends, log = bars

    def place(value):
        value = (math.log10(value) if value > 0 else -math.inf) if log else value
        return min(ends[1], max(ends[0], value))

    def rounded(value):
        """With as many digits as the pointer can tell apart."""
        return float(f"{10**value:.3g}" if log else within(value, ends[1] - ends[0]))

    limits = tuple(map(place, now))
    widgets.rect(x, y + 9, width, 4, widgets.colors.surface, 0)
    new, _ = widgets.histogram(text, role, counts, ends, limits, x, y, width)
    if new is None or new == limits:
        return new and now
    # What was not dragged stays exactly as it is. An end stands for everything beyond it,
    # such as a few very high ones.
    return tuple(
        old if value == limit else beyond if value == end else rounded(value)
        for old, limit, value, end, beyond in zip(now, limits, new, ends, EVERYTHING)
    )


def told(field, kept):
    """What a filter leaves in the plot, in words."""
    if isinstance(kept, frozenset):
        names = field.groups[1]
        if len(kept) <= 3:
            return ", ".join(names[code] for code in sorted(kept)) or "None"
        return f"{len(kept)} of {counted(len(names), 'label')}"
    low, high = (number(value) for value in kept)
    if kept[0] == -math.inf:
        text = f"up to {high}"
    else:
        text = f"from {low}" if kept[1] == math.inf else f"{low} to {high}"
    return f"{text} {field.unit}".rstrip()


class Head:
    """What can be done with one field of the channels or units of a view."""

    def __init__(self, ui, view, name):
        self.ui, self.viewer, self.view = ui, ui.viewer, view
        self.name, self.field = name, view.fields[name]
        self.key = "head", view.name, name

    @staticmethod
    def offered(view, name):
        """Whether there is anything to choose for this column."""
        field = view.fields.get(name)
        if not view.has_rows or view.count < 2 or field is None:
            return False
        return field.plain and field.kind != "id" and not field.constant

    def open(self, rect):
        """A list of its labels, or a histogram of its numbers."""
        foot = SWITCH * len(self._switches()) + 10
        pickers = self.ui.pickers
        if not self.field.labeling:
            pickers.ask(_Numbers(self, rect, foot))
            return
        pickers.list(
            self.key,
            self.view,
            rect,
            lambda text: search(list(self._labels()), text),
            hint=f"Search {self.name}",
            several=True,
            foot=self._label_foot,
            foot_height=foot + 30,
        )

    def keep(self, kept):
        self.viewer._filter(self.view, self.name, kept)

    # A filter of labels.

    def _shown(self):
        """The codes of the labels that the filter leaves in the plot."""
        kept = self.view.filters.chosen.get(self.name)
        if isinstance(kept, frozenset):
            return kept
        codes = self.field.groups[0]
        return frozenset((codes if kept is None else codes[passes(self.field, kept)]).tolist())

    def _labels(self):
        codes, names = self.field.groups
        shown, counts = self._shown(), np.bincount(codes, minlength=len(names))
        for code, name in enumerate(names):
            if counts[code]:
                toggle = partial(self._toggle, code)
                yield Item(name, toggle, code in shown, grouped(int(counts[code])))

    def _toggle(self, code):
        """Take a label out or back in. With Alt keep only this one, or bring all back."""
        shown, every = self._shown(), frozenset(self.field.groups[0].tolist())
        if imgui.get_io().key_alt:
            new = every if shown == {code} else frozenset([code])
        else:
            new = shown ^ {code}
        self.keep(None if new == every else new)

    def _label_foot(self, x, y, width):
        w, shown = self.ui.widgets, self._shown()
        every = frozenset(self.field.groups[0].tolist())
        whole = shown == every
        tip, role = ("Hide all", "none") if whole else ("Show all", "all")
        if w.eye(whole, tip, role, x + 17, y + 17):
            self.keep(frozenset() if whole else None)
        text = f"{len(shown)} of {counted(len(every), 'label')}"
        w.text(x + width - 14, y + 17, text, self.ui.colors.hint, right=True)
        self.draw_switches(x, y + 30, width)

    # What else the column can do.

    def _switches(self):
        """What is on or off: its text, its role, whether it is on and what a click does."""
        view, name, switches = self.view, self.name, []
        if name in self.ui.pickers.sources(view):
            by = view.follows(view.look, view.chosen)
            usual = view.follows(view.look, replace(view.chosen, by=None))
            new = ONE if by == name else name
            rule = replace(view.chosen, by=None if new == usual else new)
            change = partial(self.viewer._set_rule, view, rule)
            switches.append(("Color by it", "color by", by == name, change))
        if view.track.is_group and self.field.measured:
            sorts = view.sort_field == name
            on = sorts and view.axis is not None
            down = view.descending if sorts else None
            change = partial(view.sort_by, name, down, not on)
            switches.append(("Place rows on its scale", "on scale", on, change))
        return switches

    def draw_switches(self, x, y, width):
        w = self.ui.widgets
        w.line(x + 1, y, width - 2)
        y += 5 + SWITCH / 2
        for text, role, on, change in self._switches():
            if w.switch(text, role, on, x + 15, y, width - 30):
                change()
                self.viewer._wake()
            y += SWITCH


class _Numbers(Popup):
    """A filter of numbers, by the handles of a histogram or typed."""

    width = 236

    def __init__(self, head, rect, foot):
        super().__init__(head.ui, head.key, head.view, rect)
        self._head = head
        self._bars = bars_of(head.field.values.to_numpy(float))
        self._filter = 88 if self._bars else 0
        self.height = self._filter + foot

    def draw(self, x, y):
        if self._bars:
            self._ends(x + 14, y, self.width - 28)
        self._head.draw_switches(x, y + self._filter, self.width)

    def _ends(self, x, y, width):
        head, w = self._head, self.ui.widgets
        field, kept = head.field, self.view.filters.chosen.get(head.name)
        now = kept or EVERYTHING
        new = filtered(w, "Filter", "filter", self._bars, now, x, y + 30, width)
        if new != now:
            head.keep(None if new in (None, EVERYTHING) else new)
            now = new or EVERYTHING
        whole = float(field.low), float(field.high)
        limits = tuple(end if math.isinf(value) else value for value, end in zip(now, whole))
        names, own = ("From", "To"), now != EVERYTHING
        changed, typed = w.knobs("end", limits, x, y + 68, width, names=names, own=own)
        if changed:
            if typed is not None:  # an end that nobody touched stays open
                typed = tuple(
                    old if value == limit else value
                    for old, limit, value in zip(now, limits, typed)
                )
            head.keep(None if typed in (None, EVERYTHING) else typed)
