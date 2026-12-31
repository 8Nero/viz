"""Thresholds of traces: lines to drag in the plots, and histograms in the inspector."""

from functools import partial
from time import perf_counter
from typing import NamedTuple

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from .. import code
from ..data.adapters import in_memory
from ..style.overlays import threshold_line
from ..style.scales import within
from ..style.widgets import drag_total

REACH = 4  # pixels from a line within which a press takes it
SAMPLES = 200_000  # values of a column that its histogram counts at most
BARS = 56


class Grip(NamedTuple):
    """The threshold that the pointer holds."""

    view: object
    column: int
    before: float
    y: float  # where its line was at the press


class Thresholds:
    """What the pointer does to the thresholds that `Viewer.set_threshold` gives."""

    def __init__(self, ui):
        self.ui = ui
        self.viewer = ui.viewer
        self._grip = None
        self._values = {}  # sorted samples of a column, by its view and position

    @property
    def busy(self):
        return self._grip is not None

    def forget(self):
        """Count again, after values changed in place."""
        self._values.clear()

    # A line in a plot.

    def _aim(self, view):
        """The column whose line is next to the pointer, or None."""
        if view not in self.viewer.time_panels:
            return None
        y, found = imgui.get_io().mouse_pos.y, []
        for column, value in view.thresholds.items():
            line = view.threshold_y(column, value)
            if line is not None and abs(line - y) <= REACH:
                found.append((abs(line - y), column))
        return min(found)[1] if found else None

    def press(self, view):
        """Take the line under the pointer. Return whether there is one."""
        column = self._aim(view)
        if column is None:
            return False
        value = view.thresholds[column]
        self._grip = Grip(view, column, value, view.threshold_y(column, value))
        return True

    def drag(self):
        """Move the line that is held, within the row that it belongs to."""
        if self._grip is None:
            return
        grip, total = self._grip, drag_total()
        row = grip.view.threshold_row(grip.column)
        if row is None:  # hidden meanwhile
            self._grip = None
            return
        if total is not None:
            y = min(row.bottom, max(row.top, grip.y + total.y))
            value = row.value(y)
            if total.y:
                value = float(within(value, row.scale.spacing))
                self.viewer._set_threshold(grip.view, grip.column, value)
            self.viewer._focus(grip.view)
        if not imgui.is_mouse_down(0):
            self._grip = None

    def cancel(self):
        """Put a line that is held back to its place. Return whether there was one."""
        grip, self._grip = self._grip, None
        if grip is not None:
            self.viewer._set_threshold(grip.view, grip.column, grip.before)
        return grip is not None

    def draw(self, hovered):
        """Light the line that the pointer holds or would take. Return whether there is one.

        A note tells its value.
        """
        view, column = hovered, None
        if self._grip is not None:
            view, column = self._grip.view, self._grip.column
        elif hovered is not None:
            column = self._aim(hovered)
        if column is None or column not in view.thresholds:
            return False
        value = view.thresholds[column]
        y = view.threshold_y(column, value)
        if y is None:
            return False
        imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ns)
        threshold_line(imgui.get_background_draw_list(), view, y, lit=True)
        text = f"{within(value, view.threshold_row(column).scale.spacing)} {view.value_unit}"
        name = f"{view.track.row_names[column]} " if view.has_rows else ""
        self.ui._note = view, f"{name}threshold {text}".rstrip(), perf_counter() + 0.2
        return True

    # The inspector.

    def _columns(self, view):
        """The columns with a threshold and the selected one, or the only one."""
        if len(view.track.labels) < 2:
            return [0]
        picked = {view.picked} if view.picked_row is not None else set()
        return [i for i in view.order.tolist() if i in view.thresholds.keys() | picked]

    def _samples(self, view, column):
        """Values of a whole column in their order, or none if they would have to be read."""
        key = view.name, column
        if key not in self._values:
            values = np.empty(0)
            if in_memory(source := view.track.source):
                values = np.asarray(source.d)[:: max(1, len(source) // SAMPLES)]
                values = values[:, column] if view.track.is_frame else values
                values = np.sort(values[np.isfinite(values)].astype(float))
            self._values[key] = values
        return self._values[key]

    def inspect(self, inspector, view):
        """A histogram with the threshold of each column, and its number to drag or to type."""
        for column in self._columns(view):
            name = view.track.row_names[column] if view.has_rows else "Threshold"
            self._line(inspector, view, column, name)

    def _line(self, inspector, view, column, name):
        w, value = self.ui.widgets, view.thresholds.get(column)
        below = view.methods.get(column) == "below"
        values = self._samples(view, column)
        role, new = f"threshold{column}", value
        ends = self._ends(view, column, values, value)
        low, high = w.held_ends(role) or ends

        def rounded(number):
            """With as many digits as the pointer can tell apart."""
            return float(within(number, high - low))

        bars = len(values) and values[0] < values[-1]
        if bars:
            inspector.at += 6
        x, y, width = inspector._row(name)
        if bars:
            inspector.at += 28
            counts, _ = np.histogram(np.clip(values, low, high), BARS, (low, high))
            w.rect(x, y + 9, width, 4, self.ui.colors.surface, 0)
            new = w.level(name, role, counts, (low, high), value, x, y, width, below=below)
            new = new if new in (value, None) else rounded(new)
            y += 30
        text = "none"
        if new is not None:
            text = f"{within(new, high - low)} {view.value_unit}".rstrip()
            if len(values):
                side = "left" if below else "right"
                share = values.searchsorted(new, side=side) / len(values)
                share = share if below else 1 - share
                text += f", {100 * share:.0f} % {'below' if below else 'above'}"
        now = (low + high) / 2 if new is None else new
        changed, typed = w.knob(
            "",
            f"{role}number",
            text,
            now,
            lambda held, pixels: rounded(held + pixels * (high - low) / 160),
            x,
            y,
            width,
            own=value is not None,
        )
        new = typed if changed else new
        if new != value:
            self.viewer._set_threshold(view, column, new)
        if new is not None and value is not None:
            self._method(inspector, view, column, below)

    def _method(self, inspector, view, column, below):
        """Which side the intervals are on, and the Python that finds them."""
        w = self.ui.widgets
        x, y, width = inspector._row("Finds")
        side = w.choice(f"method{column}", ("Above", "Below"), below, x, y, width - 30)
        if side is not None:
            value = view.thresholds[column]
            self.viewer._set_threshold(view, column, value, ("above", "below")[side])
        tip = "Copy the Python that finds these intervals"
        if w.icon(icons.ICON_FA_COPY, tip, f"found{column}", inspector.right - 9, y):
            self.ui.copy(partial(code.found, self.viewer, view, column))

    def _ends(self, view, column, values, value):
        """Between which values to look for a threshold. A few extreme ones share a last bar."""
        if len(values) and values[0] < values[-1]:
            low, high = np.quantile(values, (0.001, 0.999)).tolist()
            if low == high:
                low, high = float(values[0]), float(values[-1])
        else:
            row = view.scale.row(view.rows.loaded[view.rows.find(column)])
            low, high = row.center - row.spacing / 2, row.center + row.spacing / 2
        return (low, high) if value is None else (min(low, value), max(high, value))
