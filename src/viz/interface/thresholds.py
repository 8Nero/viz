"""Thresholds of traces: their numbers in the inspector and a drag of their lines in a plot."""

from functools import partial
from time import perf_counter
from typing import NamedTuple

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from .. import code
from ..style.scales import within
from ..style.widgets import drag_total

REACH = 4  # pixels from a line within which a press takes it
SIDES = "above", "below"


class Grip(NamedTuple):
    """The line that the pointer holds."""

    panel: object
    column: int
    value: float  # at the press


class Thresholds:
    """Move and take away what `Viewer.set_threshold` gives."""

    def __init__(self, ui):
        self.ui = ui
        self.viewer = ui.viewer
        self._grip = None

    # A line in a plot.

    @property
    def busy(self):
        return self._grip is not None

    def near(self, panel):
        """The column whose line a press would take, in a tuple, or None."""
        if not self.ui.shown or not panel.thresholds:
            return None
        found, pointer = [], imgui.get_io().mouse_pos.y
        for column, value in panel.thresholds.items():
            y = panel.threshold_y(column, value)
            if y is not None and abs(y - pointer) <= REACH:
                found.append((abs(y - pointer), column))
        return min(found)[1:] if found else None

    def press(self, panel):
        """Take the line under the pointer. Return whether there is one."""
        if (found := self.near(panel)) is None:
            return False
        self._grip = Grip(panel, *found, panel.thresholds[found[0]])
        return True

    def drag(self):
        """Move the line that is held, as far as its row goes."""
        if self._grip is None:
            return
        (panel, column, value), total = self._grip, drag_total()
        row = panel.threshold_row(column) if column in panel.thresholds else None
        if row is None or not imgui.is_mouse_down(0):
            self._grip = None
        if row is None or total is None:
            return
        scale, per_pixel = row.scale, row.scale.spacing / row.height
        y = scale.screen_y(value, row.middle, row.height) + total.y
        y = min(row.bottom, max(row.top, y))
        new = float(within(scale.center + (row.middle - y) * per_pixel, scale.spacing))
        if new != panel.thresholds[column]:
            self.viewer._set_threshold(panel, column, new)
        text = f"{within(new, scale.spacing)} {panel.value_unit}".rstrip()
        if share := self._share(panel, column):
            text += f", {share}"
        self.ui._note = panel, text, perf_counter() + 1.4
        self.viewer._wake(1.5)

    def cancel(self):
        """Put a line that is held back to its place. Return whether there was one."""
        grip, self._grip = self._grip, None
        if grip is None:
            return False
        if grip.column in grip.panel.thresholds:
            self.viewer._set_threshold(grip.panel, grip.column, grip.value)
        return True

    # The inspector.

    def _share(self, view, column):
        """How much of the recording lies on the side that counts, or nothing if unknown."""
        side = view.methods[column]
        samples = getattr(view.primary.usual, "samples", None)
        if samples is None:
            return ""
        values, threshold = samples[:-2, column], view.thresholds[column]
        known = np.count_nonzero(np.isfinite(values))
        found = values < threshold if side == "below" else values > threshold
        return f"{100 * np.count_nonzero(found) / known:.0f} % {side}" if known else ""

    def inspect(self, inspector, view):
        """The number of each threshold, and that of the histogram also without one."""
        shown = self.ui.ranges.column(view)
        for column in view.order.tolist():
            if column == shown or column in view.thresholds:
                name = "Threshold" if column == shown else view.track.row_names[column]
                self._line(inspector, view, column, name)

    def _line(self, inspector, view, column, name):
        """A number to drag or to type, the side that counts, and the Python that finds it."""
        w, value = self.ui.widgets, view.thresholds.get(column)
        scale = view.scale.row(view.rows.loaded[view.rows.find(column)])
        x, y, width = inspector._row(name)
        text, room = "none", width
        if value is not None:
            text, room = (
                f"{within(value, scale.spacing)} {view.value_unit}".rstrip(),
                width - 113,
            )
        changed, new = w.knob(
            "",
            f"threshold{column}",
            text,
            scale.center if value is None else value,
            lambda held, pixels: float(
                within(held + pixels * scale.spacing / 160, scale.spacing)
            ),
            x,
            y,
            room,
            own=value is not None,
        )
        if changed and new != value:
            self.viewer._set_threshold(view, column, new)
        if value is None or column not in view.thresholds:
            return
        side = view.methods[column]
        words = self._share(view, column) or side
        if w.button(words, f"method{column}", x + room + 5, y, 82):
            other = SIDES[side == "above"]
            self.viewer._set_threshold(view, column, view.thresholds[column], other)
        imgui.set_item_tooltip(f"Find what is {SIDES[side == 'above']} the line instead")
        tip = "Copy the Python that finds these intervals"
        if w.icon(icons.ICON_FA_COPY, tip, f"found{column}", inspector.right - 9, y):
            self.ui.copy(partial(code.found, self.viewer, view, column))
