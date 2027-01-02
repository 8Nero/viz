"""Change intervals by hand: drag an end, and add, remove or label one."""

from functools import partial
from time import perf_counter
from typing import NamedTuple

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from ..data import edits
from ..data.adapters import in_memory
from ..style.scales import lasting
from ..style.theme import u32
from ..style.widgets import HEIGHT, NAME, drag_total, fit
from .pickers import Item, search

REACH = 6  # pixels from an end within which a press takes it
STRIP = 30  # pixels of the strip with the labels
SNAP = 3  # pixels from a border within which a measured time is meant to end there
CROWD = 50  # intervals under the pointer that are too many to tell their ends apart


class Grip(NamedTuple):
    """The end of an interval that the pointer holds."""

    panel: object  # the plot where the press was
    view: object
    before: object  # the intervals at the press
    index: int
    end: int  # 0 for the start and 1 for the end
    time: float
    together: bool  # whether a neighbor that touches comes along


class Editing:
    """What the pointer and the keys do to the intervals that `Viewer.editing` names."""

    def __init__(self, ui):
        self.ui = ui
        self.viewer = ui.viewer
        self._grip = None
        self._last = {}  # the label that was given last in each view, for the next interval

    @property
    def busy(self):
        return self._grip is not None

    # An end in a plot.

    def away(self, panel):
        """Pixels from the pointer to the end that a press would take, or None."""
        found = self._nearest(panel)
        return None if found is None else found[0]

    def _aim(self, panel):
        """The visible end next to the pointer, as the position of its interval and 0 or 1."""
        found = self._nearest(panel)
        return None if found is None else found[2:]

    def _nearest(self, panel):
        viewer, view = self.viewer, self.viewer._editing
        if view is None or panel not in viewer.time_panels:
            return None
        layer = panel.layers.get(view.name) or panel.tints.get(view.name)
        if layer is None or not layer.enabled or layer.data is None:
            return None
        x, y = imgui.get_io().mouse_pos
        _, top, width, height = panel.subplot.viewport.rect
        t, pixel, track = self.ui._time_at(panel, x), viewer.span / max(1, width), view.track
        first = track.support[:, 1].searchsorted(t - REACH * pixel)
        stop = track.support[:, 0].searchsorted(t + REACH * pixel, side="right")
        if stop - first > CROWD:
            return None
        found = []
        for i in range(first, stop):
            if not track.interval_visible(i):
                continue
            if hasattr(layer, "edges_at"):  # a tint has the height of the plot
                low, high = layer.edges_at(i)
                if not low <= (y - top) / max(1, height) <= high:
                    continue
            ends = track.support[i]
            for end, edge in enumerate(ends):
                away = abs(edge - t)
                if away <= REACH * pixel:
                    # Of two that touch, the one that the pointer is in.
                    outside = not ends[0] <= t <= ends[1]
                    found.append((round(away / pixel), outside, i, end))
        return min(found) if found else None

    def press(self, panel):
        """Take the end under the pointer. Return whether there is one."""
        found = self._aim(panel)
        if found is None:
            return False
        view, (i, end) = self.viewer._editing, found
        time, together = float(view.track.support[i, end]), not imgui.get_io().key_alt
        self._grip = Grip(panel, view, view.track.source, i, end, time, together)
        return True

    def drag(self):
        """Move the end that is held. All plots show it, and one undo takes all of it back."""
        if self._grip is None:
            return
        grip, viewer, total = self._grip, self.viewer, drag_total()
        if total is not None:
            if viewer.playing:
                viewer.pause()  # else the plot moves on under the pointer
            pixel = viewer.span / max(1, grip.panel.subplot.viewport.rect[2])
            t = grip.time + total.x * pixel
            if abs(t - viewer.time) <= REACH * pixel:
                t = viewer.time  # exactly, such as at a frame of a video
            self._move(grip, t)
        if not imgui.is_mouse_down(0):
            self._grip = None
            if grip.view.track.source is not grip.before:
                viewer._changes.remember(grip.view, grip.before)

    def _move(self, grip, t):
        """Start from the intervals at the press, so that a neighbor comes back too."""
        viewer, view = self.viewer, grip.view
        source = edits.dragged(
            grip.before, grip.index, grip.end, t, (viewer.start, viewer.stop), grip.together
        )
        viewer._exchange(view, source, keep=True)
        viewer._select(view, grip.index)
        viewer._focus(view)
        self._grip = grip
        start, stop = map(float, view.track.support[grip.index])
        text = f"{(start, stop)[grip.end]:.3f} s, {lasting(stop - start)} long"
        self.ui._note = grip.panel, text, perf_counter() + 1.4
        viewer._wake(1.5)

    def cancel(self):
        """Put an end that is held back to its place. Return whether there was one."""
        grip, self._grip = self._grip, None
        if grip is None:
            return False
        if grip.view.track.source is not grip.before:
            self.viewer._exchange(grip.view, grip.before, keep=True)
            self.viewer._select(grip.view, grip.index)
        return True

    def forget(self, view):
        """Let go of an end after the intervals of its view are others."""
        if self._grip is not None and self._grip.view is view:
            self._grip = None

    def draw(self, panel):
        """Show which end the pointer holds or would take."""
        viewer, grip = self.viewer, self._grip
        found = self._aim(panel) if grip is None else (grip.index, grip.end)
        if found is None:
            return
        view = viewer._editing if grip is None else grip.view
        imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        panel = panel if grip is None else grip.panel
        left, top, width, height = panel.subplot.viewport.rect
        x = round(panel.x(view.track.support[found], viewer._window))
        if left <= x <= left + width:
            draw, ink = imgui.get_background_draw_list(), u32(self.ui.colors.bright)
            draw.add_rect_filled((x - 1, top), (x + 2, top + height), ink)

    # What the keys and the inspector do.

    @property
    def picked(self):
        """The selected interval of the view under edit, or None."""
        view = self.viewer._editing
        return view.told if view is not None and view is self.viewer.selected else None

    def candidate(self):
        """The intervals that the key begins to edit: those clicked last, or the only ones."""
        viewer = self.viewer
        views = [view for view in viewer.panels if view.track.kind == "intervals"]
        view = viewer.focused
        return view if view in views else views[0] if len(views) == 1 else None

    def toggle(self):
        viewer, view = self.viewer, self.candidate()
        if viewer.editing is not None and view in (None, viewer._editing):
            viewer.editing = None
        elif view is None:
            self.ui.tell("Click the intervals to edit first")
        else:
            viewer.editing = view.name

    def paint(self, number=None):
        """Give the label with this number to what is measured or selected."""
        view = self.viewer._editing
        groups = view.track.groups
        labels = groups.field.labels if groups else ()
        if number is None:
            self.ui.tell("Press the number of a label in the strip above the bar")
        elif number > len(labels):
            what = f"no label {number}" if labels else "no label yet. Give one in the inspector"
            self.ui.tell(f"{view.name} has {what}")
        elif (span := self._span(view)) is not None:
            label = self._last[view.name] = labels[number - 1]
            if self.viewer.range is not None and self._says(view, *span, label):
                span = self.viewer.range  # the few pixels beyond the border were meant
            self._try(self.viewer.paint_interval, *span, label)

    def _says(self, view, start, stop, label):
        """Whether one interval with this label covers the time already."""
        i = view.track.support[:, 0].searchsorted(start + edits.TOUCH, side="right") - 1
        if i < 0 or view.track.support[i, 1] < stop - 2 * edits.TOUCH:
            return False
        groups = view.track.groups
        code = groups.codes[i]
        return code < len(groups.field.labels) and groups.field.labels[code] == label

    def clear(self):
        if (span := self._span(self.viewer._editing)) is not None:
            self._try(self.viewer.clear_intervals, *span)
            self.viewer.range = None

    def _span(self, view):
        """The measured time, or that of the selected interval, or None after telling so."""
        viewer = self.viewer
        if viewer.range is None:
            if self.picked is not None:
                return tuple(map(float, view.track.support[self.picked]))
            self.ui.tell("Measure a time with Shift + drag or click an interval first")
            return None
        # A border that was aimed at is meant exactly.
        pixels = max(1, max(p.subplot.viewport.rect[2] for p in viewer.time_panels))
        borders, reach = view.track.support.ravel(), SNAP * viewer.span / pixels
        span = []
        for t in viewer.range:
            near = borders[np.abs(borders - t) <= reach]
            span.append(float(near[np.abs(near - t).argmin()]) if len(near) else t)
        return tuple(span) if span[0] < span[1] else viewer.range

    def add(self):
        viewer = self.viewer
        if viewer.range is None:
            self.ui.tell("Measure the time of the new interval first, with Shift + drag")
            return
        self._try(viewer.add_interval, *viewer.range, self._last.get(viewer.editing))

    def remove(self):
        if self.picked is None:
            self.ui.tell("Click the interval to delete first")
        else:
            self._try(self.viewer.remove_interval, self.picked)

    def label(self, view, i, label):
        self._last[view.name] = label
        self._try(self.viewer.label_interval, i, label)

    def take(self, view, name, *args):
        """Begin again from other intervals, or from those that a threshold finds."""
        before = view.track.source
        self._try(self.viewer.take_intervals, name, *args)
        if view.track.source is not before:
            self.ui.tell(
                f"Replaced with {name}. {self.ui.shortcuts['undo'].label} takes it back"
            )

    def _others(self, view):
        """The other intervals of the figure, each with its text and the arguments of `take`."""
        for other in self.viewer.panels:
            track = other.track
            if track.kind == "intervals" and other is not view:
                yield other.name, (other.name,)
            # The click waits for the whole recording, which takes too long from a file.
            if not other.thresholds or view.track.groups or not in_memory(track.source):
                continue
            for i, value in sorted(other.thresholds.items()):
                name, args = other.name, ()
                if track.is_frame:
                    if track.source.columns.duplicated(keep=False)[i]:
                        continue  # no label tells it apart
                    name, args = f"{name} {track.row_names[i]}", (track.labels[i],)
                yield f"{name} {other.methods[i]} {value:g}", (other.name, *args)

    def _try(self, call, *args):
        try:
            call(self.viewer.editing, *args)
        except ValueError as reason:
            self.ui.tell(str(reason))

    def save(self):
        """Save the intervals under edit, or those that the key would edit."""
        view = self.viewer._editing or self.candidate()
        if view is None:
            self.ui.tell("Click the intervals to save first")
            return
        self.write(view.name)

    def write(self, name):
        """Save intervals and tell where. Return whether that worked."""
        try:
            self.ui.tell(f"Saved {self.viewer.save(name)}")
        except (OSError, TypeError) as reason:  # such as a field of arrays
            self.ui.tell(f"Could not save {name}. {reason}")
            return False
        return True

    # The strip above the bar.

    @property
    def room(self):
        """The height of the strip, which is there during an edit."""
        return STRIP if self.viewer._editing is not None else 0

    def strip(self, top, width, left):
        """What to do with the measured time or the selected interval, from `left` on."""
        ui, w, view, y = self.ui, self.ui.widgets, self.viewer._editing, top + STRIP / 2
        imgui.set_next_window_pos((0, top))
        imgui.set_next_window_size((width, STRIP))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        flags = imgui.WindowFlags_
        rest = flags.no_move | flags.no_scrollbar | flags.no_scroll_with_mouse | flags.no_nav
        imgui.begin("##editing", None, ui.window_flags | rest)
        imgui.pop_style_var()  # tooltips keep theirs
        w.rect(0, top, width, 1, ui.colors.divider, 0)
        with w.font(bold=True, size=NAME):
            w.text(14, y, fit(view.name, left - 24), ui.colors.bright)
        self._label_keys(view, left, self._actions(view, width, y) - 12, y)
        imgui.end()

    def _actions(self, view, width, y):
        """Buttons up to the right edge. Return where they begin."""
        viewer, ui, w = self.viewer, self.ui, self.ui.widgets
        measured, picked = viewer.range is not None, self.picked is not None
        actions = [
            ("Add", "add", icons.ICON_FA_PLUS, measured),
            ("Clear", "clear", icons.ICON_FA_ERASER, measured or picked),
            ("Delete", "remove", icons.ICON_FA_TRASH, picked),
            ("Undo", "undo", icons.ICON_FA_ROTATE_LEFT, bool(viewer._changes.done)),
            ("Redo", "redo", icons.ICON_FA_ROTATE_RIGHT, bool(viewer._changes.undone)),
            ("Save", "save", icons.ICON_FA_FLOPPY_DISK, view.name in viewer.unsaved),
            ("Done", "edit", icons.ICON_FA_CHECK, True),
        ]
        words = width >= 900
        x = width - 10
        for word, action, glyph, live in reversed(actions):
            size = w.width(word) + 16 if words else 28
            x -= size
            # An idle one still answers, and tells what it lacks.
            if w.button(word if words else glyph, f"{action} edit", x, y, size, idle=not live):
                if action == "edit":
                    viewer.editing = None  # the key can also go on to other intervals
                    break
                ui.run(action)
            tip = "Stop editing" if action == "edit" else ui.shortcuts[action].description
            imgui.set_item_tooltip(f"{tip} ({ui.shortcuts[action].label})")
        return x

    def _label_keys(self, view, x, end, y):
        """Every label with the number that gives it, as far as there is room."""
        w, colors, groups = self.ui.widgets, self.ui.colors, view.track.groups
        labels = groups.field.labels if groups else ()
        swatches = view.primary.group_colors
        given = None if self.picked is None or not groups else groups.codes[self.picked]
        for k in range(len(labels)):
            number, name = str(k + 1) if k < 9 else "", fit(groups.names[k], 130)
            before = w.width(number) + 6 if number else 0
            size = before + 16 * (swatches is not None) + w.width(name, bold=True) + 16
            last = k == len(labels) - 1
            if x + size > end - (0 if last else 40):
                rest = f"+{len(labels) - k}"
                if x + 34 <= end and w.button(rest, "more labels", x, y, 34):
                    self.viewer.inspect(view.name)
                return
            clicked, hot = w.target(groups.names[k], f"give{k}", x, y, size)
            w.face(x, y, size, hot or k == given)
            at = x + 8
            w.text(at, y, number, colors.hint)
            at += before
            if swatches is not None:
                w.rect(at, y - 5, 10, 10, swatches[k], 2)
                at += 16
            ink = colors.bright if hot or k == given else colors.text
            w.text(at, y, name, ink, bold=k == given)
            if clicked:
                self.paint(k + 1)
                return  # the labels can be others now
            x += size + 4

    def inspect(self, inspector, view):
        """Begin to edit these intervals, then change the selected one."""
        viewer, w = self.viewer, self.ui.widgets
        on = viewer._editing is view
        if inspector._switch("Edit", "edit", on):
            viewer.editing = None if on else view.name
        if viewer._editing is view and any(self._others(view)):

            def items():
                for text, args in self._others(view):
                    yield Item(text, partial(self.take, view, *args))

            x, y, width = inspector._row("Replace with")
            inspector._drop(view, "Other intervals", "take", items, x, y, width)
        i = self.picked
        if not on or viewer._editing is not view or i is None:
            return
        groups = view.track.groups
        text = groups.names[groups.codes[i]] if groups else "None"
        x, y, width = inspector._row("Selected")
        opened = self.ui.pickers.opened("give", view.name)
        if w.field(text, "give", x, y, width, opened=opened):
            rect = x, y - HEIGHT / 2, width, HEIGHT
            find = partial(self._labels, view, i)
            self.ui.pickers.list(
                ("give", view.name), view, rect, find, hint="Label or a new one", typed=True
            )

    def _labels(self, view, i, typed):
        """The labels to give to an interval, and the typed text as a new one."""
        groups, give = view.track.groups, partial(self.label, view, i)
        items = [Item("None", partial(give, None), not groups)]
        labels = groups.field.labels if groups else ()
        for code, label in enumerate(labels):
            on = bool(groups.codes[i] == code)
            hint = str(code + 1) if code < 9 else ""
            items.append(Item(groups.names[code], partial(give, label), on, hint))
        found, new = search(items, typed), typed.strip()
        texts = not groups or groups.field.texts or not len(labels)
        if new and texts and new not in [item.text for item in items]:
            found.append(Item(new, partial(give, new), hint="new label"))
        return found
