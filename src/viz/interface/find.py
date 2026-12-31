"""One list over the dimmed plots to find views, rows, intervals, times and actions."""

import math
from bisect import insort
from functools import partial

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from ..style.scales import grouped
from ..style.widgets import COMMAND, FONT_SIZE, NAME, fit, text_width
from .pickers import Item, Lines, with_numbers

WIDTH, HEAD = 460, 44  # of the list, and height of the line to type in
MOST = 40  # rows and intervals that one search lists
LINES = 13  # that it shows without scrolling


class Find(Lines):
    """With nothing typed it tells every key and what the pointer does."""

    row = 28  # height of one line

    def __init__(self, controls):
        super().__init__(controls)
        self.viewer = controls.viewer
        self.opened = False
        self._new = False  # whether this is the first draw, with the key that opened it
        self._text = ""
        self._items = []
        self._known = {}  # what a search in the rows of a view looks through

    def open(self):
        self.ui.moving.cancel()
        self.ui.drop_drag()
        self.ui.pickers.close()
        self.opened = self._new = True
        self._search("")

    def close(self):
        self.opened = False

    def forget(self, view):
        """Look again through the rows of a view, which are others now."""
        self._known.pop(view.name, None)
        if self.opened:
            self._search(self._text)

    def _search(self, text):
        self._text = text
        words = text.lower().split()
        self._items = list(self._found(text, words) if words else self._keys_and_gestures())
        self.restart(arrows=bool(words))

    # What there is to find.

    def _found(self, text, words):
        yield from self._time(text)
        views = self.viewer.views.values()
        for view in views:
            if all(word in f"{view.name} {view.type_name}".lower() for word in words):
                hidden = "" if self.viewer._shown(view) else ", hidden"
                yield Item(view.name, partial(self._show, view), hint=view.type_name + hidden)
        left, more = MOST, 0
        for view in views:
            rows, joined = self._matches(view, words)
            yield from self._rows(view, rows[:left], joined)
            more += len(rows[left:])
            left -= len(rows[:left])
        if more:
            yield Item(f"{grouped(more)} more rows. Type more of a name or a label")
        for name, key, action in (*self._actions(), *self._for_views()):
            if all(word in name.lower() for word in words):
                yield Item(name, action, hint=key)

    def _time(self, text):
        viewer = self.viewer
        try:
            typed = float(text.strip().lower().removesuffix("s").replace(",", "."))
        except ValueError:
            return
        if math.isfinite(typed):
            t = min(viewer.stop, max(viewer.start, typed))
            end = "end" if t < typed else "start"
            hint = "time" if t == typed else f"{end} of the data"
            yield Item(f"Go to {t:.15g} s", partial(viewer.jump, t), hint=hint)

    def _matches(self, view, words):
        """Source positions of the rows with every word, those that a word names first.

        Digits mean a label such as 12 and not a text with them, such as the region CA1, unless
        a text has them after the word before, such as layer 5. The words come back so joined.
        """
        intervals = _has_intervals(view)
        # A path is made of samples and has no rows to select.
        if not (intervals or view.has_rows) or view.look == "path":
            return np.empty(0, np.intp), words
        if view.name not in self._known:
            self._known[view.name] = _texts(view)
        ids, fields = self._known[view.name]
        texts = ids, *(labels for labels, _ in fields)
        words = with_numbers(words, lambda text: any(_has(t, text).any() for t in texts))
        title = f"{view.name} {view.noun}".lower()
        found, named = np.ones(len(ids), dtype=bool), np.zeros(len(ids), dtype=bool)
        if intervals and view.track.visible is not None:
            found &= view.track.visible
        for word in words:
            named |= ids == word
            if word.isdigit():
                found &= _has(ids, word)
            elif word not in title:
                has = _has(ids, word)
                for labels, codes in fields:
                    has |= _has(labels, word)[codes]
                found &= has
        rows = np.flatnonzero(found & named), np.flatnonzero(found & ~named)
        return np.concatenate(rows), words

    def _rows(self, view, rows, words):
        # An image colors values and not rows.
        table = view.paint.table if len(rows) and view.look != "image" else None
        for i in rows.tolist():
            if _has_intervals(view):
                track, start = view.track, float(view.track.support[i, 0])
                hint = f"{start:.2f} s"
                if track.groups:
                    hint = f"{track.groups.names[track.groups.codes[i]]}, {hint}"
            else:
                start = None
                hint = self._field(view, i, words) or view.noun
                if not view.shows(i):
                    hint += ", hidden"
            colors = () if table is None else (table[i],)
            choose = partial(self._select, view, i, start)
            yield Item(f"{view.name} {view.row_name(i)}", choose, hint=hint, colors=colors)

    def _field(self, view, i, words):
        """The field that has a word which the name of the row does not, or None."""
        name = f"{view.name} {view.noun} {view.row_name(i)}".lower()
        words = [word for word in words if not word.isdigit() and word not in name]
        for key, field in view.fields.items():
            if words and field.texts and any(word in field.text(i).lower() for word in words):
                return f"{key} {field.text(i)}"
        return None

    def _actions(self):
        """What there is to do, as a text, its key and a function. The keys come first."""
        ui, viewer = self.ui, self.viewer
        for key in ui.shortcuts.values():
            if key.available(viewer) and key.action != "find":
                yield from key.each(ui.commands[key.action])
        for probe in viewer.probe_views:
            yield (
                f"Swap the kept and hidden contacts of {probe.name}",
                "",
                partial(ui.invert_contacts, probe),
            )
            yield f"Keep all contacts of {probe.name}", "", partial(ui.keep_all, probe)
        yield "Copy the layout and look as Python", "", ui.copy_look
        other = "Light" if viewer.theme == "dark" else "Dark"
        yield f"{other} theme", "", ui.switch_theme
        yield "Reset the layout", "", viewer.reset_layout
        yield "Reset sizes, ranges and colors to automatic", "", viewer.reset_style

    def _for_views(self):
        """Some for each input, so only once something is typed."""
        for view in self.viewer.spatial_panels:
            state = view.state
            for axis, name in enumerate(state.titles) if len(state.axes) == 3 else ():
                text = f"Look along {name} of {view.name}"
                if state.looks_along(axis):
                    text = f"Turn {view.name} back"
                yield text, "", partial(self._look_along, view, axis)

    def _keys_and_gestures(self):
        yield from (Item(text, action, hint=key) for text, key, action in self._actions())
        yield Item("With the pointer")
        yield from (Item(text, hint=gesture) for gesture, text in gestures(self.viewer))

    # What a choice does.

    def _show(self, view):
        """Bring a view on screen and tell about it."""
        if not view.visible:
            self.viewer.show(view.name)
        self.ui.focus(view)
        self.ui.inspector.open(view)

    def _look_along(self, view, axis):
        self.ui.focus(view)
        view.state.look_along(axis)

    def _select(self, view, i, start):
        """Select a row where it can be seen, and go to the start of an interval."""
        viewer = self.viewer
        if not viewer._is_drawn(view):
            viewer.show(view.name)
        if view.columns is not None and not view.shows(i):
            rows = list(view.columns)
            insort(rows, i)
            viewer._select_columns(view, tuple(rows))
        if start is not None:
            viewer.jump(start)
        viewer._select(view, i)
        self.ui.focus(view)

    # The list.

    def draw(self):
        if not self.opened:
            return
        w, colors, size = self.ui.widgets, self.ui.colors, imgui.get_io().display_size
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((0, 0))
        imgui.set_next_window_size(size)
        if self._new:
            imgui.set_next_window_focus()
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        rest = flags.no_move | flags.no_saved_settings | flags.no_nav
        imgui.begin("##find", None, flags.no_decoration | flags.no_background | rest)
        imgui.pop_style_var()
        w.rect(0, 0, size.x, size.y, colors.surface, 0, 0.45)
        width = min(WIDTH, size.x - 40)
        x, y = round((size.x - width) / 2), max(16, round(size.y / 10))
        # The keys are many, but all of them should be in sight.
        fitting = int((size.y - y - HEAD - 40) // self.row)
        limit = min(LINES, fitting) if self._text else fitting
        lines = max(1, min(len(self._items), limit))
        height = HEAD + lines * self.row + 8
        w.card(x, y, width, height, 7)
        w.glyph(x + 20, y + 22, icons.ICON_FA_MAGNIFYING_GLASS, colors.hint, 12)
        hint = "Find a view, a unit, an interval, a time or an action"
        with w.font(size=16.4):
            text = self.ui.pickers.entry("##find", hint, self._text, x + 32, y + 22, width - 48)
        if text != self._text:
            self._search(text)
        w.line(x + 1, y + HEAD - 1, width - 2)
        imgui.push_font(None, NAME)
        top, room = y + HEAD + 4, lines * self.row
        _, chosen = self.draw_items("##found", self._items, x, top, width, room)
        if not self._items:
            w.text(x + 16, top + self.row / 2, "Nothing found", colors.hint)
        imgui.pop_font()
        imgui.end()
        if chosen is not None or self._leaves(x, y, width, height):
            self.close()
        if chosen is not None:
            chosen.choose()
        self._new = False

    def _leaves(self, x, y, width, height):
        """Whether Esc, a click beside the list or the key that opened it closes it."""
        io, pressed = imgui.get_io(), imgui.is_key_pressed
        again = (io.key_ctrl or io.key_super) and pressed(imgui.Key.k, False)
        inside = x <= io.mouse_pos.x < x + width and y <= io.mouse_pos.y < y + height
        beside = imgui.is_mouse_clicked(0) and not inside
        return not self._new and (pressed(imgui.Key.escape) or again or beside)

    def _line(self, item, x, y, width, lit):
        w, colors = self.ui.widgets, self.ui.colors
        if lit:
            w.rect(x + 5, y - self.row / 2, width - 10, self.row, colors.hover)
        for color in item.colors:
            w.square(x + 15, y, color)
        self._words(item, x, y, width, colors.bright if lit else colors.text)

    def _words(self, item, x, y, width, ink=None):
        w, colors, right = self.ui.widgets, self.ui.colors, x + width - 16
        left = x + (38 if item.colors else 16)
        if not (item.hint or item.choose):  # a heading
            ink = colors.hint
        # A long field makes room for the name, which tells the row.
        room = right - left - 12
        room = max(room - text_width(item.text), room / 3)
        imgui.push_font(None, FONT_SIZE)
        hint = fit(item.hint, room)
        w.text(right, y, hint, colors.hint, right=True)
        right -= text_width(hint) + 12
        imgui.pop_font()
        w.text(left, y, fit(item.text, right - left), ink or colors.text)


def _has_intervals(view):
    return view.view_type == "Intervals"


def _has(texts, word):
    """Which of the texts have this in them."""
    return np.char.find(texts, word) >= 0


def _texts(view):
    """The names of the rows, then each field of texts: its labels and the one of every row.

    All in lower case. A million rows can share a few labels, or each have their own.
    """
    if _has_intervals(view):
        ids = np.asarray(view.track.source.index).astype(f"U{len(str(view.count))}")
    else:
        ids = np.char.lower(np.array([view.row_name(i) for i in range(view.count)], str))
    fields = []
    for field in view.fields.values():
        if field.texts:
            codes, labels = field.values.factorize()
            # A missing one has the code -1.
            fields.append((np.char.lower([*map(str, labels), ""]), codes))
    return ids, fields


def gestures(viewer):
    """What the pointer does in the views on show, as pairs of a gesture and its meaning."""
    panels = viewer.time_panels
    count = len(viewer.placed.views)
    if count:
        yield "Click", "Go there and select what is under the pointer"
    yield "Drag", "Move the window or the picture" if count else "Move the window in the bar"
    if any(len(panel.state.reader.columns) == 3 for panel in viewer.spatial_panels):
        yield "Drag a path in 3D", "Turn it. With Shift it moves, once zoomed in"
        yield "Name of an axis", "Click to look along it in 3D. Again turns back"
    if panels:
        yield "Drag the ruler", "Move the cursor. Click its time to type another"
    if count:
        yield "Scroll", "Zoom around the pointer" + ", or sideways to move" * bool(panels)
        if any(p.sizes or p.heatmap for p in panels):
            yield "Alt + scroll", "Size what is drawn. With Shift its width"
        if panels:
            yield "Shift + drag", "Measure a time. Drag its ends to adjust it"
        if viewer.editing is not None:
            yield "Shift + drag, then 1 … 9", "Label that time. 0 clears it"
            yield "Drag an end", f"Move it in {viewer.editing}. Alt leaves a neighbor in place"
        if any(p.thresholds for p in panels):
            yield "Drag a threshold", "Move the dashed line. Esc puts it back"
        if any(p.has_rows and p.count > 1 or p.track.groups for p in panels):
            yield "Inspector row", "Point at a row or label to see it stand out in the plots"
            yield "An eye in the inspector", "Hide one. Shift for a range, Alt for all others"
        if any(probe.visible for probe in viewer.probe_views):
            yield "Drag on a probe", "Keep the contacts in the box in every view"
            yield "Shank number", "Click to keep that shank. Shift adds or drops it"
        if any(probe.visible and len(probe.inputs) > 1 for probe in viewer.probe_views):
            yield "Input beside a probe's name", "Click to show the rows of another"
    if count:
        text = f"Drag it, {COMMAND}-click to type, double-click for auto"
        yield "Inspector number", text
        yield "Double-click", "Fit an interval or a measured time, or reset the view"
        yield "Click a name", "Open the inspector. Right-click for more"
        if any(p.jump_targets for p in panels):
            yield "Right-click", "Fit or copy the interval under the pointer"
        if count > 1:
            yield "Border", "Drag to resize both sides. Esc cancels"
            yield "Drag a name", "Move the view, or put a trace on top of another"
        yield (
            "Corner",
            "Fill the window with the view, or close it"
            if count > 1 or viewer.maximized
            else "Close the view",
        )
    yield f"{COMMAND} + scroll", "Zoom the session in the bar. Double-click for all"
    yield "Session row", "Click to go to the nearest event or interval and select it"
    yield "Row name", "Click to show the view, drag to place it"
