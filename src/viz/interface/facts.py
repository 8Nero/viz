"""What the inspector tells about the rows of a view: a table, then what it has no room for."""

import math
from contextlib import contextmanager
from functools import partial
from time import perf_counter

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from ..style.coloring import ONE
from ..style.widgets import NAME, fit, text_width
from .heads import Head, told
from .pickers import Item, search, used_colors, with_numbers

LINE = 21  # height of a field
TITLE = 43  # and of the name of the row above its fields
HEAD = 27  # and of the names of the columns above the table
ROW = 23  # and of a row of the table
ARROW = 14  # room for the arrow in the head of a column
SHORT = 86  # room that a long text keeps
PAUSE = 0.2  # seconds without the wheel after which a swipe can take another direction
FEWEST = 6  # rows that the table shows even if the inspector has to scroll for them


class Facts:
    """The rows with the fields that the user chose, or a few, and all of these for one row."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self._sorted = {}  # field and direction of the tables that a plot has no order for
        self._orders = {}  # what the last order of each of them was made from, and the order
        # Before a click on an eye, until the pointer leaves: what the order of the table
        # belongs to, that order and the rows in the plot.
        self._kept = None
        self._shifts = {}  # how far the columns of each table are scrolled sideways
        self._area = None  # the upper and lower edge of a table that scrolls sideways
        self._swiped, self._sideways = 0.0, False  # when the wheel last turned, and its way
        self._grabbed = 0  # where the columns were when the bar was taken
        self._revealed = {}  # the fields in use that they have already scrolled to
        self._widths = {}  # room that the values of a field need
        self._typed = {}  # what was searched for in a table
        self._words = {}  # what a search looks through, and the fields that it comes from
        self._matches = None  # the last text, where it was looked for and what was found
        self._seen = {}  # the selection that a table has already scrolled to
        self._last = None  # the view and the row of the last eye that was clicked
        self._listed = ()  # source positions of the rows in the table, as they lie there

    def forget(self, view, fields):
        """Drop what was worked out from the rows and fields that a view had until now."""
        for known in (self._orders, self._words, self._seen, self._shifts, self._revealed):
            known.pop(view.name, None)
        for field in fields:
            self._widths.pop(field, None)
        self._kept = self._last = None

    def draw(self, view, x, y, width, bottom):
        """Fill the rest of the inspector and return where the content ends."""
        self._area = None
        if view in self.viewer.probe_views:
            rows = view.picked is not None
        elif view in self.viewer.panels:
            rows = view.state is None and (view.has_rows or view.track.kind != "trace")
        else:
            rows = view.points is not None
        if not rows:
            return y
        self.view, self.x, self.width = view, x, width
        self.left, self.right = x + 16, x + width - 14
        self.live = {
            name: view.live(name, self.viewer.time)
            for name in view.live_fields
            if name not in view.fields
        }
        if not view.tabled:
            y = self._title(y - 8, view.picked, chooser=True) + 9
            return self._fields(y, view.shown_fields)
        self.ui.widgets.line(x + 1, y - 8, width - 1)
        # What is missing of a picked row comes below the table, so that the row stays under the
        # pointer.
        columns = self._columns()
        missing = self._missing(columns)
        below = TITLE + LINE * len(missing) + 8 if missing else 0
        height = max(bottom - y - below, HEAD + FEWEST * ROW)
        y = self._table(y, height, columns, fill=not missing)
        if missing and (missing := self._missing(columns)):  # a click can pick another row
            y = self._fields(self._title(y, view.picked) + 9, missing)
        return y

    def _missing(self, columns):
        """The chosen fields of the picked row that the table leaves out or cuts."""
        i, rooms = self.view.picked, {name: room for name, _, room in columns}
        if i is None:
            return []
        if self._over:  # all of them in one place, whatever is scrolled into view
            return self.view.shown_fields
        return [
            name
            for name in self.view.shown_fields
            if name not in rooms or self._cut(name, i, rooms[name]) != self._value(name, i)
        ]

    # The chosen fields, one below the other.

    def _known(self):
        """Every field that can be shown: the metadata, what viz knows, then the live facts."""
        fields, chosen = self.view.fields.items(), self.view.chosen_fields or ()
        known = (name for name, field in fields if field.kind != "other" or name in chosen)
        return [*known, *self.live]

    def _value(self, name, i):
        """The text of a field for one row, or what all of them span."""
        if name not in self.live:
            field = self.view.fields[name]
            return field.summary if i is None else field.text(i)
        if i is None:
            return " to ".join(dict.fromkeys(self._ends(name)))
        value = self.live[name][i]
        return self.view.write_live(value, i) if np.isfinite(value) else ""

    def _ends(self, name):
        """The texts of the lowest and the highest value among all rows, if there are any."""
        values = self.live[name]
        known = np.flatnonzero(np.isfinite(values))
        if not len(known):
            return []
        ends = values[known].argmin(), values[known].argmax()
        return [self._value(name, known[k]) for k in ends]

    def _unit(self, name):
        return self.view.value_unit if name in self.live else self.view.fields[name].unit

    def _told(self, name, i):
        """The value with its unit, or nothing at all if it is missing."""
        value = self._value(name, i)
        return f"{value} {self._unit(name)}".rstrip() if value else ""

    def _tinted(self):
        """Whether each row has a color of its own in the plot."""
        return self.view.has_rows and not self.view.heatmap

    def _title(self, y, i, chooser=False):
        """The name of a row or of all, and the way to choose the fields.

        A table has both above it already.
        """
        w, colors, view = self.ui.widgets, self.ui.colors, self.view
        known, shown = self._known(), view.shown_fields
        w.line(self.x + 1, y, self.width - 1)
        y += 20
        indent = 0
        if i is not None and self._tinted():
            indent = 18
            self._swatch(i, y, self._place(i))
        if i is None:
            title = f"All {view.noun}s"
        else:
            title = view.row_name(i)
            if title.lstrip("-").replace(".", "", 1).isdigit():  # a number needs its word
                title = f"{view.noun.capitalize()} {title}"
        right = self.right
        if chooser and len(known) > 2:
            label = f"{len(known)} fields"
            if len(shown) < len(known):
                label = f"{len(shown)} of {len(known)}"
            right = self._chooser(label, y)
        ink = colors.hint if i is None else colors.bright
        with w.font(bold=True, size=NAME):
            title = fit(title, right - self.left - indent - 8)
            if title:
                w.text(self.left + indent, y, title, ink)
        return y + 14

    def _chooses(self):
        """Whether there are fields to choose from."""
        return len(self._known()) > 2

    def _tooled(self):
        """Whether there is anything to do with the table as a whole."""
        view = self.view
        return view.count > 1 or self._chooses() or view.shown_count < view.count

    def _hides(self):
        """Whether the rows of this view can be hidden one by one."""
        return self.view.has_rows and self.view in self.viewer.panels

    def _fields(self, y, names):
        """These values of the selected row, one below the other."""
        for name in names:
            self._field(name, y, self.view.picked)
            y += LINE
        return y + 2

    def _chooser(self, label, y):
        """The number of fields on show. A click lists all of them."""
        w, colors, view = self.ui.widgets, self.ui.colors, self.view
        width = text_width(label) + 28
        left = self.right - width + 6
        clicked, hot = w.target(label, "fields", left, y, width, 22)
        hot = hot or self.ui.pickers.opened("fields", view.name)
        imgui.set_item_tooltip("Choose what to show")
        if hot:
            w.rect(left, y - 11, width, 22, colors.hover)
        w.text(self.right - 15, y, label, colors.bright if hot else colors.hint, right=True)
        w.arrow(self.right - 5, y, hot)
        if clicked:
            self._choose(y)
        return left

    def _choose(self, y):
        """List all fields below this line."""
        view = self.view
        self.ui.pickers.list(
            ("fields", view.name),
            view,
            (self.left - 6, y - 12, self.width - 18, 24),
            partial(self._items, view),
            hint="Search fields",
            several=True,
            foot=partial(self._foot, view),
        )

    def _items(self, view, text):
        """All fields with their values, ticked if they are shown."""
        shown, i = view.shown_fields, view.picked

        def tick(name):
            # A new one goes last, beside the sign that adds it, and comes in sight at once.
            on = name in view.shown_fields
            rest = tuple(k for k in view.shown_fields if k != name)
            view.chosen_fields = rest if on else (*rest, name)
            if not on:
                self._shifts[view.name] = math.inf

        items = []
        for name in self._known():
            hint = self._told(name, i)
            curve = None if name in self.live or i is None else view.fields[name].array(i)
            items.append(Item(name, partial(tick, name), name in shown, hint, curve=curve))
        return search(items, text)

    def _foot(self, view, x, y, width):
        w = self.ui.widgets
        if w.button("Auto", "auto", x + 8, y + 18, 52, on=view.chosen_fields is None):
            view.chosen_fields = None
        text = f"{len(view.shown_fields)} of {len(self._known())} shown"
        w.text(x + width - 12, y + 18, text, self.ui.colors.hint, right=True)

    def _field(self, name, y, i):
        """One field of a row with its value. A click sorts the rows by it."""
        w, colors, view = self.ui.widgets, self.ui.colors, self.view
        left, right = self.left, self.right
        field = None if name in self.live else view.fields[name]
        array = None if field is None else field.array(i)
        sorts = view.tabled and field is not None and field.plain and view.count > 1
        width = right - left + 12
        clicked, hot = w.target(name, f"field {name}", left - 6, y, width, LINE)
        if clicked and sorts:
            self._sort(name)
        if hot and sorts:
            w.rect(left - 6, y - LINE / 2, width, LINE, colors.hover)
        by, down = self._sorting()
        value, unit = self._value(name, i), self._unit(name)
        if array is None and unit and value:
            w.text(right, y, unit, colors.hint, right=True)
            right -= text_width(unit) + 4
        keyed = view.look != "image" and view.follows(view.look) == name
        marks = 22 * keyed + 16 * (by == name)
        room = right - left - marks - 12
        needed = 72 if array is not None else text_width(value)
        named = min(text_width(name), max(0.45 * room, room - needed))
        ink = colors.bright if by == name else colors.text if hot and sorts else colors.hint
        w.text(left, y, fit(name, named + 1), ink)
        at = left + named
        if keyed:
            w.strip(used_colors(view.paint, 15), at + 7, y, 15, 8)
            at += 22
        if by == name:
            w.glyph(at + 10, y, self.arrow(down), colors.bright, 9)
        if array is not None:
            w.curve(array, right - 72, y, 72, 12, colors.bright)
            return
        cut = fit(value, room - named)
        w.text(right, y, cut, colors.bright, right=True)
        whole = value if field is None else field.full(i)
        if cut != value or whole != value:
            w.tip(f"{whole} {unit}".rstrip())
        elif sorts:
            imgui.set_item_tooltip("Sort by it")

    @staticmethod
    def arrow(down):
        return icons.ICON_FA_ARROW_DOWN if down else icons.ICON_FA_ARROW_UP

    # The order of the rows. A plot with rows shares it with the table.

    def _shared(self):
        """Whether the plot lies in the order of the table."""
        view = self.view
        return view.has_rows and view in self.viewer.panels and not view.graded

    def _sorting(self):
        """The field that sorts the rows, and whether its highest value is on top."""
        if self._shared():
            return self.view.sort_field, self.view.down
        return self._sorted.get(self.view.name, (None, None))

    def _sort(self, name):
        """The first click sorts, the second turns the order around and the third lets go."""
        view, (by, down) = self.view, self._sorting()
        usual = self._shared() and view.axis is not None  # a scale begins with the highest
        if by != name:
            new = name, None
        elif bool(down) == usual:
            new = name, not usual
        else:
            new = None, None
        if self._shared():
            view.sort_by(*new, view.scaled)
        else:
            self._sorted[view.name] = new

    def _table_key(self):
        """What the order of a table belongs to."""
        return self.view.name, *self._sorting(), self.view.columns

    def _order(self):
        """Source positions from top to bottom, hidden rows last and without hidden intervals."""
        view = self.view
        if self._shared():
            hidden = tuple(i for i in range(view.count) if not view.shows(i))
            if hidden:
                hidden = view.track.row_order(view.sort_field, view.down, hidden)
            return np.concatenate((view.order, hidden)).astype(np.intp)
        by, down = self._sorting()
        shown = None  # the columns in the plot or a mask of its intervals. None for all
        if view in self.viewer.panels:
            shown = view.columns if view.has_rows else view.track.visible
        key = by, down
        last_key, last_shown, order = self._orders.get(view.name, (None, None, None))
        if last_key != key or last_shown is not shown:
            if by is None:
                order = np.arange(view.count)[:: -1 if down else 1]
            else:
                order = view.fields[by].order(down)
            if shown is not None and view.has_rows:
                here = np.isin(order, shown)
                order = np.concatenate((order[here], order[~here]))
            elif shown is not None:
                order = order[shown[order]]
            self._orders[view.name] = key, shown, order
        return order

    # Every row with the first fields that fit.

    def _table(self, y, height, columns, fill):
        """Fill the height, or take only as much of it as there are rows."""
        w, view, mouse = self.ui.widgets, self.view, imgui.get_io().mouse_pos
        # The table reaches down to the bar. A drag can also end outside the window.
        low = imgui.get_io().display_size.y - self.ui.size
        inside = mouse.x >= self.x and y <= mouse.y < low and not self.ui._outside
        if not inside or self._kept and self._kept[0] != self._table_key():
            self._kept = None
        order = self._kept[1] if self._kept else self._order()
        reveal = None
        if self._tooled():
            typed = self._typed.get(view.name, "")
            order = self._tools(order, y + 14)
            if self._typed[view.name] != typed:
                reveal = 0
            y, height = y + 28, max(height - 28, HEAD + FEWEST * ROW)
        self._listed = order
        w.line(self.x + 1, y + 26, self.width - 1)
        self._across(y, height)
        self._header(columns, y + 12)
        # Follow a selection that was made elsewhere, once.
        if view.picked != self._seen.get(view.name):
            self._seen[view.name] = view.picked
            places = np.flatnonzero(order == view.picked)
            reveal = int(places[0]) if len(places) else reveal
        squares = self._squares()
        # Squares that are all the same tell nothing. One still opens the colors of its row.
        alike = squares is not None and len(squares) > 0 and (squares == squares[0]).all()
        top, room = y + HEAD, height - HEAD
        if not fill:
            room = min(room, max(1, len(order)) * ROW)
        for k, middle in w.rows(
            f"##table {view.name}",
            self.x + 6,
            top,
            self.width - 6,
            room,
            len(order),
            ROW,
            reveal,
            still=self.ui.pickers.open,
        ):
            self._row(int(order[k]), middle, columns, squares, alike)
        return top + room

    def _tools(self, order, y):
        """What concerns the whole table, in one line above it. Return the rows that are listed.

        A text looks for rows by their label or their texts. Beside it are the sign that adds a
        column and the eye of all rows that are listed. It is crossed as long as one is hidden.
        """
        w, view, x = self.ui.widgets, self.view, self.right - 7
        w.rect(self.left - 6, y - 12, self.width - 18, 24, self.ui.colors.surface)
        w.glyph(self.left + 5, y, icons.ICON_FA_MAGNIFYING_GLASS, self.ui.colors.hint, 10)
        hidden = view.shown_count < view.count
        eye = hidden or self._hides() and view.count > 1
        plus = x - 22 * eye
        if self._chooses():
            tip = f"Choose columns\n{len(view.shown_fields)} of {len(self._known())} on show"
            on = self.ui.pickers.opened("fields", view.name)
            ink = self.ui.colors.bright if on else None
            if w.icon(icons.ICON_FA_PLUS, tip, "fields", plus, y, ink=ink, size=14, width=20):
                self._choose(y)
        text, start = self._typed.get(view.name, ""), self.left + 13
        room = plus - 12 - start
        clears = imgui.InputTextFlags_.escape_clears_all
        text = w.entry("##rows", f"Search {view.noun}s", text, start, y, room, clears)
        self._typed[view.name] = text
        if text.strip():
            order = self._found(text, order)
            if len(order) and self._hides():
                only = frozenset(order.tolist()) == view.column_set
                tip = "Show all" if only else "Show only these"
                if w.eye(not only, tip, "found", x, y):
                    self._keep(range(view.count) if only else order.tolist())
                return order
        if hidden:
            if w.eye(False, "Show all", "every", x, y):
                self._show_all()
        elif eye and w.eye(True, "Hide all", "none", x, y):
            self._keep([])
        return order

    def _found(self, text, order):
        """Those of these rows in which every word occurs."""
        rows, names = self._searched(), self.view.row_name
        last = self._matches
        if last and last[0] == text and last[1] is rows and np.array_equal(last[2], order):
            return last[3]
        words = with_numbers(text.lower().split(), lambda word: any(word in r for r in rows))
        # Other digits mean a label such as 12 and not a text with them, such as the region CA1.
        found = [
            all(word in (names(i) if word.isdigit() else rows[i]) for word in words)
            for i in order
        ]
        found = order[np.array(found, dtype=bool)]
        self._matches = text, rows, order, found
        return found

    def _searched(self):
        """The label and the texts of every row, in lower case."""
        view = self.view
        fields = [view.fields[name] for name in view.shown_fields if name in view.fields]
        fields = [field for field in fields if field.texts]
        if self._words.get(view.name, (None,))[0] != fields:
            rows = range(view.count)
            # A break between two texts keeps a phrase from going on in the next one.
            found = ["\n".join((view.row_name(i), *(f.text(i) for f in fields))) for i in rows]
            self._words[view.name] = fields, [text.lower() for text in found]
        return self._words[view.name][1]

    def _need(self, name):
        """Room for the values of a field and its name.

        Only long texts are cut.
        """
        texts, field = (), self.view.fields.get(name)
        key = (self.view.name, name) if field is None else field
        if field is None:
            texts = self._ends(name)
        elif key not in self._widths:
            texts = field.samples
        # It never shrinks, so that the columns stay in place during playback.
        width = max([self._widths.get(key, 0), *map(text_width, texts)])
        self._widths[key] = width
        if field is not None and not field.numeric:
            width = min(110, width)
        # The arrow of the order has its room at all times, so that no column moves for it.
        title = min(110, self.ui.widgets.width(name, True)) + 12 + self._arrows(name)
        return max(width, title) + 16

    def _columns(self):
        """The name, left edge and width of each column, the label of the row first.

        The others scroll sideways below it if they are wider than the inspector.
        """
        view = self.view
        # Those of the last rows, because numbers grow longer.
        names = [view.row_name(i) for i in range(max(0, view.count - 60), view.count)]
        square = 18 if self._squares() is not None else 0
        with self.ui.widgets.font(bold=True):
            widest = max(map(text_width, names), default=0)
            names = widest + square + 10 + 20 * self._hides()
            first = max(text_width(view.noun) + 18, names)
        end = self.right + 6  # where the search bar ends
        first = min(max(40, first), (0.6 if self._hides() else 0.55) * (end - self.left))
        start = self.left + first
        self._span = start, end
        names = view.shown_fields
        names = [k for k in names if k in self.live or view.fields[k].kind != "array"]
        needs = {name: self._need(name) for name in names}
        room, whole = end - start, sum(needs.values())
        # Long texts give way if that saves the others from scrolling.
        slack = {name: max(0, needs[name] - SHORT) for name in names if self._leans_left(name)}
        if 0 < whole - room <= (most := sum(slack.values())):
            share = (whole - room) / most
            needs |= {name: needs[name] - share * slack[name] for name in slack}
            whole = room
        spare = max(0, room - whole) / max(1, len(names))
        edges, at = {}, 0
        for name, need in needs.items():
            edges[name] = at, need + spare
            at += need + spare
        self._over = max(0, whole - room)
        shift = self._shift(edges, room)
        columns = [(name, start + at - shift, width) for name, (at, width) in edges.items()]
        return [(None, self.left, first), *columns]

    def _shift(self, edges, room):
        """How far the columns are scrolled. One that just got something to do comes in view."""
        view, shift = self.view, self._shifts.get(self.view.name, 0)
        if not self.ui.pickers.open:  # a list only tries out what the pointer is on
            used = self._used()
            for name in used:
                if name in edges and name not in self._revealed.get(view.name, ()):
                    at, width = edges[name]
                    shift = min(at, max(shift, at + width - room))
                    break
            self._revealed[view.name] = used
        self._shifts[view.name] = shift = min(self._over, max(0, shift))
        return shift

    def _used(self):
        """The fields that sort, filter or color the rows."""
        view = self.view
        keyed = [view.follows(view.look)] if self._squares() is not None else []
        return [self._sorting()[0], *self._filters(), *keyed]

    def _across(self, y, height):
        """Scroll the columns sideways by the bar below the heads."""
        if not self._over:
            return
        w, name = self.ui.widgets, self.view.name
        (start, end), shift = self._span, self._shifts[self.view.name]
        room = end - start
        share = room / (room + self._over)
        x, width = start + shift * share, room * share
        w.target("Scroll sideways", "across", x, y + 23, width, 8)
        held = imgui.is_item_active()
        if imgui.is_item_activated():
            self._grabbed = shift
        if held:
            shift = self._grabbed + imgui.get_mouse_drag_delta(0, 0).x / share
        ink = self.ui.colors.text if held or imgui.is_item_hovered() else self.ui.colors.muted
        w.rect(x, y + 24, width, 3, ink, 1.5)
        if shift > 0:  # a column goes on behind the names
            w.rect(start, y, 1, height, self.ui.colors.hover, 0)
        self._shifts[name] = min(self._over, max(0, shift))
        self._area = y, y + height

    def swipe(self, event):
        """Scroll the columns by a wheel event over the table, before ImGui moves the rows.

        A finger never moves quite straight, so a swipe keeps the direction that it began with.
        """
        if self._area is None or self.ui.inspector.view is not self.view:
            return
        (top, bottom), now = self._area, perf_counter()
        if event["x"] <= self.x or not top <= event["y"] < bottom or self.ui.pickers.open:
            return
        dx, dy, shift = event["dx"], event["dy"], "Shift" in event["modifiers"]
        if now - self._swiped > PAUSE:
            self._sideways = abs(dx) > abs(dy)
        self._swiped = now
        if not (self._sideways or shift):
            return
        if shift and not dx:
            dx = dy
        elif "glfw" in type(self.viewer.figure.canvas).__module__:
            dx = -dx  # it counts to the left and a browser to the right
        name = self.view.name
        self._shifts[name] = min(self._over, max(0, self._shifts[name] + 0.6 * dx))
        event["dx"] = event["dy"] = 0

    def _in_sight(self, columns):
        """The columns of fields of which a part is in view, with their numbers."""
        start, end = self._span
        for k, (name, left, width) in enumerate(columns):
            if k and left + width > start and left < end:
                yield k, name, left, width

    @contextmanager
    def _clipped(self):
        """Draw and listen only where the columns scroll."""
        draw, (start, end) = imgui.get_window_draw_list(), self._span
        low, high = draw.get_clip_rect_min(), draw.get_clip_rect_max()
        imgui.push_clip_rect((start, low.y), (end, high.y), True)
        try:
            yield
        finally:
            imgui.pop_clip_rect()

    def _squares(self):
        """The color of every row, or None if they say nothing."""
        view = self.view
        if self._tinted() or view.track.kind == "intervals" and view.paint.by != ONE:
            return view.paint.table
        return None

    def _leans_left(self, name):
        """Texts begin at the left and numbers end at the right."""
        return name in self.view.fields and not self.view.fields[name].numeric

    def _filters(self):
        return self.view.filters.chosen if self.view in self.viewer.panels else {}

    def _arrows(self, name):
        """The room for the arrow in the head of a column, if that has more to offer."""
        listed = self.view in self.viewer.panels and Head.offered(self.view, name)
        return ARROW * listed

    def _offer(self, name, k, x, y):
        """The arrow beside the name of a column, or the sign of its filter."""
        w, colors, view = self.ui.widgets, self.ui.colors, self.view
        head, kept = Head(self.ui, view, name), view.filters.chosen.get(name)
        clicked, hot = w.target(f"More about {name}", f"head{k}", x - 9, y, 18)
        if kept is None:
            w.tip(f"Filter by {name}, and more")
        else:
            w.tip(f"Only {told(head.field, kept)}")
        hot = hot or self.ui.pickers.opened(*head.key)
        if kept is None:
            w.arrow(x, y, hot)
        else:
            w.glyph(x, y, icons.ICON_FA_FILTER, colors.bright, 9)
        if clicked:
            head.open((x - 9, y - 12, 18, 24))

    def _header(self, columns, y):
        _, left, width = columns[0]
        self._head(0, None, left, width, y)
        with self._clipped():
            for column in self._in_sight(columns):
                self._head(*column, y)

    def _head(self, k, name, left, width, y):
        """The name of a column, what it does to the rows and the arrow for more."""
        w, colors, view = self.ui.widgets, self.ui.colors, self.view
        (by, down), arrow = self._sorting(), self._arrows(name)
        sorts = view in self.viewer.panels
        sorts &= name is None or name in view.fields and view.fields[name].plain
        sorted_by = sorts and by == name and (name is not None or down)
        right = name is not None and not self._leans_left(name)
        with w.font(bold=True):
            text = fit(name or view.noun, width - 10 - arrow)
            extent = text_width(text)
        if arrow:  # before the head, so that it gets the click
            self._offer(name, k, left + width - 9, y)
        clicked, hot = w.target(name or view.noun, f"column{k}", left, y, width)
        if clicked and sorts:
            self._sort(name)
            self._revealed[view.name] = self._used()  # it stays in place for the next click
        ink = colors.bright if sorted_by or hot and sorts else colors.hint
        if name and hot:  # what all rows span
            w.tip(f"{name}\n{self._told(name, None)}".strip())
        x = left + width - 6 - arrow - extent if right else left + 10 * (name is not None)
        w.text(x, y, text, ink, bold=True)
        if name is not None and view.look != "image" and name == view.follows(view.look):
            w.strip(used_colors(view.paint), x, y + 10, extent, 2)
        if sorted_by:
            at = x - 9 if right else x + extent + 10
            w.glyph(at, y, self.arrow(down), colors.bright, 9)

    def _cut(self, name, i, room):
        """The text of a cell. A live value takes the room that it needs."""
        text = self._value(name, i)
        if name in self.live:
            return text
        return fit(text, room - (16 if self._leans_left(name) else 10))

    def _row(self, i, y, columns, squares, alike):
        """One row. A click selects it, and goes to the time of an interval or event."""
        w, colors, view = self.ui.widgets, self.ui.colors, self.view
        x, width = self.x + 6, self.width - 6
        shown, picked = view.shows(i), view.picked == i
        left, right = columns[0][1], self.right
        over = w.points_at(y, ROW)
        if over:
            self.ui.inspector.point(view, row=i)
        if over or picked:
            # From the edge of the inspector, which the list leaves free to be dragged.
            draw = imgui.get_window_draw_list()
            low, high = draw.get_clip_rect_min(), draw.get_clip_rect_max()
            draw.push_clip_rect((self.x + 1, low.y), (high.x, high.y))
            alpha = 1 if picked else 0.6
            w.rect(self.x + 1, y - ROW / 2, width + 5, ROW, colors.hover, 0, alpha)
            if picked:
                w.rect(self.x + 1, y - ROW / 2, 3, ROW, colors.bright, 0)
            draw.pop_clip_rect()
        # The parts of a row that do something else come first, so that they get the click.
        if self._hides() and (over or not shown):
            verb = "Hide" if shown else "Show"
            if w.eye(shown, f"{verb} {view.row_name(i)}", f"eye{i}", self._span[0] - 14, y):
                self._toggle(i)
        place = None if squares is None else self._place(i)
        if place is not None:
            if not alike or over or self.ui.pickers.opened("color", view.name, place):
                self._swatch(i, y, place, 1.0 if shown else 0.35)
        elif squares is not None and not alike:
            w.square(left, y, squares[i])
        clicked, hot = w.target(view.row_name(i), f"row{i}", x, y, right - x, ROW)
        ink = colors.bright if shown else colors.muted
        indent = 18 if squares is not None else 0
        with w.font(bold=True):
            name = fit(view.row_name(i), columns[0][2] - indent - 6 - 20 * self._hides())
            w.text(left + indent, y, name, ink)
        ink = ink if picked or not shown else colors.text
        with self._clipped():
            for _, name, start, room in self._in_sight(columns):
                self._cell(i, name, start, room, y, ink, hot)
        if clicked:
            self._pick(i)

    def _cell(self, i, name, start, room, y, ink, hot):
        """The value of one field. The pointer tells what had to be cut."""
        w, text = self.ui.widgets, self._cut(name, i, room)
        if self._leans_left(name):
            w.text(start + 10, y, text, ink)
        else:
            if name in self.live:  # small values can need more room than the highest one
                key = self.view.name, name
                self._widths[key] = max(self._widths[key], text_width(text))
            w.text(start + room - 6, y, text, ink, right=True)
        pointer, (low, high) = imgui.get_io().mouse_pos.x, self._span
        if (
            hot
            and name not in self.live
            and max(start, low) <= pointer < min(start + room, high)
        ):
            whole = self.view.fields[name].full(i)
            if whole != text:
                w.tip(f"{whole} {self._unit(name)}".rstrip())

    def _place(self, i):
        """What a click on the color of a row changes: the row, its label or nothing."""
        if self._tinted():
            return None, i
        paint = self.view.paint
        if paint.swatches is None or paint.field.codes[i] < 0:
            return None
        return paint.by, int(paint.field.codes[i])

    def _swatch(self, i, y, place, alpha=1.0):
        """The color of one row or of its label, to be changed where it stands."""
        view, x, swatch = self.view, self.left, self.ui.pickers.swatch
        name, color = view.row_name(i), view.paint.table[i]
        swatch(view, name, f"swatch{i}", x, y, color, place, alpha)

    def _pick(self, i):
        viewer, view = self.viewer, self.view
        first = view.picked is None
        if view.has_rows:
            viewer._select(view, None if view.picked == i else i)
        else:
            viewer._select(view, i)
            source = view.track.source
            times = source.start if view.track.kind == "intervals" else source.t
            viewer.jump(float(times[i]))
        # Fields that appear with the first selection can cover its row, so let the table scroll.
        self._seen[view.name] = None if first else view.picked

    def _show_all(self):
        viewer, view, track = self.viewer, self.view, self.view.track
        if track.kind != "intervals":
            viewer._select_columns(view, tuple(range(view.count)))
            return
        viewer.show_lengths(view.name)
        if track.groups:
            viewer.show_categories(view.name)

    def _toggle(self, i):
        """Hide or show a column or unit. With Alt keep only this one, or bring all back.

        With Shift all from the last one to this one become as this one does.
        """
        view = self.view
        now = range(view.count) if view.columns is None else view.columns
        if self._kept is None:  # a second click at the same place takes the first one back
            self._kept = self._table_key(), self._order(), now
        some, self._last = self._up_to(i), (view.name, i)
        if imgui.get_io().key_alt:
            self._keep(range(view.count) if tuple(now) == (i,) else [i])
        elif i in now:
            self._keep([k for k in now if k not in some])
        else:
            rows = dict.fromkeys([*self._kept[2], *now, *some])
            self._keep([k for k in rows if k in some or view.shows(k)])

    def _up_to(self, i):
        """This row, and with Shift also those in the table since the last eye clicked."""
        ends = [i]
        if imgui.get_io().key_shift and self._last and self._last[0] == self.view.name:
            ends.append(self._last[1])
        places = np.flatnonzero(np.isin(self._listed, ends))
        if len(places) < 2:  # a search can leave the last one out
            return {i: None}
        return dict.fromkeys(self._listed[places[0] : places[-1] + 1].tolist())

    def _keep(self, rows):
        """Show these columns or units, in the order that they were given in or the table's."""
        given = self._kept[2] if self._kept else self.view.columns or ()
        # Hidden rows stay known until all are back, so that each returns to its place.
        known = rows if len(rows) == self.view.count else dict.fromkeys([*given, *rows])
        if list(given) == sorted(given):
            rows, known = sorted(rows), sorted(known)
        self.viewer._select_columns(self.view, tuple(rows))
        if self._kept:
            self._kept = self._table_key(), self._kept[1], tuple(known)
