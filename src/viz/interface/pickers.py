"""The lists and color fields that open over the plots, from the inspector or a color key."""

import re
from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial
from typing import NamedTuple

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from ..style.coloring import (
    AUTOMATIC,
    EACH,
    ONE,
    ROWS,
    TIME,
    VALUE,
    ColorRule,
    ValueColors,
    full_turn,
)
from ..style.colormaps import catalog, choices, color_name, colormap, hex_color
from ..style.theme import rgba, u32
from ..style.widgets import SHORT_LIST, fit, map_colors, text_width

ROW = 25  # height of one line of a list
SEARCH = 36  # and of the search line above it
FOOT = 36  # and of a line of buttons below it
SHADES = 48, 20  # colors across and down the field for any color
SPECTRUM = "#ff0000", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#ff00ff", "#ff0000"


class Item(NamedTuple):
    """One line of a list, or a heading if there is nothing to choose."""

    text: str
    choose: Callable | None = None
    on: bool = False  # the present choice, or one of several
    hint: str = ""  # quiet words at the right
    cmap: object = None  # a map before the text
    colors: list = ()  # packed for ImGui, at the right
    curve: np.ndarray | None = None  # numbers to draw instead of the hint
    preview: ColorRule | None = None  # what the plots show while the pointer is here
    point: Callable | None = None  # lets what it names stand out there


def search(items, text):
    """The items with every typed word: an exact name first, then those that begin like it."""
    typed = text.strip().lower()
    if not typed:
        return items
    found = [item for item in items if all(w in item.text.lower() for w in typed.split())]
    return sorted(
        found, key=lambda q: (q.text.lower() != typed, not q.text.lower().startswith(typed))
    )


def with_numbers(words, told):
    """Join digits to the words before them where a row tells both, such as "layer 5".

    `told` says whether a label or a text of any row has this. Other digits stay on their own,
    and mean the number of a row.
    """
    joined = []
    for word in words:
        if joined and word.isdigit() and told(both := f"{joined[-1]} {word}"):
            joined[-1] = both
        else:
            joined.append(word)
    return joined


def used_colors(paint, most=24):
    """The colors in use, packed for a preview: one per label or row, or some of a map."""
    if paint.color is not None:
        return [u32(paint.color)]
    if paint.swatches is not None:
        labels = max(1, len(paint.swatches) - 1)  # the last one is of a missing label
        return [u32(color) for color in paint.swatches[: min(labels, most)]]
    if paint.field is None and paint.by in (ONE, EACH) and paint.count <= most:
        return [u32(color) for color in paint.table]
    return map_colors(paint.map, most) if paint.map else [u32(c) for c in paint.table[:most]]


def color_at(across, down):
    """Any color by its place in a field: hues across, white at the top and black below."""
    stops = np.linspace(0, 1, len(SPECTRUM))
    hue = np.array([np.interp(across, stops, channel) for channel in rgba(SPECTRUM)[:, :3].T])
    white, black = max(0.0, 0.96 * (1 - 2 * down)), max(0.0, 0.92 * (2 * down - 1))
    channels = np.rint(255 * (hue * (1 - white) + white) * (1 - black)).astype(int)
    return "#{:02x}{:02x}{:02x}".format(*channels)


@cache
def _shades():
    """The corners of the small rectangles that fill the field, row by row."""
    across, down = SHADES
    return [
        [u32(color_at(i / across, j / down)) for i in range(across + 1)]
        for j in range(down + 1)
    ]


def _typed_color(text):
    """The color that a name or a code stands for, or None while it is incomplete."""
    text = text.strip()
    try:
        return hex_color(f"#{text}" if re.fullmatch("[0-9a-fA-F]{6}", text) else text)
    except ValueError:
        return None


def _entered():
    """Whether either Enter key went down."""
    keys = imgui.Key.enter, imgui.Key.keypad_enter
    return any(imgui.is_key_pressed(key, False) for key in keys)


class Popup:
    """Where a popup belongs and how large it is."""

    def __init__(self, ui, key, view, rect, valid=lambda: True):
        self.ui = ui
        self.key = key  # tells the field that opened it
        self.view = view
        self.look = view.look
        self.rect = rect  # x, y, width and height of that field
        self.valid = valid  # whether what it offers still exists
        self.done = False

    def beside(self, window_height):
        """The height that is free next to the field, and whether that is above it."""
        _, y, _, height = self.rect
        below, above = window_height - y - height - 12, y - 12
        return (above, True) if self.height > below and above > below else (below, False)

    def place(self):
        """The corner of the popup, always within the window."""
        x, y, _, height = self.rect
        window = imgui.get_io().display_size
        _, above = self.beside(window.y)
        top = y - self.height - 4 if above else y + height + 4
        left = min(x, window.x - self.width - 8)
        return max(6, left), max(6, min(top, window.y - self.height - 6))


class Lines:
    """The items of a list, to be chosen by the pointer or the arrows and Enter."""

    row = ROW

    def __init__(self, ui, at=-1):
        self.ui = ui
        self._at = at  # the present one, or the last one that was
        self._reveal = at if at >= 0 else None
        # Once the arrows move, the pointer that rests on the list no longer counts.
        self._arrows = False

    def restart(self, arrows):
        """Begin at the top of other items, with the first one lit if the keys choose."""
        self._at, self._arrows, self._reveal = -1, arrows, 0

    def draw_items(self, name, items, x, top, width, height):
        """Draw those in view. Return the one that is lit and the one that was chosen."""
        w, io = self.ui.widgets, imgui.get_io()
        if self._at < 0 and self._arrows:
            self._step(items, 1)
        entered, chosen, pointed = self._keys(items), None, None
        over = x <= io.mouse_pos.x < x + width and top <= io.mouse_pos.y < top + height
        if over and (io.mouse_delta.x or io.mouse_delta.y):
            self._arrows = False
        reveal, self._reveal = self._reveal, None
        for i, middle in w.rows(
            name, x + 1, top, width - 2, height, len(items), self.row, reveal
        ):
            item = items[i]
            if item.choose is None:
                self._words(item, x, middle, width)
                continue
            clicked, hot = w.target(item.text, f"item{i}", x + 4, middle, width - 12, self.row)
            if hot and not self._arrows and not w.typing:  # Enter takes the number alone
                pointed = i
            self._line(item, x, middle, width, i == (self._at if self._arrows else pointed))
            if clicked:
                chosen = item
        if pointed is not None:
            self._at = pointed
        lit = None
        if (pointed is not None or self._arrows) and 0 <= self._at < len(items):
            lit = items[self._at] if items[self._at].choose else None
        if entered and chosen is None:
            chosen = lit
        return lit, chosen

    def _step(self, items, step):
        """Go on to the next line, or to the first or last one if there is no present line."""
        i = self._at + step
        if not 0 <= self._at < len(items):
            i = 0 if step > 0 else len(items) - 1
        while 0 <= i < len(items) and items[i].choose is None:
            i += step
        if 0 <= i < len(items):
            self._at = self._reveal = i

    def _keys(self, items):
        """Move with the arrows. Return whether Enter chose a line."""
        pressed, key = imgui.is_key_pressed, imgui.Key
        if step := pressed(key.down_arrow) - pressed(key.up_arrow):
            self._arrows = True
            self._step(items, step)
        return _entered()

    def _words(self, item, x, y, width):
        """A line without a choice."""
        self.ui.widgets.text(x + 12, y + 2, item.text, self.ui.colors.hint)


class _List(Lines, Popup):
    """Lines to choose from in a popup, with a search field if there are many."""

    def __init__(
        self,
        ui,
        key,
        view,
        rect,
        find,
        *,
        hint="Search",
        width=206,
        most=14,
        several=False,
        foot=None,
        foot_height=FOOT,
        typed=False,
        **options,
    ):
        Popup.__init__(self, ui, key, view, rect, **options)
        self._find = find  # returns the items for a typed text
        self._several = several  # a choice leaves the list open
        self._foot = foot  # draws below the lines
        self._hint = hint
        self._text = ""
        items = find("")
        self._searches = typed or len(items) > SHORT_LIST  # `typed` if a text can be new
        Lines.__init__(self, ui, next((i for i, item in enumerate(items) if item.on), -1))
        self._head = SEARCH if self._searches else 5
        self._low = foot_height if foot else 5
        self.width = max(width, rect[2])
        self._rows = min(len(items), most)
        room, _ = self.beside(ui.viewer.figure.canvas.get_logical_size()[1])
        fitting = int((room - self._head - self._low) // ROW)
        self._rows = min(self._rows, max(2, fitting))  # at least two, if there are so many

    @property
    def height(self):
        return self._head + self._rows * ROW + self._low

    def draw(self, x, y):
        w, colors = self.ui.widgets, self.ui.colors
        if self._searches:
            text = self._search(x, y)
            if text != self._text:
                self._text = text
                self.restart(arrows=bool(text))
        items, top = self._find(self._text), y + self._head
        lines = self._rows * ROW
        lit, chosen = self.draw_items(f"##items {self.key}", items, x, top, self.width, lines)
        if not items:
            w.text(x + 16, top + 14, "Nothing by that name", colors.hint)
        self.ui.pickers.preview(lit and (self._at, lit.text), lit and lit.preview)
        if lit and lit.point:
            lit.point()
        if self._foot:
            foot = y + self.height - self._low
            w.line(x + 1, foot, self.width - 2)
            self._foot(x, foot, self.width)
        if chosen is not None:
            chosen.choose()
            self.done = not self._several

    def _search(self, x, y):
        """The text field above the lines. It has the keyboard when nothing else needs it."""
        w, colors = self.ui.widgets, self.ui.colors
        middle = y + 18
        w.glyph(x + 17, middle, icons.ICON_FA_MAGNIFYING_GLASS, colors.hint, 11)
        text = self.ui.pickers.entry(
            "##search", self._hint, self._text, x + 26, middle, self.width - 36
        )
        w.line(x + 1, y + SEARCH - 1, self.width - 2)
        return text

    def _keys(self, items):
        """Space also chooses one of several, without a search."""
        if self.ui.widgets.typing:
            return False  # a number below the lines has the keys
        if imgui.is_key_pressed(imgui.Key.tab, False):
            self.done = True
        # The backend has no key for Space and only passes on what it types.
        typed = imgui.get_io().input_queue_characters
        space = self._several and not self._searches and ord(" ") in typed
        return super()._keys(items) or space

    def _line(self, item, x, y, width, lit):
        w, colors = self.ui.widgets, self.ui.colors
        if lit:
            w.rect(x + 4, y - ROW / 2, width - 12, ROW, colors.hover)
        if self._several:
            w.box(x + 11, y, item.on)
        elif item.on:
            w.glyph(x + 16, y, icons.ICON_FA_CHECK, colors.bright, 10)
        left, right = x + 30, x + width - 14
        if item.cmap is not None:
            w.strip(map_colors(item.cmap, 58), left, y, 58, 12)
            left += 68
        if item.colors:
            w.strip(item.colors, right - 40, y, 40)
            right -= 50
        room, ink = right - left, colors.bright if lit or item.on else colors.text
        named = min(text_width(item.text), room * (0.62 if item.hint else 1))
        w.text(left, y, fit(item.text, named + 1), ink)
        room -= named + 12
        if item.curve is not None:
            w.curve(item.curve, right - 74, y, 74, 16, colors.bright)
        elif item.hint and room > 14:
            hint = fit(item.hint, room)
            w.text(right, y, hint, colors.text if lit else colors.hint, right=True)


class _Colors(Popup):
    """One color: automatic, one of the theme, any other from the field, or its name."""

    width, height = 236, 176

    def __init__(self, ui, key, view, rect, place):
        super().__init__(ui, key, view, rect)
        self._place = place  # of a row or label with a color of its own, None for all of them
        self._text = ""

    def _rule(self, color):
        rule = self.view.chosen
        if self._place is None:
            return replace(rule, by=ONE, color=color)
        return rule.with_own(*self._place, color)

    @property
    def _own(self):
        """The color that the user chose before, or None."""
        rule = self.view.chosen
        return rule.color if self._place is None else rule.own.get(self._place)

    def draw(self, x, y):
        w, colors = self.ui.widgets, self.ui.colors
        own = self._own
        chosen = shown = ()  # nothing, or one color in a tuple, where None is the automatic one
        if w.button("Auto", "auto", x + 8, y + 20, 44, on=own is None):
            chosen = (None,)
        if imgui.is_item_hovered():
            shown = (None,)
        for i, color in enumerate((colors.trace, colors.stack, *colors.labels)):
            left = x + 58 + 22 * i
            clicked, hot = w.target(color, f"swatch{i}", left - 3, y + 20, 22)
            w.rect(left, y + 12, 16, 16, color, 3)
            if hot or color == own:
                corners = (left - 3, y + 9), (left + 19, y + 31)
                imgui.get_window_draw_list().add_rect(*corners, u32(colors.bright), 5)
            if hot:
                shown = (color,)
            if clicked:
                chosen = (color,)
        pointed, taken = self._field(x + 8, y + 40, self.width - 16, 94)
        shown = (pointed,) if pointed else shown
        chosen = (taken,) if taken else chosen
        typed, entered = self._name(x + 8, y + self.height - 20, self.width - 16, shown, own)
        if typed and not shown:
            shown = (typed,)
        if entered:
            chosen = (typed,)
        if chosen:
            self.ui.viewer._set_rule(self.view, self._rule(*chosen))
            self.done = True
        else:
            self.ui.pickers.preview(shown or None, self._rule(*shown) if shown else None)

    def _field(self, x, y, width, height):
        """Every hue. Return the color under the pointer and one that was clicked."""
        imgui.set_cursor_screen_pos((x, y))
        clicked = imgui.invisible_button("Any color###shades", (width, height))
        # A drag can end beside the field, or with Esc, which keeps the old color.
        clicked |= imgui.is_item_deactivated() and imgui.is_mouse_released(0)
        lit = imgui.is_item_hovered() or imgui.is_item_active()
        draw, shades = imgui.get_window_draw_list(), _shades()
        across, down = SHADES
        dx, dy = width / across, height / down
        for j in range(down):
            for i in range(across):
                low = x + i * dx, y + j * dy
                high = low[0] + dx, low[1] + dy
                (a, b), (d, c) = shades[j][i : i + 2], shades[j + 1][i : i + 2]
                draw.add_rect_filled_multi_color(low, high, a, b, c, d)
        if not lit and not clicked:
            return None, None
        mouse = imgui.get_io().mouse_pos
        px, py = np.clip((mouse.x, mouse.y), (x, y), (x + width, y + height)).tolist()
        color = color_at((px - x) / width, (py - y) / height)
        draw.add_circle((px, py), 6, u32("#ffffff"), thickness=1.5)
        return color, color if clicked else None

    def _name(self, x, y, width, shown, own):
        """Type a name or a code. Return the color and whether Enter took it."""
        w, colors = self.ui.widgets, self.ui.colors
        w.rect(x, y - 12, width, 24, colors.surface)
        now = shown[0] if shown and shown[0] else own
        hint = color_name(now) if now else "Name or hex code"
        room = width - 20 - (52 if self._text else 0)
        self._text = self.ui.pickers.entry("##name", hint, self._text, x + 20, y, room)
        color = _typed_color(self._text) if self._text else None
        if square := color or now:
            w.square(x + 7, y, square)
        if color:
            w.text(x + width - 9, y, "Enter", colors.hint, right=True)
        return color, bool(color) and _entered()


class Pickers:
    """One popup at a time. What the pointer is on shows in the plots at once."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self._popup = self._asked = None
        self._shown = None  # the line or color that the plots preview
        self._early = False  # whether something was typed before the text field listened

    @property
    def open(self):
        return self._popup is not None

    def opened(self, *key):
        """Whether this list is open, so that the field that it belongs to stays lit."""
        return self._popup is not None and self._popup.key == key

    def ask(self, popup):
        """Open this one with the next draw, in place of any other."""
        self._asked = popup

    def list(self, key, view, rect, find, **options):
        """Offer the items that `find` returns for a typed text."""
        self._asked = _List(self.ui, key, view, rect, find, **options)

    def color(self, view, rect, place=None):
        """Offer colors for all of a view, or for one row or label of its own."""
        self._asked = _Colors(self.ui, ("color", view.name, place), view, rect, place)

    def swatch(self, view, name, role, x, y, color, place=None, alpha=1.0):
        """The color of a row, a label or a whole view. A click offers others."""
        w = self.ui.widgets
        clicked, hot = w.target(f"Color of {name}", role, x - 5, y, 20, 22)
        imgui.set_item_tooltip("Pick a color")
        w.square(x, y, color, alpha)
        if hot or self.opened("color", view.name, place):
            low, high = (x - 2, y - 7), (x + 12, y + 7)
            imgui.get_window_draw_list().add_rect(low, high, u32(self.ui.colors.bright), 4)
        if clicked:
            self.color(view, (x - 3, y - 12, 10, 24), place)

    def draw(self):
        if self._asked is not None:
            self.close()
            self._popup, self._asked = self._asked, None
            imgui.open_popup("##picker")
        popup = self._popup
        if popup is None:
            return
        x, y = popup.place()
        imgui.set_next_window_pos((x, y))
        imgui.set_next_window_size((popup.width, popup.height))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        imgui.push_style_var(imgui.StyleVar_.popup_rounding, 6)
        imgui.push_style_color(imgui.Col_.border, u32(self.ui.colors.rail))
        flags = imgui.WindowFlags_
        shown = imgui.begin_popup(
            "##picker", flags.no_move | flags.no_scrollbar | flags.no_scroll_with_mouse
        )
        imgui.pop_style_color()
        imgui.pop_style_var(2)
        if not shown:
            self.close()
            return
        viewer, view = self.viewer, popup.view
        # A probe shows the colors of its rows even while their own view is hidden.
        places = view, *(probe for probe in viewer.probe_views if probe.host is view)
        stale = popup.look != view.look or not any(map(viewer._has_plot, places))
        stale |= not popup.valid()
        leave = imgui.is_key_pressed(imgui.Key.escape) and not self.ui.widgets.typing
        if not stale:
            popup.draw(x, y)
        if stale or leave or popup.done:
            imgui.close_current_popup()
            self.close()
        imgui.end_popup()

    def close(self):
        self.preview(None, None)
        self._popup = None

    def forget(self, view):
        """Close a list about a view whose labels are others now."""
        if self._popup is not None and self._popup.view is view:
            self.close()

    def preview(self, name, rule):
        """Try a rule in the plots until the pointer goes on. None shows the chosen one."""
        if name == self._shown:
            return
        self._shown = name
        view = self._popup.view
        if rule is not None or view.preview is not None:
            view.preview = None if rule is None else (view.look, rule)
            self.viewer._repaint(view)

    def entry(self, label, hint, text, *place):
        """A text field that takes the keyboard whenever nothing else has it.

        It listens only from the second draw on. ImGui drops what is typed until then.
        """
        w = self.ui.widgets
        if imgui.is_any_item_active() or w.typing:
            return w.entry(label, hint, text, *place)
        imgui.set_keyboard_focus_here()
        early = "".join(map(chr, imgui.get_io().input_queue_characters))
        self._early |= bool(early)
        text = w.entry(label, hint, text + early, *place)
        if imgui.is_item_active():
            # All of the text is selected at first, so the next letter would replace it.
            if self._early:
                field = imgui.internal.get_input_text_state(imgui.get_item_id())
                field.reload_user_buf_and_move_to_end()
            self._early = False
        return text

    # What the colors of a view follow, and through which map.

    def sources(self, view):
        """Everything that the colors of this view can follow, with the words for it."""
        if view.look == "points" and view.points is None:
            return {}
        fields = view.color_fields
        words = {
            ONE: "One color",
            EACH: f"Each {view.noun}",
            VALUE: "Value",
            TIME: "Time",
            ROWS: "As its rows",
        }
        # An image and shares of one say nothing in a single color.
        offered = () if view.look == "image" or view.areas else (ONE,)
        offered = *offered, *self.viewer._color_words(view)
        found = {by: words.get(by, by) for by in offered if by not in fields}
        # Nor do IDs, or a field that has the same value everywhere.
        useful = {
            name: name
            for name, field in fields.items()
            if field.kind != "id" and not field.constant
        }
        found |= {by: by for by in offered if by in useful}
        found |= {by: by for by in useful if by not in ("start", "end")}
        by = view.follows(view.look, view.chosen)
        found.setdefault(by, by)
        return found

    def open_sources(self, view, rect):
        """Choose what the colors follow. Each source keeps its own map and limits."""

        def items():
            rule = view.chosen
            now = view.follows(view.look, rule)
            usual = view.follows(view.look, replace(rule, by=None))
            # The field is called "As labels" beside this list.
            labels = view.track.groups if view in self.viewer.panels else None
            for by, name in self.sources(view).items():
                # The usual one stays automatic, so that it goes along with other labels.
                new = replace(rule, by=None if by == usual else by)
                choose = partial(self.viewer._set_rule, view, new)
                colors = self._strip(view, new, by)
                hint = "labels" if labels and by == labels.name else ""
                yield Item(name, choose, by == now, hint, colors=colors, preview=new)

        self.list(
            ("sources", view.name),
            view,
            rect,
            lambda text: search(list(items()), text),
            hint="Search fields",
            foot=partial(self._source_foot, view),
        )

    def open_inputs(self, probe, rect):
        """Choose the input that a probe shows. It stays, also once it no longer follows."""

        def items():
            now, choose = probe.chosen_input, self.viewer.set_probe
            yield Item("Auto", partial(choose, probe.name), now is None, "first that follows")
            for name, view in probe.inputs.items():
                yield Item(name, partial(choose, probe.name, name), name == now, view.type_name)

        self.list(("inputs", probe.name), probe, rect, lambda text: search([*items()], text))

    def _source_foot(self, view, x, y, width):
        """The way back from every choice of colors, including those of single rows."""
        automatic = view.chosen == AUTOMATIC
        if self.ui.widgets.button("Auto", "auto", x + 8, y + 18, 52, on=automatic):
            self.viewer._set_rule(view, AUTOMATIC)
            self._popup.done = True  # like a choice from the lines
        imgui.set_item_tooltip("Leave all colors to viz")

    def _strip(self, view, rule, by):
        """What the rows, or the values of a line, would look like with this rule."""
        colors = self.ui.colors
        if view.look == "points":
            return used_colors(view.point_paint(rule))
        if view.look == "contacts":
            return used_colors(view.contact_paint(rule))
        if view.look == "rows" and (by != VALUE or by in view.fields):
            return used_colors(view.row_paint(view.primary.base, colors, rule))
        if by == ONE:
            return [u32(rule.color or colors.trace)]
        cmap, limits = rule.maps.get(by), rule.limits.get(by)
        if by == VALUE:
            paint, span = view.values, view.primary.span
        elif by == TIME:
            paint, span, limits = ValueColors(), None, (0.0, 1.0)
        else:  # another trace along the path, which may have colored it before
            other = self.viewer.views[by]
            paint = view.state.paints.get(by) or ValueColors(*other.value_kind)
            span = other.primary.span
            if all(q is None for q in (cmap, limits, span, paint.span, paint.kind)):
                return ()  # nothing tells yet which colors suit
        return used_colors(paint.trial(span, colors, cmap, limits))

    def open_map(self, view, rect):
        """Every map of cmap, those first that suit what the colors of this view stand for."""
        paint = view.paint
        has_ends = paint.limits is not None and paint.by != TIME and not full_turn(paint)
        self.list(
            ("map", view.name),
            view,
            rect,
            partial(self._maps, view, paint.suits),
            hint=f"Search {len(catalog())} color maps",
            width=268,
            most=13,
            foot=partial(self._map_foot, view, has_ends),
            foot_height=FOOT + 29 * has_ends,
            valid=lambda: view.paint.map is not None,
        )

    def _map_of(self, view, rule):
        """What the colors of a view follow with this rule, and the map that they take."""
        by = view.follows(view.look, rule)
        chosen = rule.maps.get(by)
        cmap = view.paint.automatic if chosen is None else colormap(chosen, self.ui.colors)
        return by, cmap

    @staticmethod
    def _with_map(rule, by, key, cmap):
        """Another map, by its key or automatic. A cyclic one spans one turn without limits."""
        rule = rule.with_map(by, key)
        return rule.with_limits(by, None) if cmap.kind == "cyclic" else rule

    def _maps(self, view, suits, text):
        """The lines of the list. A map that is tried out can change what suits, not them."""
        rule = view.chosen
        by, now = self._map_of(view, rule)
        items = []
        # The names of all maps can be typed with the end that turns them around.
        text = text.strip().lower()
        name = text.removesuffix("_r")
        for heading, maps in choices(suits, self.ui.colors, name):
            if heading:
                items.append(Item(heading))
            for m in maps:
                if name != text:
                    m = m.reversed
                elif m is now.reversed:  # a reversed one stays reversed
                    m = now
                new = self._with_map(rule, by, m.key or m, m)
                choose = partial(self.viewer._set_rule, view, new)
                items.append(Item(m.name, choose, m is now, m.source, cmap=m, preview=new))
        return items

    def _map_foot(self, view, has_ends, x, y, width):
        w, take = self.ui.widgets, partial(self.viewer._set_rule, view)
        # The arrows leave a map on screen that the buttons then change.
        rule = view.rule(view.look)
        by, now = self._map_of(view, rule)
        if w.button("Auto", "auto", x + 8, y + 18, 52, on=rule.maps.get(by) is None):
            take(self._with_map(view.chosen, by, None, view.paint.automatic))
        on = now.name.endswith("_r")
        w.face(x + 65, y + 18, 30, on)
        ink = self.ui.colors.bright if on else self.ui.colors.text
        sign = icons.ICON_FA_RIGHT_LEFT
        if w.icon(sign, "Reverse", "reverse", x + 80, y + 18, ink=ink, width=30):
            turned = now.reversed
            take(rule.with_map(by, turned.key or turned))
        limits = view.paint.limits
        if not has_ends or limits is None:
            return
        names, own = ("From", "To"), by in rule.limits
        changed, new = w.knobs("limit", limits, x + 8, y + 47, width - 16, names=names, own=own)
        if changed:
            take(rule.with_limits(by, new))
