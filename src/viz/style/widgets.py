"""Text, controls and cards in one quiet style, for everything around the plots."""

import math
import re
import sys
from bisect import bisect_left
from contextlib import contextmanager
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from .scales import seconds, within
from .theme import u32

COMMAND = "Cmd" if sys.platform == "darwin" else "Ctrl"
FONT_SIZE = 14  # of most words, 12 px in the units of a web page
NAME = 15  # of names and values in the plots and of the labels of a setting
ICON = 24, 22  # hit target of a bare glyph
TOOLS_WIDTH = 2 * ICON[0] + 10  # room beside a view's name for its two buttons
SHORT_LIST = 12  # longer lists get a search field
HEIGHT = 24  # of a field, a knob or a choice
GRIP = 7  # pixels from a handle of a histogram that are meant for it
FOCUS = 3  # draws until a new text field has to be active
EYES = icons.ICON_FA_EYE_SLASH, icons.ICON_FA_EYE  # of what is hidden and what is shown
MINUS = re.compile(r"(?<![\w.)\]-])-(?=\.?[\dπ])")  # not in 2026-12-23, A-1 or 1e-5


def widget_label(text, role):
    """Show literal hashes, then give ImGui an ID independent of the visible text."""
    # ImGui hides everything after ## and starts the ID over at ###. A zero-width space breaks
    # up user-supplied hashes, also in a role that names an input or a field.
    literal, role = (str(part).replace("#", "#\u200b") for part in (text, role))
    return f"{literal}###{role}"


def drag_total():
    """Pixels from the press to the pointer, also on the frame that ends the drag, or None.

    ImGui recognizes a drag after 6 px. Adding up the steps from there would lose those.
    """
    held = imgui.is_mouse_down(0) or imgui.is_mouse_released(0)
    return imgui.get_mouse_drag_delta(0, 0) if held and dragged() else None


def dragged():
    """Whether the pointer has left the place of the last press far enough to make it a drag."""
    io = imgui.get_io()
    farthest = io.mouse_drag_max_distance_sqr[0]
    if imgui.is_mouse_released(0):  # ImGui no longer measures in this frame
        total = imgui.get_mouse_drag_delta(0, 0)
        farthest = max(farthest, total.x**2 + total.y**2)
    return farthest >= io.mouse_drag_threshold**2


def type_number(label, value, form, focus):
    """A text field for a number. ImGui's own drags and sliders hold a float32, which cannot
    tell samples apart late in a long recording.

    It opens with a `focus` of FOCUS. Return what is left of that, or None once the field is
    done, and the number that Enter took, if any.
    """
    if focus == FOCUS:
        imgui.set_keyboard_focus_here()
    flags = imgui.InputTextFlags_.enter_returns_true | imgui.InputTextFlags_.auto_select_all
    entered, typed = imgui.input_double(label, value, 0, 0, form, flags)
    # nan and 1e999 are numbers to ImGui.
    return _listening(focus, entered), typed if entered and math.isfinite(typed) else None


def _listening(focus, entered):
    """What is left of FOCUS for the last text field, or None once it is done."""
    # ImGui takes a draw or two to pass on the focus, which Find can take away.
    active = imgui.is_item_active()
    focus = 0 if active else max(0, focus - 1)
    return None if entered or not (focus or active) else focus


def typeset(text):
    """A text as it is drawn, with a true minus before numbers.

    Only the drawing has it, so that labels can still be found, copied and typed.
    """
    return MINUS.sub("\u2212", text) if "-" in text else text


def text_width(text):
    return imgui.calc_text_size(typeset(text)).x


def fit(text, room):
    """As much of a text as one line has room for, with an ellipsis where it is cut."""
    text = " ".join(text.splitlines())
    if text_width(text) <= room:
        return text
    # The index of the first length that is too wide is also the last length that fits.
    lengths = range(1, len(text))
    cut = bisect_left(lengths, True, key=lambda n: text_width(text[:n] + "…") > room)
    return text[: max(1, cut)].rstrip() + "…"


def fit_name(text, room):
    """The same with the cut in the middle, because long names often differ only at the end."""
    text = " ".join(text.splitlines())
    if text_width(text) <= room:
        return text

    def kept(n):
        return f"{text[: (n + 1) // 2].rstrip()}…{text[len(text) - n // 2 :].lstrip()}"

    lengths = range(1, len(text))
    return kept(max(1, bisect_left(lengths, True, key=lambda n: text_width(kept(n)) > room)))


@lru_cache(maxsize=512)
def map_colors(cmap, count):
    """A few colors of a map, packed for a preview. The same map is always the same object."""
    return [u32(color) for color in cmap.strip(count)]


class Held(NamedTuple):
    """What the pointer holds in a histogram."""

    role: str
    ends: tuple  # of the axis, which stays in place meanwhile
    part: str  # "low", "high" or "line"
    away: float  # pixels from there to the pointer
    limits: tuple  # at the press
    twice: bool  # whether this is the second click of two, as long as nothing has moved


class Widgets:
    """Controls at a place in the present window. `y` is always the middle of a line.

    Each one is an invisible button under a drawing. Its text can come from the user, so the
    role alone identifies it to ImGui.
    """

    def __init__(self):
        self.colors = None  # the palette of the figure
        self.bold = None  # the face of names and of what is chosen
        self._held = None  # what a knob had at the press
        self._moved = False  # whether the pointer has left the place of the press
        self._typing = None  # the knob whose number is typed
        self._text = ""  # what its field says
        self._fresh = False  # whether the click that opened it can still become a double-click
        self._put = (
            None  # the histogram that got its line by the last press, and the one before
        )
        self._drawn = False  # whether this draw had it
        self._focus = None  # what is left of FOCUS for its text field
        self._scrolled = {}  # the scroll position of each list
        self._ends = None  # what is `Held` in a histogram

    @property
    def typing(self):
        """Whether a number is being typed, which then has the keyboard."""
        return self._typing is not None

    def settle(self):
        """End the typing if this draw no longer had the knob, such as after another view."""
        if not self._drawn:
            self._typing = None
        self._drawn = False

    @property
    def once(self):
        """Whether a click is not the second of two, for buttons that close or move something.

        The first click brings something else under the pointer, which must not get the second.
        """
        return imgui.get_io().mouse_clicked_last_count[0] < 2

    def tip(self, text):
        """All of a long text for the last item, in as many lines as it needs."""
        if imgui.begin_item_tooltip():
            imgui.push_text_wrap_pos(420)
            imgui.text_unformatted(text)
            imgui.pop_text_wrap_pos()
            imgui.end_tooltip()

    @contextmanager
    def font(self, bold=False, size=0.0):
        """Write in bold or in another size. Without either all stays as it is."""
        imgui.push_font(self.bold if bold else None, size)
        try:
            yield
        finally:
            imgui.pop_font()

    def width(self, text, bold=False):
        with self.font(bold):
            return text_width(text)

    def text(self, x, y, text, ink, *, right=False, bold=False):
        """Write from x on, or up to x."""
        with self.font(bold):
            left = x - text_width(text) if right else x
            # Whole pixels keep small text sharp. Half of one always goes up, unlike in round(),
            # or lines at half pixels would lie at uneven distances.
            top = y - imgui.get_font_size() / 2
            position = math.ceil(left - 0.5), math.ceil(top - 0.5)
            imgui.get_window_draw_list().add_text(position, u32(ink), typeset(text))

    def middle(self, x, y, width, text, ink, *, bold=False):
        """Write in the middle of a width."""
        with self.font(bold):
            self.text(x + (width - text_width(text)) / 2, y, text, ink, bold=bold)

    def glyph(self, x, y, icon, ink, size):
        """An icon with its center at this place."""
        imgui.push_font(None, size)
        extent = imgui.calc_text_size(icon)
        position = x - extent.x / 2, y - extent.y / 2
        imgui.get_window_draw_list().add_text(position, u32(ink), icon)
        imgui.pop_font()

    def card(self, x, y, width, height, rounding, draw=None):
        """The ground of what lies above the rest, with an edge around it."""
        draw = draw or imgui.get_window_draw_list()
        corners = (x, y), (x + width, y + height)
        draw.add_rect_filled(*corners, u32(self.colors.raised), rounding)
        draw.add_rect(*corners, u32(self.colors.rail), rounding)

    def rect(self, x, y, width, height, ink, rounding=4.0, alpha=1.0):
        draw = imgui.get_window_draw_list()
        draw.add_rect_filled((x, y), (x + width, y + height), u32(ink, alpha), rounding)

    def line(self, x, y, width):
        """Keep two parts of a window apart."""
        self.rect(x, math.floor(y), width, 1, self.colors.divider, 0)

    def target(self, text, role, x, y, width, height=HEIGHT):
        """An invisible button. Return whether it was clicked and whether it is lit."""
        imgui.set_cursor_screen_pos((x, y - height / 2))
        clicked = imgui.invisible_button(widget_label(text, role), (max(1, width), height))
        return clicked, imgui.is_item_hovered() or imgui.is_item_active()

    def points_at(self, y, height):
        """Whether the pointer is on this line of the window, also while a button there is held."""
        held = imgui.HoveredFlags_.allow_when_blocked_by_active_item
        away = imgui.get_io().mouse_pos.y - y
        return imgui.is_window_hovered(held) and -height / 2 <= away < height / 2

    def face(self, x, y, width, hot):
        """The background of a control."""
        ink = self.colors.hover if hot else self.colors.surface
        self.rect(x, y - HEIGHT / 2, width, HEIGHT, ink)

    def choice(self, role, texts, active, x, y, width, *, signs=()):
        """A few options side by side. Return the index of another one that was clicked.

        A glyph in `signs` stands for the text at its place, which is then its tooltip.
        """
        self.face(x, y, width, False)
        step = width / len(texts)
        chosen = None
        for i, text in enumerate(texts):
            left = x + i * step
            clicked, hot = self.target(text, f"{role}{i}", left, y, step)
            if hot or i == active:
                alpha = 1.0 if i == active else 0.6
                self.rect(left + 2, y - 10, step - 4, 20, self.colors.hover, 3, alpha)
            ink = self.colors.bright if i == active else self.colors.text
            if i < len(signs) and signs[i]:
                imgui.set_item_tooltip(text)
                self.glyph(left + step / 2, y, signs[i], ink, 12)
            else:
                self.middle(left, y, step, fit(text, step - 2), ink, bold=i == active)
            if clicked and i != active:
                chosen = i
        return chosen

    def field(self, text, role, x, y, width, *, opened=False):
        """What was chosen from a list. A click opens the list."""
        clicked, hot = self.target(text, role, x, y, width)
        hot = hot or opened
        self.face(x, y, width, hot)
        ink = self.colors.bright if hot else self.colors.text
        self.text(x + 8, y, fit(text, width - 28), ink)
        self.arrow(x + width - 12, y, hot)
        return clicked

    def arrow(self, x, y, hot):
        """The sign of a field that opens a list."""
        ink = self.colors.bright if hot else self.colors.hint
        self.glyph(x, y, icons.ICON_FA_CHEVRON_DOWN, ink, 8)

    def knob(
        self, name, role, text, value, move, x, y, width, *, own, held=None, unit="", about=""
    ):
        """A number to drag, or to type after a click. Return whether it changed and the new one.

        A new one of None means automatic. Typing the old one again counts as a change. With a
        `unit` of s it is a length of time, which can be typed in other units as well.
        `move` gets what was `held` at the press, or else the value, and the pixels since then.
        An `own` number is one that the user chose. Without a name it stands in the middle.
        """
        key = imgui.get_id(role)
        if self._typing == key:
            self._drawn = True
            return self._entry(role, value, x, y, width, seconds if unit else float)
        colors = self.colors
        _, hot = self.target(name or text, role, x, y, width)
        if imgui.is_item_activated():
            self._held = value if held is None else held
            self._moved = False
        self.face(x, y, width, hot)
        if name:
            self.text(x + 7, y, name, colors.text if hot or own else colors.hint)
            # What viz chose stands back behind what the user did.
            ink = colors.bright if own else colors.text if hot else colors.muted
            self.text(x + width - 7, y, text, ink, right=True, bold=own)
        else:
            cut = fit(text, width - 8)
            self.middle(x, y, width, cut, colors.bright if own else colors.text, bold=own)
        if hot:
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        if imgui.is_item_hovered():
            tip = "Drag, or click to type. Double-click for automatic"
            about = about or ("" if name or cut == text else text)  # what it is, or all of it
            imgui.set_item_tooltip(f"{about}\n{tip}".strip())
            if imgui.is_mouse_double_clicked(0):
                self._held = None
                return True, None
        if self._held is not None and (imgui.is_item_active() or imgui.is_item_deactivated()):
            # A knob follows at once, without the 6 px that make a drag over a plot.
            pixels = imgui.get_mouse_drag_delta(0, 0).x
            self._moved |= pixels != 0
            new = move(self._held, pixels) if self._moved else value
            if imgui.is_item_deactivated():
                self._held = None
                # Esc lets go of the knob as well, without a release.
                if not self._moved and self.once and imgui.is_mouse_released(0):
                    self._typing, self._focus, self._drawn = key, FOCUS, True
                    digits = max(6, sum(map(str.isdecimal, text)))  # at least those on show
                    self._text, self._fresh = f"{value:.{digits}g} {unit}".strip(), True
            return new != value, new
        return False, value

    def knobs(self, role, limits, x, y, width, *, names=("", ""), own, known=True):
        """Two knobs for a range. Return whether it changed and the new one, None for auto.

        Before it is `known`, an end can only be typed. Ends that would cross change nothing.
        """
        low, high = limits
        half, changed, new = (width - 5) / 2, False, limits
        for i, (name, value) in enumerate(zip(names, limits)):
            moved, end = self.knob(
                name,
                f"{role}{i}",
                within(value, high - low) if known else "auto",
                value,
                lambda held, pixels, i=i: held[i] + pixels * known / 160 * (held[1] - held[0]),
                x + i * (half + 5),
                y,
                half,
                own=own,
                held=limits,
            )
            if moved and end is None:
                changed, new = True, None
            elif moved:
                asked = (low, end) if i else (end, high)
                if asked[0] < asked[1]:
                    changed, new = True, asked
        return changed, new

    def _entry(self, role, value, x, y, width, read):
        """The same number as text. Enter takes it, or automatic if there is none."""
        imgui.set_cursor_screen_pos((x, y - imgui.get_frame_height() / 2))
        imgui.set_next_item_width(width)
        if self._focus == FOCUS:
            imgui.set_keyboard_focus_here()
        flags = imgui.InputTextFlags_.enter_returns_true | imgui.InputTextFlags_.auto_select_all
        entered, typed = imgui.input_text_with_hint(f"##type {role}", "auto", self._text, flags)
        self._focus = _listening(self._focus, entered)
        if self._fresh and imgui.is_mouse_clicked(0):  # the first press since it opened
            self._fresh = False
            if imgui.is_item_hovered() and imgui.is_mouse_double_clicked(0):
                self._typing = None
                imgui.internal.clear_active_id()  # its field would keep the keyboard
                return True, None
        if self._focus is None:
            self._typing = None
        if not entered:
            return False, value
        if typed == self._text:  # which can have fewer digits
            return True, value
        if not typed.strip():
            return True, None
        try:
            new = read(typed.replace("\u2212", "-"))
        except ValueError:
            return False, value
        return (True, new) if math.isfinite(new) else (False, value)

    def entry(self, label, hint, text, x, y, width, flags=0):
        """A text field without a frame of its own."""
        imgui.set_cursor_screen_pos((x, y - imgui.get_frame_height() / 2))
        imgui.set_next_item_width(width)
        slots = imgui.Col_.frame_bg, imgui.Col_.frame_bg_hovered, imgui.Col_.frame_bg_active
        for slot in slots:
            imgui.push_style_color(slot, 0)
        _, text = imgui.input_text_with_hint(label, hint, text, flags)
        imgui.pop_style_color(len(slots))
        return text

    def held_ends(self, role):
        """The ends of a histogram during a drag, so that it does not move under the pointer."""
        return self._ends.ends if self._ends and self._ends.role == role else None

    @staticmethod
    def between(limits, ends, x, width):
        """The left edge and the width of what lies between two limits."""
        low, high = (
            min(1, max(0, (value - ends[0]) / (ends[1] - ends[0]))) for value in limits
        )
        return x + low * width, max(2, (high - low) * width)

    def histogram(
        self,
        text,
        role,
        counts,
        ends,
        limits,
        x,
        y,
        width,
        *,
        handles=True,
        middle=None,
        lined=False,
        line=None,
        below=False,
    ):
        """A histogram with a handle at each limit. Return the limits and the value of the line.

        Limits of None are automatic. `y` is the middle of the bars. The handles never meet and
        never leave the ends. The turn of an angle has none. Around a `middle` both move.
        If it is `lined`, a press beside the handles puts a dashed line there, and a double-click
        on the line takes it away. The bars that the line finds are lit: those above, or `below`.
        """
        base = y + 8
        imgui.set_cursor_screen_pos((x - 8, base - 24))
        imgui.invisible_button(widget_label(text, role), (width + 16, 36))
        active, mouse = imgui.is_item_active(), imgui.get_io().mouse_pos.x
        new, value = limits, line

        def place(number):
            return x + width * min(1, max(0, (number - ends[0]) / (ends[1] - ends[0])))

        if handles and (active or imgui.is_item_hovered()):
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        tip = "Drag an end" if handles else "An angle spans its whole turn"
        if lined:
            tip += " or the line" if line is not None else ", or click for a threshold"
        imgui.set_item_tooltip(tip + "\nDouble-click for automatic" * handles)
        if handles and imgui.is_item_activated():
            parts = {"low": place(limits[0]), "high": place(limits[1])}
            if line is not None:
                parts = {"line": place(line), **parts}
            part = min(parts, key=lambda name: abs(mouse - parts[name]))
            away, twice = mouse - parts[part], imgui.is_mouse_double_clicked(0)
            if lined and abs(away) > GRIP:
                part, away = "line", 0
                value = float(np.interp(mouse, (x, x + width), ends))
                self._put = role, line  # a second click takes this back
            elif not (twice and self._put and self._put[0] == role):
                self._put = None
            away = away if abs(away) <= GRIP else 0
            self._ends = Held(role, ends, part, away, limits, twice)
        held = self._ends if self.held_ends(role) else None
        if active and held and imgui.get_mouse_drag_delta(0, 0).x:
            self._ends = held._replace(twice=False)
            at = float(np.interp(mouse - held.away, (x, x + width), ends))
            (low, high), gap = held.limits, 0.02 * (ends[1] - ends[0])
            if held.part == "line":
                value = at
            elif middle is not None:
                half = max(abs(at - middle), gap / 2)
                new = middle - half, middle + half
            elif held.part == "high":
                new = low, min(ends[1], max(at, low + gap))
            else:
                new = max(ends[0], min(at, high - gap)), high
        elif held and held.part != "line" and active:
            new = held.limits  # as they were, until the pointer moves
        if not active and held:
            if held.twice and imgui.is_mouse_released(0):
                if held.part == "line" and not self._put:
                    value = None
                else:
                    new = None
                    value = self._put[1] if self._put else line
            self._ends = None
        half = width / len(counts) / 2
        left, right = map(place, limits if new is None else new)
        at = None if value is None else place(value)

        def lit(middle):
            found = at is None or (middle > at) != below
            return found and left - half < middle < right + half

        self._bars(counts, x, base, width, lit)
        for edge in (left, right) if handles else ():
            self._handle(edge, base)
        if at is not None:
            for k in range(5):  # dashed, as in the plot
                self.rect(at - 1, base - 24 + 6 * k, 2, 4, self.colors.bright, 0)
        return new, value

    def _bars(self, counts, x, base, width, lit):
        step, most = width / len(counts), max(1, counts.max())
        for i in np.flatnonzero(counts):
            tall, at = max(1.5, 22 * counts[i] / most), x + i * step
            alpha = 0.8 if lit(at + step / 2) else 0.25
            self.rect(at, base - tall, step, tall, self.colors.stack, 0, alpha)

    def _handle(self, at, base):
        self.rect(at - 1, base - 22, 2, 27, self.colors.bright, 0)
        circle = (at, base + 6), 4, u32(self.colors.bright)
        imgui.get_window_draw_list().add_circle_filled(*circle)

    def switch(self, text, role, on, x, y, width):
        """A line with a switch at its right end. Return whether it was clicked."""
        colors = self.colors
        clicked, hot = self.target(text, role, x - 6, y, width + 12, 26)
        with self.font(size=NAME):
            self.text(x, y, fit(text, width - 36), colors.bright if hot else colors.text)
        right = x + width
        self.rect(right - 26, y - 7, 26, 14, colors.bright if on else colors.rail, 7)
        middle = right - 7 if on else right - 19
        ink = u32(colors.raised if on else colors.hint)
        imgui.get_window_draw_list().add_circle_filled((middle, y), 5, ink)
        return clicked

    def icon(self, glyph, tip, role, x, y, *, ink=None, size=12, width=26):
        """A bare glyph with its center at this place. Return whether it was clicked."""
        clicked, hot = self.target(tip, role, x - width / 2, y, width)
        imgui.set_item_tooltip(tip)
        self.glyph(x, y, glyph, self.colors.bright if hot else ink or self.colors.hint, size)
        return clicked

    def eye(self, shown, tip, role, x, y):
        """Whether something is on show. Return whether it was clicked, to change that."""
        ink = self.colors.text if shown else self.colors.muted
        return self.icon(EYES[bool(shown)], tip, role, x, y, ink=ink, size=11, width=22)

    def button(self, text, role, x, y, width, *, on=False, idle=False):
        """A word to click. An `idle` one stands back, as it would do nothing now."""
        clicked, hot = self.target(text, role, x, y, width)
        self.face(x, y, width, hot or on)
        ink = self.colors.bright if hot or on else self.colors.text
        ink = self.colors.muted if idle else ink
        self.middle(x, y, width, fit(text, width - 8), ink, bold=on)
        return clicked

    def strip(self, colors, x, y, width, height=10):
        """Colors side by side, already packed for ImGui."""
        draw = imgui.get_window_draw_list()
        step = width / len(colors)
        for i, color in enumerate(colors):
            left = x + i * step
            draw.add_rect_filled((left, y - height / 2), (left + step, y + height / 2), color)

    def box(self, x, y, on):
        """The box of a line that can be ticked."""
        draw = imgui.get_window_draw_list()
        if on:
            self.rect(x, y - 6, 12, 12, self.colors.bright, 2.5)
            self.glyph(x + 6, y, icons.ICON_FA_CHECK, self.colors.raised, 9)
        else:
            draw.add_rect((x, y - 6), (x + 12, y + 6), u32(self.colors.muted), 2.5)

    def square(self, x, y, color, alpha=1.0):
        """The color of a row or a label."""
        self.rect(x, y - 5, 10, 10, color, 2.5, alpha)

    def curve(self, values, x, y, width, height, ink):
        """A list of numbers, such as a waveform, drawn as it is."""
        count = int(width)
        if len(values) > 2 * count:  # the lowest and the highest value of each pixel
            starts = np.arange(count) * len(values) // count
            ends = np.fmin.reduceat(values, starts), np.fmax.reduceat(values, starts)
            values = np.column_stack(ends).ravel()
        known = np.isfinite(values)
        if not known.any():
            return
        low, high = values[known].min(), values[known].max()
        xs = np.linspace(x, x + width, len(values)) if len(values) > 1 else x + width / 2
        bottom = low if high > low else low - 0.5  # equal numbers lie in the middle
        ys = y + height * (0.5 - (values - bottom) / (high - low or 1))
        points = np.column_stack((xs, ys))
        draw = imgui.get_window_draw_list()
        edges = np.flatnonzero(np.diff(known, prepend=False, append=False))
        for start, stop in edges.reshape(-1, 2):
            if stop - start == 1:
                draw.add_circle_filled(tuple(points[start]), 1.5, u32(ink))
            else:
                draw.add_polyline(points[start:stop].tolist(), u32(ink), 1.3, 0)

    def rows(self, name, x, y, width, height, count, row_height, reveal, *, still=False):
        """Yield the position and the middle of each row in view of a scrolling list.

        `reveal` is a row to bring into view. The wheel does not move a `still` list. Read the
        generator to its end.
        """
        scroll = self._scrolled.get(name, 0.0)
        seen = reveal is None or scroll <= reveal * row_height <= scroll + height - row_height
        if not seen:
            # Just into view, at the upper or the lower edge, or into the middle if it is far.
            edges = reveal * row_height, (reveal + 1) * row_height - height
            near = min(edges, key=lambda edge: abs(edge - scroll))
            far = abs(near - scroll) > 2 * row_height
            scroll = (reveal + 0.5) * row_height - height / 2 if far else near
            imgui.set_next_window_scroll((-1, max(0.0, scroll)))
        imgui.set_next_window_content_size((0, count * row_height))
        imgui.set_cursor_screen_pos((x, y))
        imgui.push_style_var(imgui.StyleVar_.scrollbar_size, 6)
        imgui.push_style_color(imgui.Col_.scrollbar_bg, 0)
        flags = imgui.WindowFlags_.no_nav
        if still:
            flags |= imgui.WindowFlags_.no_scroll_with_mouse
        shown = imgui.begin_child(name, (width, height), 0, flags)
        imgui.pop_style_color()
        imgui.pop_style_var()
        if shown:
            self._scrolled[name] = scroll = imgui.get_scroll_y()
            first = int(scroll // row_height)
            for i in range(first, min(count, first + math.ceil(height / row_height) + 1)):
                yield i, y - scroll + (i + 0.5) * row_height
        imgui.end_child()
