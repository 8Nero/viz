"""The keyboard, gestures over the views and what is drawn on top of them."""

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import imgui_bundle
import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

# isort: split
# imgui-bundle must select GLFW before fastplotlib on macOS.
from fastplotlib.ui import ImguiWindow

from .. import code
from ..style.coloring import VALUE, full_turn
from ..style.overlays import PLATE, sample_dots, time_marks, wrapped_text
from ..style.scales import between, bounded
from ..style.theme import u32
from ..style.widgets import COMMAND, FONT_SIZE, ICON, Widgets, drag_total, dragged, fit
from .editing import Editing
from .find import Find
from .inspector import Inspector
from .legends import Legends
from .menus import Menus
from .moving import Moving
from .pickers import Pickers
from .ranges import Ranges
from .rulers import Rulers
from .sizes import DRAGGED
from .steps import Steps
from .thresholds import Thresholds
from .timeline import BAR, SPEEDS, Timeline
from .unsaved import Unsaved, ask_before_closing


class Shortcut(NamedTuple):
    label: str
    action: str  # the name of its command
    description: str
    events: list[str]  # two give the command -1 and 1, more of them their number from 1
    available: Callable = lambda viewer: True
    both: tuple = ()  # what each of two keys does

    @property
    def tip(self):
        return f"{self.description} ({self.label})"

    def each(self, command):
        """What every key does, as a text, the label of the key and a function."""
        if not self.both:
            return [(self.description, self.label, partial(command, None))]
        *held, first, second = self.label.split()
        keys = "  ".join([*held, first]), "  ".join([*held, second])
        return zip(self.both, keys, (partial(command, -1), partial(command, 1)))


def _has_intervals(viewer):
    return bool(viewer.intervals)


def _edits(viewer):
    return viewer.editing is not None and not viewer.controls.editing.busy


def _has_guides(viewer):
    return any(view.has_guides for view in viewer.views.values())


class Grab(NamedTuple):
    """A drag that began over a time plot. It moves the window unless it measures."""

    panel: object
    since: float | None = None  # the end of the measured time that stays where it is
    slip: float = 0.0  # pixels from the press to the end that moves
    kept: tuple | None = None  # the measured time that Esc brings back


# One table feeds the key handler, the tooltips, the menus and Find.
KEYS = [
    Shortcut("Space", "toggle", "Play or pause", [" "]),
    Shortcut(
        "←  →",
        "step",
        "Previous or next spike, event, interval, frame or sample",
        ["ArrowLeft", "ArrowRight"],
        both=(
            "Previous spike, event, interval, frame or sample",
            "Next spike, event, interval, frame or sample",
        ),
    ),
    Shortcut(
        "Shift  ←  →",
        "page",
        "Step a whole window",
        ["Shift+ArrowLeft", "Shift+ArrowRight"],
        both=("Step back by a whole window", "Step on by a whole window"),
    ),
    Shortcut(
        f"{COMMAND}  ←  →",
        "bound",
        "Start or end before or after, in the view clicked last",
        ["Control+ArrowLeft", "Control+ArrowRight"],
        lambda viewer: getattr(viewer.focused, "name", None) in viewer.controls.timeline.stamps,
        ("Go back to a start or end in the view", "Go on to a start or end in the view"),
    ),
    Shortcut(
        "Shift+Tab  Tab",
        "cycle",
        "Previous or next view, which the keys act on",
        ["Shift+Tab", "Tab"],
        lambda viewer: bool(viewer.controls.steps.stops),
        ("Go to the view before", "Go to the next view"),
    ),
    Shortcut(
        "↑  ↓",
        "choose",
        "Select another row of the view clicked last",
        ["ArrowUp", "ArrowDown"],
        lambda viewer: any(view.has_rows for view in (*viewer.time_panels, *viewer.tiles)),
        ("Select the row above", "Select the row below"),
    ),
    Shortcut(
        "−  +",
        "zoom",
        "Zoom time out or in",
        ["-", "+"],
        both=("Zoom time out", "Zoom time in"),
    ),
    Shortcut(
        "[  ]",
        "rate",
        "Slower or faster playback",
        ["[", "]"],
        both=("Play slower", "Play faster"),
    ),
    Shortcut(
        "Home  End",
        "edge",
        "Start or end of the data",
        ["Home", "End"],
        both=("Go to the start of the data", "Go to the end of the data"),
    ),
    Shortcut("L", "loop", "Loop the selection, the interval here or the window", ["l"]),
    Shortcut("I", "inspect", "Open or close the inspector", ["i"]),
    Shortcut("D", "session", "Show or fold the rows of the session", ["d"]),
    Shortcut("F", "fill", "Fill the window with the view clicked last, and back", ["f"]),
    Shortcut(
        "G",
        "guide",
        "Guides of the view clicked last, on or off",
        ["g"],
        _has_guides,
    ),
    Shortcut(
        "Shift G",
        "guides",
        "Guides of all views, on or off",
        ["Shift+g"],
        _has_guides,
    ),
    Shortcut("E", "edit", "Edit the intervals clicked last, or stop", ["e"], _has_intervals),
    Shortcut(
        "1 … 9",
        "paint",
        "Label the measured time or the selected interval under edit",
        list("123456789"),
        _edits,
    ),
    Shortcut("0", "clear", "Clear the measured time or the selected interval", ["0"], _edits),
    Shortcut("A", "add", "Add the measured time to the intervals under edit", ["a"], _edits),
    Shortcut("Delete", "remove", "Delete the selected interval under edit", ["Delete"], _edits),
    Shortcut(
        f"{COMMAND} Z",
        "undo",
        "Take back the last edit",
        ["Control+z"],
        lambda viewer: bool(viewer._changes.done),
    ),
    Shortcut(
        f"Shift {COMMAND} Z",
        "redo",
        "Make that edit again",
        ["Shift+Control+z"],
        lambda viewer: bool(viewer._changes.undone),
    ),
    Shortcut(
        f"{COMMAND} S",
        "save",
        "Save the intervals under edit or clicked last",
        ["Control+s"],
        _has_intervals,
    ),
    Shortcut("R", "reset", "Reset the window and all views", ["r"]),
    Shortcut("Backspace", "back", "Go back to the view before the last jump", ["Backspace"]),
    Shortcut(f"{COMMAND} C", "copy", "Copy the selection as Python", ["Control+c"]),
    Shortcut(f"/  or  {COMMAND} K", "find", "Find anything", ["/"]),
    Shortcut("?", "keys", "All keys and what the pointer does", ["?"]),
    Shortcut("Esc", "leave", "Close or let go, one thing at a time", ["Escape"]),
]
SHORTCUTS = {key.action: key for key in KEYS}
# The shortcut of each event, with what it gives its command.
BINDINGS = {
    event: (key, (-1, 1)[i] if len(key.events) == 2 else i + 1)
    for key in KEYS
    for i, event in enumerate(key.events)
}
# Other ways to type a shortcut.
SAME = {"=": "+", "Control+k": "/"}
HELD = "+", "=", "-"  # they go on while the system repeats their character
ARROWS = {
    "ArrowLeft": imgui.Key.left_arrow,
    "ArrowRight": imgui.Key.right_arrow,
    "ArrowUp": imgui.Key.up_arrow,
    "ArrowDown": imgui.Key.down_arrow,
}
MODIFIERS = {
    "Shift": imgui.Key.mod_shift,
    "Control": imgui.Key.mod_ctrl,
    "Alt": imgui.Key.mod_alt,
    "Meta": imgui.Key.mod_super,
}
REACH = 6  # pixels from an end of the measured time within which a drag takes it
REPEAT = 0.25, 0.1  # seconds before a held arrow repeats, and between its steps
# GLFW's keypad + and keypad Enter arrive under this one name. Only + also types a character.
KEYPAD_ENTER = chr(335)


def glfw_clipboard(canvas):
    """Let ImGui use the clipboard of the system in a desktop window. Return whether it can.

    By itself it keeps a private one, which only its own text fields see.
    """
    if "glfw" not in type(canvas).__module__:
        return False
    import glfw

    platform = imgui.get_platform_io()
    platform.platform_set_clipboard_text_fn = lambda _, text: glfw.set_clipboard_string(
        None, text
    )
    platform.platform_get_clipboard_text_fn = lambda _: (
        glfw.get_clipboard_string(None) or b""
    ).decode()
    return True


def _face(weight):
    """A face of Archivo. What it lacks, such as Greek, comes from Roboto, and then the icons."""
    own = Path(__file__).parents[1] / "fonts" / f"Archivo-{weight}.ttf"
    fonts = Path(imgui_bundle.__file__).parent / "assets" / "fonts"
    atlas, merge = imgui.get_io().fonts, imgui.ImFontConfig()
    merge.merge_mode = True
    face = atlas.add_font_from_file_ttf(str(own), FONT_SIZE)
    more = (
        fonts / "Roboto" / f"Roboto-{weight}.ttf",
        fonts / "Font_Awesome_6_Free-Solid-900.otf",
    )
    for path, size in zip(more, (FONT_SIZE, FONT_SIZE - 1)):
        atlas.add_font_from_file_ttf(str(path), size, merge)
    return face


class Controls(ImguiWindow):
    """A fixed edge window that also draws over the views, where the pointer acts."""

    shortcuts = SHORTCUTS

    def __init__(self, viewer, shown=True):
        super().__init__()
        self.viewer = viewer
        # Without its controls a figure keeps the pan, zoom, clicks and readings of its plots.
        self.shown = shown
        self.view_ids = {name: i for i, name in enumerate(viewer.views)}
        self._in_menu = False
        self._pressed = None  # a printable key still waiting for its character
        self._shifted = False  # whether Shift was down with the last key
        self._turn = "repeat"  # what the next character is: "first", "repeat" or "late"
        self._held = None  # an arrow that repeats and its shortcut
        self._down = False  # whether ImGui has seen that arrow go down
        self.hovered = None  # view under the pointer
        self._outside = False  # whether the pointer has left the window
        self._place = 0, 0  # where it was last
        self._turned = 0  # when it last pressed, let go, came or left
        self._pressed_view = None  # where the last press began, unless on a name
        self._grab = None  # the drag that began over a time plot
        self._pressed_range = None  # the measured time below the last press
        self._box = None  # the probe where a drag began, its place and that of the probe
        self._panned = 0.0, 0.0  # pixels of this drag, and those that moved the window
        self._scrolled = 0.0, 0.0, 0.0  # sideways and up in this gesture, and when it ends
        # Pixels of a swipe in one unit of the wheel. GLFW alone counts tenths of them, and
        # against the way of a browser.
        self._swipe = -10 if "glfw" in type(viewer.figure.canvas).__module__ else 100
        self._blocked = False  # whether a menu or a widget has the pointer
        self.pointer = None  # the time under the pointer, in a time plot or on a path
        self._item = None  # source position of the row under the pointer
        self._told = "", 0.0  # what happened last, in words, and when they go
        self._note = None  # a view, a few words about a gesture over it and when they go
        self.steps = Steps(viewer)
        self.widgets = Widgets()
        self.menus = Menus(self)
        self.pickers = Pickers(self)
        self.inspector = Inspector(self)
        self.legends = Legends(self)
        self.moving = Moving(self)
        self.editing = Editing(self)
        self.ranges = Ranges(self)
        self.thresholds = Thresholds(self)
        self.unsaved = Unsaved(self)
        self.rulers = Rulers(self)
        self.timeline = Timeline(self)
        self.find = Find(self)
        self.commands = self._commands()

        figure = viewer.figure
        figure.canvas.add_event_handler(
            self._drag,  # before ImGui and the cameras
            "pointer_down",
            "pointer_move",
            "pointer_up",
            "pointer_enter",
            "pointer_leave",
            "key_down",
            "resize",
            order=-100,
        )
        figure.canvas.add_event_handler(
            self._modifiers, "pointer_down", "wheel", "key_down", order=-100
        )
        figure.canvas.add_event_handler(self.inspector.swipe, "wheel", order=-100)
        if shown:
            figure.canvas.add_event_handler(self._key, "key_down")
            # Before ImGui, which keeps the characters of a text field to itself.
            figure.canvas.add_event_handler(self._char, "char", order=-100)
        figure.canvas.add_event_handler(
            self._pointer, "pointer_enter", "pointer_leave", "pointer_move"
        )
        imgui.set_current_context(self._imgui)
        self._clipboard = glfw_clipboard(viewer.figure.canvas)
        ask_before_closing(viewer)
        self.font, self.widgets.bold = map(_face, ("Regular", "Bold"))
        self.set_theme(viewer.palette)
        figure.add_imgui_window(self, location="bottom", size=BAR if shown else 0)
        figure.add_imgui_window(self.inspector, location="right", size=0)

    def set_theme(self, colors):
        self.colors = self.widgets.colors = colors
        imgui.set_current_context(self._imgui)
        style = imgui.get_style()
        style.frame_rounding = 4
        style.popup_rounding = 8
        style.popup_border_size = 1
        style.window_rounding = style.window_border_size = 0
        style.item_spacing = (8, 5)
        style.frame_padding = (6, 4)
        slots = {
            imgui.Col_.window_bg: colors.surface,
            imgui.Col_.popup_bg: colors.raised,
            imgui.Col_.border: colors.divider,
            imgui.Col_.separator: colors.divider,
            imgui.Col_.text: colors.text,
            imgui.Col_.text_disabled: colors.hint,
            imgui.Col_.frame_bg: colors.rail,
            imgui.Col_.frame_bg_hovered: colors.hover,
            imgui.Col_.frame_bg_active: colors.hover,
            imgui.Col_.button_hovered: colors.hover,
            imgui.Col_.button_active: colors.hover,
            imgui.Col_.header: colors.hover,
            imgui.Col_.header_hovered: colors.hover,
            imgui.Col_.header_active: colors.hover,
            imgui.Col_.text_selected_bg: colors.surface,
            imgui.Col_.input_text_cursor: colors.bright,
            imgui.Col_.check_mark: colors.bright,
            imgui.Col_.scrollbar_bg: colors.raised,
            imgui.Col_.scrollbar_grab: colors.muted,
            imgui.Col_.scrollbar_grab_hovered: colors.text,
            imgui.Col_.scrollbar_grab_active: colors.text,
            imgui.Col_.nav_cursor: colors.muted,  # the menu row that the arrows reached
        }
        for slot, color in slots.items():
            style.set_color_(slot, imgui.color_convert_u32_to_float4(u32(color)))
        # Buttons are bare glyphs until the pointer is over them.
        style.set_color_(imgui.Col_.button, (0, 0, 0, 0))

    def _commands(self):
        """What each shortcut does, given -1 or 1 for one of two keys, else a digit or None."""
        viewer, steps, editing = self.viewer, self.steps, self.editing
        return {
            "toggle": lambda _: viewer.pause() if viewer.playing else viewer.play(viewer.speed),
            "step": lambda n: steps.step(n > 0),
            "page": steps.slide,
            "bound": lambda n: steps.bound(n > 0),
            "cycle": lambda n: steps.cycle(n > 0),
            "choose": lambda n: steps.choose(n > 0),
            "zoom": lambda n: viewer._zoom(2.0**-n),
            "rate": self._rate,
            "edge": lambda n: viewer.jump(viewer.stop if n > 0 else viewer.start),
            "loop": lambda _: steps.toggle_loop(),
            "inspect": lambda _: self.inspector.toggle(),
            "session": lambda _: self.timeline.toggle(),
            "fill": self._fill,
            "guide": self._guide,
            "guides": self._guides,
            "edit": lambda _: editing.toggle(),
            "paint": editing.paint,
            "clear": lambda _: editing.clear(),
            "add": lambda _: editing.add(),
            "remove": lambda _: editing.remove(),
            "undo": self._undo,
            "redo": lambda _: viewer.redo(),
            "save": lambda _: editing.save(),
            "reset": lambda _: viewer.reset(),
            # The key that deletes on a Mac has this name.
            "back": lambda _: viewer.back() if editing.picked is None else editing.remove(),
            "copy": lambda _: self.copy(partial(code.selection, viewer)),
            "find": lambda _: self.find.open(),
            "keys": lambda _: self.find.open(keys=True),
            "leave": self._leave,
        }

    def run(self, action, given=None):
        """Do what a shortcut does, as its key or a click on its button."""
        self.commands[action](given)

    def _rate(self, sign):
        # The nearest listed speed on that side of any speed set from Python.
        options = [s for s in SPEEDS[::sign] if sign * (s - self.viewer.speed) > 0]
        if options:
            self.viewer.speed = options[0]

    def _fill(self, _):
        viewer = self.viewer
        if viewer.maximized:
            viewer.maximize()
        elif viewer.focused is not None and viewer.focused.visible:
            viewer.maximize(viewer.focused.name)
        else:
            self.tell_hidden()

    def _guide(self, _):
        view = self.viewer.focused
        if view is not None and view.visible and view.has_guides:
            self.switch_guides(view)

    def _guides(self, _):
        self.viewer.guides = not self.viewer.guides

    def _undo(self, _):
        self.editing.cancel()
        self.viewer.undo()

    def switch_guides(self, view):
        """Keep the names and values of a view on screen, or leave them to the pointer."""
        self.viewer.show_guides(view.name, not view.guides)

    def drop_drag(self):
        """Take back what a drag measured or a box, or leave what was dragged where it is.

        Return whether there was a drag over the plots.
        """
        if self.editing.cancel() or self.thresholds.cancel():
            return True
        grab, box, picture = self._grab, self._box, self._pressed_view
        self._grab = self._box = self._pressed_view = None
        if box is not None:
            probe, _, _ = box
            boxed, probe.trial = probe.trial is not None, None
            return boxed
        if not imgui.is_mouse_dragging(0):
            return False
        if grab is not None:
            if grab.since is not None:
                self.viewer.range = grab.kept
        elif picture in self.viewer.tiles:
            picture.subplot.controller.enabled = False  # until the next draw
        else:
            return False
        return True

    def _leave(self, _):
        viewer = self.viewer
        if self.drop_drag():
            return
        selected = viewer.selected is not None and viewer._in_sight(viewer.selected)
        if selected or viewer.range is not None:
            self.steps.release()
        elif viewer.editing is not None:
            viewer.editing = None
        elif viewer.maximized:
            viewer.maximize()
        elif self.inspector.view is not None:
            self.inspector.close()
        elif self.steps.target is not None:
            self.steps.release()
        elif self.timeline.open:
            self.timeline.toggle()
        elif self.steps.line is not None:
            self.steps.release()

    # Actions without a key.

    def switch_theme(self):
        self.viewer.theme = "light" if self.viewer.theme == "dark" else "dark"

    def invert_contacts(self, probe):
        """Swap the kept and the hidden contacts of a probe view."""
        self._keep(probe, ~probe.link.selected)

    def keep_shank(self, probe, shank, more=False):
        """Show one shank, or all if it was alone. With `more` it only joins or leaves."""
        self._keep(probe, probe.link.keep(shank, more), amend=more)

    def keep_all(self, probe):
        """Bring all contacts of a probe view back."""
        self._keep(probe, np.ones_like(probe.link.selected))

    def _keep(self, probe, kept, amend=False):
        """Show these contacts wherever the rows follow the probe. None of them means all."""
        link = probe.link
        kept = kept if kept.any() else ~kept
        self.viewer._select_probe(link, kept, link.step, link.targets, amend)

    def copy_look(self):
        """Copy whatever differs from what viz.show(session) does by itself."""
        self.copy(partial(code.look, self.viewer))

    def copy(self, write):
        """Take the Python that a function writes to the clipboard, and tell about it."""
        try:
            text = write()
        except code.Unwritable as reason:
            self.tell(str(reason))
            return
        lines = len(text.splitlines())
        if not text:
            self.tell("Nothing to copy. viz.show(session) looks like this by itself")
        elif self._clipboard:
            imgui.set_current_context(self._imgui)
            imgui.set_clipboard_text(text)
            self.tell(f"Copied {text if lines == 1 else f'{lines} lines of Python'}")
        else:  # the browser of a notebook keeps its clipboard to itself
            shown = text if lines == 1 else f"print(viewer.code()) shows the {lines} lines"
            self.tell(f"No clipboard here. {shown}")

    def forget(self, view, fields):
        """Drop what is kept about a view and the fields that it had, after new data."""
        self.menus.close()
        self.editing.forget(view)
        self.pickers.forget(view)
        self.inspector.forget(view, fields)
        self.find.forget(view)
        self.timeline.renew(view)

    def tell(self, text):
        """Say in a few words at the bottom what a key or a menu has done."""
        self._told = text, perf_counter() + 2.4
        self.viewer._wake(2.5)  # until it is gone

    def tell_hidden(self):
        """Say why a key does nothing for the view clicked last, which can be a row below."""
        view, key = self.viewer.focused, self.shortcuts["session"].label
        if view is not None:
            self.tell(f"{view.name} is hidden. Click its name in the session ({key})")

    def note(self, view):
        """What a gesture over this view has just changed, or None."""
        if self._note is not None and self._note[0] is view:
            _, text, until = self._note
            if perf_counter() < until:
                return text
        return None

    @property
    def _imgui(self):
        """The ImGui context of this figure. Between two frames another one can be current."""
        return self.viewer.figure.imgui_renderer.imgui_context

    @property
    def _typing(self):
        """Whether the keys go to a field, even if it only listens from the next frame on."""
        wanted = self._imgui.io.want_text_input or self._imgui.want_text_input_next_frame > 0
        return wanted or self.rulers.typing or self.widgets.typing or self.find.opened

    def _key(self, event):
        """Act on a named key. A printable one waits for the character that it types."""
        key = event["key"]
        # Cmd on a Mac and Ctrl elsewhere are the same.
        modifiers = {"Control" if name == "Meta" else name for name in event["modifiers"]}
        self._late_key()
        self._shifted = "Shift" in modifiers
        self._turn, self._held, self._down = "first", None, False
        # ImGui stops letters and arrows while a field has the keyboard, but not punctuation.
        if self._typing or modifiers - {"Shift", "Control"}:
            if key == KEYPAD_ENTER:
                self._pressed = key
        elif len(key) > 1:
            # Esc also ends a drag that needs Shift.
            shortcut = key if key == "Escape" else "+".join([*sorted(modifiers), key])
            self._act(shortcut)
            if key in ARROWS:
                self._held = ARROWS[key], shortcut
        elif "Control" in modifiers:
            self._act(f"Control+{key.lower()}")  # it types no character
        else:
            self._pressed = key

    def _char(self, event):
        """Follow the keyboard layout. GLFW names keys by their place on a US keyboard."""
        text, place, turn = event["data"] or "", self._pressed, self._turn
        self._pressed, self._turn = None, "repeat"
        if turn == "late":  # its key has acted already
            event["stop_propagation"] = True
        if not text.isascii():
            text = place  # Greek and Cyrillic letters keep the US place
        wanted = turn == "first" or (turn == "repeat" and text in HELD)
        if text and wanted and not self._typing and self._act(text):
            event["stop_propagation"] = True  # or it would be the first one in Find

    def _late_key(self):
        """Act on a printable key without a character, which some backends never send."""
        key, self._pressed = self._pressed, None
        if key is None:
            return
        if key == KEYPAD_ENTER and (self._typing or self._in_menu):
            for down in (True, False):  # it does what the main one does
                self._imgui.io.add_key_event(imgui.Key.keypad_enter, down)
        elif not self._typing:
            self._turn = "late"  # a character that still comes must not act again
            if key == "/" and self._shifted:
                key = "?"  # GLFW names the key by its place
            self._act(key)

    def _repeat(self):
        """Go on while an arrow is held. The canvas drops the key repeats of the system."""
        if self._held is None:
            return
        key, shortcut = self._held
        busy = self._typing or self._in_menu or imgui.is_mouse_down(0)
        before, self._down = self._down, imgui.is_key_down(key)
        # ImGui can take the press a frame late, after a click or the end of the last press.
        if busy or (before and not self._down):
            self._held = None
        elif before and imgui.get_key_pressed_amount(key, *REPEAT):
            self._act(shortcut)  # the press itself has acted already

    def _act(self, key):
        """Do what a shortcut stands for. Return whether there is one."""
        if self._in_menu:
            return False  # its keys must not reach the plots behind it
        if len(key) == 1:
            key = key.lower()
        key = SAME.get(key, key)
        binding = BINDINGS.get(key)
        # By the key, because Caps Lock types capitals too.
        if self._shifted and (len(key) == 1 or key.startswith("Control+")):
            binding = BINDINGS.get(f"Shift+{key}", binding)
        if binding is None:
            return False
        shortcut, given = binding
        if shortcut.available(self.viewer):
            self.run(shortcut.action, given)
        return True

    def _pointer(self, event):
        io, kind = self._imgui.io, event["event_type"]
        self._outside = kind == "pointer_leave"
        if self._outside:
            self._held = None  # a notebook that loses the focus never sees the key go up
            # ImGui would keep the last place and its tooltip. A drag goes on out there.
            if not any(io.mouse_down):
                io.add_mouse_pos_event(-imgui.FLT_MAX, -imgui.FLT_MAX)
        elif kind == "pointer_enter":
            io.add_mouse_pos_event(*self._place)  # it may not have moved in between
        else:
            self._place = event["x"], event["y"]

    def _drag(self, event):
        """Let a border or a drag of a view have the event before ImGui and the cameras.

        ImGui keeps the keys while the pointer holds one of its widgets, so Esc lets go here.
        """
        io, kind = self._imgui.io, event["event_type"]
        imgui.set_current_context(self._imgui)  # another viewer can have drawn last
        # A notebook holds a move back for up to 20 ms and sends all else at once. So a press and
        # a release bring their own place, and a move from before the last change is left out.
        if kind == "pointer_move":
            if event["time_stamp"] < self._turned:
                event["stop_propagation"] = True
                return
            if io.mouse_down[0] and not event["buttons"]:
                io.add_mouse_button_event(0, False)  # the release went to another window
        elif kind.startswith("pointer"):
            self._turned = event["time_stamp"]
            if kind in ("pointer_down", "pointer_up"):
                io.add_mouse_pos_event(event["x"], event["y"])
        self.moving.handle(event)
        held = io.mouse_down[0] and self._imgui.active_id and not io.want_text_input
        if kind == "key_down" and event["key"] == "Escape" and held:
            imgui.internal.clear_active_id()
            event["stop_propagation"] = True

    def _modifiers(self, event):
        """Tell ImGui which modifiers are down now.

        By itself it follows their keys, but a notebook never sees one that goes down or up in
        another cell, tab or window.
        """
        for name, key in MODIFIERS.items():
            self._imgui.io.add_key_event(key, name in event["modifiers"])

    def draw(self):
        """Report a failing widget and keep the window drawing.

        ImGui rejects every later frame once one ends inside an open window, menu or font.
        """
        state = imgui.internal.ErrorRecoveryState()
        imgui.internal.error_recovery_store_state(state)
        try:
            self._draw()
        except Exception as exc:  # noqa: BLE001 (the viewer reports it)
            io = imgui.get_io()
            # Close what the widget left open without raising or printing on every frame.
            io.config_error_recovery_enable_assert = False
            io.config_error_recovery_enable_debug_log = False
            imgui.internal.error_recovery_try_to_recover_state(state)
            io.config_error_recovery_enable_assert = True
            io.config_error_recovery_enable_debug_log = True
            self.viewer._report(exc)
        self.viewer._notice()

    def _draw(self):
        self._late_key()
        self._repeat()
        imgui.push_font(self.font, FONT_SIZE)
        self._plots()
        self._link_rows()
        if self.shown:
            self._tools()
        self.moving.draw()
        # The rest can change what the plots show, so it comes after their picture.
        self.inspector.show()
        self.rulers.draw()
        if self.shown:
            self.timeline.draw()
        self.legends.settle()
        self.menus.draw()
        self.unsaved.draw()
        self.pickers.draw()
        self.viewer._point(*self.inspector.pointed)
        self.widgets.settle()
        self.find.draw()
        self._message()
        self.viewer._read_ahead()
        # Only an open menu takes the arrows, Enter and Escape. Elsewhere they are shortcuts,
        # and a list that opens from the inspector reads them itself.
        io, navigation = imgui.get_io(), imgui.ConfigFlags_.nav_enable_keyboard
        if imgui.is_popup_open("", imgui.PopupFlags_.any_popup) and not self.pickers.open:
            io.config_flags |= navigation
        else:
            io.config_flags &= ~navigation
        imgui.pop_font()

    def _link_rows(self):
        """Light the contact of the row under the pointer, and the other rows on it.

        The pointer can rest on it in a plot or in the table of the inspector.
        """
        view, row = self.hovered, self._item
        if row is None:
            view, row, _ = self.viewer._pointed
        if row is None:
            return
        for probe in self.viewer.probe_views:
            site = probe.link.site(view.name, row)
            if site is None or not probe.visible:
                continue
            probe.ring(site)
            for panel in self.viewer.time_panels:
                sites = probe.link.contacts.get(panel.name)
                if sites is not None and panel is not view and panel.primary.enabled:
                    # The selected one stands out already.
                    others = panel.order != panel.picked
                    panel.highlight_rows(others & (sites[panel.order] == site))

    def _plots(self):
        """Draw against the clock used for this frame, even if input seeks ahead."""
        viewer = self.viewer
        io = imgui.get_io()
        if viewer._fault is not None:
            # Drawn first, because any part below may be the one that fails.
            front = imgui.get_foreground_draw_list()
            wrap = max(200, io.display_size.x - 20)
            size = imgui.calc_text_size(viewer._fault, wrap_width=wrap)
            x = max(10, (io.display_size.x - size.x) / 2)
            bottom = min(36 + size.y, io.display_size.y - self.size)
            low, high = (x - 8, 26), (x + size.x + 8, bottom)
            front.push_clip_rect(low, high)
            front.add_rect_filled(low, high, u32(self.colors.raised), 4)
            wrapped_text(front, (x, 31), self.colors.error, viewer._fault, wrap)
            front.pop_clip_rect()
        self._item = None
        self.moving.draw_borders()
        self._in_menu = popup = imgui.is_popup_open("", imgui.PopupFlags_.any_popup)
        if popup and not self._typing and imgui.is_key_pressed(imgui.Key.escape):
            # ImGui leaves one level at a time, and a submenu under the pointer opens again.
            imgui.internal.close_popup_to_level(0, True)
        if not popup:  # an open menu keeps the view it belongs to, wherever the pointer goes
            inside = (
                view
                for view in viewer.views.values()
                if view.visible and view.subplot.viewport.is_inside(*io.mouse_pos)
            )
            self.hovered = None if self._outside else next(inside, None)
        self._blocked = popup or io.want_capture_mouse
        capture = self._blocked or self.moving.busy or self._outside
        hovered = None if capture else self.hovered
        # The first click of two can have closed a window that lay over this plot.
        twice = imgui.is_mouse_double_clicked(0) and self._pressed_view is hovered
        if imgui.is_mouse_clicked(0):
            self._pressed_view = hovered
        grabbed = (self._grab or self._box) is not None and imgui.is_mouse_dragging(0)
        grabbed |= (self.editing.busy or self.thresholds.busy) and imgui.is_mouse_dragging(0)
        hover = None if hovered is None or grabbed else self._aim(hovered)
        self.pointer = self.rulers.pointed if hover is None else hover.time
        for view in viewer.tiles:
            here = hover if view is hovered else None
            waiting, problem = viewer._view_waiting(view), viewer._problem(view)
            if view in viewer.spatial_panels:
                view.state.overlay(here, waiting, problem)
                if here is not None and view.state.axis is not None:
                    self.legends.point((view, view.state.axis), view.state.tip)
            else:
                view.overlay(here, waiting, problem)
            over_name = self.legends.draw(view, here)
            if over_name and imgui.is_mouse_clicked(0):
                self._pressed_view = None
            if view not in viewer.probe_views:  # which has no camera to move
                controller = view.subplot.controller
                controller.enabled = not capture
                # A drag of the name moves the view and not the picture. The wheel still zooms.
                controller.let(not over_name)
        over_name = self._time_plots(hovered, hover)
        if not over_name and (self.editing.busy or self._edits_end(hovered)):
            self.editing.draw(hovered)
        self._gestures(hovered, hover, twice, over_name)

    def _aim(self, view):
        """What is under the pointer in this view."""
        x, y = imgui.get_io().mouse_pos
        if view not in self.viewer.panels:
            return view.hover_at(x, y)
        if view.state is not None:
            return view.state.hover_at(x, y)
        _, top, _, height = view.subplot.viewport.rect
        return view.hover_at(self._time_at(view, x), (y - top) / max(1, height))

    def _time_at(self, panel, x):
        left, _, width, _ = panel.subplot.viewport.rect
        return self.viewer.center + ((x - left) / max(1, width) - 0.5) * self.viewer.span

    def _time_plots(self, hovered, hover):
        """Paint marks beneath the name lines. Return if the pointer is on one of those."""
        viewer = self.viewer
        panels, window = viewer.time_panels, viewer._window
        if not panels:
            return False
        for panel in panels:
            here = hover if panel is hovered else None
            if panel.areas:
                panel.areas.point(here and here.item)
            panel.overlay(
                window,
                viewer._view_waiting(panel),
                viewer._problem(panel),
                here,
            )
        epoch, chosen = viewer._picked_interval, viewer.selected
        time_marks(
            panels,
            window,
            epoch,
            epoch and chosen.primary.ink(chosen.picked)[0],
            viewer.range,
            self.pointer,
            hovered,
        )
        draw, colors = imgui.get_background_draw_list(), self.colors
        if hovered in panels and hover is not None and hover.row is not None:
            sample_dots(
                draw, hovered, window, hover.time, hover.row, colors.bright, colors.surface
            )
        # The cursor must not cover the readings in a corner, so they come after it.
        over = [self.legends.draw(p, hover if p is hovered else None) for p in panels]
        return any(over)

    def _gestures(self, hovered, hover, twice, over_name):
        """Drag, scroll and click over the plots."""
        viewer, io = self.viewer, imgui.get_io()
        timed = hovered in viewer.time_panels
        # A drag belongs to the plot where it began, wherever the pointer goes. One that
        # began in a spatial view must not move time.
        if imgui.is_mouse_clicked(0):
            if not twice:  # the first click of two lets go of the measured time
                self._pressed_range = self._range_at(hovered, hover) if timed else None
            self._grab = None
            if timed and not over_name:
                if io.key_shift:
                    self._grab = Grab(hovered, hover.time)
                elif not (self._edits_end(hovered) and self.editing.press(hovered)):
                    self._grab = self._end_at(hovered)
                    if self._grab is None and not self.thresholds.press(hovered):
                        self._grab = Grab(hovered)
            self._panned = 0.0, 0.0
            if over_name:
                self._pressed_view = None
            self._box = None
            # The name of a view has taken its press already.
            if hovered in viewer.probe_views and self._pressed_view is hovered:
                self._box = hovered, tuple(io.mouse_pos), hovered.subplot.viewport.rect
        self.editing.drag()
        self.thresholds.drag()
        total = drag_total()
        if self._box is not None:
            self._drag_box(*self._box)
        if self._grab is not None and total is not None:
            panel = self._grab.panel
            if self._grab.since is not None:
                self._measure(self._grab)
            elif total.x != self._panned[0]:
                # Beyond an end of the session the window waits for the pointer to come back.
                per_second = max(1, panel.subplot.viewport.rect[2]) / viewer.span  # pixels
                before, applied = viewer.center, self._panned[1]
                viewer._pan(before - (total.x - applied) / per_second)
                self._panned = total.x, applied + (before - viewer.center) * per_second
        if imgui.is_mouse_down(0):
            on_end = self._grab is not None and self._grab.kept is not None
        else:
            on_end = timed and not over_name and self._end_at(hovered) is not None
        if on_end:
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        elif self.thresholds.busy or (
            timed and not over_name and self.thresholds.near(hovered)
        ):
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ns)
        if hover is None:
            return
        if timed:
            self.scroll(hovered, hover.time)
        if over_name:
            return
        if hovered in viewer.spatial_panels and hovered.state.turning:
            return  # what was meant is no longer under the pointer
        if hovered in viewer.probe_views:
            self._item = hover.item
        if timed:
            if hover.row is not None and hovered.has_rows:
                self._item = hover.item
            if self.shown and imgui.is_mouse_clicked(1):
                if hit := hovered.interval_hit(hover.time, io.mouse_pos.y):
                    self.menus.open_band(*hit)
        if self.editing.busy:
            return  # a second press soon after the first one takes the end again
        if twice:
            self._fit(hovered, hover)
        elif self._clicked(hovered):
            self._click(hovered, hover)

    def _drag_box(self, probe, start, place):
        """Try the contacts in the box in the probe, and keep them once it is let go."""
        if not probe.visible or probe.subplot.viewport.rect != place:
            probe.trial = self._box = None  # the box lies over other contacts now
            return
        if dragged():
            end = tuple(imgui.get_io().mouse_pos)
            probe.trial = probe.inside(start, end)
            probe.box(start, end)
            self.viewer._focus(probe)
        if not imgui.is_mouse_down(0):
            kept, probe.trial, self._box = probe.trial, None, None
            if kept is not None:
                self._keep(probe, kept)

    def scroll(self, panel, t):
        """Zoom, move the window or size the marks. The sum of a gesture tells if it goes sideways.

        On the timeline there is no panel with marks to size. With Cmd or Ctrl that one zooms and
        moves itself.
        """
        io, viewer, now = imgui.get_io(), self.viewer, perf_counter()
        sideways, up = io.mouse_wheel_h, io.mouse_wheel
        if not (sideways or up):
            return
        across, along, until = self._scrolled
        if now >= until:  # another gesture begins
            across = along = 0.0
        across, along = across + sideways, along + up
        self._scrolled = across, along, now + 0.2
        flat = abs(across) > abs(along)
        if panel is None and (io.key_ctrl or io.key_super):
            if flat:
                self.timeline.pan(self._swipe * sideways)
            elif up:
                self.timeline.zoom(2 ** (-up / 4))
        elif io.key_alt and panel is not None and self.shown:
            # macOS turns the wheel sideways while Shift is held.
            self._resize_marks(panel, up or sideways, io.key_shift)
        elif flat:
            width = viewer._pixels if panel is None else panel.subplot.viewport.rect[2]
            viewer._pan(viewer.center + self._swipe * sideways * viewer.span / max(1, width))
        elif up:
            viewer._zoom(2 ** (-up / 4), t)

    def _range_at(self, panel, hover):
        """The measured time if the pointer is on it or next to one of its ends, or None."""
        measured = self.viewer.range
        if measured is None or hover is None:
            return None
        inside = measured[0] <= hover.time <= measured[1]
        return measured if inside or self._end_at(panel) else None

    def _end_at(self, panel):
        """The drag of the end of the measured time next to the pointer, or None."""
        viewer = self.viewer
        if viewer.range is None:
            return None
        left, _, width, _ = panel.subplot.viewport.rect
        x, ends = imgui.get_io().mouse_pos.x, viewer.range
        slips = [left + (0.5 + (t - viewer.center) / viewer.span) * width - x for t in ends]
        k = int(abs(slips[1]) < abs(slips[0]))
        if abs(slips[k]) > REACH or not left <= x + slips[k] <= left + width:
            return None
        return Grab(panel, ends[1 - k], slips[k], ends)

    def _edits_end(self, panel):
        """Whether a press here takes the end of an interval under edit.

        The end of the measured time goes first only if it is closer. Both lie at one place
        after that time got a label.
        """
        away = self.editing.away(panel)
        if away is None:
            return False
        measured = self._end_at(panel)
        return measured is None or away <= round(abs(measured.slip))

    def _measure(self, grab):
        """Select the time from the end that stays to the pointer. The ruler tells its length."""
        viewer, (panel, since, slip, _) = self.viewer, grab
        left, _, width, _ = panel.subplot.viewport.rect
        x = min(max(imgui.get_io().mouse_pos.x + slip, left), left + width)
        ends = (
            min(max(t, viewer.start), viewer.stop) for t in (since, self._time_at(panel, x))
        )
        start, stop = sorted(ends)
        viewer.range = (start, stop) if start < stop else None
        viewer._focus(panel)

    def _fit(self, view, hover):
        """Frame the measured time or the interval under a double-click, or reset another view."""
        viewer = self.viewer
        if view in viewer.time_panels and self._pressed_range is not None:
            viewer.range = self._pressed_range
            viewer.frame(*viewer.range)
        elif view in viewer.time_panels and view.track.kind == "intervals":
            start, stop = (0, 0) if hover.item is None else view.track.support[hover.item]
            if start < stop:
                viewer.frame(start, stop)
        elif view in viewer.probe_views:
            self.keep_all(view)
        else:
            viewer._reset_view(view)

    def _clicked(self, view):
        """Whether a press just ended where it began on this view, and is not a second click."""
        io = imgui.get_io()
        return (
            imgui.is_mouse_released(0)
            and view is self._pressed_view
            and view is self.hovered
            and io.mouse_clicked_last_count[0] == 1
            and not dragged()
        )

    def _click(self, view, hover):
        """Take the cursor there and select what was hit. Nothing there lets go."""
        viewer, io = self.viewer, imgui.get_io()
        if view in viewer.spatial_panels and view.state.axis is not None:
            view.state.look_along(view.state.axis)
            self.focus(view)
            return
        shank = view.shank_at(*io.mouse_pos) if view in viewer.probe_views else None
        if shank is not None:
            self.keep_shank(view, shank, more=io.key_shift)
        # A sample of a path selects nothing.
        elif hover.cell is None or view not in viewer.spatial_panels:
            viewer._select(view, hover.item)
        self.focus(view)
        t = hover.time if hover.snap is None else hover.snap
        if t is not None:
            viewer.seek(t)

    def focus(self, view):
        """Let the keys act on a view, and an open inspector tell about it if it can."""
        self.viewer._focus(view)
        self.steps.free = False
        if self.inspector.view is not None and self.viewer._has_plot(view):
            self.inspector.open(view)

    def _resize_marks(self, panel, wheel, shift):
        """Size what this plot draws, by the wheel, without opening the inspector."""
        viewer = self.viewer
        factor = math.exp(0.4 * wheel)
        if not shift and panel.can_adjust_gain:
            panel.set_gain(panel.scale.gain * factor)
            text = f"Gain {panel.scale.gain:.2g}×"
        elif not shift and panel.heatmap:
            paint = panel.heatmap.paint
            if paint.fitted is None or full_turn(paint):
                return  # nothing is loaded yet, or an angle has its whole turn
            low, high = paint.limits
            fixed = low if low >= 0 else (low + high) / 2
            now = high - low
            # Stay where the two ends still differ.
            usual = paint.fitted[1] - paint.fitted[0]
            share = bounded(now / factor, now, 1e-4 * usual, 1e4 * usual) / now
            limits = tuple(fixed + (end - fixed) * share for end in (low, high))
            viewer._set_rule(panel, panel.chosen.with_limits(VALUE, limits))
            text = f"{between(limits)} {panel.value_unit}".rstrip()
        else:
            name = "width" if shift else "height"
            if name not in panel.sizes:
                return
            now = getattr(panel.marks, name)
            size = bounded(now * factor, now, *DRAGGED)
            viewer._set_marks(panel, **{name: size})
            text = f"{name.capitalize()} {size:.2g}×"
        self._note = panel, text, perf_counter() + 1.4
        viewer._wake(1.5)  # until it is gone

    def icon(self, label, tip):
        """A bare glyph with a tooltip."""
        pressed = imgui.button(label, ICON)
        imgui.set_item_tooltip(tip)
        return pressed

    def _message(self):
        text, until = self._told
        if perf_counter() >= until:
            return
        draw, size = imgui.get_foreground_draw_list(), imgui.get_io().display_size
        text = fit(text, size.x - 68)
        width = imgui.calc_text_size(text).x + 28
        # Above the rulers, with the time of the cursor.
        x, y = round((size.x - width) / 2), size.y - self.size - 60
        self.widgets.card(x, y, width, 30, 5, draw)
        draw.add_text((x + 14, y + 8), u32(self.colors.bright), text)

    def _tools(self):
        """Fill the window with the view under the pointer, or close it."""
        view = self.hovered
        if view is None or not view.visible or self.moving.busy:
            return  # Python can hide a view while its menu keeps it
        left, top, width, height = view.subplot.viewport.rect
        flags = imgui.WindowFlags_
        place = left + width - 4, top + min(4, (height - ICON[1]) / 2)
        imgui.set_next_window_pos(place, imgui.Cond_.always, (1, 0))
        imgui.set_next_window_bg_alpha(PLATE)
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (0, 0))
        imgui.push_style_var(imgui.StyleVar_.window_rounding, 4)
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        imgui.begin(
            "##tools",
            None,
            flags.no_decoration
            | flags.always_auto_resize
            | flags.no_saved_settings
            | flags.no_move
            | flags.no_focus_on_appearing
            | flags.no_nav,
        )
        imgui.pop_style_var(2)  # this window has them now, and tooltips keep the defaults
        imgui.push_id(self.view_ids[view.name])
        v = self.viewer
        # The name of a narrow view needs the room of the other button.
        if v.maximized or (len(v.placed.views) > 1 and width >= 160):
            if self.icon(
                icons.ICON_FA_COMPRESS if v.maximized else icons.ICON_FA_EXPAND,
                "Bring the others back" if v.maximized else "Fill the window",
            ):
                v.maximize(None if v.maximized else view.name)
                self.hovered = None
            imgui.same_line()
        if self.icon(icons.ICON_FA_XMARK, "Close") and self.widgets.once:
            v.hide(view.name)
            self.hovered = None
        imgui.pop_id()
        imgui.end()
        imgui.pop_style_var()
