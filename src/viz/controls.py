"""One slim bar with a menu, tools on the view under the pointer, and the keyboard."""

import math
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import imgui_bundle
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

# isort: split
# imgui-bundle must select GLFW before fastplotlib on macOS.
from fastplotlib.ui import ImguiWindow

from . import theme
from .probe_window import ProbeWindow, drag_total
from .scales import visible_time
from .theme import u32
from .views import LABEL, PLATE, TIME_BAR, time_bar_host, timeline, wrapped_text


def _gain_panels(viewer):
    return [p for p in viewer.time_panels if p.can_adjust_gain]


def _has_axes(viewer):
    return bool(viewer.time_panels or viewer.spatial_panels)


def _can_jump(viewer):
    if any(track.has_visible_categories for track in viewer.intervals):
        return True  # an interval set is a target even without its row
    return any(
        (p.track.kind == "events" and p.primary.enabled) or p.interval is not None
        for p in viewer.time_panels
    )


class Shortcut(NamedTuple):
    label: str
    action: str
    description: str
    events: list[str]  # two events call the action with -1 and +1
    available: Callable = lambda viewer: True


# One table feeds the key handler, the tooltips, the menu and the help overlay.
KEYS = [
    Shortcut("Space", "toggle", "Play or pause", [" "]),
    Shortcut("←  →", "step", "Step a quarter window", ["ArrowLeft", "ArrowRight"]),
    Shortcut(
        "Shift ←  →", "page", "Step a whole window", ["Shift+ArrowLeft", "Shift+ArrowRight"]
    ),
    Shortcut("↓  ↑", "zoom", "Zoom time out or in", ["ArrowDown", "ArrowUp"]),
    Shortcut("P  N", "jump", "Previous or next interval or event", ["p", "n"], _can_jump),
    Shortcut(
        "Ctrl ←  →",
        "jump",
        "Same as P and N",
        ["Control+ArrowLeft", "Control+ArrowRight"],
        _can_jump,
    ),
    Shortcut(
        "Comma  Period",
        "frame",
        "Previous or next video frame",
        [",", "."],
        lambda viewer: any(cam.visible for cam in viewer.cameras.values()),
    ),
    Shortcut("[  ]", "rate", "Slower or faster playback", ["[", "]"]),
    Shortcut("Home  End", "edge", "Start or end of the data", ["Home", "End"]),
    Shortcut("Backspace", "back", "Go back to the view before the last jump", ["Backspace"]),
    Shortcut("L", "loop", "Loop the interval at the cursor, else the window", ["l"]),
    Shortcut(
        "−  +",
        "amplitude",
        "Adjust amplitude over a trace",
        ["-", "+"],
        lambda viewer: bool(_gain_panels(viewer)),
    ),
    Shortcut(
        "S", "scales", "Show or hide the scale bars", ["s"], lambda v: bool(v.time_panels)
    ),
    Shortcut("A", "axes", "Show or hide boxed axes", ["a"], _has_axes),
    Shortcut("T", "theme", "Switch dark and light themes", ["t"]),
    Shortcut("R", "reset", "Reset time and refit views", ["r"]),
    Shortcut("?", "help", "Show or hide this list", ["?"]),
    Shortcut(
        "Esc", "leave", "Close a menu, then the key list, then a maximized panel", ["Escape"]
    ),
]
SPEEDS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
FONT_SIZE = 14
MIN_LEGEND_HEIGHT = 8 * FONT_SIZE
ICON = 24, 22  # hit target of a bare glyph
TOOLS_WIDTH = 4 * ICON[0] + 10
SHORT_LIST = 12  # longer lists get a search field and a scrolling viewport
ARROWS = {
    "ArrowLeft": imgui.Key.left_arrow,
    "ArrowRight": imgui.Key.right_arrow,
    "ArrowUp": imgui.Key.up_arrow,
    "ArrowDown": imgui.Key.down_arrow,
}
REPEAT = 0.25, 0.1  # seconds before a held arrow repeats, and between its steps
# GLFW's keypad + and keypad Enter arrive under this one name. Only + also types a character.
KEYPAD_ENTER = chr(335)
# What , . - [ and ] type on US and European keyboards while Shift is held to read values.
UNSHIFTED = {"<": ",", ";": ",", ">": ".", ":": ".", "_": "-", "{": "[", "}": "]"}
HEADER = object()
DURATION = object()  # a real metadata column can also be named "Duration"
CATEGORY_MAPS = [(HEADER, "Categories"), *((p, p) for p in theme.CATEGORIES)]
NUMERIC_MAPS = [
    *CATEGORY_MAPS,
    (HEADER, "Cyclic"),
    *((p, "shifted" if p == "twilight_shifted" else p) for p in theme.CYCLIC),
    (HEADER, "Perceptually uniform"),
    *((p, p) for p in theme.UNIFORM),
    (HEADER, "Sequential"),
    *((p, p) for p in theme.SEQUENTIAL),
]


def _label(text, role, index=""):
    """Show literal hashes, then give ImGui an ID independent of the visible text."""
    # ImGui hides everything after ##. A zero-width space breaks up user-supplied
    # hashes, including a trailing # immediately before our own ### ID marker.
    literal = str(text).replace("#", "#\u200b")
    return f"{literal}###{role}{index}"


def _choice(label, active):
    """Check the current option and only apply a change when another is chosen."""
    return imgui.menu_item(label, "", active)[0] and not active


def _drop_option(viewer, source, target):
    """A drop can also restore a hidden layer or pin automatic bands."""
    kind, issue = viewer.layer_option(target, source)
    existing = target.layers.get(source.name)
    if existing is not None and existing.visible and source.track is not viewer._automatic:
        issue = "Layer already present"
    return existing, kind, issue


def _can_drop_layer(viewer, source):
    for target in viewer.time_panels:
        if target is not source:
            _, _, issue = _drop_option(viewer, source, target)
            if not issue:
                return True
    return False


def _grip_tip(viewer, view):
    if view in viewer.tiles:
        if not viewer.time_panels:
            return "Drag sideways to reorder"
        if len(viewer.tiles) == 1:
            return "Drag above or below the time plots"
        return "Drag sideways to reorder, or up or down to move the row"
    if len(viewer.time_panels) == 1:
        return "Drag above or below the spatial views"
    if _can_drop_layer(viewer, view):
        return "Drop at an edge to move, or in the middle to add a layer"
    return "Drop at the top or bottom of a time plot to move this panel"


def _pointer_help(viewer):
    """Describe gestures that have a target in the visible layout."""
    panels = viewer.time_panels
    count = len(panels) + len(viewer.tiles)
    yield "Drag", "Pan a plot or scrub the time strip" if count else "Scrub the time strip"
    if count:
        yield "Scroll", "Zoom around the pointer"
    yield (
        "Double-click",
        "Center a time plot or type a time in the bar" if panels else "Type a time in the bar",
    )
    if count:
        yield "Click a name", "Open the panel or layer settings"
        yield "Shift", "Inspect the data under the pointer"
        if any(p.jump_targets for p in panels):
            yield "Shift + band", "Shade its time span across all time plots"
            yield "Right-click", "Fit the interval under the pointer"
        if count > 1:
            yield "Divider", "Drag to resize adjacent views. Esc cancels"
            yield "Grip", "Drag to move a panel. Esc cancels"
            if any(_can_drop_layer(viewer, source) for source in panels):
                yield "Grip to center", "Add a layer to a compatible plot"
        yield (
            "Corner",
            "Settings, maximize or restore, and hide"
            if count > 1 or viewer.maximized
            else "Open settings or hide the panel",
        )
    yield "+", "Views, playback and display settings"


def decimals(resolution):
    """Digits after the point that tell apart times a resolution in seconds from each other."""
    return min(6, max(0, math.ceil(-math.log10(resolution))))


class Controls(ImguiWindow):
    """A fixed edge window that also draws over the views, where the pointer acts."""

    BAR_HEIGHT = 30

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self._view_ids = {name: i for i, name in enumerate(viewer.views)}
        self.probe_windows = {
            link: ProbeWindow(link, i, _label) for i, link in enumerate(viewer._probes.values())
        }
        self.help = False
        self._typing = False
        self._in_menu = False
        self._pressed = None  # a printable key still waiting for its character
        self._shift = False  # whether Shift was held for the last key
        self._turn = "repeat"  # what the next character is: "first", "repeat" or "late"
        self._held = None  # an arrow that repeats and its shortcut
        self._down = False  # whether ImGui has seen that arrow go down
        self._editing = False  # the time is in text entry
        self._focus = False
        self._hovered = None  # view under the pointer
        self._outside = False  # ImGui keeps the last position after the pointer leaves
        self._drag = None
        self._panned = None  # pixels already applied by the drag of a time plot
        self._grip = 0.0  # seconds from the pointer to the cursor while the thumb is held
        self._moving = None
        self._blocked = False
        self._camera = None  # name of the camera under the pointer
        self._row = None  # track and row under the pointer
        self._followed = None  # name of the interval set that N, P and L used last
        self._limits = [0.0, 1.0]  # manual range being edited
        self._trail = 0.0
        self._editing_axis = None
        self._picker_source = None
        self._query = ""
        self._matches = ()
        self._actions = {}
        self._tips = {}
        self._hints = {}
        for key in KEYS:
            action = getattr(self, f"_{key.action}")
            self._tips.setdefault(key.action, f"{key.description} ({key.label})")
            self._hints.setdefault(key.action, key.label)
            signs = (-1, 1) if len(key.events) == 2 else (None,)
            for event, sign in zip(key.events, signs):
                callback = action if sign is None else partial(action, sign)
                self._actions[event] = key, callback

        figure = viewer.figure
        figure.canvas.add_event_handler(
            self._resize,
            "pointer_down",
            "pointer_move",
            "pointer_up",
            "pointer_leave",
            "key_down",
            "resize",
            order=-100,
        )
        figure.canvas.add_event_handler(self._key, "key_down")
        # Before ImGui, which keeps the characters of a text field to itself.
        figure.canvas.add_event_handler(self._char, "char", order=-100)
        figure.canvas.add_event_handler(self._pointer, "pointer_enter", "pointer_leave")
        figure.canvas.add_event_handler(self._pointer, "pointer_move")
        imgui.set_current_context(figure.imgui_renderer.imgui_context)
        # One sans face with icons merged in, and fixed-width digits for the time.
        fonts = Path(imgui_bundle.__file__).parent / "assets" / "fonts"
        atlas = imgui.get_io().fonts
        merge = imgui.ImFontConfig()
        merge.merge_mode = True
        self.font = atlas.add_font_from_file_ttf(str(fonts / "DroidSans.ttf"), FONT_SIZE)
        atlas.add_font_from_file_ttf(
            str(fonts / "Font_Awesome_6_Free-Solid-900.otf"), FONT_SIZE - 1, merge
        )
        self.mono = atlas.add_font_from_file_ttf(
            str(fonts / "Inconsolata-Medium.ttf"), FONT_SIZE
        )
        self.set_theme(viewer.palette)
        figure.add_imgui_window(self, location="bottom", size=self.BAR_HEIGHT)

    def set_theme(self, colors):
        self.colors = colors
        imgui.set_current_context(self.viewer.figure.imgui_renderer.imgui_context)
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
            imgui.Col_.checkbox_selected_bg: colors.rail,
            imgui.Col_.scrollbar_bg: colors.raised,
            imgui.Col_.scrollbar_grab: colors.muted,
            imgui.Col_.scrollbar_grab_hovered: colors.text,
            imgui.Col_.scrollbar_grab_active: colors.text,
            # Corners and edges of the probe window.
            imgui.Col_.resize_grip: colors.muted,
            imgui.Col_.resize_grip_hovered: colors.text,
            imgui.Col_.resize_grip_active: colors.accent,
            imgui.Col_.separator_hovered: colors.muted,
            imgui.Col_.separator_active: colors.accent,
            imgui.Col_.nav_cursor: colors.muted,  # the menu row that the arrows reached
        }
        for slot, color in slots.items():
            style.set_color_(slot, imgui.color_convert_u32_to_float4(u32(color)))
        # Buttons are bare glyphs until the pointer is over them.
        style.set_color_(imgui.Col_.button, (0, 0, 0, 0))
        style.set_color_(
            imgui.Col_.check_mark, imgui.color_convert_u32_to_float4(u32(colors.accent))
        )

    # Actions named in KEYS.

    def _toggle(self):
        viewer = self.viewer
        if viewer.playing:
            viewer.pause()
        else:
            viewer.play(viewer.speed)

    def _step(self, sign):
        self.viewer.seek(self.viewer.center + 0.25 * sign * self.viewer.span)

    def _page(self, sign):
        self.viewer.seek(self.viewer.center + sign * self.viewer.span)

    def _zoom(self, sign):
        self._scale(2.0**-sign)

    def _jump(self, sign):
        viewer, loop = self.viewer, self.viewer.loop
        track, row = self._pointed(events=True)
        t = track.neighbor(viewer.center, sign > 0, row) if track else None
        if t is None:
            return
        viewer.jump(t)
        # A loop around one interval moves along to the next.
        if loop and track.interval_at(loop[0]) == loop:
            viewer.loop = track.interval_at(t)

    def _back(self):
        self.viewer.back()

    def _frame(self, sign):
        t = self.viewer.frame_time(sign > 0, self._camera)
        if t is not None:
            self.viewer.seek(t)

    def _rate(self, sign):
        # The nearest listed speed on that side of any speed set from Python.
        options = [s for s in SPEEDS[::sign] if sign * (s - self.viewer.speed) > 0]
        if options:
            self.viewer.speed = options[0]

    def _edge(self, sign):
        self.viewer.jump(self.viewer.stop if sign > 0 else self.viewer.start)

    def _loop(self):
        viewer = self.viewer
        if viewer.loop is not None:
            viewer.loop = None
            return
        track, _ = self._pointed()
        bounds = track.interval_at(viewer.center) if track else None
        if bounds is None:
            bounds = viewer.center - viewer.span / 2, viewer.center + viewer.span / 2
        if max(bounds[0], viewer.start) < min(bounds[1], viewer.stop):
            viewer.loop = bounds

    def _scales(self):
        self.viewer.scales = not self.viewer.scales

    def _axes(self):
        self.viewer.guides = "none" if self.viewer.guides == "axes" else "axes"

    def _theme(self):
        self.viewer.theme = "light" if self.viewer.theme == "dark" else "dark"

    def _amplitude(self, sign):
        traces = _gain_panels(self.viewer)
        for panel in traces:
            if len(traces) == 1 or (self._row and self._row[0] is panel.track):
                panel.amplitude(sign)

    def _reset(self):
        self.viewer.reset()

    def _help(self):
        self._moving = None
        self.help = not self.help

    def _leave(self):
        if self.help:
            self.help = False
        elif self.viewer.maximized:
            self.viewer.maximize()

    def _pointed(self, *, events=False):
        """Pointed row first, then its selected bands, then the interval set used last."""
        track, row = self._row or (None, 0)
        if track is not None:
            panel = self.viewer.views[track.name]
            if (
                events
                and track.kind == "events"
                and panel.primary.enabled
                and row < len(panel.order)
            ):
                return track, panel.order[row]
            if (interval := panel.interval) is not None:
                self._followed = interval.name
                return interval, 0
        shown = [track for p in self.viewer.time_panels for track in p.jump_targets]
        intervals = {track.name: track for track in shown or self.viewer.intervals}
        return intervals.get(self._followed, next(iter(intervals.values()), None)), 0

    def _key(self, event):
        """Act on a named key. A printable one waits for the character that it types."""
        key = event["key"]
        held = set(event["modifiers"])
        self._late_key()
        self._turn, self._held, self._down = "first", None, False
        self._shift = "Shift" in held
        # ImGui stops letters and arrows while a field has the keyboard, but not punctuation.
        if self._typing or held - {"Shift", "Control"}:
            if key == KEYPAD_ENTER:
                self._pressed = key
        elif len(key) > 1:
            shortcut = "+".join([*sorted(held), key])
            self._act(shortcut)
            if key in ARROWS:
                self._held = ARROWS[key], shortcut
        elif "Control" not in held:
            self._pressed = key

    def _char(self, event):
        """Follow the keyboard layout. GLFW names keys by their place on a US keyboard."""
        text, place, turn = event["data"] or "", self._pressed, self._turn
        self._pressed, self._turn = None, "repeat"
        if not text.isascii():
            text = place  # Greek and Cyrillic letters keep the US place
        elif self._shift:  # a notebook sends no modifiers with a character
            text = UNSHIFTED.get(text, text)
        # The system repeats the character of a held key. Only frame steps go on with it.
        wanted = turn == "first" or turn == "repeat" and text in (",", ".")
        if text and wanted and not self._typing:
            self._act(text)

    def _late_key(self):
        """Act on a printable key without a character, which some backends never send."""
        key, self._pressed = self._pressed, None
        if key is None:
            return
        self._turn = "late"  # a character that still comes must not act again
        if self._typing:
            for down in (True, False):  # the keypad's Enter ends an entry like the main one
                imgui.get_io().add_key_event(imgui.Key.keypad_enter, down)
        else:
            self._act(key)

    def _repeat(self):
        """Go on while an arrow is held. The canvas drops the key repeats of the system."""
        if self._held is None:
            return
        key, shortcut = self._held
        busy = self._typing or self._in_menu or imgui.is_mouse_down(0)
        before, self._down = self._down, imgui.is_key_down(key)
        # ImGui can take the press a frame late, after a click or the end of the last press.
        if busy or before and not self._down:
            self._held = None
        elif before and imgui.get_key_pressed_amount(key, *REPEAT):
            self._act(shortcut)  # the press itself has acted already

    def _act(self, key):
        if self._in_menu:
            return  # its keys must not reach the plots behind it
        if len(key) == 1:
            # Backends differ on Shift: GLFW sends ? as Shift with /.
            key = {"/": "?", "=": "+"}.get(key, key.lower())
        binding = self._actions.get(key)
        if binding is not None:
            shortcut, action = binding
            if shortcut.available(self.viewer):
                action()

    def _pointer(self, event):
        self._outside = event["event_type"] == "pointer_leave"
        if self._outside:
            self._held = None  # a notebook that loses the focus never sees the key go up

    def _area(self):
        width, height = self.viewer.figure.canvas.get_logical_size()
        return width, max(1, height - self.BAR_HEIGHT)

    def _divider(self, x, y):
        if self._blocked or self.help or self._outside:
            return
        width, height = self._area()
        if not (0 <= x < width and 0 <= y < height):
            return
        for key, (_, pos, _) in self.viewer.dividers.items():
            axis = key[0]
            if not axis:
                top, bottom = self.viewer.tile_bounds
                if not top <= y / height < bottom:
                    continue
            if abs((x, y)[axis] - pos * (width, height)[axis]) <= 4:
                return key

    def _resize(self, event):
        """Claim divider presses before ImGui panning and spatial camera controls."""
        v = self.viewer
        kind = event["event_type"]
        cancel = kind in ("pointer_leave", "resize") or event.get("key") == "Escape"
        if cancel:
            self._moving = None
            for window in self.probe_windows.values():
                window.start = None
        if kind == "pointer_down" and event["button"] == 1:
            key = self._divider(event["x"], event["y"])
            if key is not None:
                axis = key[0]
                origin = event["y" if axis else "x"]
                self._drag = key, origin, v.dividers[key], v._ratios[axis].copy()
        if self._drag is None:
            return
        key, origin, bounds, ratios = self._drag
        axis = key[0]
        if key not in v.dividers:
            self._drag = None
            return
        if cancel:
            v._resize(key, bounds, ratios, 0)
            self._drag = None
            return
        if kind not in ("pointer_down", "pointer_move", "pointer_up"):
            return
        event["stop_propagation"] = True
        if kind == "pointer_down":
            return
        length = max(1, self._area()[axis])
        start, pos, end = bounds
        minimum = (120, 60)[axis] / length
        delta = (event["y" if axis else "x"] - origin) / length
        # A panel that already starts below the minimum can still grow.
        delta = max(min(0, start + minimum - pos), min(delta, max(0, end - pos - minimum)))
        v._resize(key, bounds, ratios, delta)
        if kind == "pointer_up":
            self._drag = None

    def _draw_divider(self, key):
        axis = key[0]
        _, pos, _ = self.viewer.dividers[key]
        w, h = self._area()
        if axis:
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ns)
            ends = (0, pos * h), (w, pos * h)
        else:
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
            top, bottom = self.viewer.tile_bounds
            ends = (pos * w, top * h), (pos * w, bottom * h)
        imgui.get_background_draw_list().add_line(*ends, u32(self.colors.accent), 2)

    def _scale(self, factor, fraction=0.5):
        viewer = self.viewer
        # A window opened outside these limits may stay there or move back towards them.
        lo = min(0.001, viewer.span)
        hi = max(viewer.stop - viewer.start, viewer.initial[1], viewer.span)
        span = max(lo, min(hi, viewer.span * factor))
        # Keep the time under the pointer fixed.
        viewer.seek(viewer.center + (fraction - 0.5) * (viewer.span - span), span)

    def draw(self):
        """Report a failing widget and keep the window drawing.

        ImGui rejects every later frame once one ends inside an open window, menu or font.
        """
        state = imgui.internal.ErrorRecoveryState()
        imgui.internal.error_recovery_store_state(state)
        try:
            self._draw()
        except Exception as exc:
            io = imgui.get_io()
            # Close what the widget left open without raising or printing on every frame.
            io.config_error_recovery_enable_assert = False
            io.config_error_recovery_enable_debug_log = False
            imgui.internal.error_recovery_try_to_recover_state(state)
            io.config_error_recovery_enable_assert = True
            io.config_error_recovery_enable_debug_log = True
            self.viewer._report(exc)

    def _draw(self):
        self._late_key()
        self._repeat()
        imgui.push_font(self.font, FONT_SIZE)
        self._plots()
        if not self.help:
            self._tools()
        self._bar()
        if self.help:
            self._overlay()
        elif self.probe_windows:
            self._probes()
        # Only an open menu takes the arrows, Enter and Escape. Elsewhere they are shortcuts.
        io, navigation = imgui.get_io(), imgui.ConfigFlags_.nav_enable_keyboard
        if imgui.is_popup_open("", imgui.PopupFlags_.any_popup):
            io.config_flags |= navigation
        else:
            io.config_flags &= ~navigation
        imgui.pop_font()

    def _probes(self):
        """Resolve both directions of hover through source positions, never sorted row IDs."""
        track, row = self._row or (None, None)
        for link, window in self.probe_windows.items():
            site = None
            if (
                track
                and track.name in link.contacts
                and (window.visible or imgui.get_io().key_shift)
            ):
                panel = self.viewer.views[track.name]
                if panel.primary.enabled and row < len(panel.order):
                    site = link.contacts[track.name][panel.order[row]]
            if window.visible:
                pointed = window.draw(self.viewer, site)
                if pointed is not None:
                    site = pointed
            if site is not None:
                for panel in self.viewer.time_panels:
                    if panel.track is track or not panel.primary.enabled:
                        continue
                    if panel.name in link.contacts:
                        panel.highlight_rows(link.contacts[panel.name][panel.order] == site)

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
            bottom = min(36 + size.y, io.display_size.y - self.BAR_HEIGHT)
            low, high = (x - 8, 26), (x + size.x + 8, bottom)
            front.push_clip_rect(low, high)
            front.add_rect_filled(low, high, u32(self.colors.raised), 4)
            wrapped_text(front, (x, 31), self.colors.error, viewer._fault, wrap)
            front.pop_clip_rect()
        self._typing = io.want_text_input
        self._color_clicked = False
        self._settings_clicked = False
        self._layer_clicked = None
        self._band_clicked = False
        self._camera = self._row = None
        # An open menu keeps the view it belongs to, wherever the pointer goes.
        self._in_menu = popup = imgui.is_popup_open("", imgui.PopupFlags_.any_popup)
        if popup and not self._typing and imgui.is_key_pressed(imgui.Key.escape):
            # ImGui leaves one level at a time, and a submenu under the pointer opens again.
            imgui.internal.close_popup_to_level(0, True)
        if self._moving is not None:
            self._hovered = self._moving
        elif self._outside and not popup:
            self._hovered = None
        elif not popup:
            self._hovered = next(
                (
                    view
                    for view in viewer.views.values()
                    if view.visible and view.subplot.viewport.is_inside(*io.mouse_pos)
                ),
                None,
            )
        self._blocked = popup or io.want_capture_mouse
        capture = (
            self.help
            or self._blocked
            or self._drag is not None
            or self._moving is not None
            or self._outside
        )
        hovered = None if capture else self._hovered
        for name, camera in viewer.cameras.items():
            if not camera.visible:
                continue
            over_title = self._view_title(camera, camera is hovered)
            camera.subplot.controller.enabled = not capture and not over_title
            waiting, problem = viewer.view_waiting(camera), viewer.problem(camera)
            camera.overlay(camera is hovered, waiting, problem)
            if camera is hovered:
                self._camera = name
        for panel in viewer.spatial_panels:
            over_title = self._view_title(panel, panel is hovered)
            panel.subplot.controller.enabled = not capture and not over_title
            panel.state.overlay(
                panel is hovered,
                viewer.view_waiting(panel),
                viewer.problem(panel),
                viewer.guides == "axes",
            )
        self._time_plots(hovered if hovered in viewer.time_panels else None)
        divider = self._drag[0] if self._drag else self._divider(*io.mouse_pos)
        if divider in viewer.dividers:
            self._draw_divider(divider)

    def _time_plots(self, hovered):
        """Paint inspection beneath the legends, then handle gestures on the same window."""
        viewer = self.viewer
        panels = viewer.time_panels
        if not panels:
            self._panned = None  # a drag that begins now is not over a time plot
            return
        io = imgui.get_io()
        center, span = viewer.center, viewer.span
        pointer = hit = guide_x = None
        if hovered is not None:
            left, top, width, height = hovered.subplot.viewport.rect
            fraction = (io.mouse_pos.x - left) / max(1, width)
            t = center + (fraction - 0.5) * span
            rows = len(hovered.labels)
            row = min(int((io.mouse_pos.y - top) * rows / max(1, height)), rows - 1)
            # The name stays interactive even with no selected probe contacts.
            pointer = hovered.hover_at(t, row)
            inspecting = io.key_shift and not io.mouse_wheel and not imgui.is_mouse_dragging(0)
            right_click = imgui.is_mouse_clicked(1)
            if inspecting or right_click:
                hit = hovered.interval_hit(t, io.mouse_pos.y)
            if inspecting:
                guide_x = io.mouse_pos.x
                if hit:
                    layer, index = hit
                    layer.shade_epoch(index, panels, center, span)
                if rows:
                    hovered.inspect(pointer, viewer.window, viewer._loaded, hit)

        host = time_bar_host(panels, viewer.scales)
        over_key = False
        for panel in panels:
            panel.overlay(
                viewer.offset,
                span,
                viewer.view_waiting(panel),
                viewer.problem(panel),
                viewer.guides,
                TIME_BAR if panel is host else 0,
                row if panel is hovered and guide_x is not None else None,
            )
            if self._legend(panel, pointer if panel is hovered else None):
                over_key = True
        axes = viewer.guides == "axes"
        timeline(panels, viewer.offset, center, span, viewer.loop, host, guide_x, axes)

        # A drag belongs to the plot where it began, wherever the pointer goes. One that
        # began in a spatial view must not move time.
        if imgui.is_mouse_clicked(0):
            self._panned = None if hovered is None or over_key else 0.0
        total = drag_total(0)
        if self._panned is not None and total is not None and total.x != self._panned:
            viewer.seek(center - (total.x - self._panned) * span / viewer.pixels)
            self._panned = total.x
        if hovered is None or over_key:
            return
        if rows:
            self._row = hovered.track, row
        if right_click and hit:
            self._band_target = hit
            self._band_clicked = True
        if io.mouse_wheel:
            self._scale(2 ** (-io.mouse_wheel / 4), fraction)
        elif imgui.is_mouse_double_clicked(0):
            viewer.jump(t)

    def _view_title(self, view, interactive):
        bounds = view.title(imgui.get_background_draw_list(), view is self._hovered)
        return interactive and self._name_hit(*bounds)

    def _name_hit(self, left, right, y, layer=None):
        """Give a drawn name its own target, separate from the adjacent color key."""
        mx, my = imgui.get_io().mouse_pos
        if not (left <= mx < right and y <= my < y + FONT_SIZE):
            return False
        imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
        if imgui.is_mouse_clicked(0):
            if layer is None or layer is layer.panel.primary:
                self._settings_clicked = True
            else:
                self._layer_clicked = layer.name
        return True

    def _legend(self, panel, pointer):
        """Fit the visible swatches and names in the existing corner."""
        draw = imgui.get_background_draw_list()
        hovered = panel is self._hovered
        if panel.track.kind == "intervals" and len(panel.layers) == 1:
            return self._interval_legend(panel, pointer)
        heatmap = panel.heatmap
        mapping = heatmap.mapping if heatmap else panel.mapping
        if not panel.primary.visible:
            mapping = None
        if len(panel.layers) == 1 and mapping is None and panel.track.groups is None:
            return self._view_title(panel, pointer is not None)
        left, top, width, height = panel.subplot.viewport.rect
        x, y = left + LABEL[0], top + LABEL[1]
        right = left + width - (TOOLS_WIDTH if hovered else 8)
        if right <= x or height <= 0:
            return
        layers = [
            layer for layer in panel.time_layers if layer.visible or layer is panel.primary
        ]
        layers.sort(key=lambda layer: layer.track.kind == "intervals")
        over_data = panel.track.kind != "intervals"
        entries = []
        for layer in layers:
            name, colors = layer.name, (layer.color,)
            if layer is heatmap and layer.visible:
                name = f"{name}  ·  {heatmap.label}"
            groups = layer.track.groups
            if layer.track.kind == "intervals":
                i = layer.active(self.viewer.offset)
                if over_data:
                    colors = layer.key(i)
                elif i is not None:
                    colors = (layer.color_at(layer.data.first + i),)
                if i is not None and groups:
                    name = f"{name}  ·  {groups.names[layer.data.codes[i]]}"
            entries.append((layer, name, colors, imgui.calc_text_size(name)))
        extent = sum(size.x + 26 for _, _, _, size in entries)
        if (
            panel.interval_layers
            and not mapping
            and (height < MIN_LEGEND_HEIGHT or x + extent > right)
        ):
            return self._view_title(panel, pointer is not None)
        if mapping:
            extent += (
                62
                if heatmap or mapping.gradient
                else imgui.calc_text_size(str(mapping.field)).x + 8
            )
        over_key = False
        draw.push_clip_rect((left, top), (right, top + height))
        draw.add_rect_filled(
            (x - 5, y - 3),
            (x + extent - 8, y + FONT_SIZE + 3),
            u32(self.colors.surface, PLATE),
            4,
        )
        for layer, name, colors, size in entries:
            start = x
            if layer.enabled and not (layer is panel.primary and mapping):
                middle = y + size.y / 2
                if over_data and layer.track.kind == "intervals":
                    self._band_swatch(draw, colors, x - 2, middle)
                else:
                    draw.add_circle_filled((x + 4, middle), 4, u32(colors[0]))
                x += 12
            if layer is panel.primary or x + size.x < right:
                ink = self.colors.bright if hovered else self.colors.text
                if not layer.enabled:
                    ink = self.colors.hint
                draw.add_text((x, y), u32(ink), name)
                if pointer is not None and self._name_hit(
                    start, min(x + size.x, right), y, layer
                ):
                    over_key = True
                    if layer.track.groups:
                        self._category_tip(layer)
                x += size.x + 14
            if layer is panel.primary and mapping:
                if heatmap:
                    x, over_gradient = self._heat_legend(heatmap, pointer, x, y, right)
                    over_key |= over_gradient
                    continue
                key_start = x
                if mapping.gradient:
                    x = self._gradient(mapping.gradient, x, y, right)
                    lo, hi = mapping.limits
                    tip = f"{mapping.field}  ·  {mapping.palette}  ·  {lo:g} – {hi:g}"
                else:
                    draw.add_text((x, y), u32(self.colors.hint), str(mapping.field))
                    x += imgui.calc_text_size(str(mapping.field)).x + 12
                    tip = f"Color by {mapping.field}"
                over_key |= self._color_key(pointer, key_start, min(x, right), y, tip)
        draw.pop_clip_rect()
        return over_key

    def _dot(self, draw, x, y, color, shown):
        """The color of a category. A hollow dot tells that the filter hides it."""
        if shown:
            draw.add_circle_filled((x, y), 4, u32(color))
        else:
            draw.add_circle((x, y), 3.5, u32(color))

    def _band_swatch(self, draw, colors, x, y):
        """A small outlined piece of a band, split between several colors."""
        step = 9 / len(colors)
        for i, color in enumerate(colors):
            draw.add_rect_filled((x + i * step, y - 4), (x + (i + 1) * step, y + 5), u32(color))
        draw.add_rect((x - 1, y - 5), (x + 10, y + 6), u32(self.colors.muted))

    def _interval_legend(self, panel, pointer):
        """Fit the complete color key or keep just the panel name."""
        draw = imgui.get_background_draw_list()
        left, top, width, height = panel.subplot.viewport.rect
        x, y = left + LABEL[0], top + LABEL[1]
        right = max(left, left + width - TOOLS_WIDTH)
        draw.push_clip_rect((left, top), (right, top + height))
        draw.add_text((x, y), u32(self.colors.bright), panel.name)
        x += imgui.calc_text_size(panel.name).x + 18
        if height >= MIN_LEGEND_HEIGHT and panel.primary.enabled:
            x = self._interval_key(panel, draw, x, y, right)
        draw.pop_clip_rect()
        return pointer is not None and self._name_hit(left + LABEL[0], min(x, right), y)

    def _interval_key(self, panel, draw, x, y, right):
        mapping = panel.interval_colors
        categories = mapping.categories or panel.track.groups
        title, labels = "", ()
        if mapping.limits is not None:
            lo, hi = mapping.limits
            title = f"Duration   {lo:.2f} – {hi:.2f} s"
        elif categories:
            if len(categories.names) > SHORT_LIST:
                return x
            title, labels = str(categories.field), categories.names
        heading = imgui.calc_text_size(title).x + 16 if title else 0
        extent = heading + (72 if mapping.limits else 0)
        extent += sum(imgui.calc_text_size(name).x + 24 for name in labels)
        if x + extent > right:
            return x
        if title:
            draw.add_text((x, y), u32(self.colors.hint), title)
            x += heading
        if mapping.limits:
            x = self._gradient(theme.preview(mapping.palette, 12), x, y, right)
        swatches = panel.primary.swatches
        for i, name in enumerate(labels):
            # Colors can follow another field than the filter.
            shown = categories is not panel.track.groups or categories.shown[i]
            self._dot(draw, x, y + 7, swatches[i % len(swatches)], shown)
            ink = self.colors.text if shown else self.colors.hint
            draw.add_text((x + 8, y), u32(ink), name)
            x += imgui.calc_text_size(name).x + 24
        return x

    def _gradient(self, gradient, x, y, right, mark=None):
        """A small shared color key, collapsing to a swatch in a narrow panel."""
        draw = imgui.get_background_draw_list()
        if x + 60 > right:
            gradient = gradient[len(gradient) // 2 : len(gradient) // 2 + 1]
        start = x
        for color in gradient:
            draw.add_rect_filled((x, y + 4), (x + 5, y + 10), u32(color))
            x += 5
        if mark is not None and x > start:
            at = start + mark * (x - start)
            draw.add_line((at, y + 2), (at, y + 12), u32(self.colors.bright), 1.5)
        return x + 12

    def _heat_legend(self, layer, pointer, x, y, right):
        mapping = layer.mapping
        mark = None
        if pointer is not None and pointer.cell is not None:
            mark = mapping.fraction(layer.data.values[pointer.cell])
        left = x
        x = self._gradient(mapping.gradient, x, y, right, mark)
        text = f"{layer.name}  ·  {layer.label}"
        if mapping.limits is not None:
            lo, hi = mapping.limits
            text += f"  ·  {lo:g} – {hi:g} {layer.panel.value_unit}"
        return x, self._color_key(pointer, left, min(x, right), y, text)

    def _color_key(self, pointer, left, right, y, tip):
        mx, my = imgui.get_io().mouse_pos
        if pointer is None or not (left <= mx < right and y <= my < y + FONT_SIZE):
            return False
        imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
        imgui.set_tooltip(tip + "\nClick to edit colors")
        self._color_clicked = imgui.is_mouse_clicked(0)
        return True

    def _category_tip(self, layer):
        groups = layer.track.groups
        swatches = layer.swatches if layer.owner.interval_colors.indices is None else ()
        if imgui.begin_tooltip():
            imgui.text_disabled(str(groups.field))
            for i, name in enumerate(groups.names[:SHORT_LIST]):
                pos = imgui.get_cursor_screen_pos()
                if swatches:
                    draw, color = imgui.get_window_draw_list(), swatches[i % len(swatches)]
                    self._dot(draw, pos.x + 4, pos.y + FONT_SIZE / 2, color, groups.shown[i])
                imgui.indent(14)
                (imgui.text if groups.shown[i] else imgui.text_disabled)(name)
                imgui.unindent(14)
            if len(groups.names) > SHORT_LIST:
                imgui.text_disabled("…")
            imgui.end_tooltip()

    def _icon(self, label, tip, color=None, width=ICON[0]):
        """A bare glyph with a tooltip. A width of zero fits the label."""
        imgui.push_style_color(imgui.Col_.text, u32(color or self.colors.text))
        pressed = imgui.button(label, (width, ICON[1]))
        imgui.pop_style_color()
        imgui.set_item_tooltip(tip)
        return pressed

    def _plus(self, name, tip):
        """A drawn plus. Font Awesome keeps its own at the code of the plain character."""
        pressed = self._icon(f"###{name}", tip)
        (left, top), (right, bottom) = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        x, y = math.floor((left + right) / 2), math.floor((top + bottom) / 2)
        draw = imgui.get_window_draw_list()
        draw.add_rect_filled((x - 5, y - 1), (x + 6, y + 1), u32(self.colors.text))
        draw.add_rect_filled((x - 1, y - 5), (x + 1, y + 6), u32(self.colors.text))
        return pressed

    def _tools(self):
        """Adjust layers and scale, or hide the view under the pointer."""
        view = self._hovered
        if view is None or self._drag is not None:
            return
        left, top, width, _ = view.subplot.viewport.rect
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((left + width - 4, top + 4), imgui.Cond_.always, (1, 0))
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
        imgui.push_id(self._view_ids[view.name])
        if not view.visible:
            # Python can hide a panel while its popup still owns the pointer.
            for popup in ("##adjust", "##colors", "##layer", "##interval"):
                if imgui.begin_popup(popup):
                    imgui.close_current_popup()
                    imgui.end_popup()
            self._hovered = None
        else:
            v = self.viewer
            if len(v.tiles) + len(v.time_panels) > 1:
                self._icon(icons.ICON_FA_GRIP_VERTICAL, _grip_tip(v, view))
                if imgui.is_item_activated():
                    self._moving = view
                if imgui.is_item_hovered():
                    imgui.set_mouse_cursor(imgui.MouseCursor_.resize_all)
                imgui.same_line()
            if self._icon(icons.ICON_FA_SLIDERS, "Panel settings"):
                self._settings_clicked = True
            self._adjust(view)
            if v.maximized or len(v.tiles) + len(v.time_panels) > 1:
                imgui.same_line()
                if self._icon(
                    icons.ICON_FA_COMPRESS if v.maximized else icons.ICON_FA_EXPAND,
                    "Restore layout" if v.maximized else "Maximize",
                ):
                    v.maximize(None if v.maximized else view.name)
                    self._hovered = None
            imgui.same_line()
        if view.visible and self._icon(
            icons.ICON_FA_XMARK, f"Hide {view.name}. The + menu brings it back"
        ):
            self.viewer.hide(view.name)
            self._hovered = None
        imgui.pop_id()
        imgui.end()
        imgui.pop_style_var()
        if self._moving is not None:
            self._reorder(self._moving)

    def _layer_drop(self, source, target, released):
        """Use the same source and unit rules as Layers → Add layer."""
        v = self.viewer
        existing, kind, issue = _drop_option(v, source, target)
        if released:
            if not issue:
                if existing is not None and not existing.visible:
                    v.set_layer_visible(target.name, source.name, True)
                else:
                    v.add_layer(target.name, source=source.name, kind=kind)
            return

        left, top, width, height = target.subplot.viewport.rect
        if issue:
            imgui.set_mouse_cursor(imgui.MouseCursor_.not_allowed)
            label = issue
        elif existing is not None:
            label = "Pin bands here" if existing.visible else "Show layer"
        else:
            label = "+ Add bands" if kind == "bands" else "+ Add trace"
        if not issue and imgui.calc_text_size(label + "  ·  " + source.name).x + 20 < width:
            label += "  ·  " + source.name
        draw = imgui.get_foreground_draw_list()
        color = self.colors.muted if issue else self.colors.layer_drop
        low, high = (left + 2, top + 2), (left + width - 2, top + height - 2)
        draw.push_clip_rect((left, top), (left + width, top + height))
        if not issue:
            draw.add_rect_filled(low, high, u32(color, 0.09))
            draw.add_rect(low, high, u32(color), thickness=3)
        size = imgui.calc_text_size(label)
        x, y = left + (width - size.x) / 2, top + (height - size.y) / 2
        draw.add_rect_filled(
            (x - 9, y - 5), (x + size.x + 9, y + size.y + 5), u32(self.colors.raised), 4
        )
        draw.add_text((x, y), u32(self.colors.text if issue else color), label)
        draw.pop_clip_rect()

    def _reorder(self, view):
        """The middle half accepts a layer. The edges insert the whole panel."""
        v = self.viewer
        released = imgui.is_mouse_released(0)
        if not imgui.is_mouse_down(0):
            self._moving = None
        if not view.visible or v.maximized:
            self._moving = None
            return
        if not released and not imgui.is_mouse_dragging(0):
            return
        x, y = imgui.get_io().mouse_pos
        w, h = self._area()
        if not (0 <= x < w and 0 <= y < h):
            return
        spatial = view in v.tiles
        group = v.tiles if spatial else v.time_panels
        if not spatial:
            for target in group:
                _, start, _, length = target.subplot.viewport.rect
                if target is not view and start + length / 4 <= y < start + 3 * length / 4:
                    self._layer_drop(view, target, released)
                    return
        left, top, width, height = view.subplot.viewport.rect
        over_tiles = bool(v.tiles) and v.tile_bounds[0] <= y / h < v.tile_bounds[1]
        move_row = (spatial or len(group) == 1) and spatial != over_tiles
        ends = None
        if move_row:
            # Spatial views stay together when crossing the time plots.
            edge = 2 if y < top else h - 2
            ends = (0, edge), (w, edge)
            left, width = 0, w
        else:
            axis = 0 if spatial else 1
            pos = (x, y)[axis]
            index = 0
            for target in group:
                rect = target.subplot.viewport.rect
                start, length = rect[axis], rect[axis + 2]
                if pos < start + length / 2:
                    edge = start
                    break
                edge = start + length
                index += target is not view
            if index != group.index(view):
                if spatial:
                    ends = (edge, top), (edge, top + height)
                else:
                    ends = (0, edge), (w, edge)
        if released:
            if not ends:
                return
            if move_row:
                v._flip_spatial_row()
            else:
                v._move(view, index)
            return
        imgui.set_mouse_cursor(imgui.MouseCursor_.resize_all)
        draw = imgui.get_foreground_draw_list()
        draw.add_rect_filled(
            (left, top), (left + width, top + height), u32(self.colors.surface, 0.45)
        )
        if ends:
            draw.add_line(*ends, u32(self.colors.accent), 3)
        label = "Spatial row" if move_row and spatial and len(group) > 1 else view.name
        size = imgui.calc_text_size(label)
        x, y = max(8, min(w - size.x - 10, x + 14)), min(h - 24, y + 12)
        draw.add_rect_filled(
            (x - 7, y - 4), (x + size.x + 7, y + size.y + 4), u32(self.colors.raised, 0.9), 4
        )
        draw.add_text((x, y), u32(self.colors.bright), label)

    def _adjust(self, view):
        panel = view in self.viewer.panels
        imgui.push_style_var(imgui.StyleVar_.window_padding, (10, 8))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (4, 6))
        # Hover opens a submenu before the click. In narrow windows the two can
        # overlap, so pressing its parent must not bring it back over the choices.
        if self._settings_clicked:
            imgui.open_popup("##adjust")
        flags = 0 if self._settings_clicked else imgui.WindowFlags_.no_bring_to_front_on_focus
        if imgui.begin_popup("##adjust", flags):
            if panel:
                self._panel_menu(view)
            else:
                if imgui.menu_item("Fit camera", "", False)[0]:
                    view.reset()
                if view.points is not None:
                    _, view.show_points = imgui.checkbox("Pose points", view.show_points)
                if view.connections is not None:
                    _, view.show_connections = imgui.checkbox(
                        "Connections", view.show_connections
                    )
                self._layout_menu(view)
            imgui.end_popup()
        if self._color_clicked:
            imgui.open_popup("##colors")
        if imgui.begin_popup("##colors"):
            if panel and view.heatmap:
                self._image_menu(view)
            elif panel and view.state is None and view.mapping:
                self._color_menu(view)
            else:
                imgui.close_current_popup()
            imgui.end_popup()
        # A legend click and the Layers fallback open the same top-level popup.
        # Resolve the placement again in case Python changed the panel meanwhile.
        if self._layer_clicked is not None:
            self._layer_name = self._layer_clicked
            imgui.open_popup("##layer")
        if imgui.begin_popup("##layer"):
            layer = view.layers.get(self._layer_name)
            if layer is None or view.state is not None or layer not in view.time_layers:
                imgui.close_current_popup()
            else:
                imgui.push_id(self._view_ids[layer.name])
                imgui.push_style_var(imgui.StyleVar_.item_spacing, (6, 3))
                self._layer_popup(layer)
                imgui.pop_style_var()
                imgui.pop_id()
            imgui.end_popup()
        if self._band_clicked:
            imgui.open_popup("##interval")
        if imgui.begin_popup("##interval"):
            self._interval_popup(*self._band_target)
            imgui.end_popup()
        imgui.pop_style_var(2)

    def _interval_popup(self, layer, row):
        track = layer.track
        if (
            not layer.enabled
            or layer.panel.layers.get(layer.name) is not layer
            or (track.groups and not track.groups.shown[track.groups.codes[row]])
        ):
            imgui.close_current_popup()
            return
        start, end = track.support[row]
        imgui.text_disabled(layer.name)
        imgui.separator()
        if imgui.menu_item("Fit interval", "", False, bool(end > start))[0]:
            self.viewer.jump(start + (end - start) / 2, 1.16 * (end - start))

    def _layout_menu(self, view):
        v = self.viewer
        tiles = v.tiles
        if v.maximized or len(tiles) + len(v.time_panels) < 2:
            return
        imgui.separator()
        if not imgui.begin_menu("Layout"):
            return
        spatial = view in tiles
        group = tiles if spatial else v.time_panels
        i = group.index(view)
        labels = ("Move left", "Move right") if spatial else ("Move up", "Move down")
        if len(group) > 1:
            for label, j in zip(labels, (i - 1, i + 1)):
                if imgui.menu_item(label, "", False, 0 <= j < len(group))[0]:
                    v._move(view, j)
        if tiles and v.time_panels:
            label = "Spatial views above" if v.spatial_below else "Spatial views below"
            if imgui.menu_item(label, "", False)[0]:
                v._flip_spatial_row()
        if imgui.menu_item("Reset layout", "", False)[0]:
            v.reset_layout()
        imgui.end_menu()

    def _panel_menu(self, panel):
        if panel.track.is_frame and imgui.begin_menu("View"):
            active = panel.view_type
            columns = panel.track.state_columns
            if _choice("Traces", active == "Traces"):
                self.viewer.set_traces(panel.name)
            if _choice("Image", active == "Image"):
                self.viewer.set_heatmap(panel.name, **panel.image_options)
            imgui.set_item_tooltip("Time across, channels down, color shows the value")
            if len(columns) >= 2:
                if _choice("Trajectory", active == "Trajectory"):
                    options = panel.trajectory_options
                    if not options:
                        x, y = panel.track.labels[columns[:2]]
                        options = {"x": x, "y": y}
                    self.viewer.set_state_space(panel.name, **options)
                imgui.set_item_tooltip("Follow two columns as X and Y over time")
            imgui.end_menu()
        if panel.state is None:
            self._time_menu(panel)
        else:
            imgui.separator()
            self._trajectory_menu(panel)
        self._layout_menu(panel)

    def _trajectory_menu(self, panel):
        reader = panel.state.reader
        options = panel.state.options
        equal = options["equal_aspect"]
        apply = partial(self.viewer.set_state_space, panel.name, **options)
        self._trajectory_axes(reader, apply)
        if self._editing_axis is not None:
            return
        if imgui.begin_menu("Trail"):
            trail = reader.trail
            if _choice("Visible window", trail is None):
                apply(trail=None)
            if _choice("Current point only", trail == 0):
                apply(trail=0)
            imgui.separator()
            if imgui.is_window_appearing():
                self._trail = trail or self.viewer.span / 2
            imgui.set_next_item_width(96)
            _, self._trail = imgui.input_double("seconds", self._trail, 0, 0, "%.6g")
            valid = math.isfinite(self._trail) and self._trail > 0
            if imgui.menu_item("Show trail", "", bool(trail), valid)[0]:
                apply(trail=self._trail)
            imgui.end_menu()
        if imgui.begin_menu("Reference"):
            reference = reader.reference
            if _choice("None", reference is None):
                apply(reference=None)
            if imgui.menu_item("Use visible window", "", False)[0]:
                apply(reference=self.viewer.window.interval())
            if _choice("Full support", reference is reader.support):
                apply(reference=reader.support)
            imgui.set_item_tooltip("Read both columns over the full recording")
            for i, track in enumerate(self.viewer.intervals):
                if _choice(_label(track.name, "epoch", i), reference is track.source):
                    apply(reference=track.source)
            imgui.end_menu()
        if imgui.menu_item("Equal aspect", "", equal)[0]:
            apply(equal_aspect=not equal)
        if imgui.menu_item("Fit camera", "", False)[0]:
            self.viewer.refit(panel.name)

    def _trajectory_axes(self, reader, apply):
        names = reader.track.column_names
        columns = reader.track.state_columns
        if imgui.is_window_appearing():
            self._editing_axis = None
        width = min(112, (imgui.get_io().display_size.x - 36) / 2)
        for axis, label in enumerate(("X", "Y")):
            if axis:
                imgui.same_line()
            title = f"{label}   {names[reader.indices[axis]]}"
            active = self._editing_axis == axis
            imgui.push_style_color(imgui.Col_.button, u32(self.colors.rail))
            if active:
                imgui.push_style_color(imgui.Col_.text, u32(self.colors.accent_text))
            if imgui.button(_label(title, "axis", axis), (width, 0)):
                self._editing_axis = None if active else axis
                self._picker_source = None
            imgui.pop_style_color(2 if active else 1)
            imgui.set_item_tooltip(f"{title} · Choose the other axis’s column to swap")
        axis = self._editing_axis
        if axis is None:
            return
        for i in self._picker(names, f"{'XY'[axis]} columns", columns):
            item = _label(names[i], "coordinate", i)
            if not imgui.menu_item(item, "", i == reader.indices[axis])[0]:
                continue
            if i != reader.indices[axis]:
                pair = list(reader.columns)
                if i == reader.indices[1 - axis]:
                    pair.reverse()
                else:
                    pair[axis] = reader.track.labels[i]
                apply(x=pair[0], y=pair[1])
            # A menu item inside the scrolling child does not auto-close.
            imgui.close_current_popup()

    def _time_menu(self, panel):
        if panel.track.kind == "intervals":
            self._interval_menu(panel.primary)
        if panel.track.is_frame and imgui.begin_menu("Columns"):
            self._column_menu(panel)
            imgui.end_menu()
        link = self.viewer._probe_for.get(panel.name)
        if link:
            window = self.probe_windows[link]
            if imgui.menu_item("Probe…", "", window.visible)[0]:
                window.visible = not window.visible
        if panel.can_adjust_gain:
            self._scale_menu(panel)
        if panel.track.fields:
            if imgui.begin_menu("Sort by"):
                v = self.viewer
                if imgui.menu_item("Original order", "", panel.sort_field is None)[0]:
                    v.sort_by(panel.name, None)
                for i, field in enumerate(panel.track.fields):
                    if _choice(_label(field, "sort", i), panel.sort_field == field):
                        v.sort_by(panel.name, field, descending=panel.descending)
                if imgui.menu_item(
                    "Descending", "", panel.descending, panel.sort_field is not None
                )[0]:
                    v.sort_by(panel.name, panel.sort_field, descending=not panel.descending)
                imgui.end_menu()
            if not panel.heatmap and imgui.begin_menu("Color by"):
                self._color_menu(panel)
                imgui.end_menu()
        if panel.heatmap:
            imgui.separator()
            self._image_menu(panel)
            imgui.separator()
        if imgui.begin_menu("Layers"):
            self._layers(panel)
            imgui.end_menu()

    def _scale_menu(self, panel):
        imgui.separator()
        imgui.align_text_to_frame_padding()
        imgui.text("Gain")
        imgui.set_item_tooltip(self._tips["amplitude"])
        imgui.same_line(0, 10)
        if self._icon(icons.ICON_FA_MINUS, "Halve gain"):
            panel.amplitude(-1)
        # Keep both buttons stationary when the gain changes digit count.
        readout = f"{panel.scale.gain:g}×"
        width = imgui.calc_text_size("0.03125×").x
        start = imgui.get_item_rect_max().x - imgui.get_window_pos().x
        imgui.same_line(start + (width - imgui.calc_text_size(readout).x) / 2)
        imgui.text(readout)
        imgui.same_line(start + width)
        if self._plus("more", "Double gain"):
            panel.amplitude(1)
        imgui.same_line()
        if imgui.button("Fit"):
            self.viewer.refit(panel.name)
        imgui.set_item_tooltip("Reset gain, unlock and fit visible samples")
        scale = panel.scale
        shared = not scale.independent
        if imgui.get_io().display_size.x >= 300:
            imgui.same_line(0, 8)
        changed, locked = imgui.checkbox("Lock range", scale.locked)
        if changed:
            self.viewer.set_scale(
                panel.name, "shared" if shared else "independent", locked=locked
            )
        imgui.set_item_tooltip(
            "Keep the current fit when larger peaks appear. Gain still works."
        )
        can_choose = len(panel.labels) > 1 or not shared
        title = "Scale"
        if can_choose:
            title += "    Shared" if shared else "    Per row"
        if imgui.begin_menu(_label(title, "scale")):
            if can_choose:
                if _choice("Shared", shared):
                    self.viewer.set_scale(panel.name)
                if _choice("Per row", not shared):
                    self.viewer.set_scale(panel.name, "independent")
                imgui.separator()
            if shared:
                limits = (scale.center - scale.spacing / 2, scale.center + scale.spacing / 2)
                if self._edit_limits("traces", limits, panel.unit):
                    self.viewer.set_scale(panel.name, limits=self._limits)
            imgui.end_menu()
        imgui.separator()

    def _edit_limits(self, role, limits, unit="", *, reset=False):
        if imgui.is_window_appearing() or reset:
            imgui.set_next_item_open(False)
        if not imgui.tree_node(_label("Manual limits", role)):
            return False
        if imgui.is_item_toggled_open():
            self._limits = list(limits or (0, 1))
        apply = self._manual_limits(unit or "Range")
        imgui.tree_pop()
        return apply

    def _picker(self, names, kind, positions=None):
        """Yield visible source positions. Only a changed search scans the labels."""
        if positions is None:
            positions = range(len(names))
        size = imgui.get_io().display_size
        row = imgui.get_frame_height_with_spacing()
        # Scroll the choices, never their controls or the shared filter heading.
        room = size.y - imgui.get_cursor_pos_y() - 24
        search = len(positions) > SHORT_LIST
        if not search and len(positions) * row <= room:
            yield from positions
            return

        source = id(names), kind
        reset = imgui.is_window_appearing() or self._picker_source != source
        if reset:
            self._picker_source = source
            self._query = ""
            self._matches = positions
        width = min(228, size.x - 36)
        changed = False
        if search:
            room -= row
            imgui.set_next_item_width(width)
            changed, self._query = imgui.input_text_with_hint(
                "##filter", f"Search {kind}", self._query
            )
        height = min(9 * row, size.y * 0.45, max(row, room))
        if changed:
            query = self._query.casefold()
            self._matches = (
                [i for i in positions if query in names[i].casefold()] if query else positions
            )
        if reset or changed:
            imgui.set_next_window_scroll((0, 0))
        flags = imgui.WindowFlags_.horizontal_scrollbar
        if imgui.begin_child("##matches", (width, height), 0, flags):
            if self._matches:
                clipper = imgui.ListClipper()
                clipper.begin(len(self._matches))
                while clipper.step():
                    yield from self._matches[clipper.display_start : clipper.display_end]
            else:
                imgui.text_disabled("No matches")
        imgui.end_child()

    def _column_menu(self, panel):
        link = self.viewer._probe_for.get(panel.name)
        if link:
            label = _label(f"Follow {link.probe.name}", "follow")
            self.probe_windows[link].target_checkbox(self.viewer, panel.name, label)
            imgui.set_item_tooltip(
                "Changing the selected columns stops following the probe. "
                "Check again to use its current contacts and row step."
            )
            imgui.separator()
        if imgui.button("Show all"):
            self.viewer.set_columns(panel.name)
            if not link:
                imgui.close_current_popup()
        names = panel.track.column_names
        for i in self._picker(names, "columns"):
            selected = i in panel.column_set
            imgui.begin_disabled(selected and len(panel.columns) == 1)
            changed, on = imgui.checkbox(_label(names[i], "column", i), selected)
            imgui.end_disabled()
            imgui.set_item_tooltip("Alt-click to show only this column")
            if changed:
                if imgui.get_io().key_alt:
                    columns = {i}
                elif on:
                    columns = panel.column_set | {i}
                else:
                    columns = panel.column_set - {i}
                self.viewer._select_columns(panel, tuple(sorted(columns)))

    def _manual_limits(self, title):
        imgui.separator()
        imgui.text_disabled(title)
        for i, label in enumerate(("Low", "High")):
            imgui.set_next_item_width(104)
            _, self._limits[i] = imgui.input_double(label, self._limits[i], 0, 0, "%.8g")
        lo, hi = self._limits
        valid = math.isfinite(lo) and math.isfinite(hi) and lo < hi
        return imgui.menu_item("Apply limits", "", False, valid)[0]

    def _combo(self, label, entries, active, *, swatches=False, automatic=None):
        imgui.set_next_item_width(172)
        pos = imgui.get_cursor_screen_pos()
        draw = imgui.get_window_draw_list()
        result = active
        text = next(name for key, name in entries if key == active)
        flags = imgui.ComboFlags_.height_large
        if imgui.begin_combo(
            label, "" if swatches else str(text).replace("#", "#\u200b"), flags
        ):
            for i, (key, name) in enumerate(entries):
                if key is HEADER:
                    imgui.separator_text(name)
                    continue
                indent = round(70 / imgui.calc_text_size(" ").x) if swatches else 0
                item = " " * indent + str(name)
                if imgui.selectable(_label(item, "item", i), key == active)[0]:
                    result = key
                if key == active and not imgui.is_item_visible():
                    imgui.set_item_default_focus()
                if swatches:
                    x, y = imgui.get_item_rect_min()
                    popup = imgui.get_window_draw_list()
                    self._swatch(popup, automatic if key == "auto" else key, x + 4, y + 4)
                    if key == active:
                        right = imgui.get_item_rect_max().x
                        popup.add_text(
                            (right - 16, y + 2), u32(self.colors.accent), icons.ICON_FA_CHECK
                        )
            imgui.end_combo()
        if swatches:
            self._swatch(draw, automatic if active == "auto" else active, pos.x + 5, pos.y + 5)
            draw.add_text((pos.x + 74, pos.y + 4), u32(self.colors.text), text)
        return result

    def _swatch(self, draw, key, x, y):
        colors = self.colors.events if key == "viz" else theme.preview(key)
        for i, color in enumerate(colors):
            draw.add_rect_filled(
                (x + i * 62 / len(colors), y),
                (x + (i + 1) * 62 / len(colors), y + 11),
                u32(color),
            )

    def _color_menu(self, panel):
        mapping = panel.mapping
        fields = [(None, "Default")] + [(f, f) for f in panel.track.fields]
        field = self._combo("Field", fields, mapping.field if mapping else None)
        if field is None:
            if mapping:
                self.viewer.color_by(panel.name, None)
            return
        choices = NUMERIC_MAPS if field in panel.track.numeric_fields else CATEGORY_MAPS
        current = panel.row_palette(field)
        palette = self._combo("Colormap", choices, current, swatches=True)
        apply = partial(self.viewer.color_by, panel.name, field, palette=palette)
        changed = not mapping or mapping.field != field or palette != current
        if changed:
            apply(limits=panel.row_limits(field, palette))
            mapping = panel.mapping
        if mapping.mode == "categorical":
            return
        imgui.separator()
        if mapping.mode == "cyclic":
            lo, hi = mapping.limits
            end = "2π" if hi == math.tau else f"{hi:g}"
            if imgui.begin_menu(_label(f"Cycle    {lo:g} – {end}", "period")):
                if imgui.is_window_appearing():
                    self._limits = list(mapping.limits)
                for label, stop in (("0 – 2π", math.tau), ("0 – 360", 360)):
                    if _choice(label, mapping.limits == (0, stop)):
                        apply(limits=(0, stop))
                if self._manual_limits("One full cycle"):
                    apply(limits=self._limits)
                imgui.end_menu()
        else:
            if _choice("Use data range", not mapping.fixed):
                apply()
            if self._edit_limits("rows", mapping.limits, reset=changed):
                apply(limits=self._limits)

    def _image_menu(self, panel):
        heat = panel.heatmap
        mapping = heat.mapping
        stats = [("mean", "Mean"), ("rms", "RMS")]
        statistic = self._combo("Values", stats, heat.statistic)
        palettes = [(p, p) for p in mapping.palettes]
        palette = self._combo(
            "Colormap", palettes, mapping.palette, swatches=True, automatic=mapping.automatic
        )
        if imgui.menu_item("Fit visible values", "", False)[0]:
            self.viewer.refit(panel.name)
        manual = self._edit_limits(
            "image", mapping.limits, panel.unit, reset=statistic != heat.statistic
        )
        if manual or statistic != heat.statistic:
            self.viewer.set_heatmap(
                panel.name,
                statistic=statistic,
                palette=palette,
                limits=self._limits if manual else None,
            )
        elif palette != mapping.palette:
            mapping.set_palette(palette)
            heat.recolor()

    def _layer_row(self, layer, *, direct=False):
        panel = layer.panel
        viewer = self.viewer
        label = f"Show on {panel.name}" if direct else layer.name
        changed, visible = imgui.checkbox(_label(label, "layer"), layer.visible)
        if changed:
            viewer.set_layer_visible(panel.name, layer.name, visible)
        if (
            layer.track.kind != "events"
            and layer is not panel.heatmap
            and layer.track.groups is None
            and (layer.track.kind != "intervals" or layer.owner.interval_colors.indices is None)
            and not (layer is panel.primary and panel.mapping)
        ):
            imgui.same_line()
            self._layer_color(panel, layer)
        if layer is panel.primary:
            return
        if layer.track is viewer._automatic:
            imgui.same_line()
            if imgui.button("Pin here"):
                viewer.add_layer(panel.name, source=layer.name)
            imgui.set_item_tooltip("These bands follow the first time plot until pinned.")
        imgui.same_line()
        if self._icon(icons.ICON_FA_XMARK, f"Remove {layer.name} from {panel.name}"):
            viewer.remove_layer(panel.name, layer.name)
            if direct:
                imgui.close_current_popup()

    def _layer_popup(self, layer):
        """Keep placement controls local and the source filter visible while scrolling."""
        imgui.text(layer.name)
        self._layer_row(layer, direct=True)
        track = layer.track
        if track.kind != "intervals" or layer.name not in layer.panel.layers:
            return
        imgui.separator()
        fields = track.interval_fields
        groups = track.groups
        if fields:
            active = groups.field if groups else None
            choices = [(None, "None")] + [(f, f) for f in fields]
            field = self._combo("Category", choices, active)
            if field != active:
                self.viewer.group_intervals(
                    layer.name, field, separate=bool(groups and groups.separate)
                )
                groups = track.groups
        if groups and layer.panel.track.kind == "intervals":
            _, layer.show_labels = imgui.checkbox("Category labels", layer.show_labels)
            changed, separate = imgui.checkbox("Rows by category", groups.separate)
            if changed:
                self.viewer.group_intervals(layer.name, groups.field, separate=separate)
        if not groups:
            self._interval_colors(layer, fields)
            return
        if imgui.is_window_appearing():
            imgui.set_next_item_open(False)
        if imgui.tree_node("Color by"):
            self._interval_colors(layer, fields)
            imgui.tree_pop()
        self._interval_filter(layer, groups)

    def _layers(self, panel):
        viewer = self.viewer
        for layer in panel.time_layers:
            imgui.push_id(self._view_ids[layer.name])
            self._layer_row(layer)
            imgui.pop_id()
        candidates = []
        for source in viewer.panels:
            if source.name not in panel.layers:
                kind, issue = viewer.layer_option(panel, source)
                if not issue:
                    candidates.append((source, kind))
        if candidates and imgui.begin_menu("Add layer"):
            for source, kind in candidates:
                hint = "Bands" if kind == "bands" else "Trace · shared scale"
                item = _label(source.name, "add", self._view_ids[source.name])
                if imgui.menu_item(item, hint, False)[0]:
                    viewer.add_layer(panel.name, source=source.name)
            imgui.end_menu()
        for layer in panel.interval_layers:
            if layer is panel.primary:
                continue
            index = self._view_ids[layer.name]
            suffix = "categories" if layer.track.interval_fields else "colors"
            title = _label(f"{layer.name} {suffix}", "categories", index)
            if imgui.menu_item(title, "", False)[0]:
                self._layer_clicked = layer.name
        targets = panel.jump_targets
        if len(targets) > 1 and imgui.begin_menu("Jump and loop"):
            selected = panel.interval
            for track in targets:
                item = _label(track.name, "navigate", self._view_ids[track.name])
                if imgui.menu_item(item, "", track is selected)[0]:
                    viewer.select_interval(panel.name, track.name)
            imgui.end_menu()

    def _interval_menu(self, layer):
        track = layer.track
        groups = track.groups
        fields = track.interval_fields
        if groups and imgui.begin_menu("View"):
            for separate, label in [(False, "Single row"), (True, "Rows by category")]:
                if _choice(label, separate == groups.separate):
                    self.viewer.group_intervals(layer.name, groups.field, separate=separate)
            imgui.end_menu()
        if fields and imgui.begin_menu("Category"):
            if _choice("None", groups is None):
                self.viewer.group_intervals(layer.name)
            for i, field in enumerate(fields):
                if _choice(
                    _label(field, "field", i), groups is not None and field == groups.field
                ):
                    self.viewer.group_intervals(
                        layer.name, field, separate=bool(groups and groups.separate)
                    )
            imgui.end_menu()
        groups = track.groups
        if groups and imgui.begin_menu("Filter"):
            self._interval_filter(layer, groups)
            imgui.end_menu()
        if groups and imgui.menu_item("Category labels", "", layer.show_labels)[0]:
            layer.show_labels = not layer.show_labels
        if imgui.begin_menu("Color by"):
            self._interval_colors(layer, fields)
            imgui.end_menu()

    def _interval_colors(self, layer, fields):
        mapping = layer.owner.interval_colors
        groups = layer.track.groups
        options = [(None, "Category" if groups else "Default")]
        field = mapping.categories.field if mapping.categories else None
        if field is not None and field not in fields:
            fields = [*fields, field]
        for key in fields:
            if groups and key == groups.field:
                continue
            label = f"{key} (field)" if key in (options[0][1], "Duration") else key
            options.append((key, label))
        options.append((DURATION, "Duration"))
        if mapping.limits is not None:
            field = DURATION
        selected = self._combo("Field", options, field)
        duration = selected is DURATION
        maps = [(p, p) for p in theme.UNIFORM] if duration else CATEGORY_MAPS
        palette = mapping.palette
        if duration != (field is DURATION):
            palette = layer.owner._palettes.get(selected, "viridis" if duration else "Set2")
        if groups or selected is not None:
            palette = self._combo("Colormap", maps, palette, swatches=True)
        if selected != field or palette != mapping.palette:
            layer.owner._palettes[field] = mapping.palette
            self.viewer.color_intervals(
                layer.name, None if duration else selected, duration=duration, palette=palette
            )
        if duration:
            lo, hi = layer.owner.interval_colors.limits
            imgui.text_disabled(f"{lo:.2f} – {hi:.2f} s")

    def _interval_filter(self, layer, groups):
        imgui.align_text_to_frame_padding()
        imgui.text_disabled("Filter across panels")
        imgui.same_line(0, 12)
        if imgui.button("Show all"):
            self.viewer.show_categories(layer.name)
            imgui.close_current_popup()
        swatches = layer.swatches if layer.owner.interval_colors.indices is None else ()
        for code in self._picker(groups.names, "categories"):
            changed, visible = imgui.checkbox(
                _label(groups.names[code], "category", code), bool(groups.shown[code])
            )
            if changed:
                self.viewer._set_category_visible(groups, code, visible)
            if swatches:
                pos = imgui.get_item_rect_max()
                imgui.get_window_draw_list().add_circle_filled(
                    (pos.x + 9, pos.y - 11), 4, u32(swatches[code % len(swatches)])
                )
                imgui.same_line()
                imgui.dummy((12, 0))

    def _layer_color(self, panel, layer):
        flags = imgui.ColorEditFlags_

        def swatch(label, color):
            return imgui.color_button(
                label,
                imgui.color_convert_u32_to_float4(u32(color)),
                flags.no_tooltip | flags.no_drag_drop,
                (18, 18),
            )

        if swatch("##ink", layer.color):
            imgui.open_popup("##colors")
        imgui.set_item_tooltip("Layer color")
        # Keep the pointer off the Add layer submenu when the color popup closes.
        left, top = imgui.get_window_pos()
        if left > 160:
            imgui.set_next_window_pos((left - 4, top), imgui.Cond_.always, (1, 0))
        if imgui.begin_popup("##colors"):
            colors = self.colors
            choices = (
                (colors.trace, *colors.comparisons)
                if layer.track.kind == "trace"
                else (colors.interval, *colors.bands)
            )
            for i, color in enumerate(choices):
                if i:
                    imgui.same_line()
                if swatch(str(i), color):
                    self.viewer.set_layer_color(panel.name, layer.name, color)
                    imgui.close_current_popup()
            if imgui.menu_item("Theme color", "", layer.custom_color is None)[0]:
                self.viewer.set_layer_color(panel.name, layer.name, None)
            imgui.end_popup()

    def _bar(self):
        viewer = self.viewer
        # Use the figure's reserved edge without its 14 px drag-to-resize handle.
        top = self.y + self.height - self.BAR_HEIGHT
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((self.x, top))
        imgui.set_next_window_size((self.width, self.BAR_HEIGHT))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (0, 0))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (5, 4))
        imgui.begin("##transport", None, self.window_flags | flags.no_move | flags.no_scrollbar)
        imgui.pop_style_var()
        if self._plus("menu", "Views and settings"):
            imgui.open_popup("##menu")
        self._menu(top)
        imgui.same_line()
        icon = icons.ICON_FA_PAUSE if viewer.playing else icons.ICON_FA_PLAY
        if self._icon(f"{icon}###play", self._tips["toggle"]):
            self._toggle()
        imgui.same_line(0, 4)
        self._time()
        imgui.same_line()
        self._span()
        # Anything but the default shows in the accent. Click it to go back.
        accent = self.colors.accent_text
        if viewer.speed != 1:
            imgui.same_line()
            tip = f"Playing at {viewer.speed:g}×. Click for 1×. {self._tips['rate']}"
            if self._icon(f"{viewer.speed:g}×###speed", tip, accent, 0):
                viewer.speed = 1.0
        if viewer.loop is not None:
            imgui.same_line()
            tip = f"Looping. Click to stop ({self._hints['loop']})"
            if self._icon(icons.ICON_FA_REPEAT, tip, accent):
                self._loop()
        imgui.same_line(0, 12)
        width = imgui.get_content_region_avail().x - 9 - ICON[0]
        if width >= 40:
            self._overview(width)
            imgui.same_line(0, 9)
        if self._icon("?###help", self._tips["help"], self.colors.hint):
            self._help()
        imgui.end()
        imgui.pop_style_var()

    def _menu(self, top):
        """List the views to show or hide, then what the keys also reach."""
        viewer = self.viewer
        imgui.set_next_window_pos((self.x + 6, top - 4), imgui.Cond_.always, (0, 1))
        imgui.set_next_window_size_constraints((170, 0), (self.width, top))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (5, 6))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (16, 5))
        if imgui.begin_popup("##menu"):
            imgui.push_id("views")
            imgui.push_item_flag(imgui.ItemFlags_.auto_close_popups, False)
            for i, view in enumerate(viewer.views.values()):
                ink = self.colors.text if view.visible else self.colors.hint
                imgui.push_style_color(imgui.Col_.text, u32(ink))
                item = _label(view.name, "view", i)
                pressed, _ = imgui.menu_item(item, view.view_type, view.visible)
                imgui.pop_style_color()
                imgui.set_item_tooltip(view.type_name)
                if pressed:
                    (viewer.hide if view.visible else viewer.show)(view.name)
            imgui.pop_item_flag()
            imgui.pop_id()
            imgui.separator()
            if self.probe_windows and imgui.begin_menu("Probes"):
                for i, (link, window) in enumerate(self.probe_windows.items()):
                    item = _label(link.probe.name, "map", i)
                    if imgui.menu_item(item, "", window.visible)[0]:
                        window.visible = not window.visible
                imgui.end_menu()
            if imgui.begin_menu(f"Speed  {viewer.speed:g}×###speed"):
                for speed in SPEEDS:
                    if imgui.menu_item(f"{speed:g}×", "", speed == viewer.speed)[0]:
                        viewer.speed = speed
                imgui.end_menu()
            if _has_axes(viewer) and imgui.begin_menu("Guides"):
                for label, mode, action in (
                    ("None", "none", None),
                    ("Scale bars", "bars", "scales"),
                    ("Boxed axes", "axes", "axes"),
                ):
                    if mode == "bars" and not viewer.time_panels:
                        continue
                    if imgui.menu_item(
                        label, self._hints.get(action, ""), viewer.guides == mode
                    )[0]:
                        viewer.guides = mode
                imgui.end_menu()
            theme = "Light theme" if viewer.theme == "dark" else "Dark theme"
            for label, name, on in (
                ("Loop", "loop", viewer.loop is not None),
                (theme, "theme", False),
                ("Reset view", "reset", False),
                (None, None, None),
                ("Shortcuts", "help", self.help),
            ):
                if label is None:
                    imgui.separator()
                elif imgui.menu_item(label, self._hints[name], on)[0]:
                    getattr(self, f"_{name}")()
            if imgui.menu_item("Quit", "", False)[0]:
                viewer.quit()
            imgui.end_popup()
        imgui.pop_style_var(2)

    def _time(self):
        """Show the cursor in float64 seconds. Drag to scrub, or double-click to type.

        ImGui's own drags and sliders hold a float32, which cannot tell samples apart
        late in a long recording.
        """
        viewer = self.viewer
        io = imgui.get_io()
        imgui.push_font(self.mono, FONT_SIZE)
        # Wide enough for any time at any zoom, so the strip never moves.
        widest = f"{max(abs(viewer.start), abs(viewer.stop)):.6f} s"
        width = imgui.calc_text_size(widest).x + 12
        if self._editing:
            imgui.set_next_item_width(width)
            if self._focus:
                imgui.set_keyboard_focus_here()
                self._focus = False
            flag = imgui.InputTextFlags_
            entered, typed = imgui.input_double(
                "##Time",
                viewer.center,
                0,
                0,
                "%.6f",
                flag.enter_returns_true | flag.auto_select_all,
            )
            if entered or imgui.is_item_deactivated():
                self._editing = False
            imgui.pop_font()
            if entered and math.isfinite(typed):  # nan and 1e999 are numbers to ImGui
                viewer.jump(typed)
            return
        text = f"{viewer.center:.{decimals(viewer.span / viewer.pixels)}f} s"
        offset = (ICON[1] - imgui.calc_text_size(text).y) / 2
        imgui.pop_font()
        imgui.button("##drag_Time", (width, ICON[1]))
        left, top = imgui.get_item_rect_min()
        draw = imgui.get_window_draw_list()
        draw.add_text(
            self.mono, FONT_SIZE, (left + 6, top + offset), u32(self.colors.text), text
        )
        if imgui.is_item_hovered():
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        imgui.set_item_tooltip("Drag, or double-click to type seconds")
        click = imgui.is_mouse_clicked(0) and (io.key_ctrl or io.key_super)
        if imgui.is_item_hovered() and (click or imgui.is_mouse_double_clicked(0)):
            self._editing = self._focus = True
        elif imgui.is_item_active() and io.mouse_delta.x:
            viewer.seek(viewer.center + io.mouse_delta.x * viewer.span / viewer.pixels)

    def _span(self):
        """Show the visible time in a fixed width, so the strip never moves."""
        left, top = imgui.get_cursor_screen_pos()
        imgui.dummy((imgui.calc_text_size("00.0 min").x + 12, ICON[1]))
        imgui.set_item_tooltip("Visible time")
        imgui.get_window_draw_list().add_text(
            (left + 6, top + (ICON[1] - FONT_SIZE) / 2),
            u32(self.colors.hint),
            visible_time(self.viewer.span),
        )

    def _overview(self, width):
        """Draw the whole recording as a rail: its gaps, the loop, the window and the cursor."""
        viewer = self.viewer
        io = imgui.get_io()
        left, top = imgui.get_cursor_screen_pos()
        imgui.invisible_button("##overview", (width, ICON[1]))
        length = viewer.stop - viewer.start
        if length <= 0:
            return

        def x(t):
            return left + (t - viewer.start) / length * width

        # The visible window stays wide enough to find and to grab.
        half = max(7, viewer.span / length * width / 2)
        if not imgui.is_item_active():
            self._grip = 0.0
        pointed = viewer.start + (io.mouse_pos.x - left) / width * length + self._grip
        pointed = min(viewer.stop, max(viewer.start, pointed))
        if imgui.is_item_activated():
            # The thumb stays under a press on it and comes to a press beside it. A window
            # over the whole recording leaves no room beside it, so there it always comes.
            held = viewer.span < length and abs(io.mouse_pos.x - x(viewer.center)) <= half
            viewer.jump(viewer.center if held else pointed)
            self._grip = viewer.center - pointed
        elif imgui.is_item_active() and io.mouse_delta.x:
            viewer.seek(pointed)
        elif imgui.is_item_hovered():
            imgui.set_tooltip(f"{pointed:.{decimals(length / width)}f} s")

        draw = imgui.get_window_draw_list()
        draw.push_clip_rect((left, top), (left + width, top + ICON[1]), True)
        y = math.floor(top + ICON[1] / 2)
        for first, stop in viewer.overview(int(width)):
            draw.add_line((left + first, y), (left + stop, y), u32(self.colors.rail))
        if viewer.loop is not None:
            lo, hi = map(x, viewer.loop)
            loop = u32(self.colors.accent, 0.5)
            draw.add_rect_filled((lo, y - 1), (max(hi, lo + 2), y + 2), loop)
        mid = math.floor(x(viewer.center))
        thumb = u32(self.colors.muted)
        draw.add_rect_filled((mid - half, y - 1), (mid + half + 1, y + 2), thumb, 1)
        draw.add_rect_filled((mid - 1, y - 7), (mid + 1, y + 8), u32(self.colors.accent))
        draw.pop_clip_rect()

    def _overlay(self):
        """List the key table that the handler uses, then the pointer gestures."""
        width, height = self.viewer.figure.canvas.get_logical_size()
        imgui.set_next_window_pos((width / 2, height / 2), imgui.Cond_.always, (0.5, 0.5))
        flags = (
            imgui.WindowFlags_.no_title_bar
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.always_auto_resize
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_saved_settings
        )
        imgui.set_next_window_size((min(438, width - 16), 0))
        imgui.set_next_window_size_constraints((0, 0), (width - 16, height - 16))
        imgui.push_style_color(imgui.Col_.window_bg, u32(self.colors.raised))
        imgui.push_style_var(imgui.StyleVar_.window_rounding, 8)
        imgui.push_style_var(imgui.StyleVar_.window_border_size, 1)
        imgui.push_style_var(imgui.StyleVar_.window_padding, (18, 14))
        imgui.begin("##keys", None, flags)
        keyboard = [(k.label, k.description) for k in KEYS if k.available(self.viewer)]
        for heading, rows in (("Keyboard", keyboard), ("Pointer", _pointer_help(self.viewer))):
            imgui.separator_text(heading)
            if imgui.begin_table(heading, 2):
                imgui.table_setup_column("Input", imgui.TableColumnFlags_.width_fixed, 100)
                imgui.table_setup_column("Action", imgui.TableColumnFlags_.width_stretch)
                for label, text in rows:
                    imgui.table_next_column()
                    imgui.text(label)
                    imgui.table_next_column()
                    imgui.push_style_color(imgui.Col_.text, u32(self.colors.hint))
                    imgui.text_wrapped(text)
                    imgui.pop_style_color()
                imgui.end_table()
        # A click closes the list, except on its scrollbar or on a control of the bar.
        if imgui.is_mouse_clicked(0) and not imgui.is_any_item_active():
            self.help = False
        imgui.end()
        imgui.pop_style_var(3)
        imgui.pop_style_color()
