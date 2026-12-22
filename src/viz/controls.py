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
from .menus import FONT_SIZE, ICON, SHORT_LIST, PanelMenus, widget_label
from .overlays import (
    LABEL,
    PLATE,
    TIME_BAR,
    inspect_panel,
    time_bar_host,
    timeline,
    wrapped_text,
)
from .probe_window import ProbeWindow, drag_total
from .theme import u32
from .transport import SPEEDS, Transport, has_axes


def _gain_panels(viewer):
    return [p for p in viewer.time_panels if p.can_adjust_gain]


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

    @property
    def tip(self):
        return f"{self.description} ({self.label})"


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
    Shortcut("A", "axes", "Show or hide boxed axes", ["a"], has_axes),
    Shortcut("T", "theme", "Switch dark and light themes", ["t"]),
    Shortcut("R", "reset", "Reset time and refit views", ["r"]),
    Shortcut("?", "help", "Show or hide this list", ["?"]),
    Shortcut(
        "Esc", "leave", "Close a menu, then the key list, then a maximized panel", ["Escape"]
    ),
]
MIN_LEGEND_HEIGHT = 8 * FONT_SIZE
TOOLS_WIDTH = 4 * ICON[0] + 10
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


class Controls(ImguiWindow):
    """A fixed edge window that also draws over the views, where the pointer acts."""

    BAR_HEIGHT = 30

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.view_ids = {name: i for i, name in enumerate(viewer.views)}
        self.probe_windows = {
            link: ProbeWindow(link, i, widget_label)
            for i, link in enumerate(viewer._probes.values())
        }
        self.help = False
        self._typing = False
        self._in_menu = False
        self._pressed = None  # a printable key still waiting for its character
        self._shift = False  # whether Shift was held for the last key
        self._turn = "repeat"  # what the next character is: "first", "repeat" or "late"
        self._held = None  # an arrow that repeats and its shortcut
        self._down = False  # whether ImGui has seen that arrow go down
        self._hovered = None  # view under the pointer
        self._outside = False  # ImGui keeps the last position after the pointer leaves
        self._drag = None
        self._panned = None  # pixels already applied by the drag of a time plot
        self._moving = None
        self._blocked = False
        self._camera = None  # name of the camera under the pointer
        self._row = None  # track and row under the pointer
        self._followed = None  # name of the interval set that N, P and L used last
        self.menus = PanelMenus(self)
        self.transport = Transport(self)
        self.commands = {}
        self.shortcuts = {}
        self._bindings = {}
        for key in KEYS:
            action = getattr(self, f"_{key.action}")
            self.commands[key.action] = action
            self.shortcuts.setdefault(key.action, key)  # first binding supplies the menu label
            signs = (-1, 1) if len(key.events) == 2 else (None,)
            for event, sign in zip(key.events, signs):
                callback = action if sign is None else partial(action, sign)
                self._bindings[event] = key, callback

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
        if track is None:
            return
        if track.is_group:
            viewer._jump_event(track, row, sign > 0)
            return
        t = track.neighbor(viewer.center, sign > 0, row)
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
        binding = self._bindings.get(key)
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
        for key, (_, pos, _) in self.viewer.layout.dividers.items():
            axis = key[0]
            if not axis:
                top, bottom = self.viewer.layout.tile_bounds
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
                self._drag = key, origin, v.layout.dividers[key], v.layout.ratios[axis].copy()
        if self._drag is None:
            return
        key, origin, bounds, ratios = self._drag
        axis = key[0]
        if key not in v.layout.dividers:
            self._drag = None
            return
        if cancel:
            v.layout.resize(key, bounds, ratios, 0)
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
        v.layout.resize(key, bounds, ratios, delta)
        if kind == "pointer_up":
            self._drag = None

    def _draw_divider(self, key):
        axis = key[0]
        _, pos, _ = self.viewer.layout.dividers[key]
        w, h = self._area()
        if axis:
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ns)
            ends = (0, pos * h), (w, pos * h)
        else:
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
            top, bottom = self.viewer.layout.tile_bounds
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
        self.transport.draw()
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
        self.menus.start_frame()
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
        if divider in viewer.layout.dividers:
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
                    inspect_panel(hovered, pointer, viewer.window, hit)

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
            self.menus.band_target = hit
            self.menus.band_clicked = True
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
                self.menus.settings_clicked = True
            else:
                self.menus.layer_clicked = layer.name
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
        self.menus.color_clicked = imgui.is_mouse_clicked(0)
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

    def icon(self, label, tip, color=None, width=ICON[0]):
        """A bare glyph with a tooltip. A width of zero fits the label."""
        imgui.push_style_color(imgui.Col_.text, u32(color or self.colors.text))
        pressed = imgui.button(label, (width, ICON[1]))
        imgui.pop_style_color()
        imgui.set_item_tooltip(tip)
        return pressed

    def plus(self, name, tip):
        """A drawn plus. Font Awesome keeps its own at the code of the plain character."""
        pressed = self.icon(f"###{name}", tip)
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
        imgui.push_id(self.view_ids[view.name])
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
                self.icon(icons.ICON_FA_GRIP_VERTICAL, _grip_tip(v, view))
                if imgui.is_item_activated():
                    self._moving = view
                if imgui.is_item_hovered():
                    imgui.set_mouse_cursor(imgui.MouseCursor_.resize_all)
                imgui.same_line()
            if self.icon(icons.ICON_FA_SLIDERS, "Panel settings"):
                self.menus.settings_clicked = True
            self.menus.draw(view)
            if v.maximized or len(v.tiles) + len(v.time_panels) > 1:
                imgui.same_line()
                if self.icon(
                    icons.ICON_FA_COMPRESS if v.maximized else icons.ICON_FA_EXPAND,
                    "Restore layout" if v.maximized else "Maximize",
                ):
                    v.maximize(None if v.maximized else view.name)
                    self._hovered = None
            imgui.same_line()
        if view.visible and self.icon(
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
        over_tiles = (
            bool(v.tiles) and v.layout.tile_bounds[0] <= y / h < v.layout.tile_bounds[1]
        )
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
                v.layout.flip_spatial_row()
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
