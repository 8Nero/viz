"""One slim bar with a menu, tools on the view under the pointer, and the keyboard."""

import math
from functools import partial
from pathlib import Path

import imgui_bundle
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

# isort: split
# imgui-bundle must select GLFW before fastplotlib on macOS.
from fastplotlib.ui import ImguiWindow

from .theme import u32
from .views import TIME_BAR, time_bar_fits, time_bar_host, timeline

# One table feeds the key handler, the tooltips, the menu and the help overlay.
# Each row is keys as shown, action, description and key events. Two events call
# the action with -1 and +1.
KEYS = [
    ("Space", "toggle", "Play or pause", [" "]),
    ("←  →", "step", "Step a quarter window", ["ArrowLeft", "ArrowRight"]),
    ("Shift ←  →", "page", "Step a whole window", ["Shift+ArrowLeft", "Shift+ArrowRight"]),
    ("↓  ↑", "zoom", "Zoom time out or in", ["ArrowDown", "ArrowUp"]),
    ("P  N", "jump", "Previous or next interval or event", ["p", "n"]),
    ("Ctrl ←  →", "jump", "Same as P and N", ["Control+ArrowLeft", "Control+ArrowRight"]),
    ("Comma  Period", "frame", "Previous or next video frame", [",", "."]),
    ("[  ]", "rate", "Slower or faster playback", ["[", "]"]),
    ("Home  End", "edge", "Start or end of the data", ["Home", "End"]),
    ("L", "loop", "Loop the interval at the cursor, else the window", ["l"]),
    ("−  +", "amplitude", "Adjust amplitude over a trace", ["-", "+"]),
    ("S", "scales", "Show or hide the scale bars", ["s"]),
    ("T", "theme", "Switch dark and light themes", ["t"]),
    ("R", "reset", "Restore the opening view", ["r"]),
    ("?", "help", "Show or hide this list", ["?"]),
]
MOUSE = [
    ("Drag", "Pan the plots, or scrub the strip in the bar"),
    ("Scroll", "Zoom around the pointer"),
    ("Double-click", "Center a plot there, or type a time in the bar"),
    ("Shift", "Inspect the time, y value, row, interval or frame"),
    ("Corner", "Adjust or hide the view under the pointer"),
    ("+", "Views, speed, loop, scales and theme"),
]
SPEEDS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
FONT_SIZE = 14
ICON = 24, 22  # hit target of a bare glyph


def decimals(resolution):
    """Digits after the point that tell apart times a resolution in seconds from each other."""
    return min(6, max(0, math.ceil(-math.log10(resolution))))


class Controls(ImguiWindow):
    """A fixed edge window that also draws over the views, where the pointer acts."""

    BAR_HEIGHT = 30

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.help = False
        self._typing = False
        self._editing = False  # the time is in text entry
        self._focus = False
        self._hovered = None  # view under the pointer
        self._outside = False  # ImGui keeps the last position after the pointer leaves
        self._camera = None  # name of the camera under the pointer
        self._row = None  # track and row under the pointer
        self._actions = {}
        self._tips = {}
        self._hints = {}
        for label, name, text, events in KEYS:
            action = getattr(self, f"_{name}")
            self._tips.setdefault(name, f"{text} ({label})")
            self._hints.setdefault(name, label)
            for event, sign in zip(events, (-1, 1) if len(events) == 2 else (None,)):
                self._actions[event] = action if sign is None else partial(action, sign)

        figure = viewer.figure
        figure.canvas.add_event_handler(self._key, "key_down")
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
            imgui.Col_.text_disabled: colors.muted,
            imgui.Col_.frame_bg: colors.raised,
            imgui.Col_.frame_bg_hovered: colors.hover,
            imgui.Col_.frame_bg_active: colors.hover,
            imgui.Col_.button_hovered: colors.hover,
            imgui.Col_.button_active: colors.hover,
            imgui.Col_.header: colors.hover,
            imgui.Col_.header_hovered: colors.hover,
            imgui.Col_.header_active: colors.hover,
            imgui.Col_.text_selected_bg: colors.rail,
        }
        for slot, color in slots.items():
            style.set_color_(slot, imgui.color_convert_u32_to_float4(u32(color)))
        # Buttons are bare glyphs until the pointer is over them.
        style.set_color_(imgui.Col_.button, (0, 0, 0, 0))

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
        track, row = self._pointed("events", "intervals")
        t = track.neighbor(self.viewer.center, sign > 0, row) if track else None
        if t is not None:
            self.viewer.seek(t)

    def _frame(self, sign):
        t = self.viewer.frame_time(sign > 0, self._camera)
        if t is not None:
            self.viewer.seek(t)

    def _rate(self, sign):
        # The nearest listed speed on that side of any speed set from Python.
        options = [s for s in SPEEDS[::sign] if sign * (s - self.viewer.speed) > 0]
        if options:
            self._set_speed(options[0])

    def _edge(self, sign):
        self.viewer.seek(self.viewer.stop if sign > 0 else self.viewer.start)

    def _loop(self):
        viewer = self.viewer
        if viewer.loop is not None:
            viewer.loop = None
            return
        track, _ = self._pointed("intervals")
        bounds = track.interval_at(viewer.center) if track else None
        if bounds is None:
            bounds = viewer.center - viewer.span / 2, viewer.center + viewer.span / 2
        if max(bounds[0], viewer.start) < min(bounds[1], viewer.stop):
            viewer.loop = bounds

    def _scales(self):
        self.viewer.scales = not self.viewer.scales

    def _theme(self):
        self.viewer.theme = "light" if self.viewer.theme == "dark" else "dark"

    def _amplitude(self, sign):
        traces = [p for p in self.viewer.panels if p.visible and p.track.kind == "trace"]
        for panel in traces:
            if len(traces) == 1 or (self._row and self._row[0] is panel.track):
                panel.amplitude(sign)

    def _reset(self):
        self.viewer.reset()

    def _help(self):
        self.help = not self.help

    def _pointed(self, *kinds):
        """The track and row under the pointer if of these kinds, else the lone intervals."""
        track, row = self._row or (None, 0)
        if track is None or track.kind not in kinds:
            track, row = (self.viewer.epochs.track if self.viewer.epochs else None), 0
        return track, row

    def _key(self, event):
        key = event["key"]
        held = set(event["modifiers"])
        if key == "Escape":
            self.help = False
        # ImGui stops letters and arrows while a field has the keyboard, but not punctuation.
        if self._typing or held - {"Shift", "Control"}:
            return
        if len(key) == 1:
            if "Control" in held:
                return
            # Backends differ on Shift: GLFW sends ? as Shift with /.
            key = {"/": "?", "=": "+"}.get(key, key.lower())
        else:
            key = "+".join([*sorted(held), key])
        action = self._actions.get(key)
        if action is not None:
            action()

    def _pointer(self, event):
        self._outside = event["event_type"] == "pointer_leave"

    def _scale(self, factor, fraction=0.5):
        viewer = self.viewer
        # Keep the time under the pointer fixed.
        span = max(0.001, min(viewer.stop - viewer.start, viewer.span * factor))
        viewer.seek(viewer.center + (fraction - 0.5) * (viewer.span - span), span)

    def _set_speed(self, speed):
        self.viewer.speed = speed
        if self.viewer.playing:
            self.viewer.play(speed)

    def draw(self):
        imgui.push_font(self.font, FONT_SIZE)
        self._plots()
        if not self.help:
            self._tools()
        self._bar()
        if self.help:
            self._overlay()
        imgui.pop_font()

    def _plots(self):
        """Draw against the clock used for this frame, even if input seeks ahead."""
        viewer = self.viewer
        center, span, offset = viewer.center, viewer.span, viewer.offset
        io = imgui.get_io()
        self._typing = io.want_text_input
        self._camera = self._row = None
        # An open menu keeps the view it belongs to, wherever the pointer goes.
        if self._outside:
            self._hovered = None
        elif not imgui.is_popup_open("", imgui.PopupFlags_.any_popup):
            self._hovered = next(
                (
                    view
                    for view in viewer.views.values()
                    if view.visible and view.subplot.viewport.is_inside(*io.mouse_pos)
                ),
                None,
            )
        for name, camera in viewer.cameras.items():
            if not camera.visible:
                continue
            camera.overlay(camera is self._hovered)
            if not io.want_capture_mouse and camera.subplot.viewport.is_inside(*io.mouse_pos):
                self._camera = name
        panels = [panel for panel in viewer.panels if panel.visible]
        pointer = None
        host = time_bar_host(panels) if panels and viewer.scales else None
        if host is not None and not time_bar_fits(host.subplot.viewport.rect):
            host = None
        epochs = viewer.epochs
        shaded = viewer._host() if epochs is not None and not epochs.visible else None
        for panel in panels:
            lift = TIME_BAR if panel is host else 0
            panel.overlay(
                offset, span, viewer.waiting, viewer.scales, panel is self._hovered, lift
            )
            viewport = panel.subplot.viewport
            if io.want_capture_mouse or not viewport.is_inside(*io.mouse_pos):
                continue
            left, top, width, height = viewport.rect
            if width <= 0 or height <= 0:
                continue
            fraction = (io.mouse_pos.x - left) / width
            t = center + (fraction - 0.5) * span
            row = int((io.mouse_pos.y - top) / height * len(panel.labels))
            self._row = panel.track, min(row, len(panel.labels) - 1)
            if io.mouse_wheel:
                self._scale(2 ** (-io.mouse_wheel / 4), fraction)
            elif imgui.is_mouse_dragging(0) and io.mouse_delta.x:
                viewer.seek(center - io.mouse_delta.x * span / width)
            elif imgui.is_mouse_double_clicked(0):
                viewer.seek(t)
            elif io.key_shift:
                pointer = io.mouse_pos.x
                # Bands of a hidden interval set still name the interval under them.
                extra = None
                if panel is shaded and epochs.track.interval_at(t) is not None:
                    details = epochs.track.describe(t, 0).split("\n")[1:]
                    extra = "\n".join([f"{epochs.name} {details[0]}", *details[1:]])
                panel.inspect(t, self._row[1], io.mouse_pos.y, extra)

        timeline(panels, center, span, viewer.loop, viewer.scales, pointer)
        if viewer.error is not None:
            front = imgui.get_foreground_draw_list()
            size = imgui.calc_text_size(viewer.error)
            x = max(10, (io.display_size.x - size.x) / 2)
            front.add_rect_filled((x - 8, 26), (x + size.x + 8, 50), u32(self.colors.raised), 4)
            front.add_text((x, 31), u32(self.colors.error), viewer.error)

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
        """In the corner of the view under the pointer: adjust a trace plot, or hide."""
        view = self._hovered
        if view is None:
            return
        left, top, width, _ = view.subplot.viewport.rect
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((left + width - 4, top + 4), imgui.Cond_.always, (1, 0))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (0, 0))
        imgui.begin(
            "##tools",
            None,
            flags.no_decoration
            | flags.no_background
            | flags.always_auto_resize
            | flags.no_saved_settings
            | flags.no_move
            | flags.no_focus_on_appearing
            | flags.no_nav,
        )
        if view.type_name in ("Tsd", "TsdFrame"):
            if self._icon(icons.ICON_FA_SLIDERS, "Amplitude"):
                imgui.open_popup("##adjust")
            self._adjust(view)
            imgui.same_line()
        if self._icon(icons.ICON_FA_XMARK, f"Hide {view.name}. The + menu brings it back"):
            self.viewer.hide(view.name)
            self._hovered = None
        imgui.end()
        imgui.pop_style_var(2)

    def _adjust(self, panel):
        """Halve, refit or double the amplitude of one trace plot."""
        imgui.push_style_var(imgui.StyleVar_.window_padding, (10, 8))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (4, 6))
        if imgui.begin_popup("##adjust"):
            imgui.align_text_to_frame_padding()
            imgui.text_disabled("Amplitude")
            imgui.same_line(0, 12)
            if self._icon(icons.ICON_FA_MINUS, "Halve"):
                panel.amplitude(-1)
            imgui.same_line()
            if imgui.button(f"{panel.scale.gain:g}×###gain", (58, ICON[1])):
                panel.amplitude(0)
            imgui.set_item_tooltip("Fit the samples in view")
            imgui.same_line()
            if self._plus("more", "Double"):
                panel.amplitude(1)
            imgui.end_popup()
        imgui.pop_style_var(2)

    def _bar(self):
        viewer = self.viewer
        # Use the figure's reserved edge without its 14 px drag-to-resize handle.
        top = self.y + self.height - self.BAR_HEIGHT
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((self.x, top))
        imgui.set_next_window_size((self.width, self.BAR_HEIGHT))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (5, 4))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (0, 0))
        imgui.begin("##transport", None, self.window_flags | flags.no_move | flags.no_scrollbar)
        if self._plus("menu", "Views and settings"):
            imgui.open_popup("##menu")
        self._menu(top)
        imgui.same_line()
        icon = icons.ICON_FA_PAUSE if viewer.playing else icons.ICON_FA_PLAY
        if self._icon(f"{icon}###play", self._tips["toggle"]):
            self._toggle()
        imgui.same_line(0, 4)
        self._time()
        # Anything but the default shows in the accent. Click it to go back.
        accent = self.colors.accent
        if viewer.speed != 1:
            imgui.same_line()
            tip = f"Playing at {viewer.speed:g}×. Click for 1×, or use [ and ]"
            if self._icon(f"{viewer.speed:g}×###speed", tip, accent, 0):
                self._set_speed(1.0)
        if viewer.loop is not None:
            imgui.same_line()
            if self._icon(icons.ICON_FA_REPEAT, "Looping. Click to stop (L)", accent):
                self._loop()
        imgui.same_line(0, 12)
        width = imgui.get_content_region_avail().x - 9
        if width >= 40:
            self._overview(width)
        imgui.end()
        imgui.pop_style_var(2)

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
            for view in viewer.views.values():
                ink = self.colors.text if view.visible else self.colors.muted
                imgui.push_style_color(imgui.Col_.text, u32(ink))
                pressed, _ = imgui.menu_item(view.name, view.type_name, False)
                imgui.pop_style_color()
                if pressed:
                    (viewer.hide if view.visible else viewer.show)(view.name)
            imgui.pop_item_flag()
            imgui.pop_id()
            imgui.separator()
            if imgui.begin_menu(f"Speed  {viewer.speed:g}×###speed"):
                for speed in SPEEDS:
                    if imgui.menu_item(f"{speed:g}×", "", speed == viewer.speed)[0]:
                        self._set_speed(speed)
                imgui.end_menu()
            theme = "Light theme" if viewer.theme == "dark" else "Dark theme"
            for label, name, on in (
                ("Loop", "loop", viewer.loop is not None),
                ("Scales", "scales", viewer.scales),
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
            if entered:
                viewer.seek(typed)
            return
        text = f"{viewer.center:.{decimals(viewer.span / viewer.pixels)}f} s"
        offset = (ICON[1] - imgui.calc_text_size(text).y) / 2
        imgui.pop_font()
        imgui.button("##drag_Time", (width, ICON[1]))
        left, top = imgui.get_item_rect_min()
        draw = imgui.get_window_draw_list()
        draw.add_text(self.mono, FONT_SIZE, (left + 6, top + offset), u32(self.colors.text), text)
        if imgui.is_item_hovered():
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        imgui.set_item_tooltip("Drag, or double-click to type seconds")
        click = imgui.is_mouse_clicked(0) and (io.key_ctrl or io.key_super)
        if imgui.is_item_hovered() and (click or imgui.is_mouse_double_clicked(0)):
            self._editing = self._focus = True
        elif imgui.is_item_active() and io.mouse_delta.x:
            viewer.seek(viewer.center + io.mouse_delta.x * viewer.span / viewer.pixels)

    def _overview(self, width):
        """Draw the whole recording as a rail: its gaps, the loop, the window and the cursor."""
        viewer = self.viewer
        io = imgui.get_io()
        left, top = imgui.get_cursor_screen_pos()
        imgui.invisible_button("##overview", (width, ICON[1]))
        length = viewer.stop - viewer.start
        if length <= 0:
            return
        pointed = viewer.start + (io.mouse_pos.x - left) / width * length
        pointed = min(viewer.stop, max(viewer.start, pointed))
        if imgui.is_item_active() and (imgui.is_item_activated() or io.mouse_delta.x):
            viewer.seek(pointed)
        elif imgui.is_item_hovered():
            imgui.set_tooltip(f"{pointed:.{decimals(length / width)}f} s")

        def x(t):
            return left + (t - viewer.start) / length * width

        draw = imgui.get_window_draw_list()
        draw.push_clip_rect((left, top), (left + width, top + ICON[1]), True)
        y = math.floor(top + ICON[1] / 2)
        for first, stop in viewer.overview(int(width)):
            draw.add_line((left + first, y), (left + stop, y), u32(self.colors.rail))
        if viewer.loop is not None:
            lo, hi = map(x, viewer.loop)
            loop = u32(self.colors.accent, 0.5)
            draw.add_rect_filled((lo, y - 1), (max(hi, lo + 2), y + 2), loop)
        # The visible window stays wide enough to find and to grab.
        mid = math.floor(x(viewer.center))
        half = max(7, viewer.span / length * width / 2)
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
        keyboard = [(keys, text) for keys, _, text, _ in KEYS]
        for heading, rows in (("Keyboard", keyboard), ("Pointer", MOUSE)):
            imgui.separator_text(heading)
            if imgui.begin_table(heading, 2):
                imgui.table_setup_column("Input", imgui.TableColumnFlags_.width_fixed, 100)
                imgui.table_setup_column("Action", imgui.TableColumnFlags_.width_stretch)
                for label, text in rows:
                    imgui.table_next_column()
                    imgui.text(label)
                    imgui.table_next_column()
                    imgui.push_style_color(imgui.Col_.text, u32(self.colors.muted))
                    imgui.text_wrapped(text)
                    imgui.pop_style_color()
                imgui.end_table()
        if imgui.is_window_hovered() and imgui.is_mouse_clicked(0):
            self.help = False
        imgui.end()
        imgui.pop_style_var(3)
        imgui.pop_style_color()

