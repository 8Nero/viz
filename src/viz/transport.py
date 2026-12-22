"""Playback bar, overview strip and the figure-wide menu."""

import math

from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from .menus import FONT_SIZE, ICON, widget_label
from .scales import visible_time
from .theme import u32

SPEEDS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def has_axes(viewer):
    return bool(viewer.time_panels or viewer.spatial_panels)


def decimals(resolution):
    """Digits after the point that tell apart times a resolution in seconds from each other."""
    return min(6, max(0, math.ceil(-math.log10(resolution))))


class Transport:
    """Keep text entry and drag state local to the bottom bar."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self._editing = False  # the time is in text entry
        self._focus = False
        self._grip = 0.0  # seconds from the pointer to the cursor while the thumb is held

    def draw(self):
        viewer = self.viewer
        # Use the figure's reserved edge without its 14 px drag-to-resize handle.
        top = self.ui.y + self.ui.height - self.ui.BAR_HEIGHT
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((self.ui.x, top))
        imgui.set_next_window_size((self.ui.width, self.ui.BAR_HEIGHT))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (0, 0))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (5, 4))
        imgui.begin(
            "##transport", None, self.ui.window_flags | flags.no_move | flags.no_scrollbar
        )
        imgui.pop_style_var()
        if self.ui.plus("menu", "Views and settings"):
            imgui.open_popup("##menu")
        self._menu(top)
        imgui.same_line()
        icon = icons.ICON_FA_PAUSE if viewer.playing else icons.ICON_FA_PLAY
        if self.ui.icon(f"{icon}###play", self.ui.shortcuts["toggle"].tip):
            self.ui.commands["toggle"]()
        imgui.same_line(0, 4)
        self._time()
        imgui.same_line()
        self._span()
        # Anything but the default shows in the accent. Click it to go back.
        accent = self.ui.colors.accent_text
        if viewer.speed != 1:
            imgui.same_line()
            tip = f"Playing at {viewer.speed:g}×. Click for 1×. {self.ui.shortcuts['rate'].tip}"
            if self.ui.icon(f"{viewer.speed:g}×###speed", tip, accent, 0):
                viewer.speed = 1.0
        if viewer.loop is not None:
            imgui.same_line()
            tip = f"Looping. Click to stop ({self.ui.shortcuts['loop'].label})"
            if self.ui.icon(icons.ICON_FA_REPEAT, tip, accent):
                self.ui.commands["loop"]()
        imgui.same_line(0, 12)
        width = imgui.get_content_region_avail().x - 9 - ICON[0]
        if width >= 40:
            self._overview(width)
            imgui.same_line(0, 9)
        if self.ui.icon("?###help", self.ui.shortcuts["help"].tip, self.ui.colors.hint):
            self.ui.commands["help"]()
        imgui.end()
        imgui.pop_style_var()

    def _menu(self, top):
        """List the views to show or hide, then what the keys also reach."""
        viewer = self.viewer
        imgui.set_next_window_pos((self.ui.x + 6, top - 4), imgui.Cond_.always, (0, 1))
        imgui.set_next_window_size_constraints((170, 0), (self.ui.width, top))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (5, 6))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (16, 5))
        if imgui.begin_popup("##menu"):
            imgui.push_id("views")
            imgui.push_item_flag(imgui.ItemFlags_.auto_close_popups, False)
            for i, view in enumerate(viewer.views.values()):
                ink = self.ui.colors.text if view.visible else self.ui.colors.hint
                imgui.push_style_color(imgui.Col_.text, u32(ink))
                item = widget_label(view.name, "view", i)
                pressed, _ = imgui.menu_item(item, view.view_type, view.visible)
                imgui.pop_style_color()
                imgui.set_item_tooltip(view.type_name)
                if pressed:
                    (viewer.hide if view.visible else viewer.show)(view.name)
            imgui.pop_item_flag()
            imgui.pop_id()
            imgui.separator()
            if self.ui.probe_windows and imgui.begin_menu("Probes"):
                for i, (link, window) in enumerate(self.ui.probe_windows.items()):
                    item = widget_label(link.probe.name, "map", i)
                    if imgui.menu_item(item, "", window.visible)[0]:
                        window.visible = not window.visible
                imgui.end_menu()
            if imgui.begin_menu(f"Speed  {viewer.speed:g}×###speed"):
                for speed in SPEEDS:
                    if imgui.menu_item(f"{speed:g}×", "", speed == viewer.speed)[0]:
                        viewer.speed = speed
                imgui.end_menu()
            if has_axes(viewer) and imgui.begin_menu("Guides"):
                for label, mode, action in (
                    ("None", "none", None),
                    ("Scale bars", "bars", "scales"),
                    ("Boxed axes", "axes", "axes"),
                ):
                    if mode == "bars" and not viewer.time_panels:
                        continue
                    hint = self.ui.shortcuts[action].label if action else ""
                    if imgui.menu_item(label, hint, viewer.guides == mode)[0]:
                        viewer.guides = mode
                imgui.end_menu()
            theme = "Light theme" if viewer.theme == "dark" else "Dark theme"
            for label, name, on in (
                ("Loop", "loop", viewer.loop is not None),
                (theme, "theme", False),
                ("Reset view", "reset", False),
                (None, None, None),
                ("Shortcuts", "help", self.ui.help),
            ):
                if label is None:
                    imgui.separator()
                elif imgui.menu_item(label, self.ui.shortcuts[name].label, on)[0]:
                    self.ui.commands[name]()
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
        imgui.push_font(self.ui.mono, FONT_SIZE)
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
            self.ui.mono, FONT_SIZE, (left + 6, top + offset), u32(self.ui.colors.text), text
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
            u32(self.ui.colors.hint),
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
            draw.add_line((left + first, y), (left + stop, y), u32(self.ui.colors.rail))
        if viewer.loop is not None:
            lo, hi = map(x, viewer.loop)
            loop = u32(self.ui.colors.accent, 0.5)
            draw.add_rect_filled((lo, y - 1), (max(hi, lo + 2), y + 2), loop)
        mid = math.floor(x(viewer.center))
        thumb = u32(self.ui.colors.muted)
        draw.add_rect_filled((mid - half, y - 1), (mid + half + 1, y + 2), thumb, 1)
        draw.add_rect_filled((mid - 1, y - 7), (mid + 1, y + 8), u32(self.ui.colors.accent))
        draw.pop_clip_rect()
