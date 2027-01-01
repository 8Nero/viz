"""The time axis below each column of time views, which carries the time of the cursor."""

import math
from typing import NamedTuple

from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from ..style.scales import decimals, tick_step, ticks
from ..style.theme import u32
from ..style.widgets import FOCUS, dragged, text_width, type_number


class Plate(NamedTuple):
    """A small label on a ruler."""

    x: float
    width: float
    runs: tuple  # words, each with its ink and whether it is bold
    fill: str
    edge: str | None = None

    def meets(self, x, width, gap=0):
        return x < self.x + self.width + gap and x + width > self.x - gap


class Rulers:
    """Draw the axes of `viewer.placed` and let the pointer move the cursor on them."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self.pointed = None  # the time under the pointer, if that was on a ruler
        self._typing = None  # the view above the ruler whose time is in text entry
        self._focus = None  # what is left of FOCUS for its text field
        self._grip = None  # pixels from the pointer to the cursor, if the press was on its time
        self._cursors = []  # the plate and the top of each time of the cursor

    @property
    def typing(self):
        return self._typing is not None

    def draw(self):
        self.pointed, self._cursors = None, []
        rulers, flags = self.viewer.placed.rulers, imgui.WindowFlags_
        if self._typing not in rulers:
            self._typing = None
        for name, (left, top, width, height) in rulers.items():
            if width < 1 or height < 1:
                continue
            imgui.set_next_window_pos((left, top))
            imgui.set_next_window_size((width, height))
            imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
            imgui.push_style_var(imgui.StyleVar_.window_min_size, (1, 1))
            imgui.begin(
                f"##ruler{self.ui.view_ids[name]}",
                None,
                flags.no_decoration
                | flags.no_background
                | flags.no_move
                | flags.no_saved_settings
                | flags.no_nav
                | flags.no_focus_on_appearing
                | flags.no_bring_to_front_on_focus,
            )
            imgui.pop_style_var(2)  # tooltips keep theirs
            self._ruler(name, left, top, width, height)
            imgui.end()

    def beside(self, x, y, width):
        """Where a plate of this width goes at a height so that it hides no time of the cursor."""
        for plate, top in self._cursors:
            if abs(top - y) < 18 and plate.meets(x, width, 3):
                before, after = plate.x - width - 3, plate.x + plate.width + 3
                room = after + width <= imgui.get_io().display_size.x - 4
                ahead = x + width / 2 >= plate.x + plate.width / 2
                return after if room and (ahead or before < 4) else max(4, before)
        return x

    def _x(self, t, left, width):
        return left + width * (0.5 + (t - self.viewer.center) / self.viewer.span)

    def _ruler(self, name, left, top, width, height):
        viewer, colors, w = self.viewer, self.ui.colors, self.ui.widgets
        cursor = self._cursor(left, width)
        self._handle(name, left, top, width, height, cursor)
        cursor = self._cursor(left, width)  # where the pointer has taken it
        self._cursors.append((cursor, top + 3))
        other = self._other(cursor, left, width)
        self._ticks(left, top, width, [cursor, other] if other else [cursor])
        if viewer.loop is not None:
            low, high = (
                min(max(self._x(t, left, width), left), left + width) for t in viewer.loop
            )
            if low < high:
                w.rect(low, top, high - low, 3, colors.bright, 0)
        for plate in filter(None, (cursor, other)):
            if plate is cursor and self._typing == name:
                self._entry(plate, left, top, width)
                continue
            w.rect(plate.x, top + 3, plate.width, 18, plate.fill, 3)
            if plate.edge:
                low, high = (plate.x, top + 3), (plate.x + plate.width, top + 21)
                imgui.get_window_draw_list().add_rect(low, high, u32(plate.edge), 3)
            x = plate.x + 7
            for text, ink, bold in plate.runs:
                w.text(x, top + 12, text, ink, bold=bold)
                x += w.width(text, bold) + 6

    def _ticks(self, left, top, width, plates):
        viewer, colors, w = self.viewer, self.ui.colors, self.ui.widgets
        apart = 66 if width < 480 else 96
        w.rect(left, top, width, 1, colors.divider, 0)
        step = tick_step(viewer.span, width, apart)
        low, high = viewer._window.bounds
        # A step begins with 1, 2 or 5. Four parts of 2 are round, and five of the others.
        small = step / (4 if f"{step:e}"[0] == "2" else 5)
        for k in range(math.ceil(low / small), math.floor(high / small) + 1):
            w.rect(math.floor(self._x(k * small, left, width)), top + 1, 1, 3, colors.rail, 0)
        last = left
        for dx, label in ticks(viewer.center, viewer.span, width, apart):
            x = left + dx
            w.rect(math.floor(x), top + 1, 1, 6, colors.muted, 0)
            half = text_width(label) / 2 + 6
            free = last <= x - half and x + half <= left + width
            if free and not any(plate.meets(x - half, 2 * half) for plate in plates):
                w.middle(x - half, top + 13, 2 * half, label, colors.hint)
                last = x + half

    def _cursor(self, left, width):
        """The time of the cursor. It stays at the edge while the cursor is out of view."""
        viewer, colors = self.viewer, self.ui.colors
        text = f"{viewer.time:.{decimals(viewer.span / 2000)}f} s"
        x, runs = self._x(viewer.time, left, width), ((text, colors.on_accent, True),)
        if viewer._window.in_view:
            size = self._size(runs)
            x = max(left + 2, min(left + width - size - 2, x - size / 2))
            return Plate(x, size, runs, colors.accent)
        before = x < left
        icon = icons.ICON_FA_CHEVRON_LEFT if before else icons.ICON_FA_CHEVRON_RIGHT
        arrow = ((icon, colors.on_accent, False),)
        runs = arrow + runs if before else runs + arrow
        size = self._size(runs)
        x = left + 4 if before else left + width - size - 4
        return Plate(x, size, runs, colors.accent)

    def _size(self, runs):
        """The width of a plate with these words."""
        return sum(self.ui.widgets.width(text, bold) + 6 for text, _, bold in runs) + 8

    def _other(self, cursor, left, width):
        """The length of a measured range, or else the time under the pointer."""
        viewer, colors = self.viewer, self.ui.colors
        digits = decimals(viewer.span / 2000)
        if viewer.range is not None:
            start, stop = viewer.range
            low, high = viewer._window.bounds
            middle = (max(start, low) + min(stop, high)) / 2
            if not low <= middle <= high:
                return None
            runs = ((f"{stop - start:.{digits}f} s", colors.surface, True),)
            fill, edge = colors.bright, None
        else:
            middle = self.ui.pointer
            if middle is None or abs(middle - viewer.time) < 2 * viewer.span / width:
                return None
            away = f"{middle - viewer.time:+.{digits}f}"
            now = f"{middle:.{digits}f}"
            runs = (now, colors.bright, True), (away, colors.hint, False)
            fill, edge = colors.raised, colors.rail
        size = self._size(runs)
        right = left + width
        x = max(left + 2, min(right - size - 2, self._x(middle, left, width) - size / 2))
        # Beside the cursor's time if both do not fit, on its own side if there is room.
        before, after = cursor.x - size - 3, cursor.x + cursor.width + 3
        sides = (after, before) if middle >= viewer.time else (before, after)
        places = sides if cursor.meets(x, size, 3) else [x]
        x = next((x for x in places if left <= x <= right - size), None)
        return None if x is None else Plate(x, size, runs, fill, edge)

    def _handle(self, name, left, top, width, height, plate):
        """Drag to move the cursor, click its time to type another one."""
        viewer = self.viewer
        if self._typing == name:
            return
        clicked, _ = self.ui.widgets.target(
            "", f"ruler{self.ui.view_ids[name]}", left, top + height / 2, width, height
        )
        hovered, seen = imgui.is_item_hovered(), viewer._window.in_view
        x = imgui.get_io().mouse_pos.x
        on_time = plate.x <= x < plate.x + plate.width
        if hovered:
            self.pointed = self._time_at(x, left, width)
            cursors = imgui.MouseCursor_
            imgui.set_mouse_cursor(cursors.hand if on_time else cursors.resize_ew)
            self.ui.scroll(viewer.views[name], self.pointed)
            if on_time:
                imgui.set_item_tooltip("Click to type a time" if seen else "Click to go there")
        if imgui.is_item_activated():
            away = self._x(viewer.time, left, width) - x if seen else 0.0
            self._grip = away if on_time else None
        moved = dragged()
        held = imgui.is_item_active() or imgui.is_item_deactivated()
        if held and (moved or self._grip is None):
            t = self.ui.steps.nearest(self._time_at(x + (self._grip or 0.0), left, width))
            if t != viewer.time:
                viewer._scrub(t)
        elif clicked and self._grip is not None and not moved:
            if seen:
                self._typing, self._focus = name, FOCUS
            else:
                viewer.seek(viewer.time)

    def _time_at(self, x, left, width):
        viewer, x = self.viewer, min(max(x, left), left + width)
        t = viewer.center + ((x - left) / width - 0.5) * viewer.span
        return min(viewer.stop, max(viewer.start, t))

    def _entry(self, plate, left, top, width):
        """The time of the cursor as text."""
        viewer = self.viewer
        longest = max(abs(viewer.start), abs(viewer.stop))
        size = text_width(f"-{longest:.6f}") + 14
        x = max(left, min(left + width - size, plate.x + (plate.width - size) / 2))
        imgui.set_cursor_screen_pos((x, top + 3))
        imgui.set_next_item_width(size)
        imgui.push_style_var(imgui.StyleVar_.frame_padding, (7, 2))
        self._focus, typed = type_number("##Time", viewer.time, "%.6f", self._focus)
        imgui.pop_style_var()
        if self._focus is None:
            self._typing = None
        if typed is not None:
            viewer.jump(typed)
