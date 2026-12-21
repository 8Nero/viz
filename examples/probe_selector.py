"""Standalone NP2013 channel picker. Run with uv run --locked examples/probe_selector.py.

The synthetic LFP covers the lowest 48 rows on each shank. Depth is measured
from the bottom electrode row. Channel IDs are synthetic column positions.
The display stretches the horizontal spacing for easier picking.

Click a site or shank header to toggle it. Alt-click isolates it. Drag to
replace the selection, Shift-drag to add and Cmd/Ctrl-drag to remove.
Hover a selected site to find its trace. Click a trace to remove it.
"""

from pathlib import Path

import imgui_bundle
import numpy as np
from imgui_bundle import hello_imgui, imgui

SIZE = (920, 760)
SHANKS = range(4)
ROWS, RECORDED, PITCH = 640, 48, 15  # rows per shank and vertical pitch in µm
FIT = (-4, RECORDED + 2)
FULL = (-24, ROWS + 8)

# The positions below refer to physical sites. Only the 384 recorded sites
# have a corresponding column in the synthetic LFP frame.
CHANNEL = np.arange(4 * RECORDED * 2)
SHANK, SITE = divmod(CHANNEL, RECORDED * 2)
ROW, COLUMN = divmod(SITE, 2)


def sample(shanks, low, high, stride, column):
    """Select physical rows, anchored to the first row in the depth interval."""
    first = (low + PITCH - 1) // PITCH
    keep = np.isin(SHANK, list(shanks)) & (ROW >= first) & (ROW * PITCH <= high)
    keep &= (ROW - first) % stride == 0
    if column != "Both":
        keep &= COLUMN == (column == "Right")
    return keep


def synthetic_lfp():
    """A repeatable half-second of correlated activity, one column per channel."""
    rng = np.random.default_rng(2013)
    t = np.arange(500)[:, None] / 1000
    phase = ROW * 0.1 + SHANK * 0.65
    burst = np.exp(-(((t - 0.29 - SHANK * 0.015) / 0.033) ** 2))
    signal = 0.4 * np.sin(2 * np.pi * 8 * t + phase)
    signal += 0.55 * burst * np.sin(2 * np.pi * 115 * t + phase)
    return signal + rng.normal(0, 0.095, signal.shape)


def color(hex_rgb):
    r, g, b = bytes.fromhex(hex_rgb)
    return imgui.color_convert_float4_to_u32((r / 255, g / 255, b / 255, 1))


BASE, SURFACE, FIELD, HOVER = map(color, ("101418", "181e24", "27313b", "354351"))
GRID, MUTED, TEXT = map(color, ("29323b", "a1afbb", "ecf0f3"))
AMBER, STEEL, TEAL = map(color, ("ffba57", "718699", "68d5c1"))


def button(label, width, active=False):
    if active:
        imgui.push_style_color(imgui.Col_.text, BASE)
        imgui.push_style_color(imgui.Col_.button, AMBER)
        imgui.push_style_color(imgui.Col_.button_hovered, color("ffd18b"))
        imgui.push_style_color(imgui.Col_.button_active, color("eea445"))
    clicked = imgui.button(label, (width, 28))
    if active:
        imgui.pop_style_color(4)
    return clicked


class Selector:
    def __init__(self):
        self.lfp = synthetic_lfp()
        self.reset()

    def reset(self):
        self.shanks = set(SHANKS)
        self.low, self.high = 270, 345
        self.stride, self.column = 1, "Both"
        self.selected = self.candidates()
        self.bounds = FIT
        self.start = None
        self.copied = None
        self.show_controls = False

    def candidates(self):
        return sample(self.shanks, self.low, self.high, self.stride, self.column)

    def load_fonts(self):
        fonts = Path(imgui_bundle.__file__).parent / "assets" / "fonts" / "Roboto"
        load = imgui.get_io().fonts.add_font_from_file_ttf
        self.regular = load(str(fonts / "Roboto-Regular.ttf"), 15)
        self.bold = load(str(fonts / "Roboto-Bold.ttf"), 16)

    @staticmethod
    def style():
        style = imgui.get_style()
        style.window_padding = (9, 7)
        style.window_border_size = 0
        style.frame_padding = (8, 6)
        style.item_spacing = (6, 6)
        style.frame_rounding = style.popup_rounding = 5
        style.scrollbar_size = 10
        slots = imgui.Col_
        for value, keys in (
            (BASE, [slots.window_bg, slots.scrollbar_bg]),
            (SURFACE, [slots.popup_bg]),
            (TEXT, [slots.text]),
            (MUTED, [slots.text_disabled]),
            (FIELD, [slots.button, slots.frame_bg, slots.border]),
            (
                HOVER,
                [
                    slots.button_hovered,
                    slots.frame_bg_hovered,
                    slots.header_hovered,
                    slots.scrollbar_grab,
                    slots.header,
                ],
            ),
            (STEEL, [slots.button_active, slots.frame_bg_active, slots.header_active]),
            (AMBER, [slots.check_mark, slots.slider_grab, slots.scrollbar_grab_active]),
        ):
            for key in keys:
                style.set_color_(key, imgui.color_convert_u32_to_float4(value))

    def title(self, x, y, text, size=17, ink=TEXT):
        imgui.push_font(self.bold, size)
        imgui.get_window_draw_list().add_text((x, y), ink, text)
        imgui.pop_font()

    def draw(self):
        io = imgui.get_io()
        w, h = io.display_size
        modifier = "Cmd" if io.config_mac_osx_behaviors else "Ctrl"
        flags = imgui.WindowFlags_
        imgui.set_next_window_pos((0, 0))
        imgui.set_next_window_size((w, h))
        imgui.push_font(self.regular, 15)
        imgui.begin(
            "Selector",
            flags=flags.no_decoration | flags.no_move | flags.no_saved_settings,
        )
        draw = imgui.get_window_draw_list()
        compact = w < 670
        if w < 330 or h < 565:
            imgui.set_cursor_pos((16, 16))
            imgui.text_wrapped("Resize to at least 330 × 565 to use the selector.")
        else:
            split = w if compact else w - min(430, max(330, int(w * 0.44)))
            draw.add_rect_filled((0, 0), (w, 58), SURFACE)
            for i in SHANKS:
                x = 22 + 6 * i
                draw.add_line((x, 18), (x, 40 - i % 2 * 4), AMBER, 3)
            if compact:
                self.title(52, 21, "NP2013 demo", 15)
                imgui.set_cursor_pos((w - 190, 15))
                if button(
                    "Map###switch" if self.show_controls else "Controls###switch", 84
                ):
                    self.show_controls = not self.show_controls
            else:
                self.title(56, 17, "Probe selector", 21)
                draw.add_text((211, 22), MUTED, "NP2013    /    imec0")
                draw.add_circle_filled((w - 262, 29), 4, TEAL)
                draw.add_text((w - 250, 21), MUTED, "Synthetic recording")
            imgui.set_cursor_pos((w - 96, 15))
            if button("Reset", 76):
                self.reset()
            self.hover = None
            self.positions = None
            if not compact or not self.show_controls:
                self.probe(split, h - 38)
            if not compact or self.show_controls:
                left = 0 if compact else split
                draw.add_rect_filled((left, 58), (w, h - 38), SURFACE)
                self.controls(left + 20, w - left - 40, h - 38)
            draw.add_line((0, h - 38), (w, h - 38), GRID)
            if compact:
                draw.add_text(
                    (16, h - 26), AMBER, f"{self.selected.sum()} / 384 selected"
                )
            else:
                guide = f"Drag to select     Shift adds     {modifier} removes     Alt-click solos"
                draw.add_text((16, h - 26), MUTED, guide)
                draw.add_text(
                    (w - 211, h - 26), MUTED, "Scroll to zoom     Right-drag pans"
                )
        imgui.end()
        imgui.pop_font()

    def probe(self, width, bottom):
        draw = imgui.get_window_draw_list()
        at = imgui.set_cursor_pos
        step = (width - 65) / 4
        centers = 54 + (np.arange(4) + 0.5) * step
        for s, x in enumerate(centers):
            channels = SHANK == s
            n = self.selected[channels].sum()
            size = min(step - 6, 88)
            at((x - size / 2, 72))
            if button(f"S{s}  ·  {n}###shank{s}", size, n == 96):
                if imgui.get_io().key_alt:
                    self.selected = channels
                else:
                    self.selected[channels] = n != 96
            imgui.set_item_tooltip(
                f"Shank {s}   ·   {n} / 96 selected\nClick to toggle, Alt-click to solo"
            )
        draw.add_text((16, 79), MUTED, "µm")
        at((14, bottom - 42))
        if button("Fit recorded", 100):
            self.bounds = FIT
        imgui.same_line()
        if button("Full probe", 88):
            self.bounds = FULL
        for i, (label, ink) in enumerate(
            (("Selected", AMBER), ("Recorded", STEEL), ("Inactive", FIELD))
        ):
            x = 18 + i * 98
            draw.add_rect_filled((x, bottom - 67), (x + 10, bottom - 57), ink, 2)
            draw.add_text((x + 16, bottom - 70), MUTED, label)
        top, end = 114, bottom - 82
        at((0, top))
        imgui.invisible_button("##map", (width, end - top))
        over = imgui.is_item_hovered()
        self.navigate(over, top, end)
        low, high = self.bounds
        dy = (end - top) / (high - low)
        dx = min(29, step * 0.28)
        xs = centers[SHANK] + (COLUMN - 0.5) * dx
        ys = top + (high - ROW) * dy
        draw.push_clip_rect((0, top), (width, end), True)
        gap = next(n for n in (1, 2, 4, 8, 16, 32, 64, 128) if dy * n >= 36)
        for row in range(0, ROWS, gap):
            y = top + (high - row) * dy
            if top <= y <= end:
                label = str(row * PITCH)
                draw.add_text((44 - imgui.calc_text_size(label).x, y - 8), MUTED, label)
                draw.add_line((52, y), (width - 12, y), GRID)

        # Draw the inactive shaft as a solid strip at overview scale.
        y0 = top + (high - ROWS + 0.5) * dy
        y1 = top + (high + 0.65) * dy
        for x in centers:
            draw.add_rect_filled((x - dx, y0), (x + dx, y1), SURFACE)
            tip = max(14, 2.8 * dy)
            draw.add_triangle_filled((x - dx, y1), (x + dx, y1), (x, y1 + tip), SURFACE)
            if dy >= 3:
                for r in range(max(int(low), RECORDED), min(int(high) + 1, ROWS)):
                    y = top + (high - r) * dy
                    for a in (x - dx / 2, x + dx / 2):
                        draw.add_rect_filled(
                            (a - dx * 0.4, y - dy * 0.38),
                            (a + dx * 0.4, y + dy * 0.38),
                            FIELD,
                            1,
                        )

        visible = (ys >= top) & (ys <= end)
        half_w, half_h = dx * 0.4, max(0.5, min(dy * 0.38, dx * 0.5))
        box = self.gesture(over, visible, xs, ys, dx, dy)
        self.positions = xs, ys, visible
        for i in np.flatnonzero(visible):
            x, y = xs[i], ys[i]
            ink = AMBER if self.selected[i] else STEEL
            draw.add_rect_filled(
                (x - half_w, y - half_h), (x + half_w, y + half_h), ink, 1
            )
        if box:
            draw.add_rect_filled(*box, AMBER & 0x30FFFFFF)
            draw.add_rect(*box, AMBER)
        if self.hover is not None:
            i = self.hover
            self.highlight(i)
            side = ("Left", "Right")[COLUMN[i]]
            imgui.set_tooltip(
                f"CH {i}    ·    Shank {SHANK[i]}    ·    {side}\n"
                f"Site {SITE[i]}    ·    {ROW[i] * PITCH} µm"
            )
        draw.pop_clip_rect()

    def highlight(self, i):
        xs, ys, visible = self.positions
        if visible[i]:
            draw = imgui.get_window_draw_list()
            draw.add_circle((xs[i], ys[i]), 9, TEXT, thickness=2)

    def navigate(self, over, top, end):
        if self.start is not None:
            return
        io = imgui.get_io()
        lo, hi = self.bounds
        span = hi - lo
        if over and io.mouse_wheel:
            anchor = (end - io.mouse_pos.y) / (end - top)
            zoom = 1.25 ** -np.clip(io.mouse_wheel, -10, 10)
            new = min(FULL[1] - FULL[0], max(6, span * zoom))
            lo += (span - new) * anchor
            span = new
        elif over and (imgui.is_mouse_dragging(1) or imgui.is_mouse_dragging(2)):
            lo += io.mouse_delta.y * span / (end - top)
        lo = max(FULL[0], min(lo, FULL[1] - span))
        self.bounds = lo, lo + span

    def gesture(self, over, visible, xs, ys, dx, dy):
        io = imgui.get_io()
        x, y = io.mouse_pos
        if over and imgui.is_mouse_clicked(0):
            self.start = x, y
        if imgui.is_key_pressed(imgui.Key.escape):
            self.start = None
        released = imgui.is_mouse_released(0)
        if self.start is not None:
            a, b = self.start
            if released:
                self.start = None
            if max(abs(x - a), abs(y - b)) > 3:
                left, right = sorted((a, x))
                top, bottom = sorted((b, y))
                if released:
                    hit = visible & (xs >= left - dx * 0.4) & (xs <= right + dx * 0.4)
                    hit &= (ys >= top - dy * 0.4) & (ys <= bottom + dy * 0.4)
                    if io.key_ctrl:
                        self.selected &= ~hit
                    elif io.key_shift:
                        self.selected |= hit
                    elif hit.any():
                        self.selected = hit
                return (left, top), (right, bottom)
        elif not over or released:
            return
        hit = visible & (abs(xs - x) < dx / 2) & (abs(ys - y) <= min(dy / 2, dx * 0.6))
        if hit.any():
            i = self.hover = np.flatnonzero(hit)[0]
            if released:
                if io.key_alt:
                    self.selected = CHANNEL == i
                else:
                    self.selected[i] = not self.selected[i]

    def controls(self, x, w, bottom):
        draw = imgui.get_window_draw_list()
        at = imgui.set_cursor_pos
        self.title(x, 78, "Selected channels")
        self.title(x + w - 87, 75, f"{self.selected.sum():3} / 384", 20, AMBER)
        width = (w - 18) / 4
        at((x, 111))
        if button("All", width):
            self.selected[:] = True
        imgui.same_line()
        if button("Clear", width):
            self.selected[:] = False
        imgui.same_line()
        if button("Invert", width):
            self.selected ^= True
        imgui.same_line()
        imgui.begin_disabled(not self.selected.any())
        copied = self.copied is not None and imgui.get_time() - self.copied < 1.5
        if button("Copied###copy" if copied else "Copy IDs###copy", width):
            imgui.set_clipboard_text(", ".join(map(str, CHANNEL[self.selected])))
            self.copied = imgui.get_time()
        imgui.end_disabled()
        draw.add_line((x, 157), (x + w, 157), HOVER)
        self.title(x, 176, "Select by depth")
        at((x + w - 96, 170))
        if button("Full range", 96):
            self.low, self.high = 0, (RECORDED - 1) * PITCH
        label_w = 93
        field = w - label_w
        for j, label in enumerate(("Shanks", "Depth (µm)", "Row step", "Columns")):
            draw.add_text((x, 214 + 37 * j), MUTED, label)
        at((x + label_w, 208))
        for s in SHANKS:
            if s:
                imgui.same_line()
            if button(f"S{s}", (field - 18) / 4, s in self.shanks):
                self.shanks ^= {s}
        at((x + label_w, 245))
        imgui.set_next_item_width(field)
        _, self.low, self.high = imgui.drag_int_range2(
            "##depth",
            self.low,
            self.high,
            2,
            0,
            (RECORDED - 1) * PITCH,
            "Min  %d",
            "Max  %d",
            imgui.SliderFlags_.always_clamp,
        )
        imgui.set_item_tooltip(
            "Drag either limit or double-click to type a depth in µm"
        )
        at((x + label_w, 282))
        for i, step in enumerate((1, 2, 4, 8, 16)):
            if i:
                imgui.same_line()
            if button(str(step), (field - 24) / 5, step == self.stride):
                self.stride = step
        at((x + label_w, 319))
        for i, side in enumerate(("Both", "Left", "Right")):
            if i:
                imgui.same_line()
            if button(side, (field - 12) / 3, self.column == side):
                self.column = side
        candidate = self.candidates()
        at((x, 361))
        imgui.begin_disabled(not candidate.any())
        if button(f"Select {candidate.sum()}###apply", w * 0.4, True):
            self.selected = candidate
        imgui.same_line()
        if button("Add", w * 0.3 - 6):
            self.selected |= candidate
        imgui.same_line()
        if button("Remove", w * 0.3 - 6):
            self.selected &= ~candidate
        imgui.end_disabled()
        draw.add_line((x, 408), (x + w, 408), HOVER)
        self.title(x, 426, "LFP preview")
        draw.add_text((x + w - 50, 428), MUTED, "500 ms")
        self.preview(x, 458, w, bottom - 472)

    def preview(self, x, y, w, h):
        imgui.set_cursor_pos((x, y))
        if self.hover is not None and self.selected[self.hover]:
            index = np.count_nonzero(self.selected[: self.hover])
            imgui.set_next_window_scroll((-1, max(0, 34 * index + 14 - h / 2)))
        imgui.begin_child("traces", (w, h))
        draw = imgui.get_window_draw_list()
        if not self.selected.any():
            imgui.text_disabled("Select a site to preview its trace.")
        linked = None
        width = imgui.get_content_region_avail().x
        times = np.linspace(x + 114, x + width - 6, len(self.lfp))
        for i in CHANNEL[self.selected]:
            mid = imgui.get_cursor_screen_pos().y + 14
            imgui.invisible_button(f"##trace{i}", (width, 28))
            if not imgui.is_item_visible():
                continue
            if imgui.is_item_hovered():
                linked = i
                imgui.set_item_tooltip(
                    f"Shank {SHANK[i]}   ·   Site {SITE[i]}\nClick to remove"
                )
                if imgui.is_item_clicked():
                    self.selected[i] = False
            ink = AMBER if self.hover == i or linked == i else TEAL
            draw.add_text((x, mid - 8), TEXT, f"CH {i:03}")
            draw.add_text((x + 57, mid - 8), MUTED, f"{ROW[i] * PITCH} µm")
            draw.add_polyline(list(zip(times, mid - 12 * self.lfp[:, i])), ink, 1.25, 0)
        imgui.end_child()
        if linked is not None and self.positions is not None:
            self.highlight(linked)


def main():
    selector = Selector()
    params = hello_imgui.RunnerParams()
    params.app_window_params.window_title = "NP2013 · Probe selector"
    params.app_window_params.window_geometry.size = SIZE
    params.ini_disable = True
    params.imgui_window_params.default_imgui_window_type = (
        hello_imgui.DefaultImGuiWindowType.no_default_window
    )
    params.callbacks.load_additional_fonts = selector.load_fonts
    params.callbacks.setup_imgui_style = selector.style
    params.callbacks.show_gui = selector.draw
    hello_imgui.run(params)


if __name__ == "__main__":
    main()
