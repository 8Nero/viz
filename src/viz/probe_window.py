"""Floating, non-modal contact map for the time panels of one probe."""

import numpy as np
from imgui_bundle import imgui

from .scales import ticks
from .theme import u32


def drag_total(button):
    """Distance from the press to the pointer, also on the frame that ends the drag.

    ImGui recognizes a drag after 6 px. Adding up the steps from there would lose those.
    """
    if imgui.is_mouse_dragging(button) or imgui.is_mouse_released(button):
        return imgui.get_mouse_drag_delta(button)
    return None


class ProbeWindow:
    def __init__(self, link, index, label):
        self.link = link
        self.title = label(f"{link.probe.name}  ·  Contacts", "probe", index)
        self.offset = (index % 6) * 25
        self.label = label
        self.visible = False
        self.start = None
        self.pan = None  # button and the pixels already applied by its drag
        # Depth is common to all shanks. Spread the columns within each
        # shank horizontally so even narrow double columns are easy to hit.
        self.x = np.zeros(len(link.xy))
        self.columns = 1
        for k, sites in enumerate(link.shanks.values()):
            x = link.xy[sites, 0]
            self.columns = max(self.columns, len(np.unique(x)))
            self.x[sites] = k + 0.5
            if np.ptp(x):
                self.x[sites] += (x - (x.min() + x.max()) / 2) / np.ptp(x) * 0.38
        depths = np.unique(link.xy[:, 1])
        self.pitch = np.median(np.diff(depths)) if len(depths) > 1 else 1
        self.fit = depths[0] - 1.5 * self.pitch, depths[-1] + self.pitch
        self.bounds = self.fit

    def target_checkbox(self, viewer, name, label):
        """Columns and the map edit the same set of following panels."""
        link = self.link
        changed, _ = imgui.checkbox(label, name in link.targets)
        if changed:
            viewer._select_probe(link, link.selected, link.step, link.targets ^ {name})

    def draw(self, viewer, linked):
        link = self.link
        colors = viewer.palette
        w, h = imgui.get_io().display_size
        width = min(w - 12, max(290, 60 + 55 * len(link.shanks)))
        height = min(h - 54, 480 + 25 * len(link.contacts))
        origin = max(0, w - width - 16 - self.offset), min(35 + self.offset, h - height)
        imgui.set_next_window_pos(origin, imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((width, height), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size_constraints((min(258, w), min(305, h)), (w, h))
        imgui.push_style_var(imgui.StyleVar_.window_rounding, 7)
        imgui.push_style_var(imgui.StyleVar_.window_border_size, 1)
        imgui.push_style_var(imgui.StyleVar_.window_padding, (10, 9))
        imgui.push_style_color(imgui.Col_.window_bg, u32(colors.raised))
        imgui.push_style_color(imgui.Col_.title_bg, u32(colors.surface))
        imgui.push_style_color(imgui.Col_.title_bg_active, u32(colors.rail))
        imgui.push_style_color(imgui.Col_.button, u32(colors.rail))
        imgui.push_style_color(imgui.Col_.frame_bg, u32(colors.rail))
        imgui.push_style_color(imgui.Col_.border, u32(colors.muted, 0.55))
        flags = imgui.WindowFlags_
        shown, self.visible = imgui.begin(
            self.title, True, flags.no_saved_settings | flags.no_collapse | flags.no_nav
        )
        hovered = None
        if shown and self.visible:
            for i, name in enumerate(link.contacts):
                self.target_checkbox(viewer, name, self.label(name, "target", i))
                imgui.set_item_tooltip(f"Apply the probe selection to {name}")
            imgui.separator()
            hovered = self._map(viewer, linked)
            if link.frames:
                imgui.align_text_to_frame_padding()
                steps = (1, 2, 4, 8, 16)
                imgui.text("Row step" if link.step in steps else f"Step {link.step}")
                imgui.set_item_tooltip(
                    "Thin channel rows on each shank. Keep all selected units."
                )
                for step in steps:
                    imgui.same_line()
                    if step == link.step:
                        imgui.push_style_color(imgui.Col_.text, u32(colors.accent_text))
                    clicked = imgui.button(str(step), (26, 22))
                    if step == link.step:
                        imgui.pop_style_color()
                    if clicked:
                        viewer._select_probe(link, link.selected, step, link.targets)
            if imgui.button("All"):
                viewer._select_probe(link, np.ones_like(link.selected), link.step, link.targets)
            imgui.same_line()
            if imgui.button("Invert"):
                viewer._select_probe(link, ~link.selected, link.step, link.targets)
            imgui.same_line()
            if imgui.button("Fit"):
                self.bounds = self.fit
        imgui.end()
        imgui.pop_style_color(6)
        imgui.pop_style_var(3)
        return hovered

    def _map(self, viewer, linked):
        link = self.link
        colors = viewer.palette
        io = imgui.get_io()
        draw = imgui.get_window_draw_list()
        width = imgui.get_content_region_avail().x
        left, top = imgui.get_cursor_screen_pos()
        gutter = 43
        step = (width - gutter) / len(link.shanks)
        draw.add_text((left + 5, top + 4), u32(colors.hint), "µm")
        for k, (key, sites) in enumerate(link.shanks.items()):
            imgui.set_cursor_screen_pos((left + gutter + k * step, top))
            title = f"S{key}" if str(key).isdigit() else str(key)
            if imgui.button(self.label(title, "shank", k), (max(1, step - 3), 22)):
                mask = link.selected.copy()
                mask[sites] = not mask[sites].all()
                if io.key_alt:
                    mask[:] = False
                    mask[sites] = True
                viewer._select_probe(link, mask, link.step, link.targets)
            imgui.set_item_tooltip(f"Toggle shank {key}  ·  Alt-click to isolate")

        left, top = imgui.get_cursor_screen_pos()
        height = max(100, imgui.get_content_region_avail().y - (54 if link.frames else 27))
        imgui.invisible_button("##contacts", (width, height))
        over = imgui.is_item_hovered()
        self._navigate(over, top, height)
        lo, hi = self.bounds
        xs = left + gutter + step * self.x
        ys = top + height * (hi - link.xy[:, 1]) / (hi - lo)
        half_w = min(11, 0.34 * step / self.columns)
        half_h = min(half_w, max(0.55, 0.38 * self.pitch * height / (hi - lo)))
        visible = (ys >= top) & (ys <= top + height)
        self.sites = xs, ys
        hovered, box = self._gesture(viewer, over, visible, half_w, half_h)
        draw.push_clip_rect((left, top), (left + width, top + height), True)
        draw.add_rect_filled((left, top), (left + width, top + height), u32(colors.surface), 4)
        for offset, text in ticks((lo + hi) / 2, hi - lo, height, 42):
            y = top + height - offset
            if top + 7 < y < top + height - 7:
                draw.add_text(
                    (left + 37 - imgui.calc_text_size(text).x, y - 7), u32(colors.hint), text
                )
                draw.add_line((left + 40, y), (left + width, y), u32(colors.divider))
        inks = u32(colors.contact), u32(colors.accent, 0.5), u32(colors.accent)
        for i in np.flatnonzero(visible):
            x, y = xs[i], ys[i]
            ink = inks[2 if link.sampled[i] else 1 if link.selected[i] else 0]
            draw.add_rect_filled((x - half_w, y - half_h), (x + half_w, y + half_h), ink, 1)
        if box:
            draw.add_rect_filled(*box, u32(colors.accent, 0.15))
            draw.add_rect(*box, u32(colors.accent))
        for i in (hovered, linked):
            if i is not None and visible[i]:
                x, y = xs[i], ys[i]
                draw.add_rect(
                    (x - half_w - 2, y - half_h - 2),
                    (x + half_w + 2, y + half_h + 2),
                    u32(colors.bright),
                    2,
                    thickness=2,
                )
        draw.pop_clip_rect()
        if hovered is not None:
            probe = link.probe
            i = hovered
            imgui.set_tooltip(
                f"Contact {probe.contact_ids[i]}  ·  Shank {probe.shank_ids[i]}\n"
                f"x {link.xy[i, 0]:g} µm   y {link.xy[i, 1]:g} µm"
            )
        elif over and not box:
            modifier = "Cmd" if io.config_mac_osx_behaviors else "Ctrl"
            imgui.set_item_tooltip(
                f"Drag to select  ·  Shift adds  ·  {modifier} removes\n"
                "Alt-click to isolate  ·  Scroll to zoom  ·  Right-drag to pan"
            )
        return hovered

    def _navigate(self, over, top, height):
        if self.start is not None:
            return
        io = imgui.get_io()
        lo, hi = self.bounds
        span = hi - lo
        for button in (1, 2):
            if imgui.is_mouse_clicked(button):
                self.pan = (button, 0.0) if over else None
        if over and io.mouse_wheel:
            factor = 1.25 ** -np.clip(io.mouse_wheel, -10, 10)
            new = np.clip(span * factor, 2 * self.pitch, self.fit[1] - self.fit[0])
            lo += (span - new) * (1 - (io.mouse_pos.y - top) / height)
            span = new
        elif self.pan is not None and (total := drag_total(self.pan[0])) is not None:
            # A pan that began on the map goes on beyond its edge.
            button, done = self.pan
            lo += (total.y - done) * span / height
            self.pan = button, total.y
        else:
            return
        lo = max(self.fit[0], min(lo, self.fit[1] - span))
        self.bounds = lo, lo + span

    def _gesture(self, viewer, over, visible, half_w, half_h):
        link = self.link
        io = imgui.get_io()
        x, y = io.mouse_pos
        xs, ys = self.sites
        if over and imgui.is_mouse_clicked(0):
            self.start = x, y
        commit = self.start is not None and imgui.is_mouse_released(0)
        if self.start is not None:
            a, b = self.start
            if not imgui.is_mouse_down(0):
                self.start = None
            if max(abs(x - a), abs(y - b)) > 3:
                left, right = sorted((a, x))
                top, bottom = sorted((b, y))
                if commit:
                    hit = visible & (xs >= left - half_w) & (xs <= right + half_w)
                    hit &= (ys >= top - half_h) & (ys <= bottom + half_h)
                    if hit.any():
                        if io.key_ctrl:
                            hit = link.selected & ~hit
                        elif io.key_shift:
                            hit |= link.selected
                        viewer._select_probe(link, hit, link.step, link.targets)
                return None, ((left, top), (right, bottom))
        if over:
            hits = np.flatnonzero(
                visible & (abs(xs - x) <= half_w + 1) & (abs(ys - y) <= half_h + 1)
            )
            if len(hits):
                i = hits[np.argmin((xs[hits] - x) ** 2 + (ys[hits] - y) ** 2)]
                if commit:
                    mask = np.zeros_like(link.selected) if io.key_alt else link.selected.copy()
                    mask[i] = not mask[i]
                    viewer._select_probe(link, mask, link.step, link.targets)
                return i, None
        return None, None
