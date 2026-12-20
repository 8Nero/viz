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
from .views import LABEL, TIME_BAR, time_bar_fits, time_bar_host, timeline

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
    ("Double-click", "Center a time plot, or type a time in the bar"),
    ("Shift", "Inspect samples, state, intervals or frame"),
    ("Corner", "Choose a view, manage layers or adjust the scale"),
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
        self._limits = [0.0, 1.0]  # manual range being edited
        self._trail = 0.0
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
            imgui.Col_.frame_bg: colors.rail,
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
        traces = [p for p in self.viewer.time_panels if p.track.kind == "trace"]
        for panel in traces:
            if len(traces) == 1 or (self._row and self._row[0] is panel.track):
                panel.amplitude(sign)

    def _reset(self):
        self.viewer.reset()

    def _help(self):
        self.help = not self.help

    def _pointed(self, *kinds):
        """Pointed row first, then its selected bands, then the lone interval set."""
        track, row = self._row or (None, 0)
        if track is not None:
            panel = self.viewer.views[track.name]
            if track.kind == "events" and "events" in kinds and panel.primary.enabled:
                return track, panel.order[row]
            if panel.interval is not None:
                return panel.interval, 0
        intervals = self.viewer.intervals
        return (intervals[0] if len(intervals) == 1 else None), 0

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
        popup = imgui.is_popup_open("", imgui.PopupFlags_.any_popup)
        if self._outside and not popup:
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
        capture = popup or io.want_capture_mouse
        for name, camera in viewer.cameras.items():
            if not camera.visible:
                continue
            camera.subplot.controller.enabled = not capture
            camera.overlay(camera is self._hovered)
            if not capture and camera.subplot.viewport.is_inside(*io.mouse_pos):
                self._camera = name
        for panel in viewer.spatial_panels:
            panel.subplot.controller.enabled = not capture
            panel.state.overlay(panel is self._hovered, viewer.panel_waiting(panel))
        panels = viewer.time_panels
        pointer = None
        host = time_bar_host(panels) if panels and viewer.scales else None
        if host is not None and not time_bar_fits(host.subplot.viewport.rect):
            host = None
        for panel in panels:
            lift = TIME_BAR if panel is host else 0
            panel.overlay(offset, span, viewer.panel_waiting(panel), viewer.scales, lift)
            self._legend(panel)
            viewport = panel.subplot.viewport
            if capture or not viewport.is_inside(*io.mouse_pos):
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
                # Crossing into a time plot during a spatial drag must not move time.
                dx, dy = imgui.get_mouse_drag_delta(0)
                if viewport.is_inside(io.mouse_pos.x - dx, io.mouse_pos.y - dy):
                    viewer.seek(center - io.mouse_delta.x * span / width)
            elif imgui.is_mouse_double_clicked(0):
                viewer.seek(t)
            elif io.key_shift:
                pointer = io.mouse_pos.x
                panel.inspect(t, self._row[1], io.mouse_pos.y)

        timeline(panels, center, span, viewer.loop, viewer.scales, pointer)
        if viewer.error is not None:
            front = imgui.get_foreground_draw_list()
            size = imgui.calc_text_size(viewer.error)
            x = max(10, (io.display_size.x - size.x) / 2)
            front.add_rect_filled((x - 8, 26), (x + size.x + 8, 50), u32(self.colors.raised), 4)
            front.add_text((x, 31), u32(self.colors.error), viewer.error)

    def _legend(self, panel):
        """Fit the visible swatches and names in the existing corner."""
        draw = imgui.get_background_draw_list()
        hovered = panel is self._hovered
        mapping = panel.mapping if panel.primary.visible else None
        if len(panel.layers) == 1 and mapping is None and panel.track.groups is None:
            panel.title(draw, hovered)
            return
        left, top, width, height = panel.subplot.viewport.rect
        x, y = left + LABEL[0], top + LABEL[1]
        right = left + width - (58 if hovered else 8)
        if right <= x or height <= 0:
            return
        layers = [
            layer for layer in panel.layers.values() if layer.visible or layer is panel.primary
        ]
        layers.sort(key=lambda layer: layer.track.kind == "intervals")
        entries = []
        for layer in layers:
            name, color = layer.name, layer.color
            groups = layer.track.groups
            if groups:
                i = layer.active(self.viewer.offset)
                if i is not None:
                    code = layer.data.codes[i]
                    name = f"{name}  ·  {groups.names[code]}"
                    color = layer.category_color(code)
            entries.append((layer, name, color, imgui.calc_text_size(name)))
        extent = sum(size.x + 26 for _, _, _, size in entries)
        if mapping:
            extent += 62 if mapping.gradient else imgui.calc_text_size(mapping.field).x + 8
        draw.push_clip_rect((left, top), (right, top + height))
        draw.add_rect_filled(
            (x - 5, y - 3),
            (x + extent - 8, y + FONT_SIZE + 3),
            u32(self.colors.surface, 0.8),
            4,
        )
        for layer, name, color, size in entries:
            if layer.enabled and not (layer is panel.primary and mapping):
                draw.add_circle_filled((x + 4, y + size.y / 2), 4, u32(color))
                x += 12
            if layer is panel.primary or x + size.x < right:
                ink = self.colors.bright if hovered else self.colors.text
                if not layer.enabled:
                    ink = self.colors.muted
                draw.add_text((x, y), u32(ink), name)
                io = imgui.get_io()
                if (
                    hovered
                    and layer.track.groups
                    and not io.want_capture_mouse
                    and x - 12 <= io.mouse_pos.x < x + size.x
                    and io.mouse_pos.y < y + FONT_SIZE
                ):
                    self._category_tip(layer)
                x += size.x + 14
            if layer is panel.primary and mapping:
                if mapping.gradient:
                    for color in mapping.gradient:
                        draw.add_rect_filled((x, y + 4), (x + 5, y + 10), u32(color))
                        x += 5
                    x += 12
                    lo, hi = mapping.limits
                    tip = f"{mapping.field}  ·  {mapping.mode}  ·  {lo:g} – {hi:g}"
                else:
                    draw.add_text((x, y), u32(self.colors.muted), mapping.field)
                    x += imgui.calc_text_size(mapping.field).x + 12
                    tip = f"Color by {mapping.field}  ·  Hold Shift to inspect a row"
                io = imgui.get_io()
                if (
                    hovered
                    and not io.want_capture_mouse
                    and io.mouse_pos.x < x
                    and io.mouse_pos.y < y + FONT_SIZE
                ):
                    imgui.set_tooltip(tip)
        draw.pop_clip_rect()

    def _category_tip(self, layer):
        groups = layer.track.groups
        if imgui.begin_tooltip():
            imgui.text_disabled(groups.field)
            for i, name in enumerate(groups.names[:12]):
                pos = imgui.get_cursor_screen_pos()
                imgui.get_window_draw_list().add_circle_filled(
                    (pos.x + 4, pos.y + FONT_SIZE / 2), 4, u32(layer.category_color(i))
                )
                imgui.indent(14)
                (imgui.text if groups.shown[i] else imgui.text_disabled)(name)
                imgui.unindent(14)
            if len(groups.names) > 12:
                imgui.text_disabled(f"+{len(groups.names) - 12} more")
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
        if view in self.viewer.panels:
            trace = view.track.kind == "trace"
            icon = icons.ICON_FA_SLIDERS if trace else icons.ICON_FA_LAYER_GROUP
            if self._icon(icon, "View and scale" if trace else "Layers and rows"):
                imgui.open_popup("##adjust")
            self._adjust(view)
            imgui.same_line()
        if self._icon(icons.ICON_FA_XMARK, f"Hide {view.name}. The + menu brings it back"):
            self.viewer.hide(view.name)
            self._hovered = None
        imgui.end()
        imgui.pop_style_var(2)

    def _adjust(self, panel):
        """Use the same representation, placement and scale settings as the Python API."""
        imgui.push_style_var(imgui.StyleVar_.window_padding, (10, 8))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (4, 6))
        if imgui.begin_popup("##adjust"):
            columns = panel.track.state_columns
            if len(columns) >= 2 and imgui.begin_menu("Representation"):
                if imgui.menu_item("Traces", "", panel.state is None)[0]:
                    self.viewer.set_traces(panel.name)
                active = panel.state is not None
                if imgui.menu_item("2D state space", "", active)[0] and not active:
                    self.viewer.set_state_space(panel.name, *panel.track.labels[columns[:2]])
                imgui.end_menu()
            if panel.state is not None:
                imgui.separator()
                self._state_menu(panel)
            else:
                self._time_menu(panel)
            imgui.end_popup()
        imgui.pop_style_var(2)

    def _state_menu(self, panel):
        reader = panel.state.reader
        trail, reference = reader.trail, reader.reference
        equal = panel.subplot.camera.maintain_aspect
        apply = partial(
            self.viewer.set_state_space,
            panel.name,
            trail=trail,
            reference=reference,
            equal_aspect=equal,
        )
        for axis, label in enumerate(("X", "Y")):
            if not imgui.begin_menu(f"{label}   {reader.columns[axis]}"):
                continue
            for i in panel.track.state_columns:
                column = panel.track.labels[i]
                imgui.push_id(i)
                if imgui.menu_item(str(column), "", i == reader.indices[axis])[0]:
                    pair = list(reader.columns)
                    if i == reader.indices[1 - axis]:
                        pair.reverse()
                    else:
                        pair[axis] = column
                    apply(*pair)
                imgui.pop_id()
            imgui.end_menu()
        if imgui.begin_menu("Trajectory"):
            if imgui.menu_item("Visible window", "", trail is None)[0]:
                apply(*reader.columns, trail=None)
            if imgui.menu_item("Current point only", "", trail == 0)[0]:
                apply(*reader.columns, trail=0)
            imgui.separator()
            if imgui.is_window_appearing():
                self._trail = trail or self.viewer.span / 2
            imgui.set_next_item_width(96)
            _, self._trail = imgui.input_double("seconds", self._trail, 0, 0, "%.6g")
            valid = math.isfinite(self._trail) and self._trail > 0
            if imgui.menu_item("Show trail", "", bool(trail), valid)[0]:
                apply(*reader.columns, trail=self._trail)
            imgui.end_menu()
        if imgui.begin_menu("Reference"):
            if imgui.menu_item("None", "", reference is None)[0]:
                apply(*reader.columns, reference=None)
            if imgui.menu_item("Use visible window", "", False)[0]:
                apply(*reader.columns, reference=self.viewer.window.interval())
            if imgui.menu_item("Full support", "", reference is reader.support)[0]:
                apply(*reader.columns, reference=reader.support)
            imgui.set_item_tooltip("Read both columns over the full recording")
            for i, track in enumerate(self.viewer.intervals):
                imgui.push_id(i)
                if imgui.menu_item(track.name, "", reference is track.source)[0]:
                    apply(*reader.columns, reference=track.source)
                imgui.pop_id()
            imgui.end_menu()
        if imgui.menu_item("Equal aspect", "", equal)[0]:
            apply(*reader.columns, equal_aspect=not equal)
        if imgui.menu_item("Fit space", "", False)[0]:
            self.viewer.refit(panel.name)

    def _time_menu(self, panel):
        if panel.track.kind == "trace":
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
            if imgui.begin_menu("Y scale"):
                self._scale_menu(panel)
                imgui.end_menu()
            imgui.separator()
        self._layers(panel)
        if panel.track.fields:
            imgui.separator()
            self._metadata_menu(panel)

    def _scale_menu(self, panel):
        scale = panel.scale
        if imgui.is_window_appearing():
            row = scale.row(0)
            self._limits = [row.center - row.spacing / 2, row.center + row.spacing / 2]
        if len(panel.labels) > 1:
            if imgui.menu_item("Shared", "", not scale.independent)[0]:
                self.viewer.set_scale(panel.name, "shared")
            if imgui.menu_item("Independent rows", "", scale.independent)[0]:
                self.viewer.set_scale(panel.name, "independent")
        if imgui.menu_item("Fit visible samples", "", False)[0]:
            self.viewer.refit(panel.name)
        if imgui.menu_item("Lock range", "", scale.locked)[0]:
            mode = "independent" if scale.independent else "shared"
            self.viewer.set_scale(panel.name, mode, locked=not scale.locked)
        imgui.separator()
        imgui.text_disabled("Fixed shared range")
        for i, label in enumerate(("Low", "High")):
            imgui.set_next_item_width(104)
            _, self._limits[i] = imgui.input_double(label, self._limits[i], 0, 0, "%.8g")
        lo, hi = self._limits
        valid = math.isfinite(lo) and math.isfinite(hi) and lo < hi
        if imgui.menu_item("Apply limits", "", False, valid)[0]:
            self.viewer.set_scale(panel.name, limits=self._limits)

    def _metadata_menu(self, panel):
        if imgui.begin_menu("Sort by"):
            if imgui.menu_item("Original order", "", panel.sort_field is None)[0]:
                self.viewer.sort_by(panel.name, None)
            for field in panel.track.fields:
                if imgui.menu_item(field, "", panel.sort_field == field)[0]:
                    self.viewer.sort_by(panel.name, field, descending=panel.descending)
            imgui.separator()
            if imgui.menu_item(
                "Descending", "", panel.descending, panel.sort_field is not None
            )[0]:
                self.viewer.sort_by(
                    panel.name, panel.sort_field, descending=not panel.descending
                )
            imgui.end_menu()
        if imgui.begin_menu("Color by"):
            mapping = panel.mapping
            if imgui.menu_item("Default", "", mapping is None)[0]:
                self.viewer.color_by(panel.name, None)
            for field, values in panel.track.fields.items():
                if not imgui.begin_menu(field):
                    continue
                options = [("Categories", "categorical")]
                if values.dtype.kind in "iuf":
                    options.extend([("Linear", "linear"), ("Cyclic", "cyclic")])
                for label, mode in options:
                    on = mapping is not None and (mapping.field, mapping.mode) == (field, mode)
                    if imgui.menu_item(label, "", on)[0]:
                        self.viewer.color_by(panel.name, field, mode=mode)
                imgui.end_menu()
            imgui.end_menu()

    def _layers(self, panel):
        viewer = self.viewer
        imgui.text_disabled("Layers")
        for layer in list(panel.layers.values()):
            imgui.push_id(layer.name)
            changed, visible = imgui.checkbox(layer.name, layer.visible)
            if changed:
                viewer.set_layer_visible(panel.name, layer.name, visible)
            if (
                layer.track.kind != "events"
                and layer.track.groups is None
                and not (layer is panel.primary and panel.mapping)
            ):
                imgui.same_line()
                self._layer_color(panel, layer)
            if layer is not panel.primary:
                imgui.same_line()
                if self._icon(icons.ICON_FA_XMARK, f"Remove {layer.name} from {panel.name}"):
                    viewer.remove_layer(panel.name, layer.name)
            imgui.pop_id()
        candidates = [
            source for source in viewer.views.values() if source.name not in panel.layers
        ]
        if candidates and imgui.begin_menu("Add layer"):
            for source in candidates:
                issue = viewer.layer_issue(panel, source)
                kind = "Bands" if source.type_name == "IntervalSet" else "Trace · shared scale"
                if imgui.menu_item(source.name, issue or kind, False, issue is None)[0]:
                    viewer.add_layer(panel.name, source=source.name)
            imgui.end_menu()
        bands = [
            layer
            for layer in panel.layers.values()
            if layer.visible and layer.track.kind == "intervals"
        ]
        for layer in bands:
            automatic = layer is not panel.primary and layer.track is viewer._automatic
            if automatic and imgui.menu_item(f"Keep {layer.name} here", "", False)[0]:
                viewer.add_layer(panel.name, source=layer.name)
            if layer.track.interval_fields and imgui.begin_menu(f"{layer.name} categories"):
                self._category_menu(layer)
                imgui.end_menu()
        if len(bands) > 1 and imgui.begin_menu("Jump and loop"):
            for layer in bands:
                if imgui.menu_item(
                    layer.name, "", layer.track is panel.interval, layer.enabled
                )[0]:
                    viewer.select_interval(panel.name, layer.name)
            imgui.end_menu()

    def _category_menu(self, layer):
        groups = layer.track.groups
        if imgui.begin_menu("Group by"):
            if imgui.menu_item("None", "", groups is None)[0]:
                self.viewer.group_intervals(layer.name)
            for field in layer.track.interval_fields:
                if imgui.menu_item(field, "", groups is not None and field == groups.field)[0]:
                    self.viewer.group_intervals(layer.name, field)
            imgui.end_menu()
        if groups is None:
            return
        if imgui.menu_item("Separate rows", "", groups.separate)[0]:
            self.viewer.group_intervals(layer.name, groups.field, separate=not groups.separate)
        imgui.set_item_tooltip("Split categories in the interval set's own panel")
        imgui.separator()
        imgui.text_disabled(groups.field)
        if imgui.menu_item("Show all", "", False)[0]:
            self.viewer.show_categories(layer.name)
        for code, name in enumerate(groups.names):
            imgui.push_id(code)
            changed, visible = imgui.checkbox(name, bool(groups.shown[code]))
            if changed:
                self.viewer.set_category_visible(layer.name, name, visible)
            pos = imgui.get_item_rect_max()
            imgui.get_window_draw_list().add_circle_filled(
                (pos.x + 9, pos.y - 11), 4, u32(layer.category_color(code))
            )
            imgui.same_line()
            imgui.dummy((12, 0))
            imgui.pop_id()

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
