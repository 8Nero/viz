"""One compact bar with an overview of the recording, plus pointer and keyboard controls."""

import math
from functools import partial

from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from . import theme
from .adapters import runs
from .theme import u32

# One table feeds the key handler, the tooltips and the help overlay.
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
    ("R", "reset", "Restore the opening view", ["r"]),
    ("?", "help", "Show or hide this list", ["?"]),
]
MOUSE = [
    ("Drag", "Pan the plots, or scrub the overview"),
    ("Scroll", "Zoom around the pointer"),
    ("Double-click", "Center a plot there, or type into Time or Window"),
    ("Shift", "Read the time, row, interval or frame under the pointer"),
]
SPEEDS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def decimals(resolution):
    """Digits after the point that show about a tenth of a resolution in seconds."""
    return min(6, max(0, round(-math.log10(resolution)) + 1))


def lit(on):
    """The accent marks state that is on: playing, looping or a speed other than 1×."""
    return u32(theme.ACCENT if on else theme.RAISED)


class Controls:
    def __init__(self, viewer):
        self.viewer = viewer
        self.help = False
        self._typing = False
        self._editing = None  # label of the field in text entry
        self._focus = False
        self._camera = None  # name of the camera under the pointer
        self._row = None  # track and row under the pointer
        self._strip = None  # overview columns, kept until the width changes
        self._actions = {}
        self._tips = {}
        for label, name, text, events in KEYS:
            action = getattr(self, f"_{name}")
            self._tips.setdefault(name, f"{text} ({label})")
            for event, sign in zip(events, (-1, 1) if len(events) == 2 else (None,)):
                self._actions[event] = action if sign is None else partial(action, sign)

        figure = viewer.figure
        figure.canvas.add_event_handler(self._key, "key_down")
        imgui.set_current_context(figure.imgui_renderer.imgui_context)
        style = imgui.get_style()
        style.frame_rounding = style.popup_rounding = style.window_rounding = 4
        style.frame_padding = (6, 5)
        colors = {
            imgui.Col_.window_bg: theme.SURFACE,
            imgui.Col_.popup_bg: theme.RAISED,
            imgui.Col_.border: theme.DIVIDER,
            imgui.Col_.text: theme.TEXT,
            imgui.Col_.text_disabled: theme.MUTED,
            imgui.Col_.frame_bg: theme.RAISED,
            imgui.Col_.frame_bg_hovered: theme.DIVIDER,
            imgui.Col_.button: theme.RAISED,
            imgui.Col_.button_hovered: theme.DIVIDER,
            imgui.Col_.button_active: theme.DIVIDER,
            imgui.Col_.header: theme.DIVIDER,
            imgui.Col_.header_hovered: theme.DIVIDER,
        }
        for slot, color in colors.items():
            style.set_color_(slot, imgui.color_convert_u32_to_float4(u32(color)))
        figure.add_imgui_window(self.draw, location="bottom", size=46)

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

    def _reset(self):
        viewer = self.viewer
        viewer.pause()
        viewer.loop = None
        viewer.seek(*viewer.initial)
        for camera in viewer.cameras.values():
            if camera.graphic is not None and camera.graphic.visible:
                camera.subplot.auto_scale(maintain_aspect=True, zoom=1.0)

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
            key = "?" if key == "/" else key.lower()
        else:
            key = "+".join([*sorted(held), key])
        action = self._actions.get(key)
        if action is not None:
            action()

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
        viewer = self.viewer
        io = imgui.get_io()
        self._typing = io.want_text_input
        self._camera = self._row = None
        if viewer.error is not None:
            front = imgui.get_foreground_draw_list()
            front.add_text((65, 35), u32(theme.ERROR), viewer.error)
        for name, camera in viewer.cameras.items():
            camera.overlay()
            if not io.want_capture_mouse and camera.subplot.viewport.is_inside(*io.mouse_pos):
                self._camera = name
        tint = viewer.epochs.bands if viewer.epochs else None
        for panel in viewer.panels:
            panel.overlay(viewer.offset, viewer.span, tint, viewer.waiting)
            viewport = panel.subplot.viewport
            if io.want_capture_mouse or not viewport.is_inside(*io.mouse_pos):
                continue
            left, top, width, height = viewport.rect
            if width <= 0 or height <= 0:
                continue
            fraction = (io.mouse_pos.x - left) / width
            t = viewer.center + (fraction - 0.5) * viewer.span
            row = int((io.mouse_pos.y - top) / height * len(panel.labels))
            self._row = panel.track, min(row, len(panel.labels) - 1)
            if io.mouse_wheel:
                self._scale(2 ** (-io.mouse_wheel / 4), fraction)
            elif imgui.is_mouse_dragging(0) and io.mouse_delta.x:
                viewer.seek(viewer.center - io.mouse_delta.x * viewer.span / width)
            elif imgui.is_mouse_double_clicked(0):
                viewer.seek(t)
            elif io.key_shift:
                imgui.set_tooltip(panel.track.describe(t, self._row[1]))

        self._marks()
        self._transport()
        if self.help:
            self._overlay()

    def _marks(self):
        """Put a head on the topmost cursor and mark the loop on every time plot."""
        viewer = self.viewer
        draw = imgui.get_background_draw_list()
        for i, panel in enumerate(viewer.panels):
            left, top, width, height = panel.subplot.viewport.rect
            mid = left + width / 2
            if i == 0:
                head = (mid - 5, top), (mid + 5, top), (mid, top + 7)
                draw.add_triangle_filled(*head, u32(theme.TEXT))
            for bound in viewer.loop or ():
                x = mid + (bound - viewer.center) * width / viewer.span
                if left <= x <= left + width:
                    draw.add_line((x, top), (x, top + height), u32(theme.ACCENT), 2.0)

    def _button(self, label, action, on):
        """A bar button with the tooltip of its action from KEYS."""
        imgui.push_style_color(imgui.Col_.button, lit(on))
        pressed = imgui.button(label, (30, 0))
        imgui.pop_style_color()
        imgui.set_item_tooltip(self._tips[action])
        return pressed

    def _transport(self):
        viewer = self.viewer
        icon = icons.ICON_FA_PAUSE if viewer.playing else icons.ICON_FA_PLAY
        if self._button(icon, "toggle", viewer.playing):
            self._toggle()
        imgui.same_line()
        imgui.push_style_color(imgui.Col_.frame_bg, lit(viewer.speed != 1))
        imgui.set_next_item_width(56)
        label = f"{viewer.speed:g}×"
        if imgui.begin_combo("##speed", label, imgui.ComboFlags_.no_arrow_button):
            for speed in SPEEDS:
                if imgui.selectable(f"{speed:g}×", speed == viewer.speed)[0]:
                    self._set_speed(speed)
            imgui.end_combo()
        imgui.pop_style_color()
        imgui.set_item_tooltip(self._tips["rate"])
        imgui.same_line()
        if self._button(icons.ICON_FA_REPEAT, "loop", viewer.loop is not None):
            self._loop()
        imgui.same_line()

        digits = decimals(viewer.span / viewer.pixels)
        dragged, typed = self._field("Time", viewer.center, viewer.stop, digits)
        if typed is not None:
            viewer.seek(typed)
        elif dragged:
            viewer.seek(viewer.center + dragged * viewer.span / viewer.pixels)
        imgui.same_line()
        length = viewer.stop - viewer.start
        dragged, typed = self._field("Window", viewer.span, length, digits)
        if typed is not None and typed > 0:
            self._scale(typed / viewer.span)
        elif dragged:
            self._scale(1.01**dragged)
        imgui.same_line()

        spacing = imgui.get_style().item_spacing.x
        self._overview(max(40, imgui.get_content_region_avail().x - 30 - 2 * spacing))
        imgui.same_line()
        if self._button("?", "help", self.help):
            self._help()

    def _field(self, label, value, widest, digits):
        """Show a float64 time. Return the pixels it was dragged and any typed value.

        ImGui's own drags and sliders hold a float32, which cannot tell samples apart
        late in a long recording.
        """
        io = imgui.get_io()
        text = f"{label}  {max(abs(widest), abs(value)):.6f} s"
        width = imgui.calc_text_size(text).x + 2 * imgui.get_style().frame_padding.x
        if self._editing != label:
            # The text after ### is the widget's identity, so it survives a changing value.
            imgui.button(f"{label}  {value:.{digits}f} s###{label}", (width, 0))
            imgui.set_item_tooltip("Drag, or double-click to type seconds")
            click = imgui.is_mouse_clicked(0) and (io.key_ctrl or io.key_super)
            if imgui.is_item_hovered() and (click or imgui.is_mouse_double_clicked(0)):
                self._editing = label
                self._focus = True
            return (io.mouse_delta.x if imgui.is_item_active() else 0.0), None
        imgui.set_next_item_width(width)
        if self._focus:
            imgui.set_keyboard_focus_here()
            self._focus = False
        flag = imgui.InputTextFlags_
        entered, typed = imgui.input_double(
            f"##{label}", value, 0, 0, "%.6f", flag.enter_returns_true | flag.auto_select_all
        )
        if entered or imgui.is_item_deactivated():
            self._editing = None
        return 0.0, typed if entered else None

    def _overview(self, width):
        """Draw the whole recording: its gaps, one IntervalSet, the window and the cursor."""
        viewer = self.viewer
        io = imgui.get_io()
        height = imgui.get_frame_height()
        left, top = imgui.get_cursor_screen_pos()
        right, bottom = left + width, top + height
        imgui.invisible_button("##overview", (width, height))
        length = viewer.stop - viewer.start
        if length <= 0:
            return
        pointed = viewer.start + (io.mouse_pos.x - left) / width * length
        pointed = min(viewer.stop, max(viewer.start, pointed))
        if imgui.is_item_active() and (imgui.is_item_activated() or io.mouse_delta.x):
            viewer.seek(pointed)
        elif imgui.is_item_hovered():
            imgui.set_tooltip(f"{pointed:.{decimals(length / width)}f} s")

        columns = int(width)
        if self._strip is None or self._strip[0] != columns:
            # Reduce the rows to pixel columns once per width, not once per frame.
            epochs = viewer.epochs.track.support if viewer.epochs else []
            self._strip = columns, [
                runs(spans, viewer.start, viewer.stop, columns).tolist()
                for spans in (viewer.coverage, epochs)
            ]
        recorded, intervals = self._strip[1]

        def x(t):
            return left + (t - viewer.start) / length * width

        def lane(pairs, inset, color):
            for first, stop in pairs:
                box = (left + first, top + inset), (left + stop, bottom - inset)
                draw.add_rect_filled(*box, u32(color))

        draw = imgui.get_window_draw_list()
        draw.add_rect_filled((left, top), (right, bottom), u32(theme.RAISED), 4)
        draw.push_clip_rect((left, top), (right, bottom), True)
        lane(recorded, 6, theme.DIVIDER)
        lane(intervals, 10, theme.INTERVAL_ACTIVE)
        if viewer.loop is not None:
            lo, hi = map(x, viewer.loop)
            bar = (lo, bottom - 3), (max(hi, lo + 2), bottom)
            draw.add_rect_filled(*bar, u32(theme.ACCENT))
        # The visible window stays at least a few pixels wide so it is easy to find.
        mid = x(viewer.center)
        half = max(2, viewer.span / length * width / 2)
        box = (mid - half, top), (mid + half, bottom)
        draw.add_rect_filled(*box, u32(theme.TEXT, 0.14), 2)
        draw.add_rect(*box, u32(theme.TEXT, 0.5), 2)
        draw.add_line((mid, top), (mid, bottom), u32(theme.TEXT))
        head = (mid - 4, top), (mid + 4, top), (mid, top + 5)
        draw.add_triangle_filled(*head, u32(theme.TEXT))
        draw.pop_clip_rect()

    def _overlay(self):
        """List the key table that the handler uses, then the pointer gestures."""
        width, height = self.viewer.figure.canvas.get_logical_size()
        imgui.set_next_window_pos((width / 2, height / 2), imgui.Cond_.always, (0.5, 0.5))
        flags = (
            imgui.WindowFlags_.no_decoration
            | imgui.WindowFlags_.always_auto_resize
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_saved_settings
        )
        imgui.push_style_color(imgui.Col_.window_bg, u32(theme.RAISED))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (18, 14))
        imgui.begin("##keys", None, flags)
        if imgui.begin_table("##keys", 2):
            for label, text in [*((keys, text) for keys, _, text, _ in KEYS), *MOUSE]:
                imgui.table_next_column()
                imgui.text(label)
                imgui.table_next_column()
                imgui.text_disabled(text)
            imgui.end_table()
        if imgui.is_window_hovered() and imgui.is_mouse_clicked(0):
            self.help = False
        imgui.end()
        imgui.pop_style_var()
        imgui.pop_style_color()
