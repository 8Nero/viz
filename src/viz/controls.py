"""One compact transport and shared pointer and keyboard controls."""

from imgui_bundle import imgui


class Controls:
    def __init__(self, viewer):
        self.viewer = viewer
        figure = viewer.figure
        figure.canvas.add_event_handler(self._key, "key_down")
        imgui.set_current_context(figure.imgui_renderer.imgui_context)
        style = imgui.get_style()
        style.frame_rounding = style.grab_rounding = 4
        style.frame_padding = (6, 5)
        style.set_color_(imgui.Col_.window_bg, (0.07, 0.10, 0.14, 1))
        style.set_color_(imgui.Col_.frame_bg, (0.13, 0.19, 0.25, 1))
        style.set_color_(imgui.Col_.slider_grab, (0.19, 0.54, 0.55, 1))
        style.set_color_(imgui.Col_.button, (0.12, 0.33, 0.38, 1))
        figure.add_imgui_window(self.draw, location="bottom", size=46)

    def _zoom(self, factor, fraction=0.5):
        viewer = self.viewer
        # Keep the time under the pointer fixed.
        span = max(0.001, min(viewer.stop - viewer.start, viewer.span * factor))
        viewer.seek(viewer.center + (fraction - 0.5) * (viewer.span - span), span)

    def _reset(self):
        viewer = self.viewer
        viewer.pause()
        viewer.seek(*viewer.initial)
        for camera in viewer.cameras.values():
            if camera.graphic is not None and camera.graphic.visible:
                camera.subplot.auto_scale(maintain_aspect=True, zoom=1.0)

    def _toggle(self):
        viewer = self.viewer
        if not viewer.playing:
            viewer.play(viewer.speed)
        else:
            viewer.pause()

    def _key(self, event):
        viewer = self.viewer
        key = event["key"]
        if key == " ":
            self._toggle()
        elif key == "r":
            self._reset()
        elif key in ("ArrowLeft", "ArrowRight"):
            step = -0.25 if key == "ArrowLeft" else 0.25
            viewer.seek(viewer.center + step * viewer.span)
        elif key in ("ArrowUp", "ArrowDown"):
            self._zoom(0.5 if key == "ArrowUp" else 2)

    def draw(self):
        viewer = self.viewer
        io = imgui.get_io()
        if viewer.error is not None:
            imgui.get_foreground_draw_list().add_text((65, 35), 0xFF9393FF, viewer.error)
        for camera in viewer.cameras.values():
            camera.overlay()
        intervals = [p.bands for p in viewer.panels if p.bands is not None]
        tint = intervals[0] if len(intervals) == 1 else None
        for panel in viewer.panels:
            panel.overlay(viewer.offset, viewer.span, tint)
            viewport = panel.subplot.viewport
            if io.want_capture_mouse or not viewport.is_inside(*io.mouse_pos):
                continue
            left, top, width, height = viewport.rect
            if width <= 0 or height <= 0:
                continue
            fraction = (io.mouse_pos.x - left) / width
            t = viewer.center + (fraction - 0.5) * viewer.span
            if io.mouse_wheel:
                self._zoom(2 ** (-io.mouse_wheel / 4), fraction)
            elif imgui.is_mouse_dragging(0) and io.mouse_delta.x:
                viewer.seek(viewer.center - io.mouse_delta.x * viewer.span / width)
            elif imgui.is_mouse_double_clicked(0):
                viewer.seek(t)
            elif io.key_shift:
                row = int((io.mouse_pos.y - top) / height * len(panel.labels))
                imgui.set_tooltip(panel.track.describe(t, min(row, len(panel.labels) - 1)))

        self._transport()

    def _transport(self):
        viewer = self.viewer
        if imgui.button("Play" if not viewer.playing else "Pause", (58, 0)):
            self._toggle()
        imgui.set_item_tooltip("Play or pause (Space)")
        imgui.same_line()
        speeds = [0.25, 0.5, 1.0, 2.0, 4.0]
        imgui.set_next_item_width(72)
        if imgui.begin_combo("##speed", f"{viewer.speed:g}x"):
            for speed in speeds:
                if imgui.selectable(f"{speed:g}x", speed == viewer.speed)[0]:
                    viewer.speed = speed
                    if viewer.playing:
                        viewer.play(speed)
            imgui.end_combo()
        imgui.same_line()
        imgui.set_next_item_width(max(56, imgui.get_content_region_avail().x - 266))
        changed, t = imgui.slider_float(
            "##time", viewer.center, viewer.start, viewer.stop, "Time  %.3f s"
        )
        if changed:
            viewer.seek(t)
        imgui.set_item_tooltip("Scrub or Ctrl-click to enter a time in seconds")
        imgui.same_line()
        if imgui.button("-", (25, 0)):
            self._zoom(2)
        imgui.set_item_tooltip("Zoom out (Down)")
        imgui.same_line()
        imgui.set_next_item_width(118)
        changed, span = imgui.drag_float(
            "##span",
            viewer.span,
            viewer.span / 100,
            0.001,
            viewer.stop - viewer.start,
            "Window  %.3f s",
            imgui.SliderFlags_.always_clamp,
        )
        if changed and span > 0:
            viewer.seek(viewer.center, span)
        imgui.set_item_tooltip("Drag or Ctrl-click to set the visible duration in seconds")
        imgui.same_line()
        if imgui.button("+", (25, 0)):
            self._zoom(0.5)
        imgui.set_item_tooltip("Zoom in (Up)")
        imgui.same_line()
        if imgui.button("Reset"):
            self._reset()
        imgui.set_item_tooltip("Restore the opening window (R)")
