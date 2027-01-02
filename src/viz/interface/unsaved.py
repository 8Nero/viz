"""Ask what to do with unsaved edits before the window closes."""

from weakref import ref

from imgui_bundle import imgui

from ..style.widgets import fit, text_width

WIDTH, HEIGHT = 380, 104
CHOICES = ("Save", "save", 64), ("Close without saving", "discard", 150), ("Cancel", "stay", 70)


def ask_before_closing(viewer):
    """Let a desktop window ask. Other canvases close with the program that shows them."""
    canvas = viewer.figure.canvas
    if "glfw" not in type(canvas).__module__:
        return
    import glfw

    known = ref(viewer)

    def wants_to_close(window):
        viewer = known()
        if viewer is not None and not viewer._on_want_close():
            glfw.set_window_should_close(window, False)

    glfw.set_window_close_callback(canvas._window, wants_to_close)


class Unsaved:
    """A small window in the middle. Enter saves, Esc or a click beside it goes back."""

    def __init__(self, ui):
        self.ui = ui
        self.viewer = ui.viewer
        self._asked = False

    def ask(self):
        self._asked = True
        self.viewer._wake()

    def draw(self):
        if self._asked:
            self._asked = False
            imgui.open_popup("##unsaved")
        window = imgui.get_io().display_size
        imgui.set_next_window_pos((window.x / 2, window.y / 2), imgui.Cond_.always, (0.5, 0.5))
        imgui.set_next_window_size((WIDTH, HEIGHT))
        if imgui.begin_popup("##unsaved", imgui.WindowFlags_.no_nav):
            chosen = self._ask()
            if chosen or not self.viewer.unsaved:
                imgui.close_current_popup()
            imgui.end_popup()
            if (chosen == "save" and self._save()) or chosen == "discard":
                self.viewer.quit()

    def _ask(self):
        """Draw the question. Return the role of the button that was chosen, or None."""
        w, colors = self.ui.widgets, self.ui.colors
        x, y = imgui.get_window_pos()
        names = self.viewer.unsaved
        w.text(
            x + 16,
            y + 24,
            fit(f"Save the changes to {', '.join(names)}?", WIDTH - 32),
            colors.bright,
        )
        files = [self.viewer._changes.file(self.viewer.views[name]) for name in names]
        told = f"To {', '.join(path.name for path in files)} in {files[0].parent}"
        w.text(x + 16, y + 46, fit(told, WIDTH - 32) if names else "", colors.hint)
        chosen, left = None, x + 16
        for text, role, width in CHOICES:
            width = max(width, text_width(text) + 20)
            if w.button(text, role, left, y + 80, width, on=role == "save"):
                chosen = role
            left += width + 8
        keys = imgui.Key.enter, imgui.Key.keypad_enter
        return "save" if any(imgui.is_key_pressed(key, False) for key in keys) else chosen

    def _save(self):
        """Save all of them. Return whether that worked, or else the window stays."""
        written = [self.ui.editing.write(name) for name in self.viewer.unsaved]
        return all(written)  # after every one had its try
