"""The menus of a right-click on the name of a view or on an interval."""

from functools import partial

from imgui_bundle import imgui

from ..code import source


class Menus:
    """One popup at a time over the views. A click asks for it and `draw` opens it."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self._asked = False
        self._entries = None  # draws the entries of the open menu, False once they are stale

    def open(self, view):
        """What can be done with a whole view."""
        self._entries, self._asked = lambda: self._view(view), True

    def open_band(self, layer, index):
        """What can be done with one interval, by its source position."""
        self._entries, self._asked = lambda: self._interval(layer, index), True

    def draw(self):
        if self._asked:
            self._asked = False
            imgui.open_popup("##menu")
        imgui.push_style_var(imgui.StyleVar_.window_padding, (10, 8))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (8, 6))
        if imgui.begin_popup("##menu"):
            if self._entries() is False:
                imgui.close_current_popup()
            imgui.end_popup()
        imgui.pop_style_var(2)

    def _view(self, view):
        v = self.viewer
        if not v._on_screen(view):
            return False
        hint, fill = (self.ui.shortcuts[name].label for name in ("inspect", "fill"))
        opened = self.ui.inspector.view is view
        if imgui.menu_item("Inspect", hint, opened)[0]:
            self.ui.inspector.toggle(view)
        if not view.visible:  # only its bands are here, over another plot
            if imgui.menu_item("Show in its own view", "", False)[0]:
                v.show(view.name)
            return True
        fits = view.fits and not view.areas
        if fits and imgui.menu_item("Fit to the data", "", False)[0]:
            v.refit(view.name)
        full, several = bool(v.maximized), len(v.placed.views) > 1
        label = "Bring the others back" if full else "Fill the window"
        if (full or several) and imgui.menu_item(label, fill, False)[0]:
            v.maximize(None if full else view.name)
        if imgui.menu_item("Hide", "", False)[0]:
            v.hide(view.name)
        self._copy(view, view.picked if v.selected is view else None)
        return True

    def _copy(self, view, index):
        """What is selected in the view, or all of its input."""
        if imgui.menu_item("Copy as Python", "", False)[0]:
            self.ui.copy(partial(source, self.viewer, view, index))

    def _interval(self, layer, index):
        panel = layer.panel
        placed = panel.visible and panel.layers.get(layer.name) is layer
        if not (placed and layer.enabled and layer.track.interval_visible(index)):
            return False
        start, end = layer.track.support[index]
        imgui.text_disabled(layer.name)
        imgui.separator()
        if imgui.menu_item("Fit interval", "", False, bool(end > start))[0]:
            self.viewer.frame(start, end)
        self._copy(layer.owner, index)
        return True
