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
        self._entries = None  # draws the entries of the open menu, or returns False if stale

    def open(self, view):
        """What can be done with a whole view."""
        self._entries, self._asked = lambda: self._view(view), True

    def open_band(self, layer, index):
        """What can be done with one interval, by its source position."""
        self._entries, self._asked = lambda: self._interval(layer, index), True

    def close(self):
        """Close the open menu in the next draw."""
        self._entries, self._asked = lambda: False, False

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
        if not self.viewer._has_plot(view):
            return False
        opened = self.ui.inspector.view is view
        for text, key, action in self.for_view(view):
            if imgui.menu_item(text, key, opened and text == "Inspect")[0]:
                action()
        return True

    def for_view(self, view):
        """What can be done with a view, as a text, the label of a key and a function."""
        viewer, keys = self.viewer, self.ui.shortcuts
        yield "Inspect", keys["inspect"].label, partial(self.ui.inspector.toggle, view)
        if not view.visible:  # only its bands are here, over another plot
            yield "Show in its own view", "", partial(viewer.show, view.name)
            return
        if view.fits and not view.areas:
            yield "Fit to the data", "", partial(viewer.refit, view.name)
        full, several = bool(viewer.maximized), len(viewer.placed.views) > 1
        if full or several:
            label = "Bring the others back" if full else "Fill the window"
            name = None if full else view.name
            yield label, keys["fill"].label, partial(viewer.maximize, name)
        yield "Hide", "", partial(viewer.hide, view.name)
        yield self._copy(view, view.picked if viewer.selected is view else None)

    def _copy(self, view, index):
        """What is selected in the view, or all of its input."""
        return (
            "Copy as Python",
            "",
            partial(self.ui.copy, partial(source, self.viewer, view, index)),
        )

    def for_interval(self, view, index):
        """The same for one interval."""
        start, end = map(float, view.track.support[index])
        if end > start:
            yield "Fit interval", "", partial(self.viewer.frame, start, end)
        yield self._copy(view, index)

    def _interval(self, layer, index):
        panel = layer.panel
        placed = panel.visible and panel.layers.get(layer.name) is layer
        if not (placed and layer.enabled and layer.track.interval_visible(index)):
            return False
        imgui.text_disabled(layer.name)
        imgui.separator()
        for text, key, action in self.for_interval(layer.owner, index):
            if imgui.menu_item(text, key, False)[0]:
                action()
        return True
