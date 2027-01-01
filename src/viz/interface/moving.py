"""Drags that change the layout: borders between views, and views by their names."""

from imgui_bundle import imgui

from ..style.theme import u32, veil
from ..style.widgets import dragged

REACH = 4  # pixels on each side of a border that also take it
BESIDE = {"left": "left of", "right": "right of", "top": "above", "bottom": "below"}
WINDOW = {
    "left": "on the left",
    "right": "on the right",
    "top": "at the top",
    "bottom": "at the bottom",
}


class Moving:
    """One drag at a time. Until it ends or Esc cancels it, no plot answers the pointer."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self.view = None  # the one whose name is held
        self._named = None  # what a click on that name inspects
        self._shown = False  # whether the held view had a place at the press
        self._border = None  # one as it was at the press, the place of the press, and
        # whether the arrangement was the automatic one

    @property
    def busy(self):
        return self.view is not None or self._border is not None

    def cancel(self):
        """Let go of a view, or put a border back."""
        self.view = None
        if self._border is not None:
            border, _, automatic = self._border
            self._border = None
            if border.key in self._keys():  # or Python has changed the layout
                self.viewer.layout.resize(border, 0)
                self.viewer.layout.automatic = automatic
                self.viewer._arrange()

    # Borders. They take the events before ImGui and the cameras of the plots.

    def handle(self, event):
        kind = event["event_type"]
        if kind == "resize" or event.get("key") == "Escape":
            if kind == "key_down" and self.busy:
                event["stop_propagation"] = True  # Esc lets go of the drag and closes nothing
            self.cancel()
        elif kind in ("pointer_down", "pointer_up") and event["button"] != 1:
            return  # ImGui sees the press of another button and needs its release as well
        elif kind == "pointer_down":
            border = self._pointed(event["x"], event["y"])
            if border is not None:
                origin = event["x" if border.across else "y"]
                self._border = border, origin, self.viewer.layout.automatic
                event["stop_propagation"] = True
        elif self._border is not None and kind in ("pointer_move", "pointer_up"):
            border, origin, _ = self._border
            lost = kind == "pointer_move" and not event["buttons"]
            if lost or border.key not in self._keys():
                # The release went to another window, or Python has changed the layout.
                self._border = None
                return
            event["stop_propagation"] = True
            moved = event["x" if border.across else "y"] - origin
            if kind == "pointer_up" and not moved:
                self.cancel()  # a click chooses no sizes
                return
            self.viewer.layout.resize(border, moved)
            self.viewer._arrange()
            if kind == "pointer_up":
                self._border = None

    def _keys(self):
        return {border.key for border in self.viewer.placed.borders}

    def _pointed(self, x, y):
        ui = self.ui
        if not ui.shown or ui._blocked or ui._outside or self.view is not None:
            return None
        for border in self.viewer.placed.borders:
            left, top, width, height = border.rect
            wide, high = (REACH, 0) if border.across else (0, REACH)
            inside = left - wide <= x < left + width + wide
            if inside and top - high <= y < top + height + high and any(border.reach):
                return border
        return None

    def draw_borders(self):
        """Lines between the views. The one that a press would take, or has, stands out."""
        draw, colors = imgui.get_background_draw_list(), self.ui.colors
        placed = self.viewer.placed
        if not placed.views:
            size = self.viewer.layout.size
            draw.add_rect_filled((0, 0), size, u32(colors.surface))
            if not self.viewer.layout.shown:
                text = "All views are hidden"
                if self.ui.shown:
                    key = self.ui.shortcuts["session"].label
                    text += f". The session brings them back ({key})"
                extent = imgui.calc_text_size(text)
                place = (size[0] - extent.x) / 2, (size[1] - extent.y) / 2
                draw.add_text(place, u32(colors.hint), text)
        held = self._border[0] if self._border else self._pointed(*imgui.get_io().mouse_pos)
        for border in placed.borders:
            left, top, width, height = border.rect
            lit = held is not None and border.key == held.key
            if lit:
                cursors = imgui.MouseCursor_
                imgui.set_mouse_cursor(
                    cursors.resize_ew if border.across else cursors.resize_ns
                )
            wide, high = (lit, 0) if border.across else (0, lit)
            low, end = (left - wide, top - high), (left + width + wide, top + height + high)
            draw.add_rect_filled(low, end, u32(colors.muted if lit else colors.divider))

    # Views.

    def take(self, view, named):
        """Hold a view by a name in it. A click without a drag inspects the `named` one, if any."""
        self.view, self._named, self._shown = view, named, self.viewer._shown(view)

    def draw(self):
        """Outline where the held view would go, or put it there on release."""
        view, viewer = self.view, self.viewer
        if view is None or viewer._shown(view) != self._shown:
            self.view = None  # Python has shown or hidden it during the drag
            return
        io = imgui.get_io()
        released = not imgui.is_mouse_down(0)
        if released:
            self.view = None
        if not dragged():
            if released and self._named is not None and self.ui.widgets.once:
                self.ui.inspector.toggle(self._named)
            return
        if self._named is None and viewer.maximized:
            viewer.maximize()  # a view from the session goes to a place among all of them
        if viewer.maximized or (self._shown and len(viewer.layout.shown) < 2):
            return  # there is no other place
        drop, on_top, words = self._aim(view, *io.mouse_pos)
        if released:
            if drop is not None:
                self._drop(view, drop, on_top)
            return
        imgui.set_mouse_cursor(imgui.MouseCursor_.resize_all)
        self._outline(view, drop, words)

    def _aim(self, view, x, y):
        """The place under the pointer, whether the view goes on top there, and it in words."""
        viewer, name = self.viewer, view.name
        drop = viewer.layout.drop(x, y, name)
        if drop is None:
            return None, False, name
        if drop.target is None:
            return drop, False, f"{name} {WINDOW[drop.side]}"
        if drop.side == "middle":
            # What already lies on a view would leave the figure with it.
            alone = view in viewer.panels and view.track.kind == "trace"
            alone = alone and len(view.layers) == 1
            if alone and viewer._can_overlay(viewer.views[drop.target], view):
                return drop, True, f"{name} on top of {drop.target}"
            if viewer._shown(view):
                return drop, False, f"Swap {name} and {drop.target}"
            drop = viewer.layout.drop(x, y, name, middle=False)
        return drop, False, f"{name} {BESIDE[drop.side]} {drop.target}"

    def _drop(self, view, drop, on_top):
        viewer, layout = self.viewer, self.viewer.layout
        if on_top:
            viewer.add_layer(drop.target, source=view.name)
            viewer.set_layer_visible(drop.target, view.name, True)
            viewer.hide(view.name)
            return
        if drop.side == "middle":
            layout.swap(view.name, drop.target)
        else:
            layout.insert(view.name, drop.target, drop.side)
        viewer._relayout()

    def _outline(self, view, drop, words):
        draw, colors = imgui.get_foreground_draw_list(), self.ui.colors
        if view.visible:
            x, y, width, height = self.viewer.placed.views[view.name]
            draw.add_rect_filled((x, y), (x + width, y + height), u32(colors.surface, 0.8))
        if drop is not None:
            x, y, width, height = drop.rect
            low, high = (x + 1, y + 1), (x + width - 1, y + height - 1)
            draw.add_rect_filled(low, high, veil(colors, 0.175), 3)
            draw.add_rect(low, high, u32(colors.bright, 0.9), 3)
        width = self.ui.widgets.width(words, bold=True)
        right, bottom = self.viewer.layout.size
        x, y = imgui.get_io().mouse_pos
        x = max(4, min(x + 10, right - width - 24))
        y = max(4, min(y + 8, bottom - 28))
        self.ui.widgets.card(x, y, width + 20, 24, 4, draw)
        with self.ui.widgets.font(bold=True):
            draw.add_text((x + 10, y + 5), u32(colors.bright), words)
