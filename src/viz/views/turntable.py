"""How a drag and the wheel move, zoom and turn a picture."""

import math

import numpy as np
from pygfx import PanZoomController

DRAG = 6  # pixels from a press until it is a drag and no longer a click, as in ImGui


class Turntable(PanZoomController):
    """A drag moves a picture and the wheel zooms it. A path in 3D turns. Shift moves it."""

    _default_controls = {
        **PanZoomController._default_controls,
        "shift+mouse1": ("turn", "drag", (0, 0)),
    }
    del _default_controls["alt+wheel"]  # it would bend the flat camera to a perspective
    solid = None  # the path in 3D of this view, which does itself what a gesture asks for
    _press = None  # where the pointer last went down
    _still = False  # whether that can be a click yet

    def let(self, move):
        """Whether a drag that starts now moves the picture. The wheel zooms in any case."""
        on, off = (int(move),) * 2, (0, 0)
        turns = self.solid is not None
        self.controls["mouse1"] = "turn" if turns else "pan", "drag", on
        self.controls["shift+mouse1"] = "pan", "drag", on if turns else off

    def handle_event(self, event, viewport):
        """Let a click with an unsteady hand or a swipe sideways do nothing to a path in 3D."""
        if event.type == "pointer_down":
            self._press, self._still = (event.x, event.y), True
        elif event.type == "pointer_move" and not event.buttons:
            for action in self._actions.values():  # the release went to another window
                action.done |= action.mode == "drag"
        elif self.solid is not None:
            if event.type == "wheel" and not event.dy:
                return
            if event.type == "pointer_move" and self._still:
                if math.dist(self._press, (event.x, event.y)) < DRAG:
                    return
                self._still = False
        super().handle_event(event, viewport)

    def shift(self, by):
        """Move a flat picture by so much of what it shows. A drag goes on from there."""
        position = np.add(self._get_camera_state()["position"], (*by, 0))
        self._set_camera_state({"position": position})
        self._cameras[0][0].set_state({"position": position})

    def _apply_action(self, action):
        """A press alone must not change anything."""
        if np.any(action.delta):
            super()._apply_action(action)

    def _update_turn(self, delta):
        self.solid.turn(*delta)

    def _update_pan(self, delta, *, vecx, vecy):
        """pygfx reads the names of the keywords here, and passes no others."""
        if self.solid is None:
            super()._update_pan(delta, vecx=vecx, vecy=vecy)
        else:
            self.solid.move(*delta)

    def _update_zoom(self, delta):
        if self.solid is None:
            super()._update_zoom(delta)
        else:
            self.solid.zoom(2 ** delta[1], self._press)

    def _update_zoom_to_point(self, delta, *, screen_pos, rect):
        if self.solid is None:
            super()._update_zoom_to_point(delta, screen_pos=screen_pos, rect=rect)
        else:
            self.solid.zoom(2**delta, screen_pos)

    def _update_cameras(self):
        """In 3D the camera follows from the angle and the size of the view alone."""
        if self.solid is not None:
            self._set_camera_state(self.solid.view)
        return super()._update_cameras()
