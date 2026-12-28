"""How a drag and the wheel move, zoom and turn a picture, and how to look from an angle."""

import math

from pygfx import PanZoomController

SPEED = 0.4  # degrees per pixel, half a turn in 450 pixels


def rotation(azimuth, elevation):
    """The quaternion of a camera that looks from this angle in degrees, with the third axis up.

    From -90 and 90 it looks straight down, with the first axis to the right as in a flat plot.
    """
    turn, tilt = math.radians(azimuth + 90) / 2, math.radians(90 - elevation) / 2
    side, up = math.sin(tilt), math.cos(tilt)
    return (
        math.cos(turn) * side,
        math.sin(turn) * side,
        math.sin(turn) * up,
        math.cos(turn) * up,
    )


class Turntable(PanZoomController):
    """A drag moves a picture and the wheel zooms it. A path in 3D turns. Shift moves it."""

    _default_controls = {
        **PanZoomController._default_controls,
        "shift+mouse1": ("turn", "drag", (0, 0)),
    }
    del _default_controls["alt+wheel"]  # it would bend the flat camera to a perspective
    solid = None  # the path in 3D of this view, which knows its angle

    def let(self, move):
        """Whether a drag that starts now moves the picture. The wheel zooms in any case."""
        on, off = (int(move),) * 2, (0, 0)
        turns = self.solid is not None
        self.controls["mouse1"] = "turn" if turns else "pan", "drag", on
        self.controls["shift+mouse1"] = "pan", "drag", on if turns else off

    def _update_turn(self, delta):
        """Turn as if the pointer held the front of the box."""
        azimuth, elevation = self.solid.angle
        angle = azimuth - SPEED * delta[0], elevation + SPEED * delta[1]
        self._set_camera_state(self.solid.turned(self._get_camera_state(), *angle))

    def _update_zoom_to_point(self, delta, *, screen_pos, rect):
        """In 3D the next turn goes around what was zoomed at, so that it stays in view."""
        super()._update_zoom_to_point(delta, screen_pos=screen_pos, rect=rect)
        if self.solid is not None:
            here = self._get_camera_state()["position"]
            self._set_camera_state({"position": self.solid.reach(here, *screen_pos)})
