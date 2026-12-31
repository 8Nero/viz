"""Render the visible plots, without asking the GPU what lies under a moving pointer."""

from fastplotlib.utils.gui import RenderCanvas
from pygfx import WgpuRenderer

UNPICKED = "pointer_move", "wheel"  # they come often, and viz finds what they hit by itself


class Renderer(WgpuRenderer):
    """Leave out what costs time and shows nothing in a figure of viz.

    A press, a release and a click still tell which graphic they hit.
    """

    def __init__(self, size):
        # The same settings as in a figure that makes its own canvas.
        canvas = RenderCanvas(size=size, max_fps=60.0, vsync=True)
        super().__init__(canvas, ppaa="none", pixel_scale=1.0)
        self._picks = True

    def convert_event(self, event):
        self._picks = event["event_type"] not in UNPICKED
        try:
            super().convert_event(event)
        finally:
            self._picks = True

    def get_pick_info(self, pos):
        """Look up the graphic at a place, which waits until the GPU has finished its work."""
        return super().get_pick_info(pos) if self._picks else {"world_object": None}

    def render(self, scene, camera, **options):
        """Skip the scene of a hidden view. The first one of a draw also clears the canvas."""
        if scene.visible or not self._renders_since_last_flush:
            super().render(scene, camera, **options)
