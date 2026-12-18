"""Shared draw loop for synthetic and gallery rendering checks."""

from time import monotonic, sleep

import pytest

from viz.adapters import Window


def draw(viewer):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        viewer.figure.canvas.draw()
        assert viewer.error is None, viewer.error
        # Bar and mouse handlers may seek in the ImGui pass after scheduling.
        target = Window(viewer.center, viewer.span, viewer.pixels)
        if viewer._loaded == target and viewer._pending is None:
            return
        sleep(0.005)
    pytest.fail("Window never finished loading")
