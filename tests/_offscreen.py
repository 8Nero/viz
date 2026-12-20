"""Shared draw loop and pointer helpers for offscreen rendering checks."""

from time import monotonic, sleep

import pytest


def draw(viewer):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        viewer.figure.canvas.draw()
        assert viewer.error is None, viewer.error
        # ImGui can change the window or representation after scheduling.
        if (
            viewer._pending is None
            and viewer._loaded == viewer.window
            and viewer._requests().keys() <= viewer._results.keys()
        ):
            return
        sleep(0.005)
    pytest.fail("Window never finished loading")


def measured(monkeypatch, *names):
    """Record the real hit target of each widget by label, whatever the font or layout."""
    from imgui_bundle import imgui

    widgets = {}

    def measure(method):
        def wrapped(label, *args):
            result = method(label, *args)
            widgets[label] = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            return result

        return wrapped

    for name in names:
        monkeypatch.setattr(imgui, name, measure(getattr(imgui, name)))
    return widgets


def send(viewer, kind, **fields):
    canvas = viewer.figure.canvas
    canvas.submit_event({"event_type": kind, "modifiers": (), **fields})
    canvas._process_events()  # the offscreen canvas has no loop to flush them
    draw(viewer)


def drag(viewer, y, first, *rest):
    """Press at the first x, pass through the rest and release at the last one."""
    send(viewer, "pointer_move", x=first, y=y, button=0, buttons=())
    send(viewer, "pointer_down", x=first, y=y, button=1, buttons=(1,))
    for x in rest:
        send(viewer, "pointer_move", x=x, y=y, button=0, buttons=())
    send(viewer, "pointer_up", x=(first, *rest)[-1], y=y, button=1, buttons=())


def click(viewer, widget):
    (left, top), (right, bottom) = widget
    drag(viewer, (top + bottom) / 2, (left + right) / 2)
