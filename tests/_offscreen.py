"""Shared draw loop, input helpers and a fake video reader for the test suite."""

from concurrent.futures import Future
from contextlib import contextmanager
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import pytest

import viz


class FakeReader:
    """Answer each request with a flat image of its index, unless the test answers later."""

    colorspace = "rgb24"
    closed = False

    def __init__(self, shape, instant=True):
        self.shape, self.instant = shape, instant
        self.requests, self.futures = [], {}

    def __getitem__(self, index):
        self.requests.append(index)
        frame = self.futures[index] = Future()
        if self.instant:
            frame.set_result(np.full((1, *self.shape[1:]), index, dtype=np.uint8))
        return frame

    def shutdown(self, wait):
        self.closed = True


def rgb(color):
    """The bytes of a #rrggbb theme color, to compare with rendered pixels."""
    return list(bytes.fromhex(color[1:]))


def shade(panel):
    """The first interval mesh behind the data of a panel, or None."""
    layers = (layer for layer in panel.interval_layers if layer is not panel.primary)
    return next((layer.graphic for layer in layers), None)


def describe(panel, t, row):
    """The hover text of a panel at a time and a displayed row."""
    return panel.describe_hover(panel.hover_at(t, row), panel.samples_at(t, row))


def open_viewer(objects, **options):
    return closing_viewer(viz.show(objects, **options))


@contextmanager
def closing_viewer(viewer):
    """Close each test figure and let its video readers finish before teardown."""
    try:
        yield viewer
    finally:
        viewer.close()
        if viewer.loader.decoders:
            viewer.loader.worker.shutdown(wait=True)
            assert all(d.reader is None for d in viewer.loader.decoders.values())


def draw(viewer):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        viewer.figure.canvas.draw()
        assert viewer.error is None, viewer.error
        # ImGui can change the window or view after scheduling.
        if (
            not viewer.loader.busy
            and viewer.loader.loaded == viewer.window
            and viewer._requests().keys() <= viewer.loader.results.keys()
        ):
            return
        sleep(0.005)
    pytest.fail("Window never finished loading")


@contextmanager
def pending_read(viewer, reader):
    """Start a read, pause it during edits, then finish it without drawing the result."""
    entered, release = Event(), Event()
    read = reader.read

    def wait(*args):
        entered.set()
        assert release.wait(5)
        return read(*args)

    try:
        # Restore the method before edits can replace it with a new reader.
        with patch.object(reader, "read", wait):
            viewer.figure.canvas.draw()
            assert entered.wait(2)
        yield
    finally:
        release.set()
    viewer.loader.pending.result(timeout=5)


def log_reads(viewer):
    """Record which sources the worker actually reads after a UI change."""
    reads = []
    for track in viewer.tracks:

        def logged(window, read=track.read, name=track.name):
            reads.append(name)
            return read(window)

        track.read = logged
    return reads


def send(viewer, kind, **fields):
    canvas = viewer.figure.canvas
    canvas.submit_event({"event_type": kind, "modifiers": (), **fields})
    canvas._process_events()  # the offscreen canvas has no loop to flush them
    draw(viewer)


def strike(viewer, key, *characters, modifiers=()):
    """What a window sends for a key: its place on a US keyboard, then what it types."""
    canvas = viewer.figure.canvas
    canvas.submit_event({"event_type": "key_down", "key": key, "modifiers": modifiers})
    for character in characters:
        canvas.submit_event({"event_type": "char", "data": character, "modifiers": modifiers})
    send(viewer, "key_up", key=key)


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


def right_click(viewer, x, y):
    point(viewer, x, y)
    send(viewer, "pointer_down", x=x, y=y, button=2, buttons=(2,))
    send(viewer, "pointer_up", x=x, y=y, button=2, buttons=())
    draw(viewer)


def point(viewer, x=300, y=100):
    send(viewer, "pointer_move", x=x, y=y, button=0, buttons=())
    draw(viewer)  # the corner tools follow the pointer by one frame


def menu(viewer, widgets, *path):
    """Let each popup settle before clicking its next item."""
    for label in path:
        click(viewer, widgets[label])
        draw(viewer)


def sliders(viewer, widgets, *path, **position):
    from imgui_bundle import icons_fontawesome_6 as icons

    point(viewer, **position)
    menu(viewer, widgets, icons.ICON_FA_SLIDERS, *path)
