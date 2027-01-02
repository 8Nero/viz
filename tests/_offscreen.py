"""Shared draw loop, input helpers and a fake video reader for the test suite."""

from concurrent.futures import Future
from contextlib import contextmanager
from functools import partial
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock, patch

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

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


def record_widgets(monkeypatch):
    """Fill a dictionary with the place of each widget, as the fixture `widgets` tells."""
    widgets = {}

    def measure(method):
        def wrapped(label, *args):
            result = method(label, *args)
            # ImGui stops showing a widget label at ##. Keep the ID for bare icons.
            visible = label.partition("##")[0].replace("\u200b", "")
            _, _, role = label.partition("###")
            place = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            widgets[visible or label] = place
            if role:
                widgets[role] = place
            return result

        return wrapped

    for name in (
        "button",
        "invisible_button",
        "menu_item",
        "input_double",
        "input_text_with_hint",
    ):
        monkeypatch.setattr(imgui, name, measure(getattr(imgui, name)))
    return widgets


def band(layer, i=None):
    """The color of a band as it is painted, from 0 to 255."""
    return np.rint(255 * layer.key(i)[0, :3])


def rgb(color):
    """The bytes of a #rrggbb theme color, to compare with rendered pixels."""
    return list(bytes.fromhex(color[1:]))


def shade(panel):
    """The first tint of intervals behind the data of a panel, or None."""
    return next((layer.graphic for layer in panel.tints.values()), None)


def place(viewer, name, t, y=0.5):
    """The pixel of a time and a fraction of the plot's height from the top."""
    left, top, width, height = viewer.views[name].subplot.viewport.rect
    return left + width * (0.5 + (t - viewer.center) / viewer.span), top + y * height


def on_ruler(viewer, name, t):
    """The place of a time on the ruler below a view, where the pointer is on no plot."""
    height = viewer.figure.canvas.get_logical_size()[1]
    return place(viewer, name, t)[0], height - viewer.controls.size - 11


def overlaid(viewer):
    """The name and the arguments of each call that paints over the plots in one draw."""
    original, lists = imgui.get_background_draw_list, []

    def record():
        lists.append(Mock(wraps=original()))
        return lists[-1]

    with patch.object(imgui, "get_background_draw_list", record):
        viewer.figure.canvas.draw()
    return [(name, args) for q in lists for name, args, _ in q.method_calls]


def plates(viewer):
    """The words on the plates of the ruler: the cursor's, then the pointer's or a length."""
    rulers, found = viewer.controls.rulers, {}

    def record(name):
        make = getattr(rulers, name)

        def recorded(*args):
            found[name] = make(*args)
            return found[name]

        return recorded

    with patch.multiple(rulers, **{name: record(name) for name in ("_cursor", "_other")}):
        viewer.figure.canvas.draw()
    return ["  ".join(text for text, *_ in plate.runs) for plate in found.values() if plate]


def told(viewer, name, t=None, row=0):
    """The name line of a view, with the pointer at a time and a displayed row or left alone."""
    view = viewer.views[name]
    if t is not None:
        point(viewer, *place(viewer, name, t, view.row_center(row)))
    legends, runs = viewer.controls.legends, []
    write = legends._write

    def record(draw, owner, line, *args):
        if owner is view:
            runs.extend(line)
        return write(draw, owner, line, *args)

    with patch.object(legends, "_write", record):
        viewer.figure.canvas.draw()
    words = [run.text + (" " if run.tied else "  ") for run in runs if run.text]
    return "".join(words).rstrip()


def value_range(panel):
    """The values at the bottom and the top of a row."""
    scale = panel.scale
    return scale.center - scale.spacing / 2, scale.center + scale.spacing / 2


def raster(units=6, **metadata):
    """Units 0, 10, 20 and so on, the last one at depth 0."""
    times = np.arange(12) / 6
    return nap.TsGroup(
        {10 * i: nap.Ts(times + i / 100) for i in range(units)},
        time_support=nap.IntervalSet(0, 3),
        metadata={
            "region": [["CA1", "CA3"][i % 2] for i in range(units)],
            "depth": 100.0 * np.arange(units)[::-1],
            **metadata,
        },
    )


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
            and viewer.loader.loaded == viewer._window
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
    reads, names = [], {id(track.source): track.name for track in viewer.tracks}
    requests = viewer._requests

    def logged(name, read, *args):
        reads.append(name)
        return read(*args)

    # Images, angles, paths and chosen rows have readers of their own.
    viewer._requests = lambda: {
        key: partial(logged, names[key.source], read) for key, read in requests().items()
    }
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


def drag(viewer, y, first, *rest, held=()):
    """Press at the first x, pass through the rest and release at the last one.

    The keys in `held` are modifiers that are down all the time.
    """
    for key in held:
        send(viewer, "key_down", key=key, modifiers=held)
    fields = {"y": y, "modifiers": held}
    send(viewer, "pointer_move", x=first, button=0, buttons=(), **fields)
    send(viewer, "pointer_down", x=first, button=1, buttons=(1,), **fields)
    for x in rest:
        send(viewer, "pointer_move", x=x, button=0, buttons=(1,), **fields)
    send(viewer, "pointer_up", x=(first, *rest)[-1], button=1, buttons=(), **fields)
    for key in held:
        send(viewer, "key_up", key=key)


def sweep(viewer, start, *stops):
    """Press at a place, go to others and stay down."""
    x, y = start
    point(viewer, x, y)
    send(viewer, "pointer_down", x=x, y=y, button=1, buttons=(1,))
    for x, y in stops:
        pull_to(viewer, x, y)


def pull_to(viewer, x, y):
    """Go on to a place with the button down."""
    send(viewer, "pointer_move", x=x, y=y, button=0, buttons=(1,))


def release(viewer, x, y):
    send(viewer, "pointer_up", x=x, y=y, button=1, buttons=())


def flick(viewer, x, y, pixels):
    """Press, move sideways and release between two draws."""
    point(viewer, x, y)
    canvas = viewer.figure.canvas
    for kind, at, buttons in (
        ("pointer_down", x, (1,)),
        ("pointer_move", x + pixels, (1,)),
        ("pointer_up", x + pixels, ()),
    ):
        event = {"x": at, "y": y, "button": 1, "buttons": buttons, "modifiers": ()}
        canvas.submit_event({"event_type": kind, **event})
    canvas._process_events()
    draw(viewer)
    draw(viewer)


def middle(widget):
    (left, top), (right, bottom) = widget
    return (left + right) / 2, (top + bottom) / 2


def click(viewer, widget, *held):
    x, y = middle(widget)
    drag(viewer, y, x, held=held)


def double_click(viewer, widget):
    """Click twice, however long a frame takes."""
    io = viewer.figure.imgui_renderer.backend.io
    usual, io.mouse_double_click_time = io.mouse_double_click_time, 60
    click(viewer, widget)
    draw(viewer)  # an open list takes the keyboard back before the next press
    click(viewer, widget)
    io.mouse_double_click_time = usual


def hover(viewer, widget):
    """Rest the pointer on a widget."""
    point(viewer, *middle(widget))


def write(viewer, text):
    for character in text:
        strike(viewer, character, character)


def start_typing(viewer, widgets, role, number):
    """Type a number into a control that is also there to drag, but do not take it yet."""
    click(viewer, widgets[role])
    draw(viewer)  # the text field gets the keyboard a frame later
    draw(viewer)
    write(viewer, number)


def enter(viewer, widgets, role, number):
    """Type another number into a control."""
    start_typing(viewer, widgets, role, number)
    strike(viewer, "Enter")
    refresh(viewer, widgets)


def refresh(viewer, widgets):
    """Leave only the widgets that are on screen now on record."""
    draw(viewer)  # a popup needs a frame to open or close
    widgets.clear()
    draw(viewer)


def inspect(viewer, widgets, name):
    """Open the inspector of a view."""
    viewer.inspect(name)
    refresh(viewer, widgets)


def inspect_all(viewer, widgets):
    """Open the inspector of every visible view. None of them moves the window or reads."""
    shown = [name for name, view in viewer.views.items() if view.visible]
    inspect(viewer, widgets, shown[0])  # makes the plots narrower, once
    window, reads = viewer._window, log_reads(viewer)
    for name in shown:
        inspect(viewer, widgets, name)
        assert "close" in widgets
    assert viewer._window == window and not reads


def hold(viewer, view, *stops):
    """Press on the name of a view and drag it over these places, without letting go."""
    left, top, _, height = view.subplot.viewport.rect
    sweep(viewer, (left + 14, top + min(14, height / 2)), *stops)


def carry(viewer, view, x, y):
    """Drag a view by its name to a place."""
    hold(viewer, view, (x, y))
    release(viewer, x, y)
    draw(viewer)


def right_click(viewer, x, y):
    point(viewer, x, y)
    send(viewer, "pointer_down", x=x, y=y, button=2, buttons=(2,))
    send(viewer, "pointer_up", x=x, y=y, button=2, buttons=())
    draw(viewer)


def point(viewer, x=300, y=100):
    send(viewer, "pointer_move", x=x, y=y, button=0, buttons=())
    draw(viewer)  # the corner tools follow the pointer by one frame


def leave(viewer):
    """Take the pointer off the inspector, whose rows and labels stand out below it."""
    point(viewer, 5, 5)
    draw(viewer)


def menu(viewer, widgets, *path):
    """Click one widget after the other, each as soon as it is on screen."""
    for label in path:
        click(viewer, widgets[label])
        refresh(viewer, widgets)


def corner_menu(viewer, widgets, view, *path):
    """Right-click the name of a view and choose from its menu."""
    left, top, *_ = view.subplot.viewport.rect
    right_click(viewer, left + 20, top + 14)
    refresh(viewer, widgets)
    menu(viewer, widgets, *path)
