"""A figure draws only while something moves, and wakes for whatever changes the picture."""

from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import draw, open_viewer, pending_read, raster, send
from viz.viewer import COVERED_FPS, HEARTBEAT, Viewer

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def clock(monkeypatch, wall):
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: wall[0])
    return wall


def rest(viewer, clock):
    """Draw until the figure asks for no other frame, and record what it asks for from then on."""
    draw(viewer)
    clock[0] += 3
    viewer.figure.canvas.draw()
    viewer.figure.canvas.request_draw = ask = Mock()
    viewer.figure.canvas.draw()
    assert not ask.called
    return ask


def session():
    t = np.linspace(0, 10, 1001)
    waves = np.column_stack([np.sin(t * k) for k in (1, 2, 3)])
    shares = np.column_stack((t / 10, 1 - t / 10))
    probe = viz.Probe("probe", (0, 1, 2), [(0, 0), (0, 20), (0, 40)])
    label = {"label": ["a", "b"]}
    return {
        "lfp": nap.TsdFrame(t=t, d=waves, metadata={"depth": [3, 1, 2]}),
        "states": nap.TsdFrame(t=t, d=shares, columns=["on", "off"]),
        "speed": nap.Tsd(t=t, d=t),
        "units": raster(),
        "epochs": nap.IntervalSet([1, 5], [3, 8], metadata=label),
        "others": nap.IntervalSet([2, 6], [4, 7], metadata=label),
    }, {"lfp": probe}


# What a script can do to the picture, by the name of the call or the property.
CHANGES = {
    "guides": lambda v: setattr(v, "guides", True),
    "show_guides": lambda v: v.show_guides("lfp"),
    "theme": lambda v: setattr(v, "theme", "light"),
    "set_layout": lambda v: v.set_layout(
        ["lfp", "units", "states", "speed", "epochs", "probe"]
    ),
    "reset_layout": lambda v: v.reset_layout(),
    "reset_style": lambda v: v.reset_style(),
    "maximize": lambda v: (v.maximize("lfp"), v.maximize()),
    "shade": lambda v: v.shade("epochs", False),
    "add_layer": lambda v: v.add_layer("units", source="speed"),
    "set_layer_visible": lambda v: v.set_layer_visible("units", "speed", False),
    "remove_layer": lambda v: v.remove_layer("units", "speed"),
    "set_color": lambda v: v.set_color("lfp", "red"),
    "set_marks": lambda v: v.set_marks("lfp", width=2),
    "show_fields": lambda v: v.show_fields("lfp", "depth"),
    "inspect": lambda v: v.inspect("lfp"),
    "range": lambda v: setattr(v, "range", (1, 2)),
    "group_intervals": lambda v: v.group_intervals("epochs", "label"),
    "set_category_visible": lambda v: v.set_category_visible("epochs", "a", False),
    "show_categories": lambda v: v.show_categories("epochs"),
    "show_lengths": lambda v: v.show_lengths("epochs", 2.5),
    "select_interval": lambda v: v.select_interval("epochs", "epochs"),
    "set_traces": lambda v: v.set_traces("states"),
    "set_columns": lambda v: v.set_columns("lfp", [0, 1]),
    "filter_rows": lambda v: v.filter_rows("units", "depth", low=20),
    "select_contacts": lambda v: v.select_contacts("probe", [0, 1]),
    "set_probe": lambda v: v.set_probe("probe", "lfp"),
    "set_orientation": lambda v: v.set_orientation("probe", "upright"),
    "set_scale": lambda v: v.set_scale("lfp", gain=2),
    "set_threshold": lambda v: v.set_threshold("lfp", {0: 0.5}),
    "refit": lambda v: v.refit("lfp"),
    "sort_by": lambda v: v.sort_by("lfp", "depth"),
    "set_heatmap": lambda v: v.set_heatmap("lfp"),
    "set_areas": lambda v: v.set_areas("states"),
    "set_state_space": lambda v: v.set_state_space("states", "on", "off"),
    "hide": lambda v: v.hide("units"),
    "show": lambda v: v.show("units"),
    "time": lambda v: setattr(v, "time", 2),
    "center": lambda v: setattr(v, "center", 3),
    "span": lambda v: setattr(v, "span", 2),
    "speed": lambda v: setattr(v, "speed", 2),
    "loop": lambda v: setattr(v, "loop", (1, 4)),
    "seek": lambda v: v.seek(4),
    "jump": lambda v: v.jump(5),
    "back": lambda v: v.back(),
    "frame": lambda v: v.frame(1, 2),
    "play": lambda v: v.play(),
    "pause": lambda v: v.pause(),
    "reset": lambda v: v.reset(),
    "reload": lambda v: v.reload(),
    "replace": lambda v: v.replace("epochs", nap.IntervalSet(2, 4, metadata={"label": ["a"]})),
}
CHANGES |= {
    "editing": lambda v: setattr(v, "editing", "epochs"),
    "add_interval": lambda v: v.add_interval("epochs", 5, 6, "b"),
    "move_interval": lambda v: v.move_interval("epochs", 0, stop=3),
    "label_interval": lambda v: v.label_interval("epochs", 0, "b"),
    "remove_interval": lambda v: v.remove_interval("epochs", 0),
    "paint_interval": lambda v: v.paint_interval("epochs", 1, 6, "b"),
    "clear_intervals": lambda v: v.clear_intervals("epochs", 1, 2),
    "take_intervals": lambda v: v.take_intervals("epochs", "others"),
    "undo": lambda v: v.undo(),
    "redo": lambda v: v.redo(),
}
STILL = {  # tell something, or end the figure
    *("close", "code", "error", "focused", "frame_indices", "maximized", "on_change"),
    *("playing", "quit", "selected_contacts", "selection", "data", "edits", "save", "unsaved"),
    *("thresholds", "threshold_methods", "threshold_intervals"),
}
FILMED = {"show_pose"}  # needs a video, as in the next test


def test_every_call_that_changes_the_picture_wakes_the_figure(clock):
    public = {name for name in dir(Viewer) if not name.startswith("_")}
    assert public == CHANGES.keys() | STILL | FILMED  # a new call belongs in one of them
    objects, probes = session()
    asleep = []
    with open_viewer(objects, probes=probes, center=5, span=10) as viewer:
        for name, change in CHANGES.items():
            ask = rest(viewer, clock)
            change(viewer)
            if not ask.called:
                asleep.append(name)
            if name == "play":
                viewer._clock.pause()  # or it never rests
    assert not asleep


def test_a_change_to_a_video_wakes_the_figure(clock, rgb_camera):
    path, _ = rgb_camera
    pose = nap.TsdFrame([0, 1, 2], np.ones((3, 4)), columns=["nose_x", "nose_y", "a_x", "a_y"])
    with open_viewer({"cam": viz.Video(path, t=[0, 1, 2], pose=pose)}) as viewer:
        ask = rest(viewer, clock)
        viewer.show_pose("cam", links=False)
        assert ask.called
        ask = rest(viewer, clock)
        viewer.set_marks("cam", brightness=2)
        assert ask.called


def test_a_figure_at_rest_stops_asking_for_frames(monkeypatch, clock):
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}, center=1, span=2) as viewer:
        canvas = viewer.figure.canvas
        rates = Mock()
        monkeypatch.setattr(canvas, "set_update_mode", rates)
        ask = rest(viewer, clock)
        rates.assert_called_once_with("ondemand", min_fps=HEARTBEAT)
        send(viewer, "pointer_leave", x=5, y=5)
        assert ask.called
        rates.assert_called_with("ondemand", min_fps=COVERED_FPS)
        rest(viewer, clock)
        viewer.play()  # needs no input to go on
        clock[0] += 3
        ask.reset_mock()
        canvas.request_draw = ask
        canvas.draw()
        assert ask.called and viewer.playing


def test_the_figure_tries_again_after_a_frame_that_was_lost(monkeypatch):
    """A covered window cancels its frame, and only a finished one asks for the next."""
    rates = []
    canvas = "rendercanvas.offscreen.OffscreenRenderCanvas.set_update_mode"
    monkeypatch.setattr(canvas, lambda self, mode, **limits: rates.append((mode, limits)))
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}, center=1, span=2) as viewer:
        draw(viewer)
    assert rates[0] == ("ondemand", {"min_fps": COVERED_FPS}) and HEARTBEAT > 0


def test_a_message_keeps_the_figure_awake_until_it_is_gone(clock):
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}) as viewer:
        ask = rest(viewer, clock)
        viewer.controls.tell("Copied")
        clock[0] += 2.4
        ask.reset_mock()
        viewer.figure.canvas.draw()
        assert ask.called


def test_a_text_field_keeps_the_figure_awake(monkeypatch, clock):
    """A held key repeats there without another event."""
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}) as viewer:
        ask = rest(viewer, clock)
        io = viewer.figure.imgui_renderer.backend.io
        original = viewer.figure.imgui_renderer.render

        def render():
            original()
            io.want_text_input = True

        monkeypatch.setattr(viewer.figure.imgui_renderer, "render", render)
        viewer.figure.canvas.draw()
        assert ask.called


def test_a_read_in_flight_keeps_the_figure_awake(clock):
    objects, _ = session()
    with open_viewer({"speed": objects["speed"]}, center=5, span=2) as viewer:
        rest(viewer, clock)
        reader = viewer.panels[0].primary.reader
        viewer.seek(9)
        with pending_read(viewer, reader):
            clock[0] += 3
            viewer.figure.canvas.request_draw = ask = Mock()
            viewer.figure.canvas.draw()
            assert ask.called
