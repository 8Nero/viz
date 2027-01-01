"""Pointing, clicking, measuring and scrolling over the plots on a real canvas."""

from time import perf_counter

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui  # before pygfx, see AGENTS.md
from pygfx import WgpuRenderer

import viz
from tests._offscreen import (
    click,
    double_click,
    drag,
    draw,
    flick,
    open_viewer,
    overlaid,
    place,
    plates,
    point,
    pull_to,
    release,
    rgb,
    send,
    strike,
    sweep,
    told,
)

pytestmark = pytest.mark.usefixtures("offscreen")
BAR = 180, 796  # a place on the bar, below every plot and beside the timeline


@pytest.fixture
def maze():
    t = np.arange(0, 20, 0.01)
    turn = 2 * np.pi * t / 20  # one lap, so that every place is passed once
    objects = {
        "path": nap.TsdFrame(t=t, d=np.c_[np.cos(turn), np.sin(turn)], columns=["x", "y"]),
        "speed": nap.Tsd(t=t, d=t),
        "licks": nap.Ts([3, 5, 7]),
        "laps": nap.IntervalSet([1, 6], [4, 8]),
    }
    with open_viewer(objects, center=5, span=10, units={"speed": "cm/s"}) as v:
        v.set_state_space("path", "x", "y", reference=nap.IntervalSet(0, 20))
        v.show("laps")
        draw(v)
        yield v


def beside(viewer, name, t, pixels):
    """A place this many pixels to the right of a time."""
    x, y = place(viewer, name, t)
    return x + pixels, y


def test_the_name_lines_tell_the_values_at_the_pointer_and_none_without_it(maze):
    v = maze
    point(v, *BAR)
    assert told(v, "speed") == "speed" and told(v, "licks") == "licks"
    assert told(v, "path") == "path"
    assert told(v, "laps", 7).endswith("laps  1  2.00 s")
    assert told(v, "speed").startswith("speed  7.0 cm/s")  # the pointer is over the laps
    point(v, *place(v, "licks", 5))
    assert told(v, "licks") == "licks  1"
    area = v.views["path"].subplot
    x, y, _ = v.views["path"].state.reference.data.value[1000]
    point(v, *area.map_world_to_screen((x, y, 0))[:2])
    assert told(v, "path").startswith("path  x -1.00")
    assert told(v, "speed").startswith("speed  10.0 cm/s")  # the time of the sample
    assert v.time == 5


def test_a_band_tells_its_label_at_the_pointer():
    t = np.arange(0, 10, 0.1)
    trials = nap.IntervalSet([1, 5], [3, 8], metadata={"choice": ["left", "right"]})
    with open_viewer({"raw": nap.Tsd(t=t, d=t), "trials": trials}, center=5, span=10) as v:
        v.add_layer("raw", source="trials")
        v.time = 2
        draw(v)
        assert told(v, "raw") == "raw  trials"
        assert told(v, "raw", 2) == "raw  2.00  trials  left"
        assert told(v, "raw", 6) == "raw  6.00  trials  right"
        assert told(v, "raw", 4) == "raw  4.00  trials"  # between two of them


def test_the_names_of_a_line_stay_in_place_when_values_come_and_go():
    t = np.arange(0, 10, 0.1)
    support = nap.IntervalSet([0, 6], [5, 10])
    raw = nap.Tsd(t=t, d=100 * np.sin(t), time_support=support)
    trials = nap.IntervalSet([1, 5], [3, 8], metadata={"choice": ["left", "right"]})
    objects = {"raw": raw, "slow": nap.Tsd(t=t, d=t), "trials": trials}
    with open_viewer(objects, center=5, span=10, units={"raw": "mV"}) as v:
        for source in ("slow", "trials"):
            v.add_layer("raw", source=source)

        def places():
            found = {a[2]: a[0] for name, a in overlaid(v) if name == "add_text"}
            return [found["slow"], found["trials"]]

        draw(v)
        point(v, *BAR)
        usual = places()
        for time in (2, 4.7, 5.5, 7):  # with a value, with a negative one and in a gap
            point(v, *place(v, "raw", time))
            assert places() == usual


def test_numbers_that_change_leave_everything_after_them_in_place():
    t = np.arange(0, 20, 0.01)
    # Its ends, -9.8 and 10.2, have as many characters but not the same width.
    objects = {"a": nap.Tsd(t=t, d=0.2 + 10 * np.sin(t)), "b": nap.Tsd(t=t, d=np.cos(3 * t))}
    with open_viewer(objects, center=5, span=8) as v:
        v.add_layer("a", source="b")
        point(v, *BAR)
        places = set()
        for time in (*np.arange(2, 8, 0.37), 2.5 * np.pi):
            v.seek(time)
            draw(v)
            calls = [q for name, q in overlaid(v) if name == "add_text" and q[2] == "b"]
            places.add(calls[0][0][0])
        assert len(places) == 1


def test_a_click_takes_the_cursor_along_and_snaps_to_what_it_hits(maze):
    v = maze
    pixel = v._window.pixel
    for name, t, pixels, time, picked in (
        ("licks", 7, 4, 7, 2),
        ("licks", 7, 20, 7 + 20 * pixel, None),
        ("laps", 6, 4, 6, 1),
        ("laps", 8, -4, 8, 1),
        ("laps", 7, 0, 7, 1),
        ("laps", 5, 0, 5, None),
        ("speed", 3, 0, 3, None),
    ):
        click(v, (beside(v, name, t, pixels),) * 2)
        assert v.time == pytest.approx(time, abs=pixel), (name, t, pixels)
        assert v.views[name].picked == picked and v.focused is v.views[name]
    assert (v.center, v.span) == (5, 10)
    # A place on the path is a time. It lets go of nothing.
    click(v, (place(v, "laps", 7),) * 2)
    area = v.views["path"].subplot
    x, y, _ = v.views["path"].state.reference.data.value[250]
    click(v, (area.map_world_to_screen((x, y, 0))[:2],) * 2)
    assert v.time == pytest.approx(2.5, abs=0.1) and v._picked_interval == (6, 8)
    assert v.focused is v.views["path"]


def test_shift_and_a_drag_measure_a_time_that_esc_lets_go(maze):
    v = maze
    (x0, y), (x1, _) = place(v, "speed", 2), place(v, "speed", 6)
    drag(v, y, x1, x0 + 90, x0, held=("Shift",))
    assert v.range == pytest.approx((2, 6), abs=v._window.pixel) and (v.center, v.time) == (
        5,
        5,
    )
    assert float(plates(v)[1].removesuffix(" s")) == pytest.approx(4, abs=2 * v._window.pixel)
    assert v.focused is v.views["speed"]
    strike(v, "l", "l")
    assert v.loop == v.range
    strike(v, "Escape")
    assert v.range is None and v.loop is not None
    drag(v, y, x0, x1)
    assert v.range is None and v.center == pytest.approx(1, abs=v._window.pixel)

    # Esc in the middle of a drag drops the measured time, and the rest of the drag.
    point(v, x0, y)
    send(v, "key_down", key="Shift", modifiers=("Shift",))
    send(v, "pointer_down", x=x0, y=y, button=1, buttons=(1,), modifiers=("Shift",))
    send(v, "pointer_move", x=x1, y=y, button=0, buttons=(1,), modifiers=("Shift",))
    assert v.range is not None
    strike(v, "Escape", modifiers=("Shift",))  # the hand is still there
    send(v, "key_up", key="Shift")
    pull_to(v, x1 + 50, y)
    release(v, x1 + 50, y)
    assert v.range is None and v.center == pytest.approx(1, abs=v._window.pixel)


def test_the_ends_of_a_measured_time_are_dragged_from_any_time_plot(maze):
    v = maze
    pixel, window = v._window.pixel, v._window
    v.range = 2, 6

    def end(name, t, pixels=0):
        return beside(v, name, t, pixels)

    # From a few pixels beside it, the end moves as far as the pointer. The other one stays.
    (x, y), (to, _) = end("licks", 6, 4), end("licks", 8, 4)
    drag(v, y, x, to)
    assert v.range == (2, pytest.approx(8, abs=pixel))
    # Beyond the other end they change places.
    (x, y), (to, _) = end("speed", 2), end("speed", 9)
    drag(v, y, x, to)
    assert v.range == pytest.approx((8, 9), abs=pixel)
    assert v._window == window

    # Esc brings back what was there before.
    (x, y), (to, _) = end("speed", 9), end("speed", 4)
    before = v.range
    sweep(v, (x, y), (to, y))
    assert v.range == pytest.approx((4, 8), abs=pixel)
    strike(v, "Escape")
    release(v, to, y)
    assert v.range == before and v._window == window

    # Shift measures anew, and any other place moves the window.
    (x, y), (to, _) = end("speed", 9), end("speed", 5)
    drag(v, y, x, to, held=("Shift",))
    assert v.range == pytest.approx((5, 9), abs=pixel)
    (x, y), (to, _) = end("speed", 7), end("speed", 8)
    before = v.range
    drag(v, y, x, to)
    assert v.range == before and v.center == pytest.approx(4, abs=pixel)


def test_the_pointer_tells_that_an_end_of_the_measured_time_can_be_dragged(maze, monkeypatch):
    v, shapes = maze, []
    monkeypatch.setattr(imgui, "set_mouse_cursor", shapes.append)

    def told_at(t, pixels=0):
        point(v, *beside(v, "speed", t, pixels))
        shapes.clear()
        v.figure.canvas.draw()
        return imgui.MouseCursor_.resize_ew in shapes

    assert not told_at(6)
    v.range = 2, 6
    assert told_at(6) and told_at(2, -5) and not told_at(4) and not told_at(6, 9)
    (x, y), (to, _) = place(v, "speed", 6), place(v, "speed", 7)
    drag(v, y, x, to)
    assert told_at(7) and not told_at(4)


def test_a_double_click_fits_the_measured_time_where_the_drag_ended(maze):
    v = maze
    v.views["speed"].set_gain(3)
    (x, y), (to, _) = place(v, "speed", 6.5), place(v, "speed", 7.5)
    drag(v, y, x, to, held=("Shift",))
    measured = v.range
    assert measured == pytest.approx((6.5, 7.5), abs=0.02)
    # At its end, in its middle, and over an interval, which it covers.
    for spot in ((to, y), place(v, "speed", 7), (to + 3, y), place(v, "laps", 7)):
        double_click(v, (spot,) * 2)
        assert v.range == measured and v.center == pytest.approx(sum(measured) / 2)
        assert v.span == pytest.approx(1.3 * (measured[1] - measured[0]))
        v.back()
        draw(v)
        assert (v.center, v.span) == (5, 10)
    assert v.views["speed"].scale.gain == 3  # which a double-click elsewhere resets
    double_click(v, (place(v, "speed", 3),) * 2)
    assert v.range is None and v.span == 10 and v.views["speed"].scale.gain == 1


def test_a_double_click_frames_an_interval_or_fits_a_trace_or_a_picture(maze):
    v = maze

    def twice(name, t):
        double_click(v, (place(v, name, t),) * 2)
        draw(v)

    speed = v.views["speed"]
    usual = speed.scale.span
    speed.set_gain(3)
    twice("speed", 3)
    low, high = (float(ends[0]) for ends in speed.primary.data.extent)
    fitted = pytest.approx(1.1 * (high - low))
    assert speed.scale.gain == 1 and speed.scale.span == fitted != usual and v.span == 10
    twice("licks", 3)
    assert v.span == 10
    twice("laps", 7)
    assert v.center == 7 and v.span == pytest.approx(1.3 * 2)
    v.back()
    camera = v.views["path"].subplot.camera
    before = camera.local.x, camera.width
    left, top, width, height = v.views["path"].subplot.viewport.rect
    drag(v, top + 0.4 * height, left + 0.1 * width, left + 0.2 * width)
    assert camera.local.x != before[0]
    double_click(v, ((left + 0.02 * width, top + 0.5 * height),) * 2)
    assert (camera.local.x, camera.width) == pytest.approx(before) and v.span == 10


def test_a_double_click_on_an_image_fits_its_colors_again():
    frame = nap.TsdFrame(t=np.arange(20.0), d=np.eye(20)[:, :3])
    with open_viewer({"image": frame}, center=10, span=10) as v:
        v.set_heatmap("image")
        v.set_color("image", limits=(-9, 9))
        draw(v)
        double_click(v, (place(v, "image", 8),) * 2)
        draw(v)
        assert v.views["image"].paint.limits == (0, 1) and v.span == 10


def test_r_resets_the_window_and_every_view_and_a_double_click_only_its_own(maze):
    v = maze
    speed, licks = v.views["speed"], v.views["licks"]
    camera = v.views["path"].subplot.camera
    opened, fitted, width = v._window, speed.scale.span, camera.width

    def change():
        v.seek(3, 4)
        v.range = 2, 4
        strike(v, "l", "l")
        speed.set_gain(3)
        v._set_marks(licks, height=2)
        x, y, w, h = v.views["path"].subplot.viewport.rect
        point(v, x + w / 2, y + h / 2)
        send(v, "wheel", x=x + w / 2, y=y + h / 2, dx=0, dy=-300)
        draw(v)
        assert camera.width != pytest.approx(width)

    change()
    window = v._window
    double_click(v, (place(v, "licks", 1.5, 0.5),) * 2)  # beside the measured time
    draw(v)
    assert licks.marks.height == 1 and speed.scale.gain == 3
    assert v.span == window.span and v.center == window.center and v.loop is not None

    v._set_marks(licks, height=2)
    time = v.time
    strike(v, "r", "r")
    draw(v)
    assert (v.time, v.center, v.span, v.loop) == (time, opened.center, opened.span, None)
    assert licks.marks.height == speed.scale.gain == 1
    assert speed.scale.span == pytest.approx(fitted)
    assert camera.width == pytest.approx(width)
    strike(v, "Backspace")
    assert (v.center, v.span) == (window.center, window.span)


def test_scrolling_sideways_moves_the_window_and_a_small_drift_does_not(maze, monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.interface.controls.perf_counter", lambda: now)
    v = maze
    x, y = place(v, "speed", 5)
    point(v, x, y)

    def scroll(*turns):
        nonlocal now
        now += 1
        for dx, dy in turns:
            now += 0.01
            send(v, "wheel", x=x, y=y, dx=dx, dy=dy, modifiers=())

    scroll((100, 0), (100, 10))
    assert v.center == pytest.approx(5 + 200 * v._window.pixel) and v.span == 10
    scroll((-200, 0))
    assert v.center == pytest.approx(5) and v.time == 5
    # Fingers never go straight up. Once a gesture goes up, no part of it moves the window.
    scroll((3, -40), (30, -20), (5, -40))
    assert v.span < 10 and v.center == pytest.approx(5, abs=v._window.pixel)


def test_esc_ends_the_drag_of_a_picture_and_leaves_the_rest_alone(maze):
    v = maze
    v._select(v.views["laps"], 0)
    v.maximize("path")
    draw(v)
    camera = v.views["path"].subplot.camera
    left, top, width, height = v.views["path"].subplot.viewport.rect
    x, y = left + 0.3 * width, top + 0.6 * height
    sweep(v, (x, y), (x + 40, y))
    strike(v, "Escape")
    before = camera.local.x
    pull_to(v, x + 90, y)
    draw(v)
    assert camera.local.x == before and v.maximized and v._picked_interval
    strike(v, "Escape")  # and the next one lets go of the next thing
    assert v._picked_interval is None and v.maximized
    release(v, x + 90, y)
    drag(v, y, x, x + 50)
    assert camera.local.x != before


def test_the_wheel_zooms_over_a_name_too_which_a_drag_still_moves(maze):
    v = maze
    left, top, *_ = v.views["speed"].subplot.viewport.rect
    point(v, left + 14, top + 14)
    send(v, "wheel", x=left + 14, y=top + 14, dx=0, dy=-200)
    assert v.span < 10
    camera = v.views["path"].subplot.camera
    left, top, *_ = v.views["path"].subplot.viewport.rect
    before, x, y = camera.width, left + 14, top + 14
    point(v, x, y)
    send(v, "wheel", x=x, y=y, dx=0, dy=-200)
    draw(v)
    assert camera.width < before
    while v.views["path"].subplot.controller._actions:  # the zoom glides to its end
        draw(v)
    place = tuple(camera.local.position)
    sweep(v, (x, y), (x + 60, y + 60))
    assert v.controls.moving.view is v.views["path"]
    assert tuple(camera.local.position) == place
    strike(v, "Escape")
    release(v, x + 60, y + 60)


def test_a_drag_beyond_the_end_comes_back_to_where_it_began(maze):
    v = maze
    v._pan(18)
    x, y = place(v, "speed", 18)
    drag(v, y, x, x - 100, x - 300, x - 250, x)
    assert v.center == pytest.approx(18)
    v._pan(18)
    drag(v, y, x, x - 300)
    assert v.center == v.stop


def test_a_flick_between_two_draws_is_a_drag_and_not_a_click(maze):
    v = maze
    flick(v, *place(v, "speed", 5), 150)
    assert v.time == 5 and v.center == pytest.approx(5 - 150 * v._window.pixel)


def test_a_release_that_never_came_ends_a_drag(maze):
    v = maze
    x, y = place(v, "speed", 5)
    sweep(v, (x, y), (x + 50, y))
    before = v.center
    send(v, "pointer_move", x=x + 50, y=y, button=0, buttons=())
    send(v, "pointer_move", x=x + 90, y=y, button=0, buttons=())
    draw(v)
    assert v.center == before != 5


def test_a_move_that_comes_late_neither_ends_a_drag_nor_brings_the_pointer_back(maze):
    """A notebook holds each move back for up to 20 ms and sends all else at once."""
    v = maze
    x, y = place(v, "speed", 5)
    point(v, x + 9, y)
    late = {"x": x + 3, "y": y, "button": 0, "buttons": (), "time_stamp": perf_counter()}
    send(v, "pointer_down", x=x, y=y, button=1, buttons=(1,))
    send(v, "pointer_move", **late)
    pull_to(v, x - 100, y)
    release(v, x - 200, y)
    assert v.time == 5 and v.center == pytest.approx(5 + 200 * v._window.pixel)

    point(v, x, y)
    late["time_stamp"] = perf_counter()
    send(v, "pointer_leave")
    send(v, "pointer_move", **late)
    assert v.controls.hovered is None and v.controls.pointer is None


def test_only_a_press_asks_the_gpu_what_it_hits(monkeypatch):
    """Moves and the wheel come often. A handler of the user still gets its clicks."""
    asked, clicks = [], []
    pick = WgpuRenderer.get_pick_info
    monkeypatch.setattr(
        WgpuRenderer, "get_pick_info", lambda *args: asked.append(args) or pick(*args)
    )
    t = np.arange(0, 10, 0.01)
    with open_viewer({"image": viz.Image(nap.TsdFrame(t=t, d=np.ones((1000, 2))))}) as v:
        draw(v)
        v.views["image"].primary.graphic.add_event_handler(clicks.append, "click")
        x, y = place(v, "image", v.center + 1)
        point(v, x, y)
        send(v, "wheel", x=x, y=y, dx=0, dy=-10, buttons=())
        assert not asked
        click(v, ((x, y), (x, y)))
        assert len(asked) == 2 and len(clicks) == 1  # the press and the release


def test_a_hidden_view_is_not_rendered(monkeypatch):
    scenes = []
    render = WgpuRenderer.render

    def record(renderer, scene, *args, **options):
        scenes.append(scene)
        render(renderer, scene, *args, **options)

    monkeypatch.setattr(WgpuRenderer, "render", record)
    t = np.arange(0, 10, 0.01)
    trace = nap.Tsd(t=t, d=np.sin(t))
    with open_viewer({"one": trace, "two": trace}) as v:
        draw(v)
        one, two = (v.views[name].subplot.scene for name in ("one", "two"))
        for hidden in (False, True, False):
            (v.hide if hidden else v.show)("two")
            draw(v)
            scenes.clear()
            image = np.asarray(v.figure.canvas.draw())
            assert one in scenes and (two in scenes) != hidden
            if not hidden:
                left, top, width, height = map(int, v.views["two"].subplot.viewport.rect)
                shown = image[top : top + height, left : left + width, :3]
                assert np.any(np.all(shown == rgb(v.palette.trace), axis=2))
