"""Paths of three columns: the box, the angle, and what lies in front of what."""

import math
from itertools import product
from types import SimpleNamespace

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    click,
    double_click,
    drag,
    draw,
    enter,
    hover,
    inspect,
    menu,
    open_viewer,
    place,
    point,
    release,
    rgb,
    send,
    sweep,
)
from viz.interface.find import gestures
from viz.style import overlays
from viz.style.scales import multiples, tick_label
from viz.views import state_space_3d
from viz.views.state_space import StateSpace

pytestmark = pytest.mark.usefixtures("offscreen")
FRONT, BEHIND, ABOVE = (-90, 0), (90, 0), (-90, 90)


@pytest.fixture
def flight():
    """Rounds in a room of 4 by 2 by 1, for 100 s at 10 Hz."""
    t = np.arange(1000) / 10
    places = np.c_[2 * np.cos(t / 3), np.sin(t / 3), np.sin(t) / 2]
    return nap.TsdFrame(t=t, d=places, columns=["x", "y", "z"])


@pytest.fixture
def crossing():
    """Two straight flights at opposite walls. From the front they cross in the middle."""
    t, up = np.r_[0:11, 20:31], np.linspace(-1, 1, 11)
    near, far = np.c_[up, np.full(11, -1), up], np.c_[up, np.ones(11), -up]
    return nap.TsdFrame(
        t,
        np.r_[near, far],
        columns=["x", "y", "z"],
        time_support=nap.IntervalSet([0, 20], [10, 30]),
    )


@pytest.fixture
def clock(monkeypatch):
    """The seconds of a box that turns by itself, which only a test lets pass."""
    now = [0.0]
    monkeypatch.setattr(state_space_3d, "perf_counter", lambda: now[0])
    return now


def drawn(graphic):
    """The vertices of a graphic that are on screen."""
    return graphic.data.value[: graphic.data.buffer.draw_range[1]]


def center(view):
    left, top, width, height = view.subplot.viewport.rect
    return left + width / 2, top + height / 2


def corners(state):
    return np.array(list(product(*zip(state.low, state.high))))


def lies(state, graphic, points):
    """Where the transform of a graphic of its own puts points on the canvas."""
    left, top, width, height = state.subplot.viewport.rect
    matrix = state.subplot.camera.camera_matrix @ graphic.world_object.world.matrix
    x, y = matrix[:2, :3] @ np.asarray(points).T + matrix[:2, 3:]
    return np.column_stack((left + (1 + x) / 2 * width, top + (1 - y) / 2 * height))


def picture(view):
    """The pixels of a view in its window, which is as empty around it as in its corner."""
    whole = np.asarray(view.subplot.canvas.draw())[..., :3]
    left, top, width, height = map(int, view.subplot.viewport.rect)
    own = np.full_like(whole, whole[top + height - 9, left + 9])
    rows, columns = slice(top, top + height), slice(left, left + width)
    own[rows, columns] = whole[rows, columns]
    return own


def ink(image, spot, color):
    """How close the pixels around a place come to a color, 0 for the very same."""
    x, y = np.maximum(np.floor(spot).astype(int), 1)
    near = image[y - 1 : y + 2, x - 1 : x + 2, :3].astype(int)
    away = abs(near - np.round(255 * np.array(tuple(color)[:3]))).max(axis=2)
    return away.min(initial=255)


def inside(state, points):
    left, top, width, height = state.subplot.viewport.rect
    x, y = (state.on_screen(points) - (left, top)).T
    return bool(np.all((x >= 0) & (x <= width) & (y >= 0) & (y <= height)))


def told_at(viewer, name, x, y):
    """The words of the name line with the pointer at a place."""
    point(viewer, x, y)
    legends, view = viewer.controls.legends, viewer.views[name]
    runs = legends._runs(view, viewer.controls._aim(view), 1000)
    return [run.text for run in runs]


def turn_on(viewer, state, clock):
    """The angles of the box in the pictures until it no longer turns by itself."""
    angles = []
    while state.turning and len(angles) < 20:
        clock[0] += 0.05
        viewer.figure.canvas.draw()
        angles.append(state.angle)
    assert not state.turning  # after a second even a turn to the other side has ended
    return angles


def turned(viewer, state, clock):
    """The angle once the box no longer turns by itself."""
    turn_on(viewer, state, clock)
    return state.angle


def name_of(viewer, labels, axis):
    """The place of the name of an axis in the last draw, as a widget."""
    labels.clear()
    draw(viewer)
    x, y = next(place for text, *place in labels if text == axis)
    return (x - 2, y - 2), (x + 2, y + 2)


def at_once(view):
    """Let the camera follow the pointer without delay, and take no two presses for a fit."""
    view.subplot.controller.damping = 0
    imgui.get_io().mouse_double_click_time = 0


def test_a_third_column_keeps_every_sample_its_gaps_and_the_order_of_the_axes():
    t = np.r_[0:5, 10:15]
    values = np.c_[t, 10.0 * t, 100 * t, -t]
    values[2, 1] = np.nan
    support = nap.IntervalSet([0, 10], [4, 14])
    frame = nap.TsdFrame(t, values, columns=list("abcd"), time_support=support)
    with open_viewer({"path": frame}, center=12, span=24) as v:
        v.set_state_space("path", "d", "b", "a", reference=support)
        draw(v)
        state = v.panels[0].state
        gap = [np.nan] * 3
        path = [gap if q in (2, 5) else [-q, 10 * q, q] for q in [*range(6), *range(10, 15)]]
        np.testing.assert_array_equal(drawn(state.graphic), path)
        assert len(state.cloud.xy) == 9 and state.current == (12, -12, 120, 12)
        v.set_state_space("path", "d", "b", trail=2)  # the third axis goes again
        draw(v)
        state = v.panels[0].state
        assert drawn(state.graphic).tolist() == [[-q, 10 * q, 0] for q in (10, 11, 12)]
        assert state.subplot.camera.local.rotation.tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("angle, across, up", [(ABOVE, 0, 1), (FRONT, 0, 2), ((0, 0), 1, 2)])
def test_straight_views_put_two_columns_where_a_flat_path_has_them(flight, angle, across, up):
    with open_viewer({"path": flight}, center=50, span=100) as v:
        v.set_state_space("path", "x", "y", "z", angle=angle)
        draw(v)
        state = v.panels[0].state
        found, values = state.on_screen(state.data.xy), state.data.xy[:, [across, up]]
        pixels = np.ptp(found[:, 0]) / np.ptp(values[:, 0])  # one scale for both axes
        expected = (values - values[0]) * (pixels, -pixels)
        np.testing.assert_allclose(found - found[0], expected, atol=0.01)


@pytest.mark.parametrize("angle", [None, (130, 70), (20, -40)])
def test_a_sample_is_drawn_where_the_pointer_finds_it_and_a_click_goes_there(flight, angle):
    path = viz.Path(flight, "x", "y", "z", angle=angle, unit="m")
    with open_viewer({"path": path}, center=50, span=16) as v:
        draw(v)
        state = v.panels[0].state
        x, y = state.on_screen([state.current[1:]])[0]
        image = np.asarray(v.figure.canvas.draw())
        assert image[int(y), int(x), :3].tolist() == rgb(v.palette.accent)
        wanted = flight.get(46)
        x, y = state.on_screen([wanted])[0]
        name, *told = told_at(v, "path", x, y)
        assert name == "path" and told[::3] == ["x", "y", "z"] and told[2::3] == ["m"] * 3
        assert list(map(float, told[1::3])) == pytest.approx(wanted, abs=0.02)
        drag(v, y, x)
        assert v.time == pytest.approx(46, abs=0.11)


def test_many_small_turns_end_at_a_straight_view_like_one_that_was_set(flight):
    with open_viewer({"path": flight}, center=50, span=100, guides="axes") as v:
        v.set_state_space("path", "x", "y", "z", angle=ABOVE)
        draw(v)
        state, expected = v.panels[0].state, np.asarray(v.figure.canvas.draw())
        v.set_state_space("path", "x", "y", "z", angle=(10, 0))
        for _ in range(300):
            state.turn(100 / 0.4 / 300, 89.9999999 / 0.4 / 300)
        draw(v)
        np.testing.assert_array_equal(np.asarray(v.figure.canvas.draw()), expected)
        assert "angle=(-90.0, 90.0)" in v.code()


@pytest.mark.parametrize("size", [(1000, 700), (400, 800), (1200, 260)])
@pytest.mark.parametrize("equal_aspect", [True, False])
def test_the_whole_box_stays_in_view_however_far_it_turns(flight, size, equal_aspect):
    with open_viewer({"path": flight}, center=50, span=100) as v:
        v.figure.canvas.set_logical_size(*size)
        v.set_state_space("path", "x", "y", "z", equal_aspect=equal_aspect)
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        at_once(view)
        x, y = center(view)
        for dx, dy in ((90, 0), (0, 60), (170, 200), (-300, -200), (50, -500)):
            sweep(v, (x, y), (x + dx, y + dy))
            release(v, x + dx, y + dy)
            assert inside(state, corners(state))
        assert state.angle[1] == -90
        sides = (state.high - state.low) * state.scale
        assert sides.max() == pytest.approx(1)
        assert np.allclose(sides, sides[0], rtol=1e-9) != equal_aspect


@pytest.mark.parametrize("held", [(), ("Shift",)], ids=["still", "gliding"])
def test_the_box_fits_the_view_whatever_size_the_window_gets(flight, held):
    with open_viewer({"path": flight}, center=50, span=100) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        if held:  # a motion that goes on for minutes
            view.subplot.controller.damping = 1000
            x, y = center(view)
            drag(v, y, x, x + 90, held=held)
            assert view.subplot.controller._actions
        heights = []
        for size in ((700, 900), (1200, 420), (420, 1200)):
            v.figure.canvas.set_logical_size(*size)
            draw(v)
            assert inside(state, corners(state))
            heights.append(np.ptp(state.on_screen(corners(state)), axis=0) / center(view))
        assert all(max(share) > 1 for share in heights)  # and does not waste it either


def test_a_drag_turns_shift_moves_and_the_wheel_zooms_at_the_pointer(flight):
    with open_viewer({"path": flight, "z": flight["z"]}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.views["path"], v.views["path"].state
        whole = state.low, state.high
        at_once(view)
        x, y = center(view)
        drag(v, y, x, x + 50, x + 100)
        assert state.angle == pytest.approx((-100, 25))
        some, box = state.data.xy[:3], state.on_screen(corners(state))
        drag(v, y, x, x + 40, held=("Shift",))  # there is nothing beside the whole path
        np.testing.assert_array_equal((state.low, state.high), whole)
        size, spot = state.high - state.low, state.on_screen(state.data.xy[[150]])[0]
        pointed = np.array([state.hover_at(*spot).cell])
        spot = state.on_screen(pointed)[0]
        send(v, "wheel", x=spot[0], y=spot[1], dx=0, dy=-900)
        assert state.high - state.low == pytest.approx(size * 2**-0.9)
        np.testing.assert_allclose(state.on_screen(pointed)[0], spot, atol=1e-6)
        before = state.on_screen(some)
        drag(v, y, x, x + 40, held=("Shift",))
        np.testing.assert_allclose(state.on_screen(some) - before, [[40, 0]] * 3, atol=1e-6)
        assert state.angle == pytest.approx((-100, 25))
        assert v.range is None  # which it measures in a time plot
        # All the time the box itself stays where it is.
        np.testing.assert_allclose(state.on_screen(corners(state)), box, atol=1e-6)
        assert (v.center, v.span) == (50, 30)
        double_click(v, [(x, y + 200)] * 2)  # where no sample is
        np.testing.assert_allclose((state.low, state.high), whole)
        assert state.angle == pytest.approx((-100, 25))
        left, top, *_ = view.subplot.viewport.rect
        drag(v, top + 14, left + 14, left + 18)  # the name moves the view instead
        assert state.angle == pytest.approx((-100, 25))


@pytest.mark.parametrize("axis, straight", [("x", (0, 0)), ("y", FRONT), ("z", ABOVE)])
def test_a_click_on_the_name_of_an_axis_looks_along_it_and_back(
    flight, labels, clock, axis, straight
):
    objects = {"path": flight, "z": flight["z"]}
    with open_viewer(objects, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z", angle=(-20, 40))
        draw(v)
        view, state = v.views["path"], v.views["path"].state
        point(v, *center(view))
        seen = []
        for expected in (straight, (-20, 40), straight):
            click(v, name_of(v, labels, axis))
            seen += turn_on(v, state, clock)
            assert state.angle == expected
        assert not set(seen) <= {straight, (-20, 40)}  # it does not jump there
        assert (v.time, v.selected, state.cuts) == (50, None, False)
        # From one straight view to the next, and then back to where it was before both.
        other = "y" if axis == "x" else "x"
        click(v, name_of(v, labels, other))
        assert turned(v, state, clock) == {"x": (0, 0), "y": FRONT}[other]
        click(v, name_of(v, labels, other))
        assert turned(v, state, clock) == (-20, 40)
    path = viz.Path(flight, "x", "y", "z", angle=straight)
    with open_viewer({"path": path}, center=50, span=30, guides="axes") as v:
        draw(v)
        click(v, name_of(v, labels, axis))  # nothing was before this view
        assert turned(v, v.panels[0].state, clock) == (-60, 25)


def test_the_name_under_the_pointer_comes_before_a_sample_behind_it():
    # Along every edge of the box, so that each name has samples right beside it.
    side = np.linspace(-1, 1, 41)
    edges = [
        np.insert(np.tile((i, k), (len(side), 1)).astype(float), axis, side, axis=1)
        for axis, i, k in product(range(3), (-1, 1), (-1, 1))
    ]
    samples = np.concatenate(edges)
    frame = nap.TsdFrame(np.arange(len(samples)), samples, columns=["x", "y", "z"])
    path = viz.Path(frame, "x", "y", "z")
    with open_viewer({"path": path}, center=246, span=600, guides="bars") as v:
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        at_once(view)
        places, names = state.on_screen(samples), dict(state._names)
        assert len(names) == 3
        for axis, (first, last) in names.items():
            # The place in the name that is closest to a sample.
            within = np.clip(places, np.add(first, 1), np.subtract(last, 1))
            x, y = within[np.hypot(*(within - places).T).argmin()]
            assert StateSpace.hover_at(state, x, y).cell is not None  # which would answer here
            assert told_at(v, "path", x, y) == ["path"] and state.axis == axis
        drag(v, y, x, x + 20)  # a drag that begins there turns the box as anywhere else
        assert not state.turning and state.angle == pytest.approx((-68, 25))


def test_a_name_under_the_pointer_is_bright_and_tells_what_a_click_shows(
    flight, labels, clock, monkeypatch
):
    now, tips = [100.0], []
    monkeypatch.setattr("viz.views.legends.perf_counter", lambda: now[0])
    monkeypatch.setattr(imgui, "set_tooltip", tips.append)
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        inks, write = {}, overlays._tick_label

        def record(draw, colors, text, x, y, share, ink):
            inks[text] = ink
            write(draw, colors, text, x, y, share, ink)

        monkeypatch.setattr(overlays, "_tick_label", record)

        def told(name):
            """The tooltip once the pointer rests on the name of an axis, which gets bright."""
            point(v, *center(view))
            assert set(inks.values()) == {v.palette.text}
            hover(v, name_of(v, labels, name))
            assert {axis for axis, ink in inks.items() if ink == v.palette.bright} == {name}
            tips.clear()
            for _ in range(7):  # it rests, however often the picture is drawn meanwhile
                now[0] += 0.1
                v.figure.canvas.draw()
            return {*tips}

        assert told("x") == {"Click to see z against y"}
        assert told("y") == {"Click to see z against x"}
        assert told("z") == {"Click to see y against x"}
        click(v, name_of(v, labels, "z"))
        assert turned(v, state, clock) == ABOVE
        assert told("z") == {"Click to turn back"}


def test_what_comes_while_the_box_turns_by_itself(flight, labels, clock):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        at_once(view)
        point(v, *center(view))
        state.zoom(2)
        held = state.low, state.high
        double_click(v, name_of(v, labels, "z"))  # out of habit
        assert state.turning
        assert turned(v, state, clock) == ABOVE
        np.testing.assert_array_equal((state.low, state.high), held)
        assert v.time == 50
        drag(v, *center(view)[::-1], held=("Shift",))  # a press alone moves nothing
        v.refit("path")
        assert not state.cuts
        drag(v, *center(view)[::-1], held=("Shift",))
        assert not state.cuts
        for interrupt in (
            lambda: drag(v, *center(view)[::-1], center(view)[0] + 50),
            lambda: v.set_state_space("path", "x", "y", "z", angle=(10, 20)),
        ):
            click(v, name_of(v, labels, "z"))
            assert state.turning
            interrupt()
            assert not state.turning
            draw(v)
        assert state.angle == (10, 20)


@pytest.mark.parametrize("start, side", [(170, 1), (-170, 1), (10, -1), (89, -1), (91, 1)])
def test_the_box_turns_the_short_way_around(flight, clock, start, side):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z", angle=(start, 25))
        draw(v)
        state = v.panels[0].state
        state.look_along(1)
        seen = [start, *(azimuth for azimuth, _ in turn_on(v, state, clock))]
        steps = (np.diff(seen) + 180) % 360 - 180
        assert len(steps) > 5 and (side * steps >= 0).all()
        assert steps.sum() == pytest.approx(side * (side * (-90 - start) % 360))
        assert state.angle == FRONT


def test_a_click_with_an_unsteady_hand_does_not_turn_the_box(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z", angle=ABOVE)
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        at_once(view)
        x, y = state.on_screen(state.data.xy[[60]])[0].round()
        time = state.hover_at(x + 3, y + 3).time
        sweep(v, (x, y), (x + 4, y - 4), (x + 3, y + 3))
        release(v, x + 3, y + 3)
        assert state.angle == ABOVE and v.time == time != 50
        # A real one turns by all of its way, and ends even if another window has the release.
        sweep(v, (x, y), (x + 4, y), (x + 20, y))
        point(v, x + 50, y)
        assert state.angle == pytest.approx((-98, 90))


def test_a_swipe_sideways_does_not_zoom_a_box(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        at_once(view)
        x, y = center(view)
        for dx in (300, -300):
            send(v, "wheel", x=x, y=y, dx=dx, dy=0)
            assert not state.cuts
        send(v, "wheel", x=x, y=y, dx=300, dy=-300)
        assert state.cuts


def test_a_zoom_beside_the_path_holds_its_closest_sample(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        left, top, width, height = view.subplot.viewport.rect
        whole, path = (state.low, state.high), state.data.xy
        for spot in np.random.default_rng(0).random((40, 2)) * (width, height) + (left, top):
            before = state.on_screen(path)
            away = np.hypot(*(before - spot).T)
            state.zoom(16, spot)
            assert 0 < state._holds(path).sum() < len(path) / 2
            stays = np.hypot(*(state.on_screen(path) - before).T) < 1e-6
            assert away[stays].min() <= away.min() + 2  # of two as close it is the one in front
            state.zoom(1 / 16, spot)
            np.testing.assert_array_equal((state.low, state.high), whole)


def test_a_zoom_on_the_marker_holds_the_current_point(crossing):
    path = viz.Path(
        crossing, "x", "y", "z", reference=crossing.time_support, angle=(-89.8, 0.2)
    )
    with open_viewer({"path": path}, center=15, span=30) as v:
        draw(v)
        state = v.panels[0].state
        front, behind = crossing.d[[5]], crossing.d[[16]]  # 5 and 25 s
        for time, held, lost in ((5, front, behind), (25, behind, front)):
            v.seek(time)
            draw(v)
            for spot in state.on_screen(np.r_[front, behind]):  # both are under the marker
                state.zoom(8, spot)
                assert state._holds(held) and not state._holds(lost)
                v.refit("path")
                draw(v)


def test_far_from_a_short_trail_a_zoom_holds_what_lies_around_it(flight):
    path = viz.Path(flight, "x", "y", "z", reference=flight.time_support, trail=1)
    with open_viewer({"path": path}, center=50, span=30) as v:
        draw(v)
        state = v.panels[0].state
        now, after, far = state.on_screen(flight.d[[500, 502, 540]])
        assert 14 < math.dist(now, after) < 70 < math.dist(now, far)
        # The other sample is closer than the trail here, but hardly.
        for spot, held in ((now + 0.6 * (after - now), [True, False]), (far, [False, True])):
            state.zoom(8, spot)
            assert state._holds(flight.d[[500, 540]]).tolist() == held
            v.refit("path")
            draw(v)


def test_a_zoom_out_and_a_move_end_at_the_whole_path(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        whole, (x, y) = (state.low, state.high), center(view)
        state.zoom(0.5, (x, y))
        assert not state.cuts
        np.testing.assert_array_equal((state.low, state.high), whole)
        for angle in ((-60, 25), (100, -30)):
            state.look(*angle)
            state.zoom(5, (x, y))
            size = state.high - state.low
            for dx, dy in ((9999, 0), (20, 0), (0, 9999), (-9999, 9999), (30, -20), (0, -9999)):
                state.move(dx, dy)
                assert (state.low >= whole[0]).all() and (state.high <= whole[1]).all()
                assert state.cuts and state.high - state.low == pytest.approx(size)
            for _ in range(9):  # around a corner of the view
                state.zoom(0.7, (x + 200, y - 150))
                assert (state.low >= whole[0]).all() and (state.high <= whole[1]).all()
            assert not state.cuts
            np.testing.assert_array_equal((state.low, state.high), whole)


def test_a_drag_with_the_right_button_zooms_a_path_flat_or_not(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        for columns in ("xy", "xyz"):
            v.set_state_space("path", *columns)
            draw(v)
            view, (x, y) = v.panels[0], center(v.panels[0])
            at_once(view)
            before = view.state.on_screen(view.state.data.xy)
            send(v, "pointer_down", x=x, y=y, button=2, buttons=(2,))
            send(v, "pointer_move", x=x, y=y - 100, button=2, buttons=(2,))
            send(v, "pointer_up", x=x, y=y - 100, button=2, buttons=())
            found, held = view.state.on_screen(view.state.data.xy), (x, y)
            if columns == "xyz":  # it holds what is closest to where the drag began
                held = before[np.hypot(*(found - before).T).argmin()]
                away = np.hypot(*(before - (x, y)).T)
                assert 9 < math.dist(held, (x, y)) < away.min() + 2
            np.testing.assert_allclose(found - held, 2**0.5 * (before - held), atol=1e-6)


def test_a_zoom_ends_where_the_samples_are_no_finer(flight):
    with open_viewer({"path": flight}, center=50, span=30, guides="axes") as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        whole = state.low, state.high
        most = 3 * len(drawn(state.grid))
        for factor, steps in ((2, 40), (0.5, 60), (None, 1)):
            for _ in range(steps):
                if factor:
                    state.zoom(factor, center(view))
                else:
                    v.refit("path")
            # Between two frames too, a grid never has more lines than usual.
            assert len(drawn(state.grid)) < most
            draw(v)
            assert max(state.high - state.low) > 1e-5 and inside(state, corners(state))
            assert 0 < len(drawn(state.grid)) < most
        np.testing.assert_allclose((state.low, state.high), whole)


@pytest.mark.parametrize("held", [(), ("Shift",)], ids=["turn", "move"])
def test_a_motion_that_still_runs_ends_with_the_path(flight, held):
    with open_viewer({"path": flight, "z": flight["z"]}, center=50, span=30) as v:
        view = v.views["path"]
        for change in (
            lambda: v.set_traces("path"),
            lambda: v.set_state_space("path", "x", "y"),
            lambda: v.set_state_space("path", "z", "x", "y"),
        ):
            v.set_state_space("path", "x", "y", "z")
            draw(v)
            view.subplot.controller.damping = 1000  # it glides for minutes, at any frame rate
            # On a fast computer two rounds are a double-click, and its fit ends the motion.
            imgui.get_io().mouse_double_click_time = 0
            x, y = center(view)
            view.state.zoom(4)
            low, angle = view.state.low, view.state.angle
            drag(v, y, x, x + 90, held=held)
            assert view.subplot.controller._actions
            assert bool(held) == (view.state.low != low).any() == (view.state.angle == angle)
            change()
            draw(v)
            found = view.subplot.camera.get_state()
            draw(v)
            again = view.subplot.camera.get_state()
            assert all(
                np.array_equal(found[key], again[key]) for key in ("position", "rotation")
            )
            if view.state is not None and len(view.state.reader.columns) == 3:
                assert view.state.angle == (-60, 25)
            else:
                assert found["rotation"].tolist() == [0, 0, 0, 1]


def test_what_was_zoomed_at_stays_in_the_box_however_far_it_turns(crossing):
    with open_viewer({"path": crossing}, center=15, span=30) as v:
        v.set_state_space("path", "x", "y", "z", angle=(-75, 5))
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        at_once(view)
        near, far = crossing.d[[6]], crossing.d[[17]]  # at opposite walls
        ((x, y),) = state.on_screen(near)
        for _ in range(4):
            send(v, "wheel", x=x, y=y, dx=0, dy=-1000)
        np.testing.assert_allclose(state.on_screen(near), [(x, y)], atol=1e-3)
        assert state.high - state.low == pytest.approx([2 / 16] * 3)
        for angle in ((-90, 0), (-150, 25), (60, -40), (-90, 90)):
            v.set_state_space("path", "x", "y", "z", angle=angle)
            draw(v)
            assert inside(state, near) and inside(state, corners(state))
            assert (state.low <= near[0]).all() and (near[0] <= state.high).all()
        assert state.high[1] < far[0, 1]


def test_outside_of_a_zoomed_box_only_a_thin_line_goes_on(crossing):
    path = viz.Path(crossing, "x", "y", "z", reference=crossing.time_support, angle=(-60, 40))
    with open_viewer({"path": path}, center=15, span=31) as v:
        v.set_color("path", "#ff4000")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        up = np.linspace(-1, 1, 81)
        lines = np.r_[np.c_[up, 0 * up - 1, up], np.c_[up, 0 * up + 1, -up]]
        high = lines[:, 2] > -0.9  # further down the path covers its shadow
        assert state.beyond.colors not in (state.reference.colors, state.box.colors)
        # Two colors that nothing else has here.
        state.beyond.colors, state.reference.colors = "#00ff40", "#0040ff"
        for factor, count in ((1, 162), (3, 27)):
            state.zoom(factor, state.on_screen([[0, -1, 0]])[0])
            draw(v)
            held = ((lines >= state.low) & (lines <= state.high)).all(axis=1)
            assert held.sum() == count
            image = picture(view)
            floor = np.c_[lines[:, :2], np.full(len(lines), state.low[2])]
            seen = np.array([inside(state, line[None]) for line in lines])
            # A shadow needs something in the box that casts it, wherever it falls.
            for points, graphic, some, there in (
                (lines, state.graphic, seen, held),
                (lines, state.beyond, seen, ~held),
                (floor, state.shadow, high, held),
            ):
                color = np.reshape(graphic.colors, (-1, 4))[0]
                off = [ink(image, spot, color) for spot in state.on_screen(points[some])]
                np.testing.assert_array_equal(np.array(off) < 30, there[some])
            # The gap between the two flights is no line anywhere.
            between = state.on_screen(np.linspace(crossing.d[10], crossing.d[11], 9)[1:-1])
            green = np.reshape(state.beyond.colors, (-1, 4))[0]
            assert min(ink(image, spot, green) for spot in between) > 30
            assert state.beyond.visible == state.cuts
        # In the box there is none, which a path that one can see through would show.
        state.graphic.visible = state.samples.visible = False
        image = picture(view)
        assert min(ink(image, spot, green) for spot in state.on_screen(lines[held])) > 30
        state.graphic.visible = state.samples.visible = True
        # The pointer only finds the three samples that are left.
        found = [state.hover_at(*spot).time for spot in state.on_screen(crossing.d)]
        assert found[4:7] == [4, 5, 6] and {*found} == {None, 4, 5, 6}
        # The current point is a small dot where it is outside, and nothing falls from it.
        for time, size in ((3, 7), (5, 13)):
            v.seek(time)
            draw(v)
            assert (state.marker.sizes, state.stem.visible) == (size, size == 13)
            spot = state.on_screen([state.current[1:]])[0]
            assert ink(picture(view), spot, np.divide(rgb(view.colors.accent), 255)) < 9
        # What lies around a short trail ends at the walls. The marker covers one of the three.
        around = crossing.time_support
        v.set_state_space("path", "x", "y", "z", trail=0, reference=around, angle=(-60, 40))
        draw(v)
        image, blue = picture(view), np.reshape(state.reference.colors, (-1, 4))[0]
        off = [ink(image, spot, blue) for spot in state.on_screen(crossing.d)]
        assert state._holds(crossing.d).sum() == 3
        assert np.flatnonzero(np.array(off) < 60).tolist() == [4, 6]


def test_the_walls_cut_the_spikes_of_a_unit(flight):
    units = nap.TsGroup({3: nap.Ts([46, 48, 55]), 8: nap.Ts([50])})
    with open_viewer({"path": flight, "units": units}, center=50, span=20) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        drag(v, *place(v, "units", 53, 0.25)[::-1])
        draw(v)
        view, state = v.views["path"], v.views["path"].state
        spikes, color = drawn(state.spikes), np.reshape(state.spikes.colors, (-1, 4))[0]
        for factor, held in ((1, [True] * 3), (3, [True, False, False])):
            state.zoom(factor, state.on_screen(spikes[:1])[0])
            draw(v)
            assert state._holds(spikes).tolist() == held and inside(state, spikes[:2])
            image = picture(view)
            off = [ink(image, spot, color) for spot in state.on_screen(spikes[:2])]
            assert [distance < 30 for distance in off] == held[:2]


@pytest.mark.parametrize("width", [1, 5])
@pytest.mark.parametrize("angle", [(-60, 25), (20, 5), ABOVE])
def test_what_runs_along_a_wall_keeps_its_width_when_the_walls_cut(width, angle):
    # Along two edges of the ceiling, so that the shadow runs along two of the floor.
    side = np.linspace(-1, 1, 11)
    places = np.r_[
        np.c_[side, 0 * side - 1, 0 * side + 1], np.c_[0 * side + 1, side, 0 * side + 1]
    ]
    frame = nap.TsdFrame(np.r_[:22, 90], np.r_[places, [[-1, 1, -1]]], columns=["x", "y", "z"])
    path = viz.Path(frame, "x", "y", "z", reference=frame.time_support, angle=angle)
    with open_viewer({"path": path}, center=11, span=30, theme="light") as v:
        v.set_color("path", "#ff4000")
        draw(v)
        view, state, found = v.panels[0], v.panels[0].state, []
        state.shadow.colors = "#0040ff"
        for low in (-1, -0.8):  # the floor comes up, and the other walls stay where they are
            v.set_marks("path", width=1)
            state._choose(np.array([-1, -1, low]), np.ones(3))
            v.set_marks("path", width=width)  # the walls make room for it at once
            assert state.cuts == (low > -1)
            draw(v)
            image = picture(view)
            for color, height in (("#ff4000", 1), ("#0040ff", low)):
                path = state.on_screen(np.c_[places[:, :2], np.full(22, height)])
                length = np.hypot(*np.diff(path, axis=0).T).sum()
                found.append((abs(image - rgb(color)).max(axis=2) < 60).sum() / length)
        assert found[0] > 1.2 * width  # pixels of ink for each one along the path
        np.testing.assert_allclose(found[2:], found[:2], rtol=0.05, atol=0.03)


def test_what_lies_in_front_covers_the_rest_and_takes_the_pointer(crossing):
    which = nap.Tsd(
        crossing.t, (crossing.t > 15).astype(float), time_support=crossing.time_support
    )
    objects = {"path": crossing, "which": which}
    with open_viewer(objects, center=15, span=31) as v:
        v.seek(10)
        for angle, code in ((FRONT, 0), (BEHIND, 1)):
            v.set_state_space("path", "x", "y", "z", angle=angle)
            v.set_color("path", by="which")
            draw(v)
            view = v.views["path"]
            x, y = center(view)
            image = np.asarray(v.figure.canvas.draw())[int(y), int(x), :3]
            np.testing.assert_allclose(
                image, 255 * view.paint.at(np.array([code]))[0, :3], atol=2
            )
            found = view.state.hover_at(x, y)
            assert found.time == (5, 25)[code] and found.cell == (0, (-1, 1)[code], 0)
            # A pixel beside it, the pointer is right on the sample behind, which it covers.
            v.set_state_space("path", "x", "y", "z", angle=(angle[0] + 0.1, 0))
            draw(v)
            front, behind = view.state.on_screen([(0, (-1, 1)[k], 0) for k in (code, 1 - code)])
            assert 0.5 < np.hypot(*(front - behind)) < 2
            assert view.state.hover_at(*behind).time == (5, 25)[code]


def test_the_shadow_lies_on_the_floor_and_only_shows_from_above(crossing):
    with open_viewer({"path": crossing}, center=15, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        v.seek(3)
        draw(v)
        state = v.panels[0].state
        path = state.data.xy
        floor = np.c_[path[:, :2], np.full(len(path), -1)]
        # It has the vertices of the path, which only another transform lays on the floor.
        assert state.shadow.world_object.geometry is state.graphic.world_object.geometry
        for azimuth, elevation in ((-60, 25), (10, 3), (170, 60), (-90, 90)):
            v.set_state_space("path", "x", "y", "z", angle=(azimuth, elevation))
            draw(v)
            found = lies(state, state.shadow, path)
            np.testing.assert_allclose(found, state.on_screen(floor), atol=1e-3)
        np.testing.assert_allclose(drawn(state.stem), [[-0.4, -1, -0.4], [-0.4, -1, -1]])
        assert state.shadow.visible and state.stem.visible
        for elevation, seen in ((-20, False), (0, False), (90, True)):
            v.set_state_space("path", "x", "y", "z", angle=(0, elevation))
            draw(v)
            assert (state.shadow.visible, state.stem.visible) == (seen, seen)
        v.seek(15)  # in the gap
        draw(v)
        assert state.shadow.visible and not state.stem.visible


@pytest.mark.parametrize("trail", [None, 0])
def test_the_box_makes_room_for_what_leaves_it_or_later_if_it_is_zoomed(trail):
    t = np.arange(0, 40, 0.5)
    frame = nap.TsdFrame(t, np.c_[np.cos(t), np.sin(t), 5 - 0.3 * t], columns=["x", "y", "z"])
    with open_viewer({"path": frame}, center=2, span=4) as v:
        v.set_state_space("path", "x", "y", "z", trail=trail)
        draw(v)
        state = v.panels[0].state
        first = lowest = state.low[2]
        highest = state.high[2]

        def shown():
            return np.array([state.current[1:]]) if trail == 0 else state.data.xy

        for time in (6, 30, 12):  # lower and lower, then up again
            v.seek(time)
            draw(v)
            lowest = min(lowest, shown()[:, 2].min())
            assert (shown() >= state.low).all() and (shown() <= state.high).all()
            assert drawn(state.stem)[1, 2] == pytest.approx(state.low[2])
            assert inside(state, corners(state))
            np.testing.assert_allclose(
                np.nanmin(drawn(state.box), axis=0), state.low, rtol=1e-6
            )
        # As if the fit had seen it, and no more.
        assert (state.low[2], state.high[2]) == (lowest, highest) and lowest < first - 5
        v.refit("path")
        draw(v)
        assert state.high[2] < 5 - 0.3 * 9.9 and inside(state, corners(state))
        at_once(v.panels[0])
        x, y = center(v.panels[0])
        send(v, "wheel", x=x, y=y, dx=0, dy=-1000)
        held = state.low, state.high
        for time in (30, 12):
            v.seek(time)
            draw(v)
            np.testing.assert_array_equal((state.low, state.high), held)
        send(v, "wheel", x=x, y=y, dx=0, dy=9000)
        assert state.low[2] < 5 - 0.3 * 29 and state.high[2] > 5 - 0.3 * 13  # both are in it
        v.seek(2)
        draw(v)
        assert (shown() >= state.low).all() and (shown() <= state.high).all()


@pytest.mark.parametrize("zoom", [1, 3])
def test_the_shadow_is_exact_also_with_heights_far_from_zero(flight, zoom):
    far = nap.TsdFrame(flight.t, flight.d + (0, 0, 1e4), columns=["x", "y", "z"])
    with open_viewer({"path": viz.Path(far, "x", "y", "z")}, center=50, span=30) as v:
        draw(v)
        state = v.panels[0].state
        state.zoom(zoom)
        # The graphics card multiplies numbers of 32 bits.
        samples = state.data.xy
        drawn = np.float32(samples - state.origin)
        matrix = np.float32(state.shadow.world_object.world.matrix)
        fallen = drawn @ matrix[:3, :3].T + matrix[:3, 3]
        floor = np.c_[samples[:, :2], np.full(len(samples), state.low[2])]
        right, up, _ = state._directions
        off = (fallen - (floor - state._middle) * state.scale) @ np.c_[right, up]
        assert abs(off).max() < 1.5 * state._pixel


def test_a_side_that_no_zoom_has_cut_still_makes_room():
    t = np.arange(0, 80, 0.1)
    frame = nap.TsdFrame(t, np.c_[np.cos(t), np.sin(t), 5 - 0.3 * t], columns=["x", "y", "z"])
    with open_viewer({"path": frame}, center=5, span=10) as v:
        v.set_state_space("path", "x", "y", "z", angle=ABOVE)
        draw(v)
        state = v.panels[0].state
        state.zoom(3, state.on_screen([state.current[1:]])[0])
        low, high = state.low, state.high
        assert state.cuts and high[2] == 5
        v.seek(30)
        draw(v)
        # From above nobody would see why a wall cuts what lies deeper now.
        x, y, z = state.data.xy.T
        aside = (x > low[0]) & (x < high[0]) & (y > low[1]) & (y < high[1])
        assert 0 < aside.sum() < len(aside)
        np.testing.assert_array_equal(state._holds(state.data.xy), aside)
        assert (state.low[2], state.high[2]) == (z.min(), 5)
        np.testing.assert_array_equal((state.low[:2], state.high[:2]), (low[:2], high[:2]))
        state.look(-60, 25)
        for zooms, time in ((False, 45), (True, 60)):
            if zooms:
                state.zoom(1.5)  # from this angle it cuts the height as well
            held = state.low, state.high
            v.seek(time)
            draw(v)
            assert state.whole[0][2] < held[0][2]
            low = held[0] if zooms else (*held[0][:2], state.whole[0][2])
            np.testing.assert_array_equal((state.low, state.high), (low, held[1]))


def test_a_column_that_only_changes_later_then_has_its_room():
    t = np.arange(0, 100, 0.5)
    frame = nap.TsdFrame(t, np.c_[np.cos(t), np.sin(t), t // 50], columns=["x", "y", "lap"])
    with open_viewer({"path": frame}, center=20, span=20) as v:
        v.set_state_space("path", "x", "y", "lap")
        draw(v)
        state = v.panels[0].state
        state.zoom(4, center(v.panels[0]))
        v.seek(50)
        draw(v)
        # A zoom could not choose a part of what was all the same.
        assert (state.low[2], state.high[2], state.cuts) == (0, 1, True)
        laps = {lap for *_, lap in state.data.xy[state._holds(state.data.xy)].tolist()}
        assert laps == {0, 1}
        state.zoom(1 / 8)
        assert (state.low[2], state.high[2], state.cuts) == (0, 1, False)
        assert state._holds(state.data.xy).all()


def test_a_point_that_rests_at_a_wall_is_in_the_box():
    # -0.7 is less and 1e-12 is more than its own 32-bit copy, in which it is drawn.
    t = np.arange(0, 60, 0.1)
    height = np.clip(-np.sin(t / 2), -0.7, 1e-12)
    frame = nap.TsdFrame(
        t, np.c_[np.cos(t / 9), np.sin(t / 9), height], columns=["x", "y", "z"]
    )
    path = viz.Path(frame, "x", "y", "z", reference=frame.time_support, angle=ABOVE)
    with open_viewer({"path": path}, center=3, span=8) as v:
        draw(v)
        state = v.panels[0].state
        state.zoom(1.5, state.on_screen([state.current[1:]])[0])
        state.look(-60, 25)
        for time, value, wall in ((3.1, -0.7, state.low[2]), (7, 1e-12, state.high[2])):
            v.seek(time)
            draw(v)
            assert (state.current[3], wall, state.cuts) == (value, value, True)
            assert state.marker.sizes == 13 and state.stem.visible
        # At an end of the whole the box ends exactly there, also so close to zero.
        for _ in range(8):
            state.zoom(1.3)
            for down, end in ((1e4, 1), (-1e4, 0)):
                state.move(0, down)
                assert (state.low[2], state.high[2])[end] == state.whole[end][2]


def test_a_zoom_at_a_point_on_the_floor_or_the_ceiling_keeps_it_in_the_box():
    # 0.01 is more and 1.1 is less than its own 32-bit copy, where the path is drawn.
    t = np.arange(0, 60, 0.1)
    height = np.clip(0.5 - np.sin(t / 2), 0.01, 1.1)
    places = np.c_[np.cos(t / 9), np.sin(t / 9), height]
    path = viz.Path(nap.TsdFrame(t, places, columns=["x", "y", "z"]), "x", "y", "z")
    with open_viewer({"path": path}, center=8, span=16) as v:
        draw(v)
        state = v.panels[0].state
        for time, value in ((3, 0.01), (9, 1.1)):
            v.seek(time)
            v.refit("path")
            draw(v)
            assert state.current[3] == value and value in np.round(
                (state.low[2], state.high[2]), 6
            )
            for _ in range(8):
                state.zoom(1.4, state.on_screen([state.current[1:]])[0])
                assert state.cuts and state._holds(state.current[1:])


@pytest.mark.parametrize("seed", range(4))
def test_the_box_is_a_part_of_the_whole_after_any_order_of_gestures(flight, seed):
    random = np.random.default_rng(seed)
    with open_viewer({"path": flight}, center=50, span=8) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        left, top, width, height = view.subplot.viewport.rect
        seen, parts = state.data.xy, 0
        for step in range(80):
            act = random.choice(
                ["closer", "closer", "back", "move", "turn", "along", "seek", "fit"]
            )
            spot = (left, top) + random.uniform(0.1, 0.9, 2) * (width, height)
            if act == "closer":
                state.zoom(2 ** random.uniform(0, 2), spot)
            elif act == "back":
                state.zoom(2 ** -random.uniform(0, 2), spot)
            elif act == "move":
                state.move(*random.uniform(-150, 150, 2))
            elif act == "turn":
                state.look(*random.uniform((-180, -90), (180, 90)))
            elif act == "along":
                state.look(*[(0, 0), FRONT, ABOVE][random.integers(3)])
            else:
                v.refit("path") if act == "fit" else v.seek(random.uniform(5, 95))
                draw(v)
                # The whole is what the last fit saw and what came since.
                seen = np.r_[seen[: 0 if act == "fit" else None], state.data.xy]
            said = f"{act} in step {step}"
            low, high = seen.min(axis=0), seen.max(axis=0)
            np.testing.assert_allclose(state.whole, (low, high), atol=1e-6, err_msg=said)
            assert (state.low > low - 1e-6).all() and (state.high < high + 1e-6).all(), said
            part = bool((state.high - state.low < (high - low) * (1 - 1e-5)).any())
            assert state.cuts == part, said
            assert part or state._holds(state.data.xy).all(), said
            parts += part
        assert 20 < parts < 75  # it was both a part and the whole for long
        state.zoom(1e-9, spot)
        assert not state.cuts
        np.testing.assert_array_equal((state.low, state.high), state.whole)


def test_the_box_makes_room_for_spikes_beyond_a_short_trail():
    t = np.arange(0, 40, 0.5)
    frame = nap.TsdFrame(t, np.c_[t, np.sin(t), 0 * t + 0.3], columns=["x", "y", "z"])
    units = nap.TsGroup({1: nap.Ts([12, 24, 27])})
    with open_viewer({"path": frame, "units": units}, center=5, span=10) as v:
        v.set_state_space("path", "x", "y", "z", trail=1)
        draw(v)
        state = v.views["path"].state
        assert state.high[0] == 10  # the path of the whole window, which the first fit holds
        v.seek(22)
        draw(v)
        assert state.high[0] == 22
        drag(v, *place(v, "units", 24, 0.5)[::-1])
        v.seek(22)
        draw(v)
        spikes = drawn(state.spikes)
        assert spikes[:, 0].tolist() == [24, 27] and state.high[0] == 27
        assert inside(state, spikes)
        assert state.low[2] == state.high[2] == 0.3  # and none for rounding


def test_the_box_only_has_the_edges_behind_the_path(flight):
    with open_viewer({"path": flight}, center=50, span=100) as v:
        for angle in ((-60, 25), (120, 25), (45, -30), (200, 80)):
            v.set_state_space("path", "x", "y", "z", angle=angle)
            draw(v)
            state = v.panels[0].state
            lines = drawn(state.box).reshape(9, 3, 3)
            assert np.isnan(lines[:, 2]).all()
            azimuth, elevation = np.radians(angle)
            viewer = [np.cos(azimuth), np.sin(azimuth), np.sin(elevation)]
            nearest = np.where(np.array(viewer) > 0, state.high, state.low)
            assert not np.isclose(lines, nearest).all(axis=2).any()  # no edge meets there


@pytest.mark.parametrize(
    "values",
    [
        [[1e3, 2, 3]] * 3,
        [[0.3, 0.7, 1.1]] * 3,  # no such number is the same in 32 bits
        [[0, 0, 5], [1, 0, 5], [1, 1, 5]],
        [[0, 0, 0.3], [1, 0, 0.3], [1, 1, 0.3]],
        [[0, 0, 0], [0, 0, 1], [0, 0, 2]],
        [[1, 1, 1], [np.nan, 0, 0], [2, 2, 2]],
    ],
    ids=["one place", "one place in decimals", "flat", "flat in decimals", "upright", "gap"],
)
def test_a_box_without_all_of_its_sides_still_shows_the_path(values):
    frame = nap.TsdFrame(np.arange(3), np.array(values, float))
    with open_viewer({"path": frame}, center=1, span=2) as v:
        for angle in (None, ABOVE, FRONT):
            for equal_aspect in (True, False):
                v.set_state_space("path", 0, 1, 2, angle=angle, equal_aspect=equal_aspect)
                draw(v)
                state = v.panels[0].state
                assert state.graphic.visible and state.marker.visible
                assert inside(state, frame.d[[0, 2]]) and inside(state, corners(state))
                # What does not change has no side, and without any side there is a cube.
                ranges = np.ptp(frame.d[[0, 2]], axis=0)
                sides = ranges if ranges.any() else [1, 1, 1]
                np.testing.assert_allclose(state.high - state.low, sides)


def test_an_empty_window_waits_for_the_first_samples_to_fit(flight):
    late = flight.restrict(nap.IntervalSet(50, 100))
    with open_viewer({"path": late, "clock": flight["x"]}, center=10, span=4) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        state = v.views["path"].state
        assert not any(
            graphic.visible for graphic in state.graphics if graphic is not state.box
        )
        v.seek(70)
        draw(v)
        assert state.graphic.visible and inside(state, state.data.xy)
        np.testing.assert_allclose(state.high, np.nanmax(state.data.xy, axis=0), rtol=1e-6)


def test_the_inspector_adds_a_third_axis_swaps_it_and_takes_it_away(flight, widgets):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        inspect(v, widgets, "path")
        menu(v, widgets, "Path")
        view = v.panels[0]
        assert view.state.reader.columns == ("x", "y") and "turn" not in widgets
        menu(v, widgets, "Z")
        # The list has no x or y, for which there is nothing to swap. Only the rows above do.
        assert max(widgets["x"][1].y, widgets["y"][1].y) < widgets["Z"][0].y < widgets["z"][0].y
        menu(v, widgets, "z")
        assert view.state.reader.columns == ("x", "y", "z")
        menu(v, widgets, "Z", "x")
        assert view.state.reader.columns == ("z", "y", "x")
        enter(v, widgets, "turn", "30")
        enter(v, widgets, "tilt", "200")
        assert view.state.angle == (30, 90)
        menu(v, widgets, "Traces")
        assert view.state is None and view.subplot.controller.solid is None
        assert view.subplot.camera.local.rotation.tolist() == [0, 0, 0, 1]
        menu(v, widgets, "Path")
        assert view.state.reader.columns == ("z", "y", "x") and view.state.angle == (30, 90)
        menu(v, widgets, "Z", "None")
        menu(v, widgets, "Traces")
        menu(v, widgets, "Path")
        assert view.state.reader.columns == ("z", "y")
        menu(v, widgets, "Z", "x")
        assert view.state.reader.columns == ("z", "y", "x") and view.state.angle == (30, 90)
        double_click(v, widgets["tilt"])
        assert view.state.angle == (-60, 25) and view.state.options["angle"] is None
        menu(v, widgets, "Z", "None")
        assert view.state.reader.columns == ("z", "y") and view.subplot.controller.solid is None


def test_a_knob_turns_the_box_without_moving_or_zooming_it(flight, widgets):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        inspect(v, widgets, "path")
        view = v.panels[0]
        at_once(view)
        x, y = center(view)
        send(v, "wheel", x=x, y=y, dx=0, dy=-500)
        held = view.state.low, view.state.high
        (left, top), (right, bottom) = widgets["turn"]
        x, y = (left + right) / 2, (top + bottom) / 2
        drag(v, y, x, x + 20, x + 60)
        assert view.state.angle == pytest.approx((-30, 25))
        np.testing.assert_array_equal((view.state.low, view.state.high), held)
        assert view.state.cuts


def test_axes_have_names_under_the_pointer_and_a_scale_on_demand(flight, labels):
    path = viz.Path(flight, "x", "y", "z", unit="m")
    with open_viewer({"path": path}, center=50, span=100) as v:
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        left, top, width, height = view.subplot.viewport.rect

        def written():
            labels.clear()
            v.figure.canvas.draw()
            assert all(left < x < left + width and top < y < top + height for _, x, y in labels)
            return [text for text, *_ in labels]

        assert written() == []
        point(v, left + 40, top + 80)
        assert written() == ["x", "y", "z"]
        point(v, left + width + 5, top + height + 5)
        v.guides = "bars"
        assert written() == ["x", "y", "z"]
        v.guides = "axes"
        names, numbers = written()[:3], labels[3:]
        assert names == ["x (m)", "y (m)", "z (m)"]
        # Each number stands beside the place of its value on the edge of the box.
        edge = np.array([[float(text), state.low[1], state.low[2]] for text, *_ in numbers])
        away = np.hypot(*(state.on_screen(edge) - [place for _, *place in numbers]).T)
        scale = edge[away < 26, 0]
        assert len(scale) > 2 and np.diff(scale) == pytest.approx(scale[1] - scale[0])
        assert scale[-1] - scale[0] > 0.6 * (state.high - state.low)[0]
        v.set_state_space("path", "x", "y", "z", angle=ABOVE)
        draw(v)
        assert [text for text in written() if "m" in text] == ["x (m)", "y (m)", "z (m)"]
        # The last one points at the viewer. It is named where the other two begin.
        place = next(place for text, *place in labels if text == "z (m)")
        begin = state.on_screen([[state.low[0], state.low[1], 0]])[0]
        assert place[0] < begin[0] and place[1] > begin[1] and math.dist(place, begin) < 40


def test_the_walls_have_a_grid_at_the_numbers_which_no_turn_changes(flight, labels):
    path = viz.Path(1.1 * flight, "x", "y", "z", reference=flight.time_support)
    with open_viewer({"path": path}, center=50, span=100) as v:
        draw(v)
        state = v.panels[0].state
        assert not state.grid.visible
        v.guides = "axes"
        draw(v)
        steps = state.steps
        assert steps == (1, 1, 0.5)  # cubes, unless a short side then has no scale
        for angle in ((-60, 25), (30, 70), (-90, 90), (0, 0), (130, -20)):
            v.set_state_space("path", "x", "y", "z", reference=flight.time_support, angle=angle)
            labels.clear()
            draw(v)
            # Where one side fills the plot there is room for more lines.
            straight = angle in ((-90, 90), (0, 0))
            assert state.steps == steps or straight and max(state.steps) <= 1
            assert state.grid.visible
            lines, (back, front) = drawn(state.grid).reshape(-1, 4, 3)[:, :3], state._sides
            for axis, step in enumerate(state.steps):
                # At each step a line goes from edge to edge over the two walls behind.
                mine = lines[np.ptp(lines[..., axis], axis=1) == 0]
                others = [i for i in range(3) if i != axis]
                np.testing.assert_allclose(mine[:, 1, others], len(mine) * [back[others]], 1e-6)
                ends = np.sort(mine[:, [0, 2]][..., others], axis=1)
                walls = np.sort([[back[i], front[i]] for i in others]).T
                np.testing.assert_allclose(ends, len(mine) * [walls], 1e-6)
                # None is left out, but right beside a wall, where it would look like an edge.
                low, high, shown = state.low[axis], state.high[axis], mine[:, 0, axis]
                at = np.arange(np.ceil(low / step), high / step) * step
                left_out = [q for q in at if not np.isclose(q, shown, atol=1e-5).any()]
                assert len(shown) + len(left_out) == len(at) >= 2
                assert all(min(q - low, high - q) < 0.06 * (high - low) for q in left_out)
        state.zoom(4)
        draw(v)
        assert all(new < old for new, old in zip(state.steps, steps))
        v.guides = "bars"
        draw(v)
        assert not state.grid.visible


def test_every_number_belongs_to_a_line_after_any_change_of_the_view(flight, labels):
    path = viz.Path(1.37 * flight, "x", "y", "z", reference=flight.time_support)
    with open_viewer({"path": path}, center=50, span=100, guides="axes") as v:
        draw(v)
        state, seen = v.panels[0].state, set()
        for change in (
            lambda: None,
            lambda: v.figure.canvas.set_logical_size(250, 230),
            lambda: v.figure.canvas.set_logical_size(1300, 700),
            lambda: (setattr(v, "guides", "bars"), draw(v), setattr(v, "guides", "axes")),
            lambda: state.zoom(3.3),
            lambda: state.move(37, -21),
            lambda: state.look(20, 50),
            lambda: v.refit("path"),
        ):
            change()
            draw(v)
            labels.clear()
            v.figure.canvas.draw()
            lines = drawn(state.grid).reshape(-1, 4, 3)[:, :3]
            seen.add(state.steps)
            ends, out = state.on_screen(lines[:, [0, 2]].reshape(-1, 3)), []
            for text, *spot in labels:
                if text in "xyz":
                    continue
                # Its tick leads to an end of the line, or to the wall which is a line itself.
                near = np.argsort(np.hypot(*(ends - spot).T))[:2] // 2
                here = [lines[i, 0, np.ptp(lines[i], axis=0) == 0] for i in near]
                if not any(np.isclose(value, float(text), atol=1e-5).any() for value in here):
                    out.append(float(text))
            walls = np.r_[state.low, state.high]
            assert all(abs(walls - value).min() < 0.06 * (1 / state.scale[0]) for value in out)
            assert len(labels) - 3 - len(out) >= 4
        assert len(seen) > 1


@pytest.mark.parametrize("low, high", [(0.1, 0.9), (0.55, 0.95), (-0.95, -0.15)])
@pytest.mark.parametrize("size", [(700, 560), (470, 470)])
def test_a_low_axis_has_a_number_too(labels, low, high, size):
    t = np.arange(1000) / 10
    height = low + (high - low) * (1 + np.sin(t)) / 2
    frame = nap.TsdFrame(t, np.c_[2 * np.cos(t / 3), np.sin(t / 3), height], columns=[*"xyz"])
    with open_viewer({"path": frame}, center=50, span=100, guides="axes") as v:
        v.figure.canvas.set_logical_size(*size)
        v.set_state_space("path", "x", "y", "z")
        labels.clear()
        draw(v)
        state = v.panels[0].state
        step = state.steps[2]
        numbers = {float(tick_label(value, step)) for value in multiples(step, low, high)}
        assert 0 < step < 1 and numbers & {
            float(text) for text, *_ in labels if text not in "xyz"
        }
        # A side without a round number has its name alone.
        state.steps = *state.steps[:2], 10
        labels.clear()
        v.figure.canvas.draw()
        assert v._fault is None and "z" in {text for text, *_ in labels}


def test_a_window_without_samples_has_no_box_to_name(crossing, labels):
    with open_viewer({"path": crossing}, center=15, span=4, guides="axes") as v:
        v.set_state_space("path", "x", "y", "z")
        labels.clear()
        draw(v)
        point(v, *center(v.panels[0]))
        assert labels == [] and v.panels[0].state._names == {}
        v.seek(20)
        draw(v)
        assert {"x", "y", "z"} <= {text for text, *_ in labels}


@pytest.mark.parametrize("guides", ["bars", "axes"])
def test_each_name_stands_at_its_own_axis(flight, monkeypatch, guides):
    given, original = [], overlays.box_axes

    def record(draw, panel, edges, *args):
        edges = list(edges)
        given[:] = [ends for _, _, ends, _ in edges]
        return original(draw, panel, edges, *args)

    def away(place, ends):
        (a, b), place = ends, np.array(place)
        share = np.clip((place - a) @ (b - a) / max(1, (b - a) @ (b - a)), 0, 1)
        return math.dist(place, a + share * (b - a))

    monkeypatch.setattr(overlays, "box_axes", record)
    path = viz.Path(flight, "x", "y", "z", unit="m", reference=flight.time_support)
    with open_viewer({"path": path}, center=50, span=30, guides=guides) as v:
        for size in ((460, 420), (900, 500)):
            v.figure.canvas.set_logical_size(*size)
            draw(v)
            state = v.panels[0].state
            # At -92, 2 and 88 degrees two edges are almost one line.
            around = *range(-170, 180, 40), -92, 2, 88
            for angle in product(around, (-65, -25, 8, 25, 50, 75)):
                state.look(*angle)
                v.figure.canvas.draw()
                assert len(state._names) == 3
                path = state.on_screen(flight.d)
                for axis, rectangle in state._names.items():
                    place = np.mean(rectangle, axis=0)
                    # No name covers the path. A pointer finds it from a little further away.
                    inside = abs(path - place) < np.ptp(rectangle, axis=0) / 2 - (3, 5)
                    assert not inside.all(axis=1).any(), (size, angle, axis)
                    if math.dist(*given[axis]) > 60 and (
                        guides == "bars" or angle[0] % 40 == 30
                    ):
                        own, *others = [away(place, given[(axis + i) % 3]) for i in range(3)]
                        assert own < min(others), (size, angle, axis)


@pytest.mark.parametrize("guides", ["bars", "axes"])
@pytest.mark.parametrize(
    "names, sizes",
    [
        (["horizontal (cm)", "depth of head (cm)", "vertical (cm)"], [(260, 220), (300, 300)]),
        ([f"Principal component {i}" for i in (1, 2, 3)], [(380, 350), (440, 400)]),
    ],
)
def test_long_names_keep_to_their_axes_in_a_straight_view(flight, names, sizes, guides):
    path = viz.Path(nap.TsdFrame(flight.t, flight.d, columns=names), *names)
    with open_viewer({"path": path}, center=50, span=100, guides=guides) as v:
        for size in sizes:
            v.figure.canvas.set_logical_size(*size)
            draw(v)
            state = v.panels[0].state
            for angle, across, up in (((0, 0), 1, 2), (FRONT, 0, 2), (ABOVE, 0, 1)):
                state.look(*angle)
                draw(v)
                x, y = state.on_screen(corners(state)).T
                place = np.mean(state._names[across], axis=0)
                assert abs(place[0] - x.mean()) < 2 and place[1] > y.max(), (size, angle)
                assert np.min(state._names[up], axis=0)[0] < x.min(), (size, angle)
                # The one that points at the viewer is not where the upright one has its name.
                place = np.mean(state._names[3 - across - up], axis=0)
                assert place[0] > x.mean() or place[1] > y.max(), (size, angle)


def test_columns_without_a_name_do_not_look_like_values(flight, labels):
    frame = nap.TsdFrame(flight.t, flight.d)
    with open_viewer({"path": frame}, center=50, span=100, guides="axes") as v:
        v.set_state_space("path", 0, 1, 2)
        labels.clear()
        draw(v)
        texts = [text for text, *_ in labels]
        assert texts[:3] == ["column 0", "column 1", "column 2"]
        assert len([float(text) for text in texts[3:]]) > 5
        hover(v, name_of(v, labels, "column 2"))
        assert v.panels[0].state.tip == "Click to see column 1 against column 0"


@pytest.mark.parametrize(
    "step, texts", [(0.5, ["-1", "0", "1"]), (0.25, ["-0.5", "0.0", "0.5"])]
)
def test_numbers_are_as_short_as_those_on_show_allow(monkeypatch, step, texts):
    # There is room for every second line, and only the others need one more digit.
    size = SimpleNamespace(x=20, y=12)
    monkeypatch.setattr(overlays.imgui, "calc_text_size", lambda text: size)
    values, found, _ = overlays._numbered(step, -2.4 * step, 2.4 * step, 30, np.array([1, 0]))
    assert found == texts and values.tolist() == [float(text) for text in texts]


@pytest.mark.parametrize("size", [(380, 330), (240, 230), (900, 260)])
def test_the_texts_around_a_box_never_cover_each_other(flight, monkeypatch, size):
    plates, original = [], overlays._tick_label

    def record(draw, colors, text, x, y, *args):
        half = imgui.calc_text_size(overlays.typeset(text)) / 2
        plates.append((text, (x, y), (half.x + 3, half.y + 1)))
        original(draw, colors, text, x, y, *args)

    monkeypatch.setattr(overlays, "_tick_label", record)
    names = ["left_wrist_x", "left_wrist_y", "left_wrist_z"]
    frame = nap.TsdFrame(flight.t, 1000 * flight.d, columns=names)
    with open_viewer({"path": viz.Path(frame, *names, unit="mm")}, center=50, span=100) as v:
        v.figure.canvas.set_logical_size(*size)
        v.guides = "axes"
        for angle in product((-90, -60, 0, 30, 135), (-50, 0, 25, 60, 90)):
            v.set_state_space("path", *names, angle=angle)
            draw(v)
            plates.clear()
            v.figure.canvas.draw()
            texts, places, half = zip(*plates)
            places, half = np.array(places), np.array(half)
            left, top, width, height = v.panels[0].subplot.viewport.rect
            assert (places - half >= (left, top)).all()
            assert (places + half <= (left + width, top + height)).all()
            apart = (abs(places[:, None] - places) >= half[:, None] + half).any(axis=2)
            assert apart[~np.eye(len(places), dtype=bool)].all()
            if min(size) > 250:
                assert sorted(text[:-5] for text in texts if "mm" in text) == names


@pytest.mark.parametrize("azimuth", [-90, 0, 90, 180])
def test_axes_keep_apart_from_straight_ahead(flight, labels, azimuth):
    with open_viewer({"path": flight}, center=50, span=100, guides="bars") as v:
        v.set_state_space("path", "x", "y", "z", angle=(azimuth, 25))
        draw(v)
        state = v.panels[0].state
        labels.clear()
        v.figure.canvas.draw()
        places = {text: np.array(place) for text, *place in labels}
        x, _ = state.on_screen(corners(state)).T
        # One axis is named at the left, and the one that points away at the right.
        assert abs(places["z"][0] - x.min()) < 20
        beside, away = ("y", "x") if azimuth in (-90, 90) else ("x", "y")
        assert abs(places[beside][0] - x.max()) < 20
        assert min(np.hypot(*(places[beside] - places[k])) for k in ("z", away)) > 15


def test_code_brings_the_columns_and_the_angle_back(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "z", "x", "y", equal_aspect=False)
        draw(v)
        assert v.code() == 'viewer.set_state_space("path", "z", "x", "y", equal_aspect=False)'
        at_once(v.panels[0])
        x, y = center(v.panels[0])
        sweep(v, (x, y), (x + 33, y + 21))
        release(v, x + 33, y + 21)
        code = v.code()
        assert "angle=(-73.2, 33.4)" in code
        with open_viewer({"path": flight}, center=50, span=30) as other:
            exec(code, {"viewer": other, "nap": nap})
            draw(other)
            point(v, *center(v.panels[0]))
            point(other, *center(other.panels[0]))
            one, two = (np.asarray(q.figure.canvas.draw()).astype(int) for q in (v, other))
            assert abs(one - two).max() == 0 and other.code() == code


def test_a_path_beside_its_data_takes_a_third_column_and_an_angle(flight):
    path = viz.Path(flight, "x", "y", "z", trail=5, angle=(10, 40))
    with open_viewer({"path": path}, center=50, span=30) as v:
        draw(v)
        state = v.panels[0].state
        assert state.reader.columns == ("x", "y", "z") and state.angle == (10, 40)
        assert state.reader.trail == 5 and not v.code()


def test_a_wrong_axis_or_angle_leaves_the_path_as_it_is(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z", angle=(5, 6))
        draw(v)
        before = v.panels[0].state
        for z, angle, problem in (
            ("x", None, "three different columns"),
            ("w", None, "Unknown column"),
            ("z", (0, 91), "elevation from -90 to 90"),
            ("z", (np.nan, 0), "elevation from -90 to 90"),
            ("z", (1, 2, 3), "elevation from -90 to 90"),
            (None, (0, 0), "three columns"),
        ):
            with pytest.raises(ValueError, match=problem):
                v.set_state_space("path", "x", "y", z, angle=angle)
        assert v.panels[0].state is before and before.angle == (5, 6)
        assert before.reader.columns == ("x", "y", "z")


def test_the_theme_and_the_spikes_of_a_unit_reach_the_box(flight):
    units = nap.TsGroup({3: nap.Ts([46, 48, 55]), 8: nap.Ts([50])})
    with open_viewer({"path": flight, "units": units}, center=50, span=20) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        state = v.views["path"].state
        x, y = place(v, "units", 53, v.views["units"].row_center(0))
        drag(v, y, x)
        draw(v)
        expected = flight.get_slice(46, 46).start, flight.get_slice(48, 48).start
        spikes = drawn(state.spikes)
        np.testing.assert_allclose(spikes[:2], flight.d[list(expected)], atol=1e-6)
        assert len(spikes) == 3
        image = np.asarray(v.figure.canvas.draw())
        for px, py in state.on_screen(spikes).astype(int):  # above the path, even from behind
            assert image[py, px, :3].tolist() == rgb(v.palette.bright) or (
                image[py, px, :3].tolist() == [round(255 * c) for c in state.spikes.colors[:3]]
            )
        angle, box = state.angle, state.box
        for theme in ("light", "dark"):
            v.theme = theme
            draw(v)
            assert state.angle == angle and state.box is box
            ink, line, shadow = (
                [round(255 * c) for c in tuple(graphic.colors)[:3]]
                for graphic in (box, state.stem, state.shadow)
            )
            assert ink == rgb(v.palette.divider) and line == rgb(v.palette.muted)
            # The shadow is quieter than a mark and apart from the path behind the trail.
            quiet, behind = rgb(v.palette.muted), rgb(v.palette.path)
            assert min(quiet, behind) < shadow < max(quiet, behind)


def test_a_flat_path_and_two_in_3d_of_one_frame_keep_apart(flight):
    units = nap.TsGroup({3: nap.Ts([46, 48, 55]), 8: nap.Ts([50])})
    columns = {"flat": "xy", "deep": "xyz", "turned": "zxy"}
    objects = {name: flight for name in columns} | {"units": units}
    with open_viewer(objects, center=50, span=20) as v:
        for name, axes in columns.items():
            v.set_state_space(name, *axes, reference=flight.time_support)
        draw(v)
        x, y = place(v, "units", 53, v.views["units"].row_center(0))
        drag(v, y, x)
        draw(v)
        at_once(v.views["deep"])
        x, y = center(v.views["deep"])
        drag(v, y, x, x + 25)
        fired = [flight.get_slice(t, t).start for t in (46, 48, 55)]
        for name, axes in columns.items():
            state = v.views[name].state
            order = ["xyz".index(axis) for axis in axes]
            np.testing.assert_allclose(state.data.xy[0], flight.d[400, order], rtol=1e-6)
            assert state.cloud.xy.shape == (1000, len(axes))
            assert state.current[1:] == pytest.approx(
                v.views["flat"].track.source.d[530, order]
            )
            spikes = drawn(state.spikes)[:, : len(axes)]
            np.testing.assert_allclose(spikes, flight.d[fired][:, order], atol=1e-6)
        assert v.views["deep"].state.angle == pytest.approx((-70, 25))
        assert v.views["turned"].state.angle == (-60, 25)  # each view turns alone


def test_alt_and_the_wheel_leave_the_camera_of_any_path_flat(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        for columns in (("x", "y"), ("x", "y", "z")):
            v.set_state_space("path", *columns)
            draw(v)
            at_once(v.panels[0])
            x, y = center(v.panels[0])
            point(v, x, y)
            send(v, "wheel", x=x, y=y, dx=0, dy=-500, modifiers=("Alt",))
            v.figure.canvas.draw()  # the camera follows an event in the next frame
            assert v.panels[0].subplot.camera.fov == 0


def test_find_tells_how_to_turn_a_path_only_while_one_can_turn(flight):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        for columns, count in ((("x", "y"), 0), (("x", "y", "z"), 2)):
            v.set_state_space("path", *columns)
            assert sum("3D" in " ".join(line) for line in gestures(v)) == count


def test_find_looks_along_an_axis_of_a_path_on_show(flight, clock):
    with open_viewer({"path": flight, "z": flight["z"]}, center=50, span=30) as v:
        find = v.controls.find

        def found(text):
            find.open()
            find._search(text)
            items = {item.text: item.choose for item in find._items if item.choose}
            find.close()
            return items

        assert not found("look along")
        v.set_state_space("path", "y", "z", "x")
        draw(v)
        state = v.views["path"].state
        assert [*found("look along")] == [f"Look along {name} of path" for name in "yzx"]
        found("along x")["Look along x of path"]()
        assert turned(v, state, clock) == ABOVE and v.focused.name == "path"
        assert [*found("path back")] == ["Turn path back"]
        found("path back")["Turn path back"]()
        assert turned(v, state, clock) == (-60, 25)
        v.hide("path")
        draw(v)
        assert not found("look along")


@pytest.mark.parametrize("axis, angle", [(0, (0, 0)), (1, BEHIND), (2, ABOVE), (2, (20, 90))])
def test_a_zoom_along_an_axis_cuts_nothing_in_front_or_behind(crossing, axis, angle):
    # The two opposite walls of the flights are in front and behind.
    order, names = [[1, 0, 2], [0, 1, 2], [0, 2, 1]][axis], ["x", "y", "z"]
    flights = nap.TsdFrame(
        crossing.t, crossing.d[:, order], columns=names, time_support=crossing.time_support
    )
    with open_viewer({"path": flights}, center=15, span=31, guides="axes") as v:
        v.set_state_space("path", *names, angle=angle)
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        others = [i for i in range(3) if i != axis]
        low, high, steps = state.low, state.high, np.array(state.steps)
        spot = state.on_screen([[0, 0, 0]])[0]  # both cross here
        for _ in range(3):
            state.zoom(2, spot)
            draw(v)
        assert (state.low[axis], state.high[axis]) == (low[axis], high[axis])
        assert (state.high - state.low)[others] == pytest.approx((high - low)[others] / 8)
        # A flat path would show the same: whatever is in the frame, however deep.
        kept = flights.d[state._holds(flights.d)]
        assert sorted(kept[:, axis]) == [-1, 1] and not kept[:, others].any()
        # It still fills the plot, with about as many lines.
        room = np.array(view.subplot.viewport.rect[2:]) * state._share
        assert 0.85 < max(np.ptp(state.on_screen(corners(state)), axis=0) / room) < 1
        now = np.array(state.steps)
        assert (1 / 16 <= now[others] / steps[others]).all()
        assert (now[others] / steps[others] <= 1 / 4).all()
        state.zoom(1 / 8, spot)
        np.testing.assert_allclose((state.low, state.high), (low, high), atol=1e-9)
        state.look(-60, 25)
        state.zoom(2)  # from any other angle a zoom takes all three
        assert state.high - state.low == pytest.approx((high - low) / 2)
        state.look(*angle)
        state.zoom(4)
        state.look(-60, 25)
        for factor, long, short in ((2, 4, 8), (3, 12, 12), (2, 24, 24)):  # the long side first
            state.zoom(factor, spot)
            found = (high - low) / (state.high - state.low)
            assert found[axis] == pytest.approx(long) and found[others] == pytest.approx(short)
            assert ((state.low >= low) & (state.high <= high)).all()
        state.zoom(12)
        state.look(*angle)
        state.zoom(1 / 999)  # and out it gives all three back
        np.testing.assert_array_equal((state.low, state.high), (low, high))


@pytest.mark.parametrize("angle", [(0, 0), FRONT, ABOVE])
def test_a_zoom_along_an_axis_holds_the_place_under_the_pointer(flight, angle):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z", angle=angle)
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        left, top, width, height = view.subplot.viewport.rect
        places = (left, top) + np.array([*product((0.3, 0.5, 0.7), repeat=2)]) * (width, height)
        before = state.on_screen(state.data.xy)
        # As far from the samples as a place in the box can be.
        aside = [np.hypot(*(before - spot).T).min() for spot in places]
        spot = places[np.argmax(aside)]
        assert max(aside) > 40
        state.zoom(2, spot)
        draw(v)
        after = state.on_screen(state.data.xy)
        np.testing.assert_allclose(after - spot, 2 * (before - spot), atol=1e-3)
        # Beside the box it holds the closest place in it, and nothing new comes in.
        for corner in ((left, top), (left + width, top + height)):
            low, high = state.low, state.high
            state.zoom(1.5, corner)
            assert (state.low >= low - 1e-9).all() and (state.high <= high + 1e-9).all()


def test_the_box_keeps_its_size_in_a_turn_and_fills_the_plot_in_a_straight_view(flight):
    with open_viewer({"path": flight}, center=50, span=100) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        for elevation in (-70, 25, 60):
            sizes = set()
            for azimuth in range(-180, 180, 15):
                state.look(azimuth, elevation)
                sizes.add(round(state.view["width"], 9))
            assert len(sizes) == 1
        room = np.array(view.subplot.viewport.rect[2:]) * state._share
        for angle in ((0, 0), FRONT, ABOVE, BEHIND, (180, -90)):
            state.look(*angle)
            draw(v)
            box = np.ptp(state.on_screen(corners(state)), axis=0)
            assert 0.85 < max(box / room) < 1  # what is left takes the names and the numbers
            for i, degrees in product(
                (0, 1), (-9, -4, 0.01, 4, 9)
            ):  # nor does it leave it on the way there
                near = list(angle)
                near[i] += degrees
                state.look(*near)
                draw(v)
                assert inside(state, corners(state))
