"""Paths of three columns: the box, the angle, and what lies in front of what."""

from itertools import product

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    double_click,
    drag,
    draw,
    enter,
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


def drawn(graphic):
    """The vertices of a graphic that are on screen."""
    return graphic.data.value[: graphic.data.buffer.draw_range[1]]


def center(view):
    left, top, width, height = view.subplot.viewport.rect
    return left + width / 2, top + height / 2


def corners(state):
    return np.array(list(product(*zip(state.low, state.high))))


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
        assert (sides == sides[0]).all() != equal_aspect


def test_a_tilt_keeps_the_box_in_view_after_the_window_got_another_size(flight):
    with open_viewer({"path": flight}, center=50, span=100) as v:
        v.set_state_space("path", "x", "y", "z", angle=FRONT)
        v.figure.canvas.set_logical_size(700, 900)
        draw(v)
        state = v.panels[0].state
        v.figure.canvas.set_logical_size(1200, 420)
        draw(v)
        v.set_state_space("path", "x", "y", "z", angle=ABOVE)
        draw(v)
        assert inside(state, corners(state))


def test_a_drag_turns_shift_moves_and_the_wheel_zooms_at_the_pointer(flight):
    with open_viewer({"path": flight, "z": flight["z"]}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        draw(v)
        view, state = v.views["path"], v.views["path"].state
        camera, some = view.subplot.camera, flight.d[:3]
        at_once(view)
        x, y = center(view)
        drag(v, y, x, x + 50, x + 100)
        assert state.angle == pytest.approx((-100, 25))
        before = state.on_screen(some)
        drag(v, y, x, x + 40, held=("Shift",))
        np.testing.assert_allclose(state.on_screen(some) - before, [[40, 0]] * 3, atol=1e-6)
        assert state.angle == pytest.approx((-100, 25))
        assert v.range is None  # which it measures in a time plot
        width, (spot,) = camera.width, state.on_screen(some[:1])
        send(v, "wheel", x=spot[0], y=spot[1], dx=0, dy=-900)
        assert camera.width == pytest.approx(width * 2**-0.9)
        np.testing.assert_allclose(state.on_screen(some[:1])[0], spot, atol=1e-6)
        assert (v.center, v.span) == (50, 30)
        double_click(v, [(x, y + 200)] * 2)  # where no sample is
        assert camera.width == pytest.approx(width) and state.angle == pytest.approx((-100, 25))
        left, top, *_ = view.subplot.viewport.rect
        drag(v, top + 14, left + 14, left + 18)  # the name moves the view instead
        assert state.angle == pytest.approx((-100, 25))


@pytest.mark.parametrize("columns", ["xy", "xyz"])
def test_a_drag_with_the_right_button_zooms_a_path(flight, columns):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", *columns)
        draw(v)
        view = v.panels[0]
        at_once(view)
        width, (x, y) = view.subplot.camera.width, center(view)
        send(v, "pointer_down", x=x, y=y, button=2, buttons=(2,))
        send(v, "pointer_move", x=x, y=y - 100, button=2, buttons=(2,))
        send(v, "pointer_up", x=x, y=y - 100, button=2, buttons=())
        assert view.subplot.camera.width < 0.8 * width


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
            x, y = center(view)
            drag(v, y, x, x + 90, held=held)
            assert view.subplot.controller._actions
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


def test_a_turn_goes_around_what_was_zoomed_at(crossing):
    with open_viewer({"path": crossing}, center=15, span=30) as v:
        v.set_state_space("path", "x", "y", "z", angle=FRONT)
        draw(v)
        view, state = v.panels[0], v.panels[0].state
        at_once(view)
        near = crossing.d[[6]]  # half a side of the box in front of its middle
        ((x, y),) = state.on_screen(near)
        for _ in range(4):
            send(v, "wheel", x=x, y=y, dx=0, dy=-1000)
        np.testing.assert_allclose(state.on_screen(near), [(x, y)], atol=1e-3)
        middle, height = center(view)
        drag(v, height, middle, middle + 60)
        assert state.angle[0] == pytest.approx(-114)
        assert np.hypot(*(state.on_screen(near)[0] - (x, y))) < 10
        assert not inside(state, crossing.d[[17]])  # as far behind the middle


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
        shadow, path = drawn(state.shadow), drawn(state.graphic)
        assert (shadow[~np.isnan(shadow[:, 0]), 2] == -1).all()
        np.testing.assert_array_equal(shadow[:, :2], path[:, :2])
        assert np.isnan(shadow).all(axis=1).sum() == 1  # the gap between both flights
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
def test_the_box_grows_with_a_path_that_leaves_it_and_the_camera_holds(trail):
    t = np.arange(0, 40, 0.5)
    frame = nap.TsdFrame(t, np.c_[np.cos(t), np.sin(t), 5 - 0.3 * t], columns=["x", "y", "z"])
    with open_viewer({"path": frame}, center=2, span=4) as v:
        v.set_state_space("path", "x", "y", "z", trail=trail)
        draw(v)
        state = v.panels[0].state
        camera, first = state.subplot.camera.get_state(), state.low[2]
        some = state.on_screen(frame.d[:4])
        for time in (6, 30, 12):  # lower and lower, then up again
            v.seek(time)
            draw(v)
            path = np.array([state.current[1:]]) if trail == 0 else state.data.xy
            assert (path >= state.low - 1e-6).all() and (path <= state.high + 1e-6).all()
            assert drawn(state.stem)[1, 2] == pytest.approx(state.low[2])
            assert trail == 0 or (drawn(state.shadow)[:, 2] <= path[:, 2]).all()
            np.testing.assert_allclose(
                np.nanmin(drawn(state.box), axis=0), state.low, rtol=1e-6
            )
        assert state.low[2] < first - 5
        now = state.subplot.camera.get_state()
        assert all(np.array_equal(now[key], camera[key]) for key in camera)
        np.testing.assert_array_equal(state.on_screen(frame.d[:4]), some)
        v.refit("path")
        draw(v)
        assert state.high[2] < 5 - 0.3 * 9.9 and inside(state, corners(state))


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
        [[0, 0, 5], [1, 0, 5], [1, 1, 5]],
        [[0, 0, 0], [0, 0, 1], [0, 0, 2]],
        [[1, 1, 1], [np.nan, 0, 0], [2, 2, 2]],
    ],
    ids=["one place", "flat", "upright", "with a gap"],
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
        double_click(v, widgets["tilt"])
        assert view.state.angle == (-60, 25) and view.state.options["angle"] is None
        menu(v, widgets, "Z", "None")
        assert view.state.reader.columns == ("z", "y") and view.subplot.controller.solid is None


def test_a_knob_turns_the_box_without_moving_or_zooming_it(flight, widgets):
    with open_viewer({"path": flight}, center=50, span=30) as v:
        v.set_state_space("path", "x", "y", "z")
        inspect(v, widgets, "path")
        view = v.panels[0]
        camera = view.subplot.camera
        at_once(view)
        x, y = center(view)
        send(v, "wheel", x=x, y=y, dx=0, dy=-500)
        size, position = (camera.width, camera.height), camera.local.position.tolist()
        (left, top), (right, bottom) = widgets["turn"]
        x, y = (left + right) / 2, (top + bottom) / 2
        drag(v, y, x, x + 20, x + 60)
        assert view.state.angle == pytest.approx((-30, 25))
        assert (camera.width, camera.height) == size
        assert camera.local.position.tolist() == pytest.approx(position)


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
        assert [text for text in written() if "m" in text] == ["x (m)", "y (m)"]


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
            if min(size) > 250:  # only an axis that points at the viewer has no name
                state = v.panels[0].state
                sides = state.low + np.diag(state.high - state.low)
                lengths = np.hypot(*(state.on_screen(sides) - state.on_screen([state.low])).T)
                expected = [f"{name} (mm)" for name, px in zip(names, lengths) if px >= 24]
                assert [text for text in texts if "mm" in text] == expected


@pytest.mark.parametrize("azimuth", [-90, 0, 90, 180])
def test_axes_keep_apart_from_straight_ahead(flight, labels, azimuth):
    with open_viewer({"path": flight}, center=50, span=100, guides="bars") as v:
        v.set_state_space("path", "x", "y", "z", angle=(azimuth, 25))
        draw(v)
        state = v.panels[0].state
        labels.clear()
        v.figure.canvas.draw()
        places = {text: np.array(place) for text, *place in labels}
        x, y = state.on_screen(corners(state)).T
        # One axis is named at the top left, and the one that points away at the right.
        assert np.hypot(*(places["z"] - (x.min(), y.min()))) < 20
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
        for columns, count in ((("x", "y"), 0), (("x", "y", "z"), 1)):
            v.set_state_space("path", *columns)
            assert sum("3D" in gesture for gesture, _ in gestures(v)) == count
