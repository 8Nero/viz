"""Spatial cameras, shared-clock selections and view changes."""

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

from tests._offscreen import (
    corner_menu,
    double_click,
    drag,
    draw,
    enter,
    inspect,
    menu,
    middle,
    open_viewer,
    pending_read,
    place,
    point,
    refresh,
    rgb,
    send,
    shade,
    strike,
    write,
)
from viz.data.adapters import StateReader
from viz.style import overlays
from viz.style.theme import rgba

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def features():
    t = np.arange(11)
    return nap.TsdFrame(
        t=t,
        d=np.column_stack((t, t**2, -t)),
        columns=["first", "second", "third"],
        metadata={"rank": [2, 0, 1]},
    )


@pytest.fixture
def spiral():
    """A path whose x is the time, in 100 s at 10 Hz."""
    t = np.arange(1000) / 10
    return nap.TsdFrame(t=t, d=np.column_stack((t, np.sin(t))), columns=["x", "y"])


def colors(state):
    """The color of every vertex on screen."""
    return state.graphic.colors.value[: len(state.data.xy)]


def test_switching_preserves_time_trace_settings_and_band_placement(features):
    with open_viewer(
        {"a": features, "b": features, "epochs": nap.IntervalSet(1, 8)}, center=3.5, span=4
    ) as v:
        a, b, _ = v.panels
        v.sort_by("a", "rank")
        v.set_color("a", by="rank", cmap="phase", limits=(0, 2))
        v.set_scale("a", "independent")
        draw(v)
        traces = a.graphic
        assert a.state is None and shade(a).visible
        v.set_state_space("a", "third", "first")
        draw(v)
        assert v.time_panels[0] is b and shade(b).visible and shade(a) is None
        assert b.primary.data is not a.state.data
        assert not traces.visible and a.subplot.camera.maintain_aspect
        assert a.state.current == (3, -3, 3)
        assert not a.state.reference.visible
        assert a.subplot.viewport.rect[0] < b.subplot.viewport.rect[0]
        with pytest.raises(ValueError, match="time view"):
            v.add_layer("a", source="epochs")
        with pytest.raises(ValueError, match="column"):
            v.set_state_space("a", 0, "third")
        v.set_traces("a")
        draw(v)
        assert a.graphic is traces and traces.visible and shade(a).visible
        assert not a.subplot.controller.enabled and not a.subplot.camera.maintain_aspect
        assert list(a.labels) == ["second", "third", "first"]
        assert a.scale.independent and a.primary.paint.by == "rank"
        assert a.primary.paint.limits == (0, 2)
        assert a.primary.data is b.primary.data and len(a.subplot.graphics) == 3
        assert (v.center, v.span) == (3.5, 4)


def test_playback_across_a_support_gap_and_independent_axis_fit(monkeypatch):
    now = 0.0
    monkeypatch.setattr("viz.clock.perf_counter", lambda: now)
    frame = nap.TsdFrame(
        t=[0, 1, 6, 7],
        d=[[0, 90], [1000, 91], [2000, 92], [3000, 93]],
        time_support=nap.IntervalSet([0, 5], [2, 8]),
    )
    with open_viewer(
        {"features": frame, "epochs": nap.IntervalSet(1, 7)}, center=1, span=2
    ) as v:
        panel, epochs = v.panels
        v.set_state_space("features", 0, 1, reference=frame.time_support, equal_aspect=False)
        draw(v)
        assert epochs.visible and shade(panel) is None
        area = panel.subplot
        ranges = area.x_range, area.y_range
        _, _, width, height = panel.subplot.viewport.rect
        room = (height - 68) / height / ((width - 68) / width)  # beside the name line
        assert np.ptp(ranges[0]) / np.ptp(ranges[1]) == pytest.approx(1000 * room)
        v.play()
        for now, point in ((2, None), (4.5, None), (5, (6, 2000, 92))):
            draw(v)
            assert v.time == now + 1 and panel.state.current == point
            assert panel.state.marker.visible == (point is not None)
            assert (area.x_range, area.y_range) == ranges
        area.camera.local.x += 50
        v.reset()
        draw(v)
        assert not v.playing and (area.x_range, area.y_range) == ranges
        v.set_traces("features")
        draw(v)
        assert epochs.visible and shade(panel).visible


def test_the_inspector_restores_a_path_and_the_menu_fits_just_its_camera(features, widgets):
    with open_viewer({"path": features}, center=5, span=4) as v:
        panel = v.panels[0]
        ref = nap.IntervalSet(1, 7)
        v.set_state_space(
            "path", "first", "third", reference=ref, trail=1.5, equal_aspect=False
        )
        v.center = 6
        inspect(v, widgets, "path")
        menu(v, widgets, "Traces")
        v.set_columns("path", ["second"])
        menu(v, widgets, "Path")
        reader = panel.state.reader
        assert reader.columns == ("first", "third")
        assert reader.trail == 1.5 and reader.reference is ref
        camera = panel.subplot.camera
        assert not camera.maintain_aspect
        fitted = camera.local.x
        camera.local.x += 10
        corner_menu(v, widgets, panel, "Fit to the data")
        assert camera.local.x == pytest.approx(fitted)
        assert (v.center, v.span) == (6, 4)
        menu(v, widgets, "Image")
        assert list(panel.labels) == ["second"]
        v.set_state_space("path", "second", "first")
        draw(v)
        reader = panel.state.reader
        assert reader.columns == ("second", "first")
        assert reader.trail is None and reader.reference is None and camera.maintain_aspect


def test_export_has_equal_aspect_no_bridge_or_time_cursor_and_a_marker():
    support = nap.IntervalSet([0, 6], [2, 8])
    frame = nap.TsdFrame(
        t=[0, 2, 6, 8], d=[[-4, -4], [-2, -2], [2, 2], [4, 4]], time_support=support
    )
    with open_viewer({"xy": frame}, center=4, span=8, guides="bars") as v:
        v.set_state_space("xy", 0, 1)
        draw(v)
        panel = v.views["xy"]
        state = panel.state
        area = panel.subplot
        _, _, w, h = area.viewport.rect
        assert np.ptp(area.x_range) / w == pytest.approx(np.ptp(area.y_range) / h)
        assert not state.marker.visible and not v.time_panels
        surface = rgb(v.palette.surface)
        for image in (v.figure.export_numpy(), v.figure.canvas.draw()):
            middle = np.asarray(image)[int(h / 2) - 10 : int(h / 2) + 10, :, :3]
            assert np.all(middle == surface)
        ranges = area.x_range, area.y_range
        graphics = state.graphics
        v.seek(6.5, span=4)
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            assert ranges == (area.x_range, area.y_range)
            assert state.marker.visible and state.current == (6, 2, 2)
            assert state.graphics == graphics
            image = v.figure.export_numpy()[:, :, :3]
            for color in (v.palette.accent, v.palette.trace):
                assert np.any(np.all(image == rgb(color), axis=2))
        v.seek(5, span=0.01)
        draw(v)
        assert not any(g.visible for g in state.graphics)


def test_reference_and_window_reads_share_by_pair_and_skip_hidden(features, monkeypatch):
    calls = []
    read = StateReader._pairs

    def record(reader, rows):
        calls.append((rows.start, rows.stop))
        return read(reader, rows)

    monkeypatch.setattr(StateReader, "_pairs", record)
    with open_viewer({"one": features, "two": features}, center=2, span=2) as v:
        for name in v.views:
            v.set_state_space(name, "third", "second", reference=features.time_support)
        draw(v)
        one, two = [panel.state for panel in v.panels]
        assert one.data is two.data and one.cloud is two.cloud
        assert one.marker is not two.marker and one.reference is not two.reference
        assert sorted(calls) == [(0, 11), (1, 4), (2, 3)]  # the last one for the cursor
        cloud = one.cloud
        view = one.subplot.x_range, one.subplot.y_range
        calls.clear()
        v.hide("two")
        v.center = 6
        draw(v)
        assert calls == [(5, 8), (6, 7)] and one.cloud is cloud
        v.show("two")
        draw(v)
        assert one.data is two.data and one.cloud is two.cloud
        assert view == (one.subplot.x_range, one.subplot.y_range)
        v.hide("one")
        v.hide("two")
        v.center = 8
        draw(v)
        assert calls == [(5, 8), (6, 7)]
        v.show("two")
        draw(v)
        assert calls[2:] == [(7, 10), (8, 9)] and two.cloud is cloud
        assert two.current == (8, -8, 64)


def test_old_read_cannot_overwrite_a_new_coordinate_pair(features):
    with open_viewer({"path": features}, center=2, span=4) as v:
        v.set_state_space("path", "first", "second")
        draw(v)
        state = v.panels[0].state
        v.seek(4)
        with pending_read(v, state.reader):
            v.set_state_space("path", "second", "third")
            v.seek(7)
        v.figure.canvas.draw()
        assert not state.marker.visible and not state.graphic.visible
        draw(v)
        assert state.current == (7, 49, -7)
        assert len(v.loader.results) == 2  # the path and its point


def test_axes_and_spatial_gestures_leave_the_clock_alone(features, widgets):
    with open_viewer({"path": features, "events": nap.Ts(t=[1, 7])}, center=4.5, span=4) as v:
        panel = v.views["path"]
        inspect(v, widgets, "path")
        menu(v, widgets, "Path")
        state = panel.state
        assert state.reader.columns == ("first", "second")
        menu(v, widgets, "Y", "first")  # the column of the other axis swaps the two
        assert state.reader.columns == ("second", "first")
        menu(v, widgets, "Y", "second")
        menu(v, widgets, "X", "third")
        assert state.current == (4, -4, 16)
        camera = panel.subplot.camera
        menu(v, widgets, "equal")
        assert not camera.maintain_aspect
        x, width = camera.local.x, camera.width
        drag(v, 150, 300, 370)
        assert camera.local.x != x
        send(v, "wheel", x=370, y=150, dx=0, dy=-200)
        assert camera.width < width
        assert (v.center, v.span) == (4.5, 4)
        v.seek(8, span=2)
        draw(v)
        v.reset()
        draw(v)
        assert (v.center, v.span) == (4.5, 4)
        assert (camera.local.x, camera.width) == pytest.approx((x, width))
        assert not camera.maintain_aspect and state.reader.columns == ("third", "second")
        menu(v, widgets, "Traces")
        assert panel.state is None and panel.graphic.visible
        assert (v.center, v.span) == (4.5, 4)


def test_axis_lists_tell_apart_columns_that_look_the_same(widgets):
    names = [5, "x", "x", *range(6, 24), "5"]
    frame = nap.TsdFrame(t=[0, 1], d=np.arange(44).reshape(2, 22), columns=names)
    with open_viewer({"Path": frame}, center=0.5, span=1) as v:
        v.set_state_space("Path", 5, 6)
        v.figure.canvas.set_logical_size(380, 280)
        inspect(v, widgets, "Path")
        assert "5  ·  column 0" in widgets
        menu(v, widgets, "X")
        assert "x  ·  column 1" not in widgets  # no label stands for just this one
        write(v, "5")
        refresh(v, widgets)
        menu(v, widgets, "5  ·  column 21")
        state = v.panels[0].state
        assert state.reader.columns == ("5", 6)
        assert not v.controls.pickers.open
        menu(v, widgets, "Y")
        write(v, "column 21")
        refresh(v, widgets)
        menu(v, widgets, "5  ·  column 21")
        assert state.reader.indices == (3, 21)


def test_what_lies_behind_a_path_moves_the_camera_and_leaves_the_path(spiral, widgets):
    laps = nap.IntervalSet([10, 40], [12, 45])
    with open_viewer({"path": spiral, "laps": laps}, center=70, span=2) as v:
        v.set_state_space("path", "x", "y", equal_aspect=False)
        inspect(v, widgets, "path")
        state, area = v.views["path"].state, v.views["path"].subplot
        path, window = state.data, v._window
        assert not state.reference.visible and area.x_range[0] > 68
        for choice, count, first in (
            ("The whole recording", 1000, 0),
            ("What is in view now", 21, 69),
            ("laps", 21 + 51, 10),
        ):
            menu(v, widgets, "behind", choice)
            assert state.reference.visible and len(state.cloud.xy) == count
            assert first - 20 < area.x_range[0] < first and area.x_range[1] > 71
        assert state.reader.reference is laps and "laps" in widgets
        assert state.data is path and v._window == window
        menu(v, widgets, "behind", "Nothing")
        assert not state.reference.visible and area.x_range[0] > 68


def test_a_trail_is_dragged_typed_or_the_visible_window(spiral, widgets):
    with open_viewer({"path": spiral}, center=50, span=4) as v:
        v.set_state_space("path", "x", "y")
        inspect(v, widgets, "path")
        state, window = v.panels[0].state, v._window

        def times():
            return pytest.approx(state.data.xy[[0, -1], 0])

        assert (48, 52) == times()
        imgui.get_io().mouse_double_click_time = 0
        x, y = middle(widgets["trail"])
        drag(v, y, x, x + 20, x + 60)  # e times as long
        assert state.reader.trail == 11 and (39, 50) == times()
        enter(v, widgets, "trail", "2.5")
        assert state.reader.trail == 2.5 and (47.5, 50) == times()
        enter(v, widgets, "trail", "1e6")
        assert state.reader.trail == v.stop - v.start
        enter(v, widgets, "trail", "0")
        assert state.reader.trail == 0 and "none" in widgets
        assert not state.graphic.visible and state.marker.visible
        double_click(v, widgets["trail"])
        assert state.reader.trail is None and v._window == window
        v.span = 8
        draw(v)
        assert (46, 54) == times()


def test_a_trail_typed_as_long_as_the_window_no_longer_follows_it(spiral, widgets):
    with open_viewer({"path": spiral}, center=50, span=4) as v:
        v.set_state_space("path", "x", "y")
        inspect(v, widgets, "path")
        enter(v, widgets, "trail", "4")
        v.span = 8
        draw(v)
        assert v.panels[0].state.reader.trail == 4


def test_a_trail_of_nothing_can_be_dragged_out_again(spiral, widgets):
    with open_viewer({"path": spiral}, center=50, span=4) as v:
        v.set_state_space("path", "x", "y", trail=0)
        inspect(v, widgets, "path")
        x, y = middle(widgets["trail"])
        drag(v, y, x, x + 30, x + 90)
        assert v.panels[0].state.reader.trail > 0


@pytest.mark.parametrize("trail", [0, 0.1])
def test_the_point_of_a_short_trail_stays_in_sight(spiral, trail):
    with open_viewer({"path": spiral}, center=50, span=4) as v:
        v.set_state_space("path", "x", "y", trail=trail)
        state = v.panels[0].state
        for fit in range(2):
            draw(v)
            left, top, width, height = state.subplot.viewport.rect
            for t in 48.2, 50, 51.8:
                v.seek(t)
                draw(v)
                x, y = state.subplot.map_world_to_screen((*state.current[1:], 0))[:2]
                assert left < x < left + width and top < y < top + height
            v.seek(50)
            draw(v)
            v.refit("path")


def test_a_path_stays_on_screen_while_another_trail_loads(spiral):
    with open_viewer({"path": spiral}, center=50, span=4) as v:
        v.set_state_space("path", "x", "y")
        draw(v)
        state = v.panels[0].state
        v.set_state_space("path", "x", "y", trail=1)
        with pending_read(v, StateReader):
            assert state.graphic.visible and state.marker.visible
        draw(v)
        assert len(state.data.xy) == 11


def test_only_other_axes_or_references_move_the_camera(spiral, widgets):
    objects = {"path": spiral, "speed": nap.Tsd(t=spiral.t, d=spiral.t)}
    with open_viewer(objects, center=50, span=4) as v:
        v.set_state_space("path", "x", "y")
        inspect(v, widgets, "path")
        camera = v.views["path"].subplot.camera
        camera.local.x += 7
        moved = camera.local.x
        enter(v, widgets, "trail", "1")
        menu(v, widgets, "source", "Time")
        menu(v, widgets, "source", "speed")
        v.theme = "light"
        v.seek(20)
        draw(v)
        assert camera.local.x == moved
        menu(v, widgets, "X", "y")
        assert camera.local.x == pytest.approx(0, abs=1)


def test_a_path_takes_its_colors_from_the_time_or_from_a_slower_trace(spiral, widgets):
    seconds = np.r_[np.arange(46.0), np.arange(52.0, 100)]
    support = nap.IntervalSet([0, 52], [45, 99])
    speed = nap.Tsd(t=seconds, d=10 * seconds, time_support=support)
    with open_viewer({"path": spiral, "speed": speed}, center=50, span=16) as v:
        v.set_state_space("path", "x", "y")
        inspect(v, widgets, "path")
        state = v.views["path"].state
        assert "path" not in v.controls.pickers.sources(v.views["path"])
        menu(v, widgets, "source", "Time")
        shades = state.paint.map.at(np.linspace(0, 1, 161))
        np.testing.assert_allclose(colors(state), shades, atol=0.02)

        menu(v, widgets, "source", "speed")
        t = state.data.xy[:, 0]
        gap, tie = (t > 45.01) & (t < 51.99), abs(t % 1 - 0.5) < 0.01
        assert state.paint.limits == (420, 580)
        nearest = state.paint.at(10 * np.rint(t))
        np.testing.assert_array_equal(colors(state)[~gap & ~tie], nearest[~gap & ~tie])
        assert (colors(state)[gap] == rgba([v.palette.muted])).all()
        assert not v.views["speed"].rules

        menu(v, widgets, "source", "One color")
        assert state.graphic.visible and (colors(state) == rgba([v.palette.trace])).all()


def test_the_key_of_a_path_by_time_ends_with_the_newest_point(spiral, monkeypatch):
    tips = []
    monkeypatch.setattr(imgui, "set_tooltip", tips.append)
    with open_viewer({"path": spiral}, center=50, span=16) as v:
        v.set_state_space("path", "x", "y")
        v.set_color("path", by="time")
        draw(v)
        state = v.views["path"].state
        np.testing.assert_allclose(colors(state)[-1], state.paint.map.table[-1])
        assert state.data.times[-1] == 58 > v.time  # not the point of now
        left, top, *_ = v.views["path"].subplot.viewport.rect
        for x in range(40, 120, 10):  # over the name and the key
            point(v, left + x, top + 17)
        assert any("from the oldest point to the newest\n" in tip for tip in tips)


def test_a_choice_that_is_taken_back_at_once_leaves_no_path_in_old_colors(spiral):
    objects = {"one": spiral, "same": spiral, "speed": nap.Tsd(t=spiral.t, d=spiral.t)}
    with open_viewer(objects, center=50, span=16) as v:
        for name in "one", "same":
            v.set_state_space(name, "x", "y")
        v.set_color("one", by="time")
        draw(v)
        v.set_color("one", by="speed")
        v.set_color("one", by="time", cmap="plasma")  # before the speeds have loaded
        draw(v)
        state = v.views["one"].state
        np.testing.assert_array_equal(colors(state), state.paint.at(state.data.ages))


@pytest.mark.parametrize("pick", ["One color", None])
def test_a_path_that_had_many_colors_is_whole_in_a_wider_window(spiral, widgets, pick):
    with open_viewer({"path": spiral}, center=50, span=2) as v:
        v.set_state_space("path", "x", "y")
        inspect(v, widgets, "path")
        state = v.views["path"].state
        if pick:
            menu(v, widgets, "source", "Time")
            menu(v, widgets, "source", pick)
        else:  # only look at the colors of the time
            menu(v, widgets, "source")
            point(v, *np.mean(widgets["Time"], axis=0))
            draw(v)
            assert np.ptp(colors(state), axis=0).any()
            strike(v, "Escape")
        v.seek(50, span=90)
        draw(v)
        assert len(colors(state)) == len(state.data.xy) > 800
        assert (colors(state) == rgba([v.palette.trace])).all()


def test_a_path_is_drawn_where_the_trace_behind_its_colors_has_no_values(spiral):
    late = spiral.t[spiral.t >= 50]
    speed = nap.Tsd(t=late, d=late)
    never = speed.restrict(nap.IntervalSet(60.01, 60.09))
    assert not len(never)
    objects = {"path": spiral, "never": never, "speed": speed}
    with open_viewer(objects, center=20, span=4) as v:
        v.set_state_space("path", "x", "y")
        state = v.views["path"].state
        for name in "never", "speed":
            v.set_color("path", by=name)
            draw(v)
            assert state.graphic.visible
            assert (colors(state) == rgba([v.palette.muted])).all()
        v.seek(70)
        draw(v)
        assert state.paint.limits == (68, 72)


def test_a_path_follows_a_trace_as_it_is_drawn(spiral):
    block = nap.Tsd(t=[0, 40], d=[1, 2], time_support=spiral.time_support)
    with open_viewer({"path": spiral, "block": block}, center=30, span=4) as v:
        v.set_state_space("path", "x", "y")
        v.set_color("path", by="block")
        for shape, value in ("line", 2), ("steps", 1), ("dots", 2):
            v.set_marks("block", shape=shape)
            draw(v)
            assert np.unique(v.views["path"].state.data.shade) == value


def test_infinite_values_do_not_stretch_the_colors_of_a_path(spiral):
    values = np.where(spiral.t % 1 == 0, np.inf, spiral.t)
    values[spiral.t % 1 == 0.5] = -np.inf
    objects = {"path": spiral, "speed": nap.Tsd(t=spiral.t, d=values)}
    with open_viewer(objects, center=50, span=4) as v:
        v.set_state_space("path", "x", "y")
        v.set_color("path", by="speed")
        draw(v)
        low, high = v.views["path"].state.paint.limits
        assert 48 < low < high < 52


def test_a_fit_of_a_path_includes_the_colors_that_follow_a_trace(spiral, widgets):
    rest = spiral.t < 50
    speed = nap.Tsd(t=spiral.t, d=np.where(rest, 0.01 * spiral.t, spiral.t))
    with open_viewer({"path": spiral, "speed": speed}, center=20, span=4) as v:
        v.set_state_space("path", "x", "y")
        v.set_color("path", by="speed")
        draw(v)
        state = v.views["path"].state
        assert state.paint.limits == pytest.approx((0.18, 0.22))
        v.seek(70)
        draw(v)
        corner_menu(v, widgets, v.views["path"], "Fit to the data")
        assert state.paint.limits == (68, 72)


@pytest.mark.parametrize(
    "size, place", [(60, (512_345.6, 5_248_321.7)), (6e-4, (8.541234, 47.376543))]
)
def test_a_small_path_far_from_zero_looks_like_one_near_it_and_tells_its_values(size, place):
    """Such as a flight around a tree in meters on a map or in degrees."""
    t = np.arange(0, 60, 0.1)
    flight = size * np.column_stack((np.cos(t / 9), np.sin(t / 5)))
    pictures = []
    for start in (0, 0), place:
        path = nap.TsdFrame(t=t, d=start + flight, columns=["x", "y"])
        units = nap.TsGroup({0: nap.Ts(t[7::50])})
        with open_viewer({"path": path, "units": units}, center=20, span=30) as v:
            v.set_state_space("path", "x", "y", reference=path.time_support)
            strike(v, "ArrowDown")  # a unit, whose spikes lie on the path
            draw(v)
            state = v.views["path"].state
            assert all(graphic.visible for graphic in state.graphics)
            pictures.append(v.figure.export_numpy().astype(int))
            ((x, y),) = overlays.on_screen(state, path.d[200:201])
            assert state.hover_at(x, y).cell == tuple(path.d[200])
    assert abs(np.subtract(*pictures)).max() < 10


def test_the_spikes_of_a_selected_unit_lie_on_the_path_in_its_color():
    t = np.arange(0, 20, 0.5)
    frame = nap.TsdFrame(
        t=t, d=np.c_[t, 99 * t, -t], time_support=nap.IntervalSet([0, 12], [10, 20])
    )
    trains = {4: nap.Ts([1, 4.1, 11, 14, 14, 19]), 7: nap.Ts([5])}
    units = nap.TsGroup(trains, metadata={"side": ["L", "R"]})
    with open_viewer({"path": frame, "units": units}, center=8, span=14) as v:
        v.set_state_space("path", 2, 0, trail=1)
        v.set_color("units", by="side")
        draw(v)
        raster, spikes = v.views["units"], v.views["path"].state.spikes
        assert not spikes.visible
        x, y = place(v, "units", 8, 0.25)
        drag(v, y, x)
        draw(v)

        def places():
            return spikes.data.value[: spikes.data.buffer.draw_range[1], :2].tolist()

        # None from the gap, and both of two at one time.
        assert places() == [[-t, t] for t in (1, 4, 14, 14)] and spikes.visible
        table = raster.primary.paint.table
        assert tuple(spikes.colors) == pytest.approx(tuple(table[0]))
        v.seek(2, span=4)
        draw(v)
        assert places() == [[-1, 1]]
        v.seek(5)
        strike(v, "ArrowDown")
        draw(v)
        assert places() == [[-5, 5]]
        assert tuple(spikes.colors) == pytest.approx(tuple(table[1]))
        window = v._window
        strike(v, "Escape")
        draw(v)
        assert not spikes.visible
        strike(v, "ArrowUp")  # the last unit again, whose spikes have been read already
        draw(v)
        assert v._window == window and places() == [[-5, 5]] and spikes.visible
