"""The rulers, the bar and the session above it."""

from threading import Event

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
    flick,
    middle,
    open_viewer,
    overlaid,
    place,
    plates,
    point,
    pull_to,
    refresh,
    release,
    rgb,
    send,
    strike,
    sweep,
    told,
)
from viz.data.timestamps import Timestamps
from viz.interface.timeline import Spot
from viz.style import widgets as widgets_module
from viz.style.widgets import fit

pytestmark = pytest.mark.usefixtures("offscreen")


def objects():
    t = np.arange(0, 100, 0.05)
    return {
        "speed": nap.Tsd(t, np.sin(t)),
        "units": nap.TsGroup({i: nap.Ts(np.arange(i + 0.5, 100, 2)) for i in range(3)}),
        "licks": nap.Ts([10, 20.25, 60, 99]),
        "laps": nap.IntervalSet([5, 40, 70], [30, 60, 90], metadata={"side": list("LRL")}),
        "rest": nap.IntervalSet([30], [50]),
    }


@pytest.fixture
def session():
    with open_viewer(objects(), center=50, span=10) as v:
        draw(v)
        yield v


def on_ruler(v, t):
    """The place of a time on the ruler."""
    ((left, top, width, height),) = v.placed.rulers.values()
    return left + width * (0.5 + (t - v.center) / v.span), top + height / 2


def on_session(v, name, t):
    """The place of a time in the row of an input, or in the bar without a name."""
    timeline = v.controls.timeline
    y = v.figure.canvas.get_logical_size()[1] - 15
    if name is not None:
        y = timeline.top + 6 + 24 * (list(v.views).index(name) + 0.5)
    return timeline._x(t), y


def press(v, place):
    click(v, (place, place))
    draw(v)


def show_rows(v):
    strike(v, "d", "d")
    draw(v)
    draw(v)


def test_the_ruler_tells_the_time_of_the_cursor_the_pointer_and_a_range(session):
    v = session
    assert plates(v) == ["50.000 s"]
    for at in on_ruler(v, 52), place(v, "speed", 52):
        point(v, *at)
        assert plates(v) == ["50.000 s", "52.000  +2.000"]
    point(v, *on_ruler(v, 48))
    assert plates(v)[1] == "48.000  -2.000"
    v.range = 47, 48.5
    assert plates(v)[1] == "1.500 s"


def test_a_drag_on_the_ruler_moves_the_cursor_in_a_window_that_holds_still(session):
    v, pixel = session, session._window.pixel
    (x, y), (end, _) = on_ruler(v, 47), on_ruler(v, 53)
    drag(v, y, x)
    assert v.time == pytest.approx(47, abs=pixel) and v.center == 50
    # A press on its time keeps the distance from the pointer to the cursor.
    before = v.time
    drag(v, y, x + 9, x + 20, end + 9)
    assert v.time == pytest.approx(before + (end - x) * pixel, abs=1e-6) and v.center == 50


def test_each_column_has_a_ruler_with_a_scale_of_its_own_width(session):
    v = session
    v.set_layout((0.3, "speed", 0.7, ["units", "licks"]))
    draw(v)
    assert v.placed.rulers.keys() == {"speed", "licks"}
    for left, top, width, _ in v.placed.rulers.values():
        v.time = 50
        drag(v, top + 11, left + width / 2, left + 0.75 * width)
        assert v.time == pytest.approx(52.5, abs=v.span / width) and v.center == 50
    # At the end of the window the cursor stays in its own plot.
    v._scrub(55)
    left, top, width, _ = v.placed.views["speed"]
    row = np.asarray(v.figure.canvas.draw())[top + 50, :, :3]
    cursor = np.flatnonzero((row == rgb(v.palette.bright)).all(axis=1))
    assert cursor[:2].tolist() == [left + width - 2, left + width - 1]
    assert len(cursor) == 4 and cursor[3] == 1279


def test_a_typed_time_is_exact_and_a_click_brings_a_lost_cursor_back(widgets):
    with open_viewer({"epochs": nap.IntervalSet(0, 20_000)}, center=100, span=10) as v:
        draw(v)
        click(v, widgets["ruler0"])
        draw(v)  # the field takes the keyboard one frame after it opens
        for character in "18000.0004":  # a float32 widget would return 18000.0
            send(v, "char", data=character)
        strike(v, "Enter")
        assert v.time == 18000.0004 and not v.controls.rulers.typing
        v._pan(18_050)
        draw(v)
        plate = plates(v)[0]
        assert "18000.000 s" in plate and plate != "18000.000 s"  # with an arrow
        ((left, top, _, height),) = v.placed.rulers.values()
        press(v, (left + 30, top + height / 2))
        assert v.time == v.center == 18000.0004

        click(v, widgets["ruler0"])
        assert v.controls.rulers.typing
        v.hide("epochs")  # and its ruler with it
        draw(v)
        assert not v.controls.rulers.typing


def test_the_field_of_the_time_leaves_the_keys_to_others_once_it_has_lost_them(session):
    v, canvas = session, session.figure.canvas
    x, y = on_ruler(v, 50)
    sweep(v, (x, y))
    draw(v)
    up = {"x": x, "y": y, "button": 1, "buttons": (), "modifiers": ()}
    canvas.submit_event({"event_type": "pointer_up", **up})
    canvas.submit_event({"event_type": "key_down", "key": "/", "modifiers": ()})
    canvas._process_events()  # both before the click has been drawn
    for _ in range(4):
        draw(v)
    assert v.controls.find.opened and not v.controls.rulers.typing
    strike(v, "Escape")
    draw(v)
    draw(v)
    strike(v, "d", "d")
    assert v.controls.timeline.open


def test_a_flick_between_two_draws_moves_the_cursor_or_the_window_all_the_way(session):
    v = session
    timeline = v.controls.timeline
    for start, pixels, moved in (
        (on_ruler(v, 50), 256, (52, 50)),
        (on_session(v, None, 50), timeline.width // 4, (75, 75)),
    ):
        v.seek(50)
        flick(v, *start, pixels)
        assert (v.time, v.center) == pytest.approx(moved, abs=0.2)


def test_esc_ends_a_drag_on_the_ruler_or_in_the_session_and_nothing_else(session):
    v = session
    show_rows(v)
    v.range = 47, 48
    draw(v)
    for x, y in on_ruler(v, 52), on_session(v, None, 50), on_session(v, "licks", 40):
        sweep(v, (x, y), (x + 30, y))
        strike(v, "Escape")
        draw(v)
        moved = v.time, v.center
        assert moved != (50, 50)
        pull_to(v, x + 90, y)
        release(v, x + 90, y)
        draw(v)
        assert (v.time, v.center) == moved
        assert v.range == (47, 48) and v.controls.timeline.open
        v.center = 50
        draw(v)


def test_a_drag_in_the_bar_moves_the_window_and_keeps_the_place_of_the_cursor(session):
    v = session
    v.time = 48
    timeline = v.controls.timeline
    step = v.stop / timeline.width
    x, y = on_session(v, None, 50)
    drag(v, y, x, x + 40, x + 100)
    assert v.center == pytest.approx(50 + 100 * step) and v.time == pytest.approx(v.center - 2)
    draw(v)
    strike(v, "Backspace")
    assert (v.center, v.time) == (50, 48)
    # Beside the window, its middle comes to the pointer.
    x, _ = on_session(v, None, 20)
    drag(v, y, x, x + 40)
    assert v.center == pytest.approx(20 + 40 * step, abs=step)
    drag(v, y, timeline._x(v.center), 1279)  # nothing is lost at an end
    assert v.time == pytest.approx(v.center - 2) and v.time <= v.stop
    # The wheel zooms around the cursor here, and around the pointer on the ruler.
    v.seek(50, span=10)
    for where, t in (lambda: on_session(v, None, 10), 50), (lambda: on_ruler(v, 53), 53):
        (x, y), before = where(), ((t - v.center) / v.span, v.span)
        point(v, x, y)
        send(v, "wheel", x=x, y=y, dx=0, dy=-200)
        draw(v)
        assert v.span < before[1]
        assert (t - v.center) / v.span == pytest.approx(before[0], abs=0.01)


def scroll(v, at, up=0, sideways=0, held=("Control",)):
    """Turn the wheel over a place, with Cmd or Ctrl unless told otherwise."""
    x, y = at
    point(v, x, y)
    v.controls._scrolled = 0.0, 0.0, 0.0  # a gesture of its own
    send(v, "wheel", x=x, y=y, dx=-sideways, dy=-up, modifiers=held)
    draw(v)
    send(v, "pointer_move", x=x, y=y, button=0, buttons=())


def part(v):
    timeline = v.controls.timeline
    return timeline.start, timeline.start + timeline.length


@pytest.mark.parametrize("held", ["Control", "Meta"])
def test_the_timeline_zooms_around_the_pointer_and_leaves_the_window_alone(session, held):
    v = session
    timeline, window = v.controls.timeline, v._window
    for name in None, "licks":
        if name:
            show_rows(v)
        window = v._window  # the rows take some of the height, but no time
        at = x, _ = on_session(v, name, 40)
        scroll(v, at, 400, held=(held,))
        assert timeline.zoomed and timeline._time_at(x) == pytest.approx(40, abs=0.2)
        assert v._window == window
        before = part(v)
        scroll(v, at, sideways=60, held=(held,))
        assert timeline.length == pytest.approx(before[1] - before[0])
        assert part(v)[0] != before[0] and v._window == window
        for _ in range(6):  # far into the window
            scroll(v, at, 400, held=(held,))
        assert timeline.length < v.span / 10 and v._window == window
        for _ in range(12):
            scroll(v, at, -400, held=(held,))
        assert part(v) == (v.start, v.start + timeline.whole) and not timeline.zoomed
    # Without the key it still zooms the window.
    scroll(v, on_session(v, None, 50), 200, held=())
    assert v.span < window.span and not timeline.zoomed


def test_a_second_click_or_a_reset_shows_the_whole_session_again(session):
    v = session
    timeline = v.controls.timeline
    for name in None, "speed":
        if name:
            show_rows(v)
        scroll(v, on_session(v, name, 50), 400)
        at = on_session(v, name, 45)
        double_click(v, (at, at))
        draw(v)
        assert not timeline.zoomed and v.time == pytest.approx(45, abs=0.2)
        v.seek(50)
        draw(v)
    scroll(v, on_session(v, None, 50), 400)
    strike(v, "r", "r")
    assert not timeline.zoomed


def test_the_timeline_follows_a_window_that_leaves_it_but_lets_one_look_elsewhere(session):
    v = session
    timeline = v.controls.timeline
    scroll(v, on_session(v, None, 50), 400)
    start, stop = part(v)
    assert 20 < stop - start < 60
    v.seek(51)
    draw(v)
    assert part(v) == (start, stop)  # still in it
    v.seek(90)
    draw(v)
    assert part(v)[0] <= 85 and part(v)[1] >= 95
    assert timeline.length == pytest.approx(stop - start)
    v.seek(50)
    v.span = 80  # a longer window leaves the part on show as long as it was
    draw(v)
    assert timeline.length == pytest.approx(stop - start)

    v.seek(50, span=5)
    timeline.show_all()
    draw(v)
    scroll(v, on_session(v, None, 0), 800)
    elsewhere = part(v)
    assert elsewhere[1] < 47
    draw(v)
    assert part(v) == elsewhere
    v.play()
    for _ in range(5):
        v._clock.move(v.center + 1)
        v.figure.canvas.draw()
    assert part(v) == elsewhere
    v.pause()
    v.seek(80)
    draw(v)
    assert part(v)[0] <= 77.5 and part(v)[1] >= 82.5


def test_a_part_shorter_than_the_window_tells_events_apart_and_follows_the_cursor():
    spikes = nap.Ts(50 + np.arange(-500, 500) / 200)  # 5 ms apart
    with open_viewer({"spikes": spikes, "all": nap.IntervalSet(0, 100)}, center=50) as v:
        v.span = 60
        draw(v)
        timeline = v.controls.timeline
        assert len(timeline._drawn("spikes", 12)) < 100  # they crowd
        for _ in range(8):
            scroll(v, on_session(v, None, 50), 400)
        shown = part(v)
        assert shown[1] - shown[0] < 1
        marks = timeline._drawn("spikes", 12)
        inside = (spikes.t >= shown[0]) & (spikes.t <= shown[1])
        assert len(marks) == inside.sum() > 10 and all(m[1] - m[0] == 2 for m in marks)
        v._scrub(shown[1] - 0.001)
        draw(v)
        assert part(v) == shown
        v._scrub(51.5)  # in the window, but not on show
        draw(v)
        assert sum(part(v)) / 2 == pytest.approx(51.5)


def test_a_drag_in_a_zoomed_timeline_is_finer_and_follows_only_after_it(session):
    v = session
    timeline = v.controls.timeline
    scroll(v, on_session(v, None, 50), 400)
    shown, step = part(v), timeline.length / timeline.width
    x, y = on_session(v, None, 50)
    sweep(v, (x, y), (x + 40, y))
    assert v.center == pytest.approx(50 + 40 * step) and step < 0.6 * 100 / timeline.width
    end = timeline.left + timeline.width
    pull_to(v, end, y)
    for _ in range(3):
        draw(v)
    assert part(v) == shown and v.center == pytest.approx(shown[1], abs=0.1)
    release(v, end, y)
    draw(v)
    draw(v)
    assert part(v)[0] > shown[0] and timeline._has(v._window.bounds)
    x, _ = on_session(v, None, v.center)
    before = v.center
    drag(v, y, x, x + 10)
    assert v.center == pytest.approx(before + 10 * step)


def test_the_frame_in_the_bar_ends_where_the_window_does(session):
    bar = session.controls.timeline
    left, right = (
        bar.left - 2,
        bar.left + bar.width + 2,
    )  # as far as it reaches past the session
    for start, stop in ((-10, 50), (20, 45), (50, 110), (-10, 110)):
        session._clock.move((start + stop) / 2, stop - start)
        draw(session)
        low = left if start < 0 else bar._x(start)
        high = right if stop > 100 else bar._x(stop)
        assert bar._window_edges() == (round(low), round(high))


def test_the_bar_shows_the_input_that_was_chosen_last(session):
    v, timeline = session, session.controls.timeline
    assert timeline.bar == "laps"
    show_rows(v)
    v.hide("rest")
    for name in "licks", "rest", "speed", "units":  # also a hidden one
        press(v, on_session(v, name, 45))
        assert timeline.bar == name
    strike(v, "d", "d")
    strike(v, "Escape")
    draw(v)
    assert timeline.bar == "units"  # it stays
    for names, name in (["speed", "licks"], "licks"), (["speed"], "speed"):
        with open_viewer({name: objects()[name] for name in names}) as other:
            draw(other)
            assert other.controls.timeline.bar == name


def test_l_loops_the_interval_in_the_bar_before_one_of_another_set(session):
    v = session  # laps and rest both have an interval at 45 s
    v.time = 45
    strike(v, "l", "l")
    assert v.loop == (40, 60)
    strike(v, "l", "l")
    strike(v, "Escape")  # and of the selected interval
    assert v._picked_interval is None
    v.hide("rest")
    v.controls.focus(v.views["rest"])
    strike(v, "l", "l")
    assert v.loop == (30, 50)


def test_a_click_in_a_row_goes_to_what_is_next_to_it_and_selects_it(session):
    v = session
    v.hide("licks")
    show_rows(v)
    x, y = on_session(v, "licks", 20.25)
    press(v, (x + 3, y))
    assert v.time == 20.25 and v.focused is v.views["licks"] and v.views["licks"].picked == 1
    strike(v, "ArrowRight")  # also without a view of its own
    assert v.time == 60 and not v.views["licks"].visible
    v.hide("speed")
    press(v, on_session(v, "speed", 50))  # a row that cannot tell what is selected
    assert v.focused is v.views["units"]
    press(v, on_session(v, "laps", 80))
    pixel = v.controls.timeline.length / v.controls.timeline.width
    assert v._picked_interval == (70, 90) and v.time == pytest.approx(80, abs=pixel)
    x, y = on_session(v, "speed", 10)
    drag(v, y, x, x + 30, on_session(v, "speed", 33)[0])
    assert v.time == v.center == pytest.approx(33, abs=0.1)


def test_a_click_in_the_bar_answers_for_the_input_it_shows(session):
    v = session
    press(v, on_session(v, None, 45))
    assert v._picked_interval == (40, 60) and v.time == pytest.approx(45, abs=0.1)
    v.controls.focus(v.views["licks"])
    draw(v)
    press(v, on_session(v, None, 60))
    assert v.selected is v.views["licks"] and v.selected.picked == 2 and v.time == 60


def test_the_row_of_the_view_that_the_keys_act_on_stands_out(session):
    v = session
    show_rows(v)
    point(v)  # on no row

    def grounds():
        image = np.asarray(v.figure.canvas.draw())[..., :3]
        rows = {name: round(on_session(v, name, 0)[1]) for name in v.views}
        plain = rgb(v.palette.surface)
        lit = [name for name, y in rows.items() if image[y - 9, 180].tolist() != plain]
        marked = [
            name for name, y in rows.items() if image[y, 1].tolist() == rgb(v.palette.bright)
        ]
        return lit, marked

    for name in "units", "laps", "speed":
        v.controls.focus(v.views[name])
        draw(v)
        assert grounds() == ([name], [name])


@pytest.mark.parametrize("width", [700, 1280])
def test_the_card_on_the_axis_tells_all_of_a_label_and_stays_on_it(width):
    label = "a rather long label of a behavioral state"
    laps = nap.IntervalSet([0, 40, 95], [5, 60, 100], metadata={"state": [label] * 3})
    with open_viewer({"laps": laps}, center=50, span=10) as v:
        v.figure.canvas.set_logical_size(width, 600)
        v.group_intervals("laps", "state")
        draw(v)
        show_rows(v)
        timeline = v.controls.timeline
        for t in 0.1, 50, 99.9:
            point(v, *on_session(v, "laps", t))
            spot = timeline._spot
            _, about, wide = timeline._told(spot)
            assert label in about and about.endswith(" s")
            left = timeline._place(spot, wide)
            assert timeline.left - 4 <= left
            assert left + wide <= timeline.left + timeline.width + 4


def test_a_row_shows_hides_and_places_its_view(session, widgets):
    v = session
    v.hide("rest")
    show_rows(v)
    refresh(v, widgets)
    click(v, widgets["shown0"])
    assert not v.views["speed"].visible
    click(v, widgets["view0"])
    draw(v)
    assert v.views["speed"].visible and v.focused is v.views["speed"]
    assert v.controls.inspector.view is None

    # In the middle of a view there is no swap with one that is hidden, only a side.
    left, top, width, height = v.views["speed"].subplot.viewport.rect
    x, y = (sum(q) / 2 for q in zip(*widgets["view4"]))
    sweep(v, (x, y))
    to = left + width / 2, top + 0.6 * height
    pull_to(v, *to)
    release(v, *to)
    draw(v)
    assert v.views["rest"].visible and v.views["speed"].visible
    tops = {name: v.views[name].subplot.viewport.rect[1] for name in ("speed", "rest", "units")}
    assert sorted(tops, key=tops.get) == ["speed", "rest", "units"]
    assert v.controls.inspector.view is None


def test_the_session_brings_the_other_views_back_when_one_fills_the_window(session, widgets):
    v = session
    v.hide("licks")
    show_rows(v)
    v.maximize("speed")
    refresh(v, widgets)
    click(v, widgets["view1"])
    assert v.maximized is None and v.focused is v.views["units"] and v.views["units"].visible
    v.maximize("speed")
    draw(v)
    x, y = middle(widgets["view2"])
    top = v.views["speed"].subplot.viewport.rect[1]
    sweep(v, (x, y), (600, top + 20))
    release(v, 600, top + 20)
    assert v.maximized is None and v.views["licks"].visible


def test_a_hidden_view_and_an_empty_window_tell_how_to_go_on(session):
    v = session
    v._focused = v.views["laps"]
    v.hide("laps")
    draw(v)
    for key in "i", "f":
        strike(v, key, key)
        assert v.controls._told[0].startswith("laps is hidden") and v.maximized is None
        v.controls._told = "", 0.0

    def written():
        return any("All views are hidden" in str(q) for name, q in overlaid(v))

    assert not written()
    for name in v.layout.shown:
        v.hide(name)
    draw(v)
    assert written()


def test_the_session_takes_at_most_half_of_the_window_and_scrolls_the_rest(
    widgets, monkeypatch
):
    many = {f"trace {i}": nap.Tsd(t=[0, 10], d=[0, 1]) for i in range(20)}
    with open_viewer(many, center=5, span=4) as v:
        for name in list(many)[3:]:
            v.hide(name)
        draw(v)
        height = v.figure.canvas.get_logical_size()[1]
        low = v.placed.rulers["trace 2"][1]
        show_rows(v)
        assert v.controls.size == 30 + height // 2
        assert v.placed.rulers["trace 2"][1] == low - height // 2
        arrange, calls = v._arrange, []
        monkeypatch.setattr(v, "_arrange", lambda: calls.append(arrange()))
        refresh(v, widgets)
        assert not calls and "view0" in widgets and "view19" not in widgets
        x, y = on_session(v, "trace 1", 5)
        point(v, x, y)
        for _ in range(8):
            send(v, "wheel", x=x, y=y, dx=0, dy=600)
        refresh(v, widgets)
        assert "view19" in widgets and "view0" not in widgets
        v.figure.canvas.set_logical_size(1280, 500)
        draw(v)
        assert v.controls.size == 30 + 250
        strike(v, "Escape")
        draw(v)
        assert v.controls.size == 30 and not v.controls.timeline.open


def test_spikes_in_a_file_are_read_after_the_window_without_keeping_it_waiting(
    monkeypatch, tmp_path, caplog
):
    from tests.test_timestamps import on_disk

    entered, release, fail = Event(), Event(), [True]
    read = Timestamps.read

    def slow(self):
        entered.set()
        assert release.wait(10)
        if fail.pop():
            raise OSError("the disk is gone")
        read(self)

    monkeypatch.setattr(Timestamps, "read", slow)
    group = nap.TsGroup({i: nap.Ts(np.arange(i + 0.5, 100, 2)) for i in range(3)})
    with open_viewer({"units": on_disk(tmp_path, group)}, center=50, span=10) as v:
        try:
            timeline = v.controls.timeline
            draw(v)
            v.figure.canvas.draw()
            assert entered.wait(5) and not v.loader.busy
            assert timeline._instead("units")[0].startswith("Reading")
            fail.append(True)
        finally:
            release.set()
        timeline._reads["units"].result(5)
        show_rows(v)
        assert "the disk is gone" in timeline._instead("units")[0] and v.error is None
        caplog.clear()  # expected here, while the fixture fails on any other
        fail[:] = [False]
        press(v, on_session(v, "units", 30))  # another try
        draw(v)
        timeline._reads["units"].result(5)
        assert timeline._instead("units") is None and timeline._drawn("units", 14)


def test_spikes_in_a_file_are_read_during_playback_too(tmp_path):
    from tests.test_timestamps import on_disk

    group = nap.TsGroup({i: nap.Ts(np.arange(i + 0.5, 1000, 2)) for i in range(3)})
    with open_viewer({"units": on_disk(tmp_path, group)}, center=50, span=10) as v:
        v.play(4)
        for _ in range(100):
            v.figure.canvas.draw()  # each one asks for the next window
        assert v.playing and v.controls.timeline.stamps["units"].ready


def test_a_late_view_says_so_with_a_line_along_its_top(session, monkeypatch):
    v = session
    ink = rgb(v.palette.text)

    def lines():
        """How many pixels at the top of the view have the color of the line."""
        left, top, width, _ = map(round, v.views["speed"].subplot.viewport.rect)
        row = np.asarray(v.figure.canvas.draw())[top + 1, left : left + width, :3]
        return (abs(row.astype(int) - ink) < 3).all(axis=1).sum()

    monkeypatch.setattr("viz.style.overlays.perf_counter", lambda: 0.8)
    assert not lines() and "reading" not in told(v, "speed")
    monkeypatch.setattr(v, "_view_waiting", lambda view: 0.5)
    v.figure.canvas.draw()
    width = v.views["speed"].subplot.viewport.rect[2]
    assert lines() == pytest.approx(0.24 * width, abs=3)
    assert told(v, "speed") == "speed  reading"
    assert not any("Loading" in str(args) for _, args in overlaid(v))


def test_a_name_says_what_it_is_for_once_the_pointer_rests_on_it(session, monkeypatch):
    v, now, tips = session, [100.0], []
    monkeypatch.setattr("viz.interface.legends.perf_counter", lambda: now[0])
    monkeypatch.setattr(imgui, "set_tooltip", tips.append)
    left, top, *_ = v.views["speed"].subplot.viewport.rect
    point(v, left + 20, top + 14)
    assert not tips
    now[0] += 1
    draw(v)
    assert set(tips) == {"Click to inspect, drag to move"}


def test_a_movie_that_cannot_be_read_is_not_called_late(monkeypatch, mp4_path, caplog):
    def broken(*args, **options):
        raise OSError("no such movie")

    monkeypatch.setattr("asyncvideo.AsyncVideoReader", broken)
    with open_viewer({"camera": viz.Video(mp4_path, t=[0, 1, 2])}, center=1) as v:
        camera = v.views["camera"]
        v.figure.canvas.draw()
        v.loader.pending.result(5)
        v.figure.canvas.draw()
        camera.caught_up -= 1  # a second later
        v.figure.canvas.draw()
        assert "no such movie" in v.error and not camera.late
    caplog.clear()  # expected here, while the fixture fails on any other


def test_words_in_front_of_the_rulers_leave_the_time_of_the_cursor_in_sight(
    session, monkeypatch
):
    v, cards = session, []
    card = v.controls.widgets.card

    def record(x, y, width, height, *args):
        cards.append((x, y, width, height))
        card(x, y, width, height, *args)

    monkeypatch.setattr(v.controls.widgets, "card", record)
    for t in 0.5, 3, 50, 99.5:
        v.seek(t)
        for away in -40, -3, 0, 3, 40:
            x, y = on_session(v, None, t)
            left = v.controls.timeline.left
            point(v, min(max(x + away, left), left + v.controls.timeline.width), y)
            v.controls.tell("Something has changed")
            cards.clear()
            draw(v)
            (plate, top), *_ = v.controls.rulers._cursors
            assert len(cards) >= 2
            for left, y, width, height in cards:
                assert 0 <= left and left + width <= 1280
                clear = left + width <= plate.x or plate.x + plate.width <= left
                assert clear or y + height <= top or top + 18 <= y


def test_pointing_at_a_row_of_the_session_does_not_shorten_its_name(monkeypatch):
    names = "reward_periods", "left_paw_position", "speed"
    laps, t = nap.IntervalSet([5, 40], [30, 60]), np.arange(0, 100, 0.05)
    frame = nap.TsdFrame(t, np.zeros((len(t), 2)), columns=["x", "y"])
    given = dict(zip(names, (laps, frame, nap.Tsd(t, np.sin(t)))))
    with open_viewer(given, center=50, span=10) as v:
        strike(v, "d")
        said, w = [], v.controls.widgets
        text = w.text

        def record(x, y, words, *args, **options):
            said.append(words)
            return text(x, y, words, *args, **options)

        monkeypatch.setattr(w, "text", record)
        for i, name in enumerate(names):
            point(v, 40, v.controls.timeline.top + 6 + viz.interface.timeline.ROW * (i + 0.5))
            said.clear()
            draw(v)
            assert name in said, said
        assert "Tsd" in said  # a short name leaves room for the type
        lane = v.controls.timeline
        point(
            v, lane._x(20), lane.top + 6 + viz.interface.timeline.ROW / 2
        )  # on the first interval
        said.clear()
        draw(v)
        assert names[0] in said and any(words.endswith("25.00 s") for words in said), said


@pytest.mark.parametrize("width, told", [(900, "3 units"), (500, "3")])
def test_a_row_tells_its_count_only_under_the_pointer(monkeypatch, width, told):
    units = nap.TsGroup({i: nap.Ts(np.arange(i, 100.0, 5)) for i in range(3)})
    with open_viewer({"units": units, "laps": nap.IntervalSet([10], [20])}) as v:
        v.figure.canvas.set_logical_size(width, 500)
        show_rows(v)
        written, w = [], v.controls.widgets
        text = w.text

        def record(x, y, words, *args, **options):
            written.append(words)
            return text(x, y, words, *args, **options)

        monkeypatch.setattr(w, "text", record)
        point(v, width / 2, 50)
        written.clear()
        draw(v)
        assert told not in written and "1 interval" not in written
        point(v, *on_session(v, "units", 50))
        written.clear()
        draw(v)
        assert told in written and "1 interval" not in written


def test_a_row_of_samples_is_as_high_as_its_rate_and_has_marks_while_there_is_room():
    def signal(rate):
        t = np.arange(0, 100, 1 / rate)
        return nap.Tsd(t, np.zeros(len(t)))

    rates = {"slow": 1, "video": 25, "probe": 2500}
    with open_viewer({name: signal(rate) for name, rate in rates.items()}, center=50) as v:
        show_rows(v)
        bar, half = v.controls.timeline, {}
        for name, rate in rates.items():
            marks = bar._drawn(name, 14)
            half[name] = max(mark[2] for mark in marks)
            assert (len(marks) > 90) == (name == "slow")
            told = bar._words(bar._aim(name, bar.left + bar.width / 2))
            assert told == f"{rate if rate < 1000 else '2\u2009500'} Hz"
        assert half["video"] < half["probe"] <= 7


def test_every_pixel_of_a_slow_unit_tells_the_rate_of_the_mark_that_is_there():
    start = 1.7e9  # where times have the fewest digits
    support = nap.IntervalSet(start, start + 1800)
    units = nap.TsGroup({0: nap.Ts(start + np.r_[100, 101, 800:1000:9])}, time_support=support)
    with open_viewer({"units": units}) as v:
        show_rows(v)
        v._select(v.views["units"], 0)
        draw(v)
        bar = v.controls.timeline
        counts, _ = bar.stamps["units"].columns(bar._columns, 0)
        told = [bar._words(bar._aim("units", bar.left + x)) for x in range(bar.width)]
        marks = counts[np.arange(bar.width) * bar._columns // bar.width]
        rates = {0: "0", 1: "0.3", 2: "0.5"}  # each column is 3.7 s wide
        assert told == [f"unit 0  {rates[count]} spikes/s" for count in marks]
        assert set(marks) == {0, 1, 2}


def test_a_unit_that_is_left_out_gives_its_row_back_to_the_group(session):
    v, timeline = session, session.controls.timeline
    show_rows(v)
    v._select(v.views["units"], 1)
    spot = Spot("units", 50)
    assert timeline._words(spot).startswith("unit 1  ")
    v.set_columns("units", [0, 2])
    draw(v)
    assert timeline._words(spot).endswith("spikes/s") and "unit" not in timeline._words(spot)
    v.set_columns("units")
    assert timeline._words(spot).startswith("unit 1  ")


def test_a_click_on_another_row_lets_go_unless_it_selects_something(session):
    v = session
    show_rows(v)
    press(v, on_session(v, "licks", 20.25))
    assert v.selected is v.views["licks"]
    press(v, on_session(v, "speed", 50))
    assert v.selected is None and v.focused is v.views["speed"]
    here = v.time
    strike(v, "ArrowRight")
    assert v.time == pytest.approx(here + v.span / 4)

    # The row of a group tells the rate of its selected unit, so that one stays.
    units = v.views["units"]
    v._select(units, 1)
    press(v, on_session(v, "units", 30))
    assert (v.selected, units.picked) == (units, 1)


def test_the_bar_has_room_for_the_length_of_the_window(monkeypatch):
    cuts = []

    def cut(text, room):
        cuts.append((text, fit(text, room)))
        return cuts[-1][1]

    monkeypatch.setattr(widgets_module, "fit", cut)
    with open_viewer({"epochs": nap.IntervalSet(0, 20_000)}, center=5_000, span=460) as v:
        for span, text in ((460, "7.67 min"), (5_328, "88.8 min"), (0.0888, "88.8 ms")):
            v.seek(5_000, span)
            draw(v)
            assert (text, text) in cuts
