"""What the arrows step through, the choice of rows and what L loops, on a real viewer."""

from threading import Event

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import click, draw, open_viewer, place, point, strike, told

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def session(rgb_camera):
    """A view of each kind. The camera has frames at 1, 1.3 and 2 s."""
    units = {3: nap.Ts([1, 4, 7.5]), 5: nap.Ts([2, 2, 19]), 8: nap.Ts([])}
    objects = {
        "signals": nap.TsdFrame(t=np.arange(21.0), d=np.zeros((21, 3)), columns=[*"abc"]),
        "units": nap.TsGroup(units, time_support=nap.IntervalSet(0, 20)),
        "licks": nap.Ts([1, 2.5, 7]),
        "laps": nap.IntervalSet([0, 4, 12], [3, 9, 15]),
        "camera": viz.Video(rgb_camera[0], t=[1, 1.3, 2]),
    }
    with open_viewer(objects, center=5, span=8) as v:
        v.figure.imgui_renderer.backend.io.mouse_double_click_time = 0
        v.show("laps")
        for t in 1, 5:  # over a frame of the camera, which opens its reader
            v.seek(t, 8)
            draw(v)
        yield v


def step(viewer, *keys):
    """The times after each of these keys."""
    times = []
    for key in keys:
        *held, key = key.split("+")
        strike(viewer, key, modifiers=held)
        draw(viewer)
        times.append(viewer.time)
    return times


def test_the_arrows_step_through_what_was_clicked_last(session):
    v, steps = session, session.controls.steps
    left, right = "ArrowLeft", "ArrowRight"
    assert steps.label == "sample" and step(v, right, left) == [6, 5]
    assert step(v, "Shift+ArrowRight", "Shift+ArrowLeft") == [13, 5] and v.span == 8
    v.seek(5, 8)
    draw(v)

    click(v, (place(v, "units", 4, 1 / 6),) * 2)
    assert steps.label == "unit 3" and step(v, right, right, left) == [7.5, 7.5, 4]
    click(v, (place(v, "licks", 7),) * 2)
    assert steps.label == "licks 2"
    assert step(v, left, left) == [2.5, 1] and v.views["licks"].picked == 0
    click(v, (place(v, "laps", 3.5),) * 2)  # beside every lap
    assert v.selected is None and steps.label == "laps" and step(v, right) == [4]
    assert v._picked_interval == (4, 9) and steps.label == "laps 1"
    v.selected, v._focused = None, v.cameras["camera"]
    v.seek(1.4)
    assert steps.label == "frame 1" and step(v, right, right, left) == [2, 2, 1.3]
    # A measured time or a group without a selected unit leaves the arrows to the window.
    v.range = 1, 2
    assert v.controls.steps.target is None
    v.range, v._focused = None, v.views["units"]
    assert v.controls.steps.target is None


def test_tab_goes_through_the_views_as_they_lie_and_esc_gives_the_arrows_to_the_time(session):
    v, steps = session, session.controls.steps
    assert v.focused.name == "signals"  # the first time plot, before any click
    order = v.layout.shown
    at, seen = order.index("signals"), []
    for _ in order:
        step(v, "Tab")
        seen.append((v.focused.name, steps.label.split()[0]))
        assert not v.controls._told[0]  # the name of the view and the bar tell it
    assert [name for name, _ in seen] == [*order[at + 1 :], *order[: at + 1]]
    labels = {"camera": "frame", "units": "unit", "licks": "licks", "laps": "laps"}
    assert dict(seen) == {**labels, "signals": "sample"}  # each of them has a dot
    assert v.views["units"].picked is None and steps.target is None

    assert step(v, "Tab", "ArrowDown", "ArrowLeft") == [5, 5, 2] and steps.label == "unit 5"
    assert step(v, "Tab", "ArrowRight") == [2, 2.5] and steps.label == "licks 1"
    step(v, "Shift+Tab")
    assert steps.label == "unit 5"  # the one that was left
    assert step(v, "Escape", "ArrowRight") == [2.5, 4.5]
    assert v.selected is None and steps.label == "2 s"

    # Esc also ends the steps of a view without a selection. A click brings them back.
    v.seek(5, 8)
    draw(v)
    click(v, (place(v, "laps", 3.5),) * 2)
    assert v.selected is None and steps.label == "laps"
    step(v, "Escape")
    assert steps.label == "2 s"
    click(v, (place(v, "laps", 3.5),) * 2)
    assert steps.label == "laps"

    v.range = 1, 2
    step(v, "Tab")
    assert v.range is None


def test_tab_takes_the_inspector_and_a_view_that_fills_the_window_along(session):
    v = session
    step(v, "i", "Tab")
    assert v.controls.inspector.view is v.views["units"]
    step(v, "i", "f")
    assert v.maximized is v.views["units"]
    step(v, "Tab")
    assert v.maximized is v.focused is v.views["licks"]
    step(v, "f")
    assert v.maximized is None


def test_the_bar_shows_the_view_that_the_keys_act_on(session):
    v, timeline = session, session.controls.timeline
    assert timeline.bar == "laps"
    for name in "licks", "signals":
        click(v, (place(v, name, 7),) * 2)
        assert timeline.bar == name
    step(v, "Escape")
    assert timeline.bar == "signals"
    while v.focused.name != "units":
        step(v, "Tab")
    assert timeline.bar == "units"


@pytest.mark.parametrize("way", ["Escape", "a click elsewhere", "a measured time"])
def test_tab_comes_back_to_the_unit_that_was_selected_last(session, way):
    v, steps = session, session.controls.steps
    click(v, (place(v, "units", 2, 3 / 6),) * 2)
    assert steps.label == "unit 5"
    if way == "Escape":
        step(v, "Escape")
    elif way == "a click elsewhere":
        click(v, (place(v, "licks", 7),) * 2)
    else:
        v.range = 1, 2
    assert v.views["units"].picked is None
    while not steps.label.startswith("unit"):
        step(v, "Tab")
    assert steps.label == "unit 5"


def test_tab_skips_hidden_views_without_steps_and_stays_in_a_field(session, widgets):
    v, steps = session, session.controls.steps
    v.controls.focus(v.views["licks"])
    v.show_lengths("laps", shortest=60)
    for name in "units", "licks", "camera", "laps":
        v.hide(name)
    draw(v)
    assert [view.name for view in steps.stops] == ["signals", "licks"]  # its row is in the bar
    v.controls.focus(v.views["signals"])
    draw(v)
    assert [view.name for view in steps.stops] == ["signals"]
    step(v, "Tab")
    assert steps.label == "sample"

    v.show("licks")
    draw(v)
    click(v, next(place for name, place in widgets.items() if name.startswith("ruler")))
    for _ in range(2):
        draw(v)
    assert v.controls._typing
    step(v, "Tab")
    assert steps.label == "sample"


def test_ctrl_and_an_arrow_go_to_the_starts_and_ends_in_the_focused_view(session):
    v, on, back = session, "Control+ArrowRight", "Control+ArrowLeft"
    click(v, (place(v, "laps", 3.5),) * 2)
    assert step(v, on, on, on) == [4, 9, 12] and v._picked_interval == (12, 15)
    assert step(v, back) == [9] and v._picked_interval == (4, 9)
    step(v, "Backspace")
    assert v.time == 12  # one jump back
    # A selected unit stays, and its group has one epoch.
    v.seek(5, 8)
    draw(v)
    click(v, (place(v, "units", 4, 1 / 6),) * 2)
    assert step(v, on, on, back) == [20, 20, 0] and v.views["units"].picked == 0
    click(v, (place(v, "signals", 2),) * 2)
    assert step(v, on) == [20] and v.focused.name == "signals"


def test_a_click_on_what_the_arrows_step_through_takes_the_next_one(session, widgets):
    v = session
    draw(v)
    for label in "unit 3", "licks", "laps":
        click(v, widgets["stepped"])
        draw(v)
        assert v.controls.steps.label.startswith(label)


def test_a_step_through_time_goes_on_from_a_window_that_has_left_the_cursor(session):
    v = session
    v.span = 2
    v._pan(12)
    assert step(v, "Shift+ArrowRight") == [7] and v.center == 14
    assert step(v, "ArrowLeft") == [6.5] and v.center == 13.5


def test_a_step_through_time_neither_skips_data_nor_goes_back(session):
    v = session
    v.span = 2
    for center, key, moved in (
        (8.3, "Shift+ArrowRight", 2),
        (8.3, "ArrowRight", 0.5),
        (8.3, "ArrowLeft", 0),
        (9.7, "Shift+ArrowLeft", -2),
        (9.7, "ArrowLeft", -0.5),
        (9.7, "ArrowRight", 0),
    ):
        v.center = 9
        v._pan(center)  # the cursor is in view, but not at its place
        step(v, key)
        assert v.center == pytest.approx(center + moved)
    step(v, "End", "Shift+ArrowLeft")
    assert v.time == v.center == 18  # at its place again

    v.center = 9
    draw(v)
    click(v, (place(v, "signals", 9.9),) * 2)  # the sample at the edge would move it
    assert v._window.bounds == (8, 10)
    step(v, "Shift+ArrowRight")
    assert v._window.bounds == (10, 12)


def test_the_other_arrows_choose_a_row_and_stop_at_the_ends(session):
    v = session
    v._focused = view = v.views["signals"]
    v.set_columns("signals", ["c", "a"])
    draw(v)
    chosen = []
    for key in ["ArrowDown"] * 3 + ["ArrowUp"] * 2:
        strike(v, key)
        chosen.append(view.row_name(view.picked))
    assert chosen == ["c", "a", "a", "c", "c"] and v.time == 5
    v._focused = v.views["licks"]  # has no rows
    strike(v, "ArrowDown")
    assert v.selected is view


def test_l_loops_a_range_or_the_selection_or_what_is_here_or_the_window(session):
    v = session
    v.range = 6, 7

    def looped():
        strike(v, "l", "l")
        loop, v.loop = v.loop, None
        return loop

    assert looped() == (6, 7) and v.time == 6
    v.selected = v.range = None
    assert looped() == (4, 9) and v._picked_interval == (4, 9)
    # The loop goes along with the selected interval, but not one that was set otherwise.
    strike(v, "l", "l")
    strike(v, "ArrowRight")
    assert v.loop == v._picked_interval == (12, 15) and v.time == 12
    v.loop = 12, 13
    strike(v, "ArrowLeft")
    assert v.loop == (12, 13) and v._picked_interval == (4, 9)
    v.loop = v.selected = None
    v.seek(10, span=2)
    draw(v)
    assert looped() == v._window.bounds


def test_a_loop_that_begins_at_its_own_end_goes_back_to_its_start(session, wall):
    v = session
    v.range = 6, 7
    v.seek(7)
    strike(v, "l", "l")
    assert v.loop == (6, 7) and v.time == 6
    v.play()
    assert v._clock.sample(wall[0] + 1.25)[0] == pytest.approx(6.25)


def test_a_range_is_checked_and_takes_the_place_of_a_selection(session):
    v = session
    click(v, (place(v, "units", 4, 1 / 6),) * 2)
    assert v.selected is v.views["units"]
    v.range = -5, 6
    assert v.range == (0, 6) and v.selected is None and v.views["units"].picked is None
    for wrong in (3, 3), (4, 2), (np.nan, 4), (30, 40):
        with pytest.raises(ValueError, match="start before its end"):
            v.range = wrong
    assert v.range == (0, 6)
    click(v, (place(v, "units", 4, 1 / 6),) * 2)
    assert v.range is None and v.views["units"].picked == 0
    v.range = None  # lets go of nothing else
    assert v.views["units"].picked == 0


def test_f_fills_the_window_with_the_view_clicked_last_and_goes_back(session):
    v = session
    click(v, (place(v, "licks", 6),) * 2)
    for filled in v.views["licks"], None:
        strike(v, "f", "f")
        draw(v)
        assert v.maximized is filled
    assert len(v.time_panels) == 4


def test_a_held_arrow_waits_for_a_slow_lookup_instead_of_starting_over(session, monkeypatch):
    v, view = session, session.views["units"]
    v._select(view, 1)
    draw(v)
    asked, release, neighbor = [], Event(), view.track.neighbor

    def slow(t, forward, row):
        asked.append(t)
        assert release.wait(5)
        return neighbor(t, forward, row)

    monkeypatch.setattr(view.track, "neighbor", slow)
    v.seek(10, span=2)
    for _ in range(3):  # the next spike, at 19 s, is not loaded
        v.controls.steps.step(True)
        v.figure.canvas.draw()
    release.set()
    draw(v)
    assert asked == [10] and v.time == 19


def test_what_is_left_out_of_a_plot_is_neither_told_nor_copied_nor_stepped_through(session):
    v = session
    point(v, 180, 796)

    def tells(name):
        draw(v)
        return told(v, name), v.code(selection=True), v.controls.steps.label

    time = "viewer.seek(5.0, 8.0)"
    v._select(v.views["units"], 1)
    assert tells("units")[1:] == ('session["units"][5]', "unit 5")
    v.set_columns("units", [3])
    assert tells("units") == ("units", time, "sample")
    v._select(v.views["signals"], 2)
    v.set_columns("signals", ["a", "b"])
    assert tells("signals")[:2] == ("signals", time)
    v._select(v.views["laps"], 1)
    v._focused = v.views["laps"]
    v.show_lengths("laps", longest=4)
    assert tells("laps") == ("laps", time, "laps")
    v.show_lengths("laps", shortest=60)  # none is left, so the arrows move the window
    assert tells("laps")[2] == "2 s" and step(v, "ArrowRight") == [7]
    v.show_lengths("laps")
    assert v._picked_interval == (4, 9)
