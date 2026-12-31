"""A figure without controls inside of another app, and what it tells that app."""

import logging

import numpy as np
import pynapple as nap
import pytest

import viz

from ._offscreen import (
    drag,
    draw,
    open_viewer,
    place,
    point,
    raster,
    right_click,
    send,
    strike,
    told,
)

pytestmark = pytest.mark.usefixtures("offscreen")


def session():
    t = np.linspace(0, 20, 2001)
    return {
        "speed": nap.Tsd(t=t, d=np.sin(t)),
        "trials": nap.IntervalSet([0, 5], [3, 8]),
    }


def flush():
    """Run what waits for the loop, which the offscreen canvas does not do by itself."""
    import fastplotlib as fpl  # after the fixture has chosen the canvas

    fpl.loop._process_tasks()


def click(viewer, x, y):
    drag(viewer, y, x)


@pytest.fixture
def heard():
    """A viewer without controls and the changes that it tells."""
    with open_viewer(session(), controls=False) as viewer:
        draw(viewer)
        calls = []
        viewer.on_change(calls.append)
        yield viewer, calls


def test_without_controls_the_plots_have_the_whole_figure():
    with open_viewer(session(), controls=False) as viewer:
        draw(viewer)
        width, height = viewer.figure.canvas.get_logical_size()
        rects = viewer.placed.views.values()
        assert not viewer.placed.rulers and viewer.controls.size == 0
        assert max(y + h for _, y, _, h in rects) == height
        assert max(x + w for x, _, w, _ in rects) == width
        viewer.hide("trials")
        viewer.show("trials")
        viewer.figure.canvas.set_logical_size(400, 200)
        draw(viewer)
        assert viewer.controls.size == 0
        assert max(y + h for _, y, _, h in viewer.placed.views.values()) == 200


def test_without_controls_the_plots_still_answer_the_pointer(heard):
    viewer, _ = heard
    point(viewer, *place(viewer, "trials", 6))
    assert "1" in told(viewer, "trials", 6)
    click(viewer, *place(viewer, "trials", 6))
    assert viewer.time == pytest.approx(6, abs=0.02)
    assert viewer.selection == ("trials", 1)
    x, y = place(viewer, "speed", 5)
    center = viewer.center
    drag(viewer, y, x, x - 100)
    assert viewer.center > center
    span = viewer.span
    send(viewer, "wheel", x=x, y=y, dx=0, dy=-100)
    assert viewer.span < span


def test_without_controls_no_key_name_or_menu_changes_the_figure(heard):
    viewer, _ = heard
    before = viewer.code(), viewer.time, viewer.span
    for key in (" ", "d", "i", "l", "f", "+", "?"):
        strike(viewer, key, key)
    strike(viewer, "End")
    assert not viewer.playing and viewer.loop is None and viewer.maximized is None
    assert not viewer.controls.timeline.open and not viewer.controls.find.opened
    assert (viewer.code(), viewer.time, viewer.span) == before
    left, top, _, _ = viewer.views["speed"].subplot.viewport.rect
    click(viewer, left + 20, top + 17)  # its name
    assert viewer.controls.inspector.view is None
    for spot in ((left + 20, top + 17), place(viewer, "trials", 6)):
        right_click(viewer, *spot)
        assert viewer.controls.menus._entries is None
    with pytest.raises(ValueError, match="no inspector"):
        viewer.inspect("speed")


def test_a_border_holds_still_without_controls(heard):
    viewer, _ = heard
    (border,) = viewer.placed.borders
    x, y, width, _ = border.rect
    before = dict(viewer.placed.views)
    send(viewer, "pointer_move", x=x + width / 2, y=y, button=0, buttons=())
    send(viewer, "pointer_down", x=x + width / 2, y=y, button=1, buttons=(1,))
    send(viewer, "pointer_move", x=x + width / 2, y=y - 60, button=0, buttons=(1,))
    send(viewer, "pointer_up", x=x + width / 2, y=y - 60, button=1, buttons=())
    assert viewer.placed.views == before


def test_what_is_selected_in_a_hidden_view_counts_only_with_the_timeline():
    for controls in (True, False):
        with open_viewer(session(), controls=controls) as viewer:
            draw(viewer)
            click(viewer, *place(viewer, "trials", 6))
            viewer.shade("trials", False)
            viewer.hide("trials")
            draw(viewer)
            assert viewer.selection == (("trials", 1) if controls else None)


def test_code_tells_that_the_controls_are_missing(heard):
    viewer, _ = heard
    assert viewer.code() == "# Only viz.show(session, controls=False) leaves out the controls"


@pytest.mark.parametrize("option", ["controls", "guides"])
def test_a_word_is_no_flag(option):
    with pytest.raises(TypeError, match=f"{option} must be True or False"):
        viz.show(session(), **{option: "off"})


def test_changes_that_come_together_make_one_call(heard):
    viewer, calls = heard
    viewer.seek(6)
    viewer.span = 4
    assert not calls  # not inside of the call that changes it
    flush()
    assert calls == [{"time": 6.0, "center": viewer.center, "span": 4.0}]
    draw(viewer)
    flush()
    viewer.seek(6)
    flush()
    assert len(calls) == 1


def test_a_click_tells_the_time_and_the_selection_after_the_draw(heard):
    viewer, calls = heard
    click(viewer, *place(viewer, "trials", 6))
    assert not calls
    flush()
    (change,) = calls
    assert change.keys() == {"time", "selection"}
    assert change["time"] == viewer.time and change["selection"] == ("trials", 1)
    viewer.range = 1, 2
    flush()
    assert calls[1:] == [{"range": (1.0, 2.0), "selection": None}]


def test_playback_tells_the_time_at_most_ten_times_a_second(heard, wall, monkeypatch):
    viewer, calls = heard
    now = [100.0]
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: now[0])
    viewer.play()
    flush()
    assert calls.pop(0) == {"playing": True}
    for _ in range(20):
        wall[0] += 0.02
        now[0] += 0.02
        draw(viewer)
        flush()
    assert 2 <= len(calls) <= 4 and all("playing" not in change for change in calls)
    calls.clear()
    viewer.pause()
    flush()
    (last,) = calls  # what the limit has held back comes with it
    assert last["playing"] is False
    assert last.get("time", viewer.time) == viewer.time


def test_a_listener_can_use_the_viewer_and_stop(heard):
    viewer, calls = heard
    stop = viewer.on_change(lambda change: viewer.seek(3))
    viewer.seek(6)
    flush()
    flush()
    flush()
    assert calls == [{"time": 6.0}, {"time": 3.0}]
    stop()
    stop()
    viewer.seek(7)
    flush()
    assert viewer.time == 7 and calls[2:] == [{"time": 7.0}]
    viewer.on_change(lambda change: viewer.close())
    viewer.seek(8)
    flush()
    viewer.seek(9)
    flush()
    assert calls[3:] == [{"time": 8.0}]


def test_a_failing_listener_stops_no_other(heard, caplog):
    viewer, _ = heard
    others = []
    viewer.on_change(lambda change: 1 / 0)
    viewer.on_change(others.append)
    for t in (6, 7):
        viewer.seek(t)
        flush()
    assert others == [{"time": 6.0}, {"time": 7.0}] and viewer.error is None
    failures = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in failures] == ["A function given to on_change failed"]
    caplog.clear()


def test_on_change_takes_only_what_it_can_call(heard):
    viewer, _ = heard

    async def later(change):
        pass

    for wrong in (None, later):
        with pytest.raises(TypeError, match="not async"):
            viewer.on_change(wrong)


def test_a_selection_has_the_original_labels():
    t = np.linspace(0, 3, 301)
    inputs = {
        "lfp": nap.TsdFrame(t=t, d=np.zeros((301, 2)), columns=["left", "right"]),
        "units": raster(),
        "licks": nap.Ts(t=[0.5, 1.5]),
    }
    with open_viewer(inputs) as viewer:
        draw(viewer)
        assert viewer.selection is None
        for name, index, item in (("lfp", 1, "right"), ("units", 2, 20), ("licks", 1, 1)):
            viewer._select(viewer.views[name], index)
            assert viewer.selection == (name, item)
            assert type(viewer.selection[1]) in (str, int)
