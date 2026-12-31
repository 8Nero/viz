"""Exercise the real figure and controls with synthetic data and a fake reader."""

import gc
import subprocess
import sys
import weakref
from collections import UserDict
from concurrent.futures import Future
from threading import Event, current_thread
from time import perf_counter
from unittest.mock import Mock

import asyncvideo
import numpy as np
import pynapple as nap
import pytest
from pygfx.utils.trackable import PropTracker

import viz
from tests._offscreen import (
    FakeReader,
    click,
    corner_menu,
    drag,
    draw,
    enter,
    inspect,
    log_reads,
    menu,
    middle,
    open_viewer,
    overlaid,
    pending_read,
    place,
    point,
    pull_to,
    refresh,
    release,
    rgb,
    send,
    shade,
    strike,
    sweep,
    write,
)
from tests.test_areas import Disk
from viz.data.adapters import Track
from viz.data.reductions import Abandoned, Window
from viz.interface.timeline import Spot
from viz.style.theme import palette
from viz.style.widgets import text_width
from viz.viewer import FPS, IDLE_FPS

pytestmark = pytest.mark.usefixtures("offscreen")


def test_playback_reanchors_on_seek_and_speed_change(wall):
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}, center=1, span=2) as viewer:
        draw(viewer)
        viewer.play(speed=0.5)
        wall[0] += 2
        draw(viewer)
        assert viewer.time == viewer.center == 2
        viewer.seek(6)
        wall[0] += 1
        draw(viewer)
        assert viewer.time == viewer.center == 6.5
        viewer.play(speed=2)
        wall[0] += 2
        draw(viewer)
        assert viewer.time == 10 and not viewer.playing
        assert viewer.center == 9.04  # up to a margin of 2 % beyond the end


def test_clock_attributes_are_checked_and_never_make_playback_jump(wall):
    with open_viewer({"epochs": nap.IntervalSet(0, 100)}, center=1, span=2) as viewer:
        draw(viewer)
        viewer.play()
        wall[0] += 10
        viewer.speed = 8
        wall[0] += 1
        draw(viewer)
        assert viewer.center == 19  # 10 s at 1x, then 1 s at 8x
        viewer.center = 50
        wall[0] += 1
        draw(viewer)
        assert viewer.center == 58
        viewer.pause()
        viewer.center, viewer.span = 500, 4
        draw(viewer)
        assert (viewer.center, viewer.span) == (100, 4)
        for name, value in (
            ("speed", 0),
            ("speed", np.nan),
            ("span", 0),
            ("center", np.nan),
            ("time", np.nan),
        ):
            with pytest.raises(ValueError):
                setattr(viewer, name, value)


def test_a_closed_viewer_releases_its_data_and_its_figure():
    signal = nap.Tsd(t=[0, 1], d=[0, 1])
    viewer = viz.show({"signal": signal}, center=0.5, span=1)
    viewer.figure.add_animations(lambda figure, viewer=viewer: viewer.time)
    draw(viewer)
    viewer.close()
    figure = viewer.figure
    refs = [weakref.ref(q) for q in (viewer, signal, figure, figure.canvas, figure.renderer)]
    viewer.hide("signal")  # does no harm as long as somebody has the viewer
    viewer.show("signal")
    del viewer, signal
    gc.collect()
    del figure
    gc.collect()
    assert [ref() for ref in refs] == [None] * 5


def test_a_closed_figure_can_go_while_another_one_draws(monkeypatch):
    """The garbage collector runs between any two steps, also while pygfx notes what it reads."""
    signal = nap.Tsd(t=[0, 1, 2], d=[0, 1, 0])
    closed = viz.show({"signal": signal}, center=1, span=2)
    draw(closed)
    closed.close()
    alive, begin = weakref.ref(closed), PropTracker._track_init

    def collect(tracker, label):
        for i, _ in enumerate(tracker._stores.items()):
            if i == 1 and alive() is not None:
                gc.collect()
        begin(tracker, label)

    with open_viewer({"signal": signal}, center=1, span=2) as viewer:
        draw(viewer)
        monkeypatch.setattr(PropTracker, "_track_init", collect)
        del closed
        material = viewer.panels[0].primary.graphic.world_object.material
        material.depth_test = not material.depth_test  # so that pygfx prepares it anew
        draw(viewer)
        assert alive() is None  # and the fixture finds no error


def test_the_figure_draws_again_after_a_frame_that_was_lost(monkeypatch):
    """A covered window cancels its frame, and only a finished one asks for the next."""
    rates = []
    canvas = "rendercanvas.offscreen.OffscreenRenderCanvas.set_update_mode"
    monkeypatch.setattr(canvas, lambda self, mode, **limits: rates.append((mode, limits)))
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}, center=1, span=2) as viewer:
        draw(viewer)
    (mode, limits), *_ = [q for q in rates if "min_fps" in q[1]]
    assert mode == "ondemand" and limits["min_fps"] > 0


def test_figure_draws_less_often_at_rest(monkeypatch, wall):
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: wall[0])
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}, center=1, span=2) as viewer:
        canvas = viewer.figure.canvas
        rates = []
        monkeypatch.setattr(canvas, "set_update_mode", lambda _, max_fps: rates.append(max_fps))
        draw(viewer)
        assert not rates  # the full rate lasts for a second after opening
        wall[0] += 2
        draw(viewer)
        assert rates == [IDLE_FPS]
        send(viewer, "wheel", x=5, y=5, dx=0, dy=0)
        assert rates == [IDLE_FPS, FPS]
        wall[0] += 2
        draw(viewer)
        viewer.play()  # playback needs no input to hold the full rate
        wall[0] += 2
        draw(viewer)
        assert rates == [IDLE_FPS, FPS, IDLE_FPS, FPS] and viewer.playing


def test_a_view_comes_back_with_the_range_it_had():
    t = np.arange(0, 100, 0.1)
    loud = np.where(t < 50, 10, 1) * np.sin(t)
    objects = {
        "lfp": nap.TsdFrame(t=t, d=np.column_stack((loud, loud))),
        "low": nap.Tsd(t, loud),
    }
    with open_viewer(objects, center=20, span=10) as v:
        draw(v)
        opened = [v.views[name].scale.spacing for name in objects]
        v.seek(80)
        for leave, back in (
            (lambda: v.hide("lfp"), lambda: v.show("lfp")),
            (lambda: v.set_heatmap("lfp"), lambda: v.set_traces("lfp")),
            (lambda: v.hide("low"), lambda: v.show("low")),
        ):
            draw(v)
            leave()
            draw(v)
            back()
            draw(v)
            assert [v.views[name].scale.spacing for name in objects] == opened
        v.refit("lfp")
        assert v.views["lfp"].scale.spacing < opened[0] / 5


@pytest.mark.parametrize("loaded", [True, False])
def test_two_traces_are_fitted_together_wherever_the_second_is_on_show(loaded):
    t = np.arange(0, 100, 0.1)
    objects = {"low": nap.Tsd(t, t % 1), "high": nap.Tsd(t, 5 + t % 1)}
    with open_viewer(objects, center=50, span=10) as v:
        if not loaded:
            v.hide("high")
        draw(v)
        v.add_layer("low", source="high")
        draw(v)
        scale = v.views["low"].scale
        assert (scale.center, scale.span) == pytest.approx((2.95, 1.1 * 5.9))
        v.remove_layer("low", "high")
        draw(v)
        assert (scale.center, scale.span) == pytest.approx((0.45, 1.1 * 0.9))


def test_a_lock_takes_any_truth_value():
    with open_viewer({"a": nap.Tsd([0, 1, 2], [0, 1, 2])}) as v:
        for value in (np.True_, 1, None, 0):
            v.set_scale("a", limits=(-3, 3))
            v.set_scale("a", locked=value)
            assert v.views["a"].scale.locked is bool(value)


def test_a_lock_right_after_a_seek_and_a_fit_holds_the_new_range():
    t = np.arange(0, 100, 0.1)
    with open_viewer({"ramp": nap.Tsd(t=t, d=10 * t)}, center=10, span=5) as v:
        draw(v)
        scale = v.panels[0].scale
        assert scale.center == pytest.approx(100, abs=1)
        for center, limits, kept in (80, None, 800), (40, (0, 50), 25):
            v.seek(center)
            v.refit("ramp")
            v.set_scale("ramp", locked=True, limits=limits)
            draw(v)
            scale = v.panels[0].scale
            assert scale.locked and scale.center == pytest.approx(kept, abs=1)
            v.seek(10)
            draw(v)
            assert scale.center == pytest.approx(kept, abs=1)


@pytest.mark.parametrize("way", ["seek", "back"])
def test_only_limits_and_older_locks_hold_against_a_fit_that_waits_for_samples(way):
    t = np.arange(0, 60, 0.01)
    lfp = nap.TsdFrame(t=t, d=np.outer(np.where(t < 30, 1, 100) * np.sin(9 * t), [1, 1]))
    with open_viewer({"lfp": lfp}, center=5, span=2) as v:
        panel = v.views["lfp"]
        calls = {
            "limits": lambda: v.set_scale("lfp", limits=(-250, 250)),
            "free": lambda: v.set_scale("lfp"),
            "lock": lambda: v.set_scale("lfp", locked=True),
            "rows": lambda: v.set_scale("lfp", "independent", locked=True),
            "fewer": lambda: v.set_columns("lfp", [0]),
        }

        def leave():
            """From loud samples to those of 5 s, whose fit waits for them."""
            v.back() if way == "back" else (v.seek(5), v.refit("lfp"))

        def result(before, after):
            v.seek(5)
            v.jump(45)
            v.refit("lfp")
            draw(v)
            for steps in before, [None], after:
                for step in steps:
                    calls[step]() if step else leave()
            draw(v)
            v.set_columns("lfp", [0, 1])
            return round(panel.scale.row(0).spacing), panel.scale.locked

        fitted = 2
        for after in [], ["limits", "free"], ["lock", "free"]:
            assert result([], after) == (fitted, False), after
        for after in ["lock"], ["limits", "free", "lock"], ["lock", "free", "lock"]:
            assert result([], after) == (fitted, True), after
        for after in ["limits"], ["limits", "lock"]:
            assert result([], after) == (500, True), after
        if way == "back":  # while a fit from the menu lets go of every lock
            assert result(["lock"], []) == (220, True)
            assert result(["lock"], ["free"]) == (fitted, False)
            assert result(["lock"], ["free", "lock"]) == (fitted, True)
            assert result(["rows"], ["fewer"]) == (220, True)


def press(viewer, key, *modifiers):
    viewer.controls._key({"key": key, "modifiers": modifiers})
    draw(viewer)


def test_lazy_events_inspect_loaded_data_and_step_on_the_worker(tmp_path, monkeypatch):
    times = np.memmap(tmp_path / "times", dtype="f8", mode="w+", shape=(10000,))
    units = np.memmap(tmp_path / "units", dtype="i8", mode="w+", shape=(10000,))
    times[:] = np.arange(len(times)) / 1000
    units[:] = np.arange(len(units)) % 4
    group = nap.TsGroup.from_sorted_arrays(times, units, lazy=True)
    reads = []
    read = group._source.read

    def record(*args, **kwargs):
        reads.append(current_thread())
        return read(*args, **kwargs)

    monkeypatch.setattr(group._source, "read", record)
    with open_viewer({"units": group}, center=5, span=0.1) as viewer:
        draw(viewer)
        reads.clear()
        click(viewer, (place(viewer, "units", 5, 0.1),) * 2)
        assert viewer.time == 5 and viewer.panels[0].picked == 0 and not reads
        press(viewer, "ArrowRight")
        assert viewer.time == pytest.approx(5.004)
        viewer.seek(5, 0.002)  # the next spike is outside the loaded window
        draw(viewer)
        press(viewer, "ArrowRight")
        assert viewer.time == pytest.approx(5.004)
        assert reads and current_thread() not in reads

        # A completed step can still be superseded before the next draw.
        viewer.controls._act("ArrowLeft")
        viewer.seek(6)
        draw(viewer)
        assert viewer.time == 6


def test_backspace_returns_through_jumps_and_fits_the_traces_again():
    t = np.arange(0, 60, 0.01)
    lfp = nap.TsdFrame(t=t, d=np.outer(np.where(t < 30, 1, 100) * np.sin(9 * t), [1, 2]))
    trials = nap.IntervalSet([10, 35], [12, 38])
    with open_viewer({"lfp": lfp, "trials": trials}, center=5, span=2) as viewer:
        panel = viewer.views["lfp"]

        def view():
            return viewer.time, viewer.center, viewer.span, viewer.loop

        viewer.loop = 4, 6
        draw(viewer)
        quiet = pytest.approx(panel.scale.span, rel=0.01)
        views = []
        for go in (*(lambda t=t: viewer.jump(t) for t in (10, 35)), *[viewer.reset] * 2):
            views.append(view())
            go()
            draw(viewer)
        views.pop()  # the second reset changed nothing, so it needs no step back
        while views:
            press(viewer, "Backspace")
            draw(viewer)
            assert view() == views.pop()
            assert (panel.scale.span == quiet) == (viewer.center < 30)  # the rest is louder
        press(viewer, "Backspace")
        assert viewer.center == 5
        with pytest.raises(ValueError):
            viewer.jump(np.nan)
        viewer.seek(6)
        viewer.back()
        assert viewer.time == 6  # a refused jump leaves nothing to go back to
        viewer.center = 5

        # A louder window that arrives after the way back must not widen the range.
        for leave in viewer.back, lambda: (viewer.seek(5), viewer.reset()):
            viewer.jump(40, span=1)
            with pending_read(viewer, panel.track):
                leave()
                viewer.figure.canvas.draw()
            draw(viewer)
            assert (viewer.center, viewer.span) == (5, 2) and panel.scale.span == quiet

        # A gain chosen after the jump stays, and so does a locked range.
        viewer.jump(40)
        panel.set_gain(2)
        press(viewer, "Backspace")
        draw(viewer)
        assert (panel.scale.gain, panel.scale.span) == (2, quiet)
        viewer.jump(40)
        draw(viewer)
        viewer.set_scale("lfp", locked=True)
        loud = panel.scale.span
        press(viewer, "Backspace")
        draw(viewer)
        assert viewer.center == 5 and panel.scale.span == loud

        # Reset takes effect even when a jump and Backspace overtake its read.
        viewer.jump(40)
        with pending_read(viewer, panel.track):
            viewer.seek(5)
            viewer.reset()
            viewer.jump(10)
            viewer.back()
        draw(viewer)
        scale = panel.scale
        assert (viewer.center, scale.gain, scale.locked, scale.span) == (5, 1, False, quiet)


def test_printable_shortcuts_follow_the_typed_character():
    with open_viewer({"signal": nap.Tsd(t=[0, 10], d=[0, 1])}, center=5, span=2) as viewer:
        draw(viewer)
        strike(viewer, "/", "-")  # the minus of a German keyboard
        assert viewer.span == 4 and not viewer.controls.find.opened
        strike(viewer, "-", "?", modifiers=("Shift",))
        assert viewer.controls.find.opened
        strike(viewer, "Escape")
        for _ in range(2):  # the field gives the keyboard back
            draw(viewer)
        strike(viewer, "5", "[", modifiers=("Alt",))
        assert viewer.speed == 0.5
        for key, character in ("]", "}"), ("/", "+"):  # with Shift on some layouts
            strike(viewer, key, character, modifiers=("Shift",))
        assert viewer.speed == 0.5 and viewer.span == 2
        strike(viewer, "l", "λ")  # Greek letters keep their place
        assert viewer.loop == (4, 6)
        strike(viewer, "l", "l", "l", "l")  # a held letter acts once
        assert viewer.loop is None
        send(viewer, "key_down", key="l")  # some backends send no character, or a late one
        send(viewer, "char", data="l")
        assert viewer.loop == (4, 6)
        for modifier in "Control", "Meta":  # one opens the list and the other closes it
            send(viewer, "key_down", key=modifier, modifiers=(modifier,))
            send(viewer, "key_down", key="k", modifiers=(modifier,))
            send(viewer, "key_up", key="k", modifiers=(modifier,))
            send(viewer, "key_up", key=modifier)
            assert viewer.controls.find.opened == (modifier == "Control")
            send(viewer, "key_down", key="l", modifiers=(modifier,))  # not ours
            assert viewer.loop == (4, 6)


def test_signs_work_with_shift_in_a_notebook():
    with open_viewer({"signal": nap.Tsd(t=[0, 10], d=[0, 1])}, center=5, span=2) as viewer:
        canvas = viewer.figure.canvas
        draw(viewer)
        for sign in "[+":  # a browser names the sign itself and types it without modifiers
            canvas.submit_event({"event_type": "key_down", "key": sign, "modifiers": ["Shift"]})
            canvas.submit_event({"event_type": "char", "data": sign})
            send(viewer, "key_up", key=sign)
        assert viewer.speed == 0.5 and viewer.span == 1


def test_held_arrows_and_signs_repeat(rgb_camera, widgets):
    path, _ = rgb_camera
    objects = {"camera": viz.Video(path, t=[1, 1.3, 2]), "epochs": nap.IntervalSet(0, 900)}
    with open_viewer(objects, center=1, span=4) as viewer:
        draw(viewer)
        strike(viewer, "-", "-", "-")
        assert viewer.span == 16
        strike(viewer, "=", "+", "+", modifiers=("Shift",))
        assert viewer.span == 4

        press(viewer, "ArrowRight", "Shift")
        assert viewer.time == 5
        viewer._focused = viewer.cameras["camera"]
        send(viewer, "key_down", key="ArrowLeft")
        send(viewer, "key_up", key="ArrowLeft")
        assert viewer.time == 2  # the last frame
        viewer.seek(1.3)
        viewer.range = 1, 2  # with a measured time the arrows go through time
        send(viewer, "key_down", key="ArrowRight")
        assert viewer.time == 2.3
        limit = perf_counter() + 10
        while viewer.time < 5 and perf_counter() < limit:
            viewer.figure.canvas.draw()
        send(viewer, "key_up", key="ArrowRight")
        released = viewer.time
        assert released > 5
        limit = perf_counter() + 0.2
        while perf_counter() < limit:
            draw(viewer)
        assert viewer.time == released

        # GLFW gives the keypad's Enter a name of its own, which its + shares.
        viewer.seek(5)
        draw(viewer)
        ((_, top, _, height),) = viewer.placed.rulers.values()
        x = viewer.time_panels[-1].x(viewer.time, viewer._window)
        click(viewer, ((x, top + height / 2),) * 2)
        draw(viewer)
        strike(viewer, chr(335), "+")
        for character in "45":
            send(viewer, "char", data=character)
        strike(viewer, chr(335))
        draw(viewer)
        assert viewer.time == 45


def test_held_arrows_repeat_by_the_clock_at_any_frame_rate(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: now)
    with open_viewer({"rest": nap.Tsd(t=[0, 900], d=[0, 1])}, center=1, span=4) as viewer:
        canvas = viewer.figure.canvas
        draw(viewer)
        for fps, again in (50, 1), (50, 0), (25, 0):  # no frame falls on the moment of a step
            viewer.seek(1)
            send(viewer, "key_down", key="ArrowRight")
            for kind in ("key_up", "key_down") * again:  # ImGui takes this press a frame late
                canvas.submit_event({"event_type": kind, "key": "ArrowRight", "modifiers": ()})
            canvas._process_events()
            for _ in range(fps):
                now += 1 / fps
                canvas.draw()
            send(viewer, "key_up", key="ArrowRight")
            assert viewer.center == 10 + again
        send(viewer, "key_down", key="ArrowRight")
        now += 5  # one long frame does not make it a held key
        viewer.figure.canvas.draw()
        assert viewer.center == 11
        send(viewer, "pointer_leave", x=-5, y=0, button=0, buttons=())
        for _ in range(50):  # a key that never goes up stops with the pointer outside
            now += 0.02
            viewer.figure.canvas.draw()
        assert viewer.center == 11


def test_a_menu_has_the_keys_until_escape_and_a_click_beside_the_list_only_closes_it(widgets):
    objects = {name: nap.Tsd(t=[0, 10], d=[0, 1]) for name in ("speed", "pupil")}
    with open_viewer(objects, center=5, span=2) as viewer:
        controls = viewer.controls

        def menu_is_open():
            widgets.clear()
            draw(viewer)
            return "Hide" in widgets

        viewer.maximize("speed")
        draw(viewer)
        corner_menu(viewer, widgets, viewer.views["speed"])
        strike(viewer, "ArrowRight")
        strike(viewer, " ", " ")
        assert viewer.time == 5 and not viewer.playing and menu_is_open()
        strike(viewer, "Escape")
        assert not menu_is_open() and viewer.maximized
        strike(viewer, "ArrowRight")
        assert viewer.time == 5.5

        menu(viewer, widgets, "find")
        assert controls.find.opened
        drag(viewer, 60, 100)  # a click beside the list
        assert not controls.find.opened and viewer.time == 5.5


@pytest.mark.parametrize("data, span", [(nap.IntervalSet(0, 10), 30), (nap.Ts(t=[5]), 4)])
def test_zooming_out_never_shrinks_a_window_wider_than_the_data(data, span):
    with open_viewer({"data": data}, center=5, span=span) as viewer:
        draw(viewer)
        strike(viewer, "-", "-")
        assert viewer.span == span
        strike(viewer, "+", "+")
        assert viewer.span == span / 2
        strike(viewer, "-", "-")
        assert viewer.span == span


@pytest.fixture
def session():
    t = np.arange(200) / 10
    wave = np.sin(t)
    objects = {
        "camera place": nap.TsdFrame(t, np.c_[wave, np.cos(t)], columns=["x", "y"]),
        "speed": nap.Tsd(t, wave),
        "rate": nap.Tsd(t, wave),
        "units": nap.TsGroup({i: nap.Ts(t[i::3]) for i in range(3)}),
        "licks": nap.Ts([1, 2]),
        "laps": nap.IntervalSet([1, 8], [5, 12], metadata={"side": ["L", "R"]}),
        0: nap.Tsd(t, wave),
    }
    units = {"speed": "cm/s", "rate": "Hz"}
    with open_viewer(objects, center=10, span=8, units=units) as viewer:
        draw(viewer)
        yield viewer


def places(viewer):
    """Where the plots of all visible views are."""
    return {v.name: tuple(v.subplot.viewport.rect) for v in viewer.views.values() if v.visible}


def test_a_layout_places_the_views_chooses_looks_and_puts_views_on_top(session):
    v, window = session, session._window
    opening, thin = places(v), v.views["laps"].subplot.viewport.rect[3]
    v.set_layout((["camera place:path", "0"], 2, ["laps", "units + speed", "licks:50"]))
    draw(v)
    now = places(v)
    assert now.keys() == {"camera place", "0", "laps", "units", "licks"}
    assert v.views["camera place"].state is not None and "speed" in v.views["units"].layers
    assert now["laps"][3] == thin and now["licks"][3] == 50
    assert now["units"][2] == pytest.approx(2 * now["0"][2], abs=2)
    # The place of each ruler is free below the last time view of its column.
    assert v.placed.rulers.keys() == {"0", "licks"}
    for name, (x, y, width, height) in v.placed.rulers.items():
        assert (x, y, width, height) == (now[name][0], sum(now[name][1::2]), width, 22)
        image = np.asarray(v.figure.canvas.draw())[y + 12, x : x + width, :3]
        assert (image == rgb(v.palette.accent)).all(axis=1).sum() > 20  # the cursor's time
    v.set_layout(["units", "camera place:traces"])
    assert v.views["units"].layers.keys() == {"units"} and places(v).keys() == {
        "units",
        "camera place",
    }
    v.set_layout()
    draw(v)
    assert places(v) == opening and v._window.center == window.center


@pytest.mark.parametrize(
    "layout, words",
    [
        (["speed", "nobody"], "nobody"),
        (["speed", "speed"], "twice"),
        (["units", "speed:path"], "TsdFrame"),
        (["units:image"], "one look"),
        (["camera place:areas"], "add up to one"),
        (["units:90"], "units"),
        (["units + camera place"], "single trace"),
        (["speed + rate"], "units"),
        (["0 + speed + rate"], "units"),
        (["camera place:path + laps"], "time view"),
        (["rate", "camera place:image + speed"], "interval bands"),
    ],
)
def test_a_wrong_layout_says_why_and_changes_nothing(session, layout, words):
    session.set_layout(["speed", "units + 0"])
    before = places(session), list(session.views["units"].layers)
    with pytest.raises(ValueError, match=words):
        session.set_layout(layout)
    draw(session)
    assert (places(session), list(session.views["units"].layers)) == before


def test_a_figure_opens_with_a_layout_and_reset_returns_to_it():
    trace = nap.Tsd(t=[0, 1, 2], d=[0, 1, 2])
    objects = {"a": trace, "b": trace, "c": trace}
    with open_viewer(objects, layout=("b", "a + c")) as v:
        draw(v)
        opening = places(v)
        assert opening.keys() == {"a", "b"} and opening["a"][0] > opening["b"][0] == 0
        v.remove_layer("a", "c")
        v.show("c")
        v.hide("a")
        v.set_color("b", "lime")
        v.reset_layout()
        draw(v)
        assert places(v) == opening and v.views["a"].layers.keys() == {"a", "c"}
        assert v.views["b"].paint.color == "#00ff00"
    for wrong in (["a", "z"], ["a:path"]):
        with pytest.raises(ValueError):
            viz.show(objects, layout=wrong)


def test_a_reset_knows_the_layout_even_if_its_list_has_changed():
    layout = ["a", ("b", ["c"])]
    with open_viewer(dict.fromkeys("abc", nap.Tsd([0, 1], [0, 1])), layout=layout) as v:
        layout[1][1].append("nobody")
        layout.remove("a")
        v.reset_layout()
        assert v.layout.shown == ["a", "b", "c"]


def test_a_reset_also_brings_back_the_look_that_took_what_lay_on_top():
    t = np.arange(20) / 10
    objects = {
        "place": nap.TsdFrame(t, np.c_[np.sin(t), np.cos(t)], columns=["x", "y"]),
        "laps": nap.IntervalSet(0.2, 0.9),
    }
    with open_viewer(objects, layout=["place + laps"]) as v:
        place = v.views["place"]
        v.set_state_space("place", "x", "y")
        v.reset_layout()
        draw(v)
        assert place.state is None and place.layers["laps"].graphic.visible


@pytest.mark.parametrize("change", ["rows", "columns", "traces"])
def test_a_reset_works_without_the_scale_that_a_line_needs(change):
    t, angles = np.arange(20) / 10, [0, 90, 180, 270]
    shares = nap.TsdFrame(t, np.full((20, 4), 0.25), columns=angles)
    objects = {
        "decoded": viz.Image(shares, scale=True),
        "heading": nap.Tsd(t, 100 * t),
        "speed": nap.Tsd(t, t),
    }
    with open_viewer(objects, layout=["decoded + heading", "speed"]) as v:
        decoded = v.views["decoded"]
        if change == "rows":
            v.set_heatmap("decoded", scale=False)
        else:
            v.set_columns("decoded", [0, 90, 270])  # no even steps
        if change == "traces":
            v.set_traces("decoded")
        v.hide("speed")
        v.reset_layout()
        draw(v)
        assert v.placed.views.keys() == {"decoded", "speed"}
        assert list(decoded.layers) == ["decoded"]
        # A later reset finds room for the line again.
        v.set_heatmap("decoded", columns=angles, scale=True)
        v.reset_layout()
        assert list(decoded.layers) == ["decoded", "heading"]
        with pytest.raises(ValueError, match="decoded cannot lie on top of speed"):
            v.set_layout(["speed + decoded"])


@pytest.mark.parametrize("layout", [None, ["speed", "place"], ["place:traces"]])
def test_a_path_gives_up_the_layers_of_its_traces_for_another_layout(layout):
    t = np.arange(20) / 10
    objects = {
        "place": nap.TsdFrame(t, np.c_[np.sin(t), np.cos(t)], columns=["x", "y"]),
        "speed": nap.Tsd(t, t),
        "laps": nap.IntervalSet(0.2, 0.9),
    }
    with open_viewer(objects) as v:
        for arrange in (lambda: v.set_layout(layout), v.reset_layout):
            v.set_traces("place")
            v.add_layer("place", source="laps")
            v.set_state_space("place", "x", "y")
            arrange()
            draw(v)
            assert v.views["place"].layers.keys() == {"place"}


def test_thin_rows_keep_their_pixels_in_any_window_and_beside_the_inspector(session):
    v = session
    v.group_intervals("laps", "side", separate=True)
    heights = {"laps": 48, "licks": 36}
    for size in ((1280, 800), (700, 1100), (1500, 500), (1280, 800)):
        v.figure.canvas.set_logical_size(*size)
        for inspected in ("units", None):
            v.inspect(inspected)
            draw(v)
            now = places(v)
            assert {name: now[name][3] for name in heights} == heights
            edge = size[0] - v.controls.inspector.size
            assert max(x + w for x, _, w, _ in now.values()) == edge
            assert max(y + h for _, y, _, h in now.values()) == size[1] - 30 - 22
    v.set_category_visible("laps", "L", False)
    draw(v)
    assert places(v)["laps"][3] == 26


def test_a_window_without_room_for_every_view_draws_the_rest_and_brings_them_back(session):
    v, opening = session, places(session)
    for size in ((200, 80), (1280, 38), (10, 10), (1, 1)):
        v.figure.canvas.set_logical_size(*size)
        draw(v)  # a plot of no height is an error for the GPU
        assert places(v).keys() < opening.keys() and v.time_panels == [
            view for view in v.panels if view.visible
        ]
    v.figure.canvas.set_logical_size(1280, 800)
    draw(v)
    assert places(v) == opening


def test_time_views_side_by_side_share_the_window_and_pan_by_their_own_width():
    trace = nap.Tsd(t=[0, 100], d=[0, 1])
    with open_viewer({"a": trace, "b": trace}, center=50, span=10, layout=("a", 3, "b")) as v:
        draw(v)
        for panel in v.panels:
            left, top, width, height = panel.subplot.viewport.rect
            v.center = 50
            # A tenth of the plot is a tenth of the window.
            drag(v, top + height / 2, left + width / 2, left + 0.4 * width)
            assert v.center == pytest.approx(51, abs=0.01)
        widths = [panel.subplot.viewport.rect[2] for panel in v.panels]
        assert widths[1] == pytest.approx(3 * widths[0], abs=3) and v._pixels == widths[1]


def test_drag_pans_by_its_whole_distance_from_the_plot_where_it_began():
    frame = nap.TsdFrame(t=[0, 100], d=[[0, 0], [1, 1]])
    trace = nap.Tsd(t=[0, 100], d=[0, 1])
    with open_viewer({"xy": frame, "a": trace, "b": trace}, center=50, span=12.8) as viewer:
        viewer.set_state_space("xy", 0, 1)
        draw(viewer)

        def pull(start, end):
            """Drag from one plot over another, 100 px to the left if they are in one column."""
            rects = [viewer.views[name].subplot.viewport.rect for name in (start, end)]
            (x, y), (stop, low) = [(left + 200, top + 60) for left, top, *_ in rects]
            stop -= 100
            # Slow at first, since ImGui recognizes a drag only after 6 px.
            slow = [(x - step, y) for step in (2, 5, 10)]
            sweep(viewer, (x, y), *slow, (stop, low))
            release(viewer, stop, low)

        pull("a", "b")
        assert viewer.center == pytest.approx(50 + 100 * viewer.span / viewer._pixels)
        assert viewer.time == 50
        viewer.center = 50
        pull("xy", "a")  # a spatial drag never moves time
        assert viewer.center == 50

        # Not even when the time plots come back in the middle of it.
        pull("a", "b")
        viewer.center = 50
        viewer.maximize("xy")
        sweep(viewer, (600, 300), (560, 300))
        viewer.maximize()
        pull_to(viewer, 520, 300)
        release(viewer, 520, 300)
        assert viewer.center == 50


@pytest.mark.parametrize("text", ["nan", "1e999"])
def test_typed_time_must_be_finite(widgets, text):
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}, center=4, span=2) as viewer:
        draw(viewer)
        click(viewer, widgets["ruler0"])
        draw(viewer)  # the field takes the keyboard one frame after it opens
        for char in text:
            send(viewer, "char", data=char)
        strike(viewer, "Enter")
        assert viewer.center == 4 and not viewer.controls.rulers.typing


@pytest.mark.parametrize(
    "part, method",
    [
        ("timeline", "_strip"),
        ("rulers", "_cursor"),
        ("legends", "draw"),
        ("inspector", "_head"),
        ("loader", "schedule"),
    ],
)
def test_a_failed_draw_is_logged_once_and_the_next_one_works(monkeypatch, caplog, part, method):
    with open_viewer({"epochs": nap.IntervalSet(0, 10)}, center=5, span=4) as viewer:
        canvas = viewer.figure.canvas
        viewer.inspect("epochs")
        draw(viewer)
        before = np.asarray(canvas.draw()).copy()
        owner = viewer.loader if part == "loader" else getattr(viewer.controls, part)
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, Mock(side_effect=RuntimeError("broken")))
            for _ in range(3):
                viewer.seek(5)
                canvas.draw()
            message = np.asarray(canvas.draw())[26:50, :, :3].astype(int)
        assert viewer.error == "RuntimeError · broken"
        red = rgb(viewer.palette.error)
        assert (abs(message - red).max(axis=2) < 30).sum() > 50  # whichever part failed
        assert [r.name for r in caplog.records] == ["viz.viewer"]
        caplog.clear()  # expected here, while the fixture fails on any other
        viewer.seek(5)
        draw(viewer)
        np.testing.assert_array_equal(canvas.draw(), before)


def test_partial_upload_cannot_be_reused_after_reset(monkeypatch, caplog):
    t = np.arange(101.0)
    with open_viewer(
        {"a": nap.Tsd(t=t, d=t), "b": nap.Tsd(t=t, d=-t)}, center=5, span=4
    ) as viewer:
        draw(viewer)
        viewer.seek(40)
        canvas = viewer.figure.canvas
        with monkeypatch.context() as patch:
            patch.setattr(
                viewer.panels[1].primary, "plot", Mock(side_effect=RuntimeError("upload"))
            )
            canvas.draw()
            viewer.loader.pending.result(timeout=5)
            canvas.draw()
        assert viewer.error == "RuntimeError · upload"
        caplog.clear()
        viewer.seek(5)
        viewer.reset()
        draw(viewer)
        for panel in viewer.panels:
            assert panel.primary.data.window == viewer._window
            np.testing.assert_array_equal(panel.primary.data.times, t[3:8])


def settle(viewer, done=lambda: True):
    """Draw until the window has loaded, whether or not every source could be read."""
    for _ in range(500):
        viewer.figure.canvas.draw()
        if viewer.loader.pending is None and viewer.loader.loaded == viewer._window and done():
            return
        if viewer.loader.pending is not None:
            viewer.loader.pending.exception(timeout=5)
    pytest.fail("Window never finished loading")


@pytest.fixture
def failing():
    """A healthy trace above a larger one whose reads fail while broken is set. Log those."""
    t = np.arange(0, 100, 0.01)
    signals = {"good": nap.Tsd(t=t, d=np.sin(t)), "bad": nap.Tsd(t=t, d=5 * np.sin(t))}
    viewer = viz.show(signals, center=50, span=10)
    broken, reads, read = Event(), [], viewer.tracks[1].read
    gone = OSError("disk gone")  # one object, as for a movie that is not opened again

    def fail(window):
        reads.append(window.center)
        if broken.is_set():
            raise gone
        return read(window)

    viewer.tracks[1].read = fail
    yield viewer, broken, reads
    viewer.close()


def red(viewer, panel):
    """How many rows of pixels in this view hold text in the color of errors."""
    left, top, width, height = map(int, panel.subplot.viewport.rect)
    image = np.asarray(viewer.figure.canvas.draw())[top : top + height, left : left + width]
    color = rgb(viewer.palette.error)
    close = abs(image[..., :3].astype(int) - color).max(axis=2) < 30
    assert not close[:, :5].any() and not close[:, -5:].any()  # the text ends inside the view
    return int(close.any(axis=1).sum())


def logged(caplog):
    """Names of the sources that the log says could not be read, then forget them."""
    names = [record.args[0] for record in caplog.records]
    caplog.clear()  # expected here, while the fixture fails on any other
    return names


def test_a_failed_read_stays_in_its_view_until_a_seek_works(failing, caplog, monkeypatch):
    viewer, broken, reads = failing
    monkeypatch.setattr("viz.data.loader.REST", (0, 0))  # only playback tries again by itself
    good, bad = viewer.panels
    viewer.add_layer("good", source="bad")
    draw(viewer)
    ranges = good.scale.span, bad.scale.span
    broken.set()
    for center in (20, 30, viewer.stop):
        viewer.seek(center)
        assert viewer.error is None  # not known for this window yet
        settle(viewer)
        assert viewer.error == "bad: OSError · disk gone"
        assert viewer._problem(bad) == "OSError · disk gone"  # below its own name
        assert viewer._problem(good) == "bad: OSError"  # short, above healthy data
        assert good.graphic.visible and not bad.graphic.visible and red(viewer, bad)
        assert (good.scale.span, bad.scale.span) == ranges
    count = len(reads)
    settle(viewer)
    assert len(reads) == count  # at rest, nothing is read again
    viewer.remove_layer("good", "bad")
    settle(viewer)
    assert viewer._problem(good) is None and not red(viewer, good)
    viewer.hide("bad")
    assert viewer.error is None
    viewer.show("bad")
    assert logged(caplog) == ["bad"]  # once
    broken.clear()
    viewer.center = 41
    draw(viewer)
    assert bad.graphic.visible and viewer._problem(bad) is None and not red(viewer, bad)
    assert bad.scale.span == ranges[1]
    broken.set()
    viewer.center = 42
    settle(viewer)
    assert logged(caplog) == ["bad"]


def test_a_failed_read_does_not_keep_the_window_of_the_others(failing, caplog):
    viewer, broken, _ = failing
    draw(viewer)
    broken.set()
    viewer.seek(20)
    settle(viewer)
    window = weakref.ref(viewer.panels[0].primary.data)
    gc.disable()  # a traceback and its frames form a cycle, which would wait for this
    try:
        viewer.seek(30)
        settle(viewer)
        assert window() is None
    finally:
        gc.enable()
    logged(caplog)


def test_an_error_belongs_to_the_read_that_the_view_needs(caplog):
    t = np.arange(0, 10, 0.1)
    frame = nap.TsdFrame(t=t, d=np.column_stack((np.cos(t), np.sin(t))))
    with open_viewer({"raw": frame, "copy": frame}, center=5, span=4) as viewer:
        viewer.hide("raw")  # one object under two names, of which one is on screen
        draw(viewer)
        copy = viewer.views["copy"]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "viz.data.adapters.read_heatmap", Mock(side_effect=OSError("disk gone"))
            )
            for columns in ([0], [0, 1]):
                viewer.set_columns("copy", columns)
                viewer.set_heatmap("copy")
                settle(viewer)
                assert viewer.error == "copy: OSError · disk gone"
            assert logged(caplog) == ["raw"]  # once for both choices of columns
            viewer.set_traces("copy")
            settle(viewer)
            assert viewer.error is None and copy.graphic.visible
        viewer.set_heatmap("copy")  # not read since, so the old error says nothing
        draw(viewer)
        assert viewer._problem(copy) is None and copy.primary.data is not None


def test_playback_goes_on_past_a_failed_read_and_tries_it_again(failing, caplog, monkeypatch):
    viewer, broken, reads = failing
    good, bad = viewer.panels

    def advance():
        for _ in range(6):
            viewer.figure.canvas.draw()
            if viewer.loader.pending is not None:
                viewer.loader.pending.exception(timeout=5)

    draw(viewer)
    broken.set()
    monkeypatch.setattr("viz.data.loader.REST", (1e9, 0))
    viewer.seek(20)
    viewer.play()
    advance()
    assert viewer.error == "bad: OSError · disk gone" and red(viewer, bad)
    reads.clear()
    before = viewer.loader.loaded.center
    advance()
    assert viewer.playing and viewer.loader.loaded.center > before and good.graphic.visible
    assert not reads and viewer.error  # the failed source rests, and its error stays
    viewer.add_layer("bad", source="good")
    with pending_read(viewer, viewer.tracks[0]):
        # Nobody reads the failed source now, so its view does not say "Trying again…".
        assert viewer._view_waiting(good) > 0 and viewer._view_waiting(bad) == 0
    viewer.pause()
    settle(viewer)
    assert reads == [viewer.center]  # playback had passed over this window
    monkeypatch.setattr("viz.data.loader.REST", (0, 0))
    viewer.play()
    advance()
    broken.clear()
    advance()
    assert viewer.playing and viewer.error is None and bad.graphic.visible
    logged(caplog)


@pytest.mark.parametrize("took, rest", [(0.01, 1), (0.2, 2)])
def test_a_failed_source_rests_in_playback(failing, caplog, monkeypatch, took, rest):
    viewer, _, _ = failing
    draw(viewer)
    now, ends = perf_counter(), []
    monkeypatch.setattr("viz.data.loader.perf_counter", lambda: now)
    monkeypatch.setattr("viz.clock.perf_counter", lambda: now)

    def fail(window):
        nonlocal now
        now += took
        ends.append(now)
        raise OSError("disk gone")

    viewer.tracks[1].read = fail
    viewer.play()
    for _ in range(60):
        now += 0.1  # the healthy source and the drawing take their time too
        viewer.figure.canvas.draw()
        viewer.loader.pending.exception(timeout=5)
    gaps = np.diff(ends) - took
    assert len(gaps) > 1 and (gaps >= rest).all() and (gaps < rest + 0.35).all()
    logged(caplog)


def test_an_error_stays_while_a_slow_read_tries_again(failing, caplog):
    viewer, broken, reads = failing
    bad = viewer.views["bad"]
    draw(viewer)
    broken.set()
    viewer.seek(19)
    with pending_read(viewer, viewer.tracks[1]):
        viewer.seek(20)
    viewer.figure.canvas.draw()
    assert viewer._problem(bad)  # a drag shows it before the last read is done
    settle(viewer)
    plain = red(viewer, bad)
    viewer.seek(30)
    with pending_read(viewer, viewer.tracks[1]):
        assert viewer.error is None and red(viewer, bad) == plain
        viewer.loader.requested -= 1  # as if the read had been running for a second
        assert red(viewer, bad) > plain  # Trying again…
        viewer.center = 35  # the read in flight fails for a window nobody wants any more
    settle(viewer)
    assert reads[-1] == 35 and viewer.error == "bad: OSError · disk gone"
    logged(caplog)


def test_a_long_error_wraps_inside_its_view_and_names_an_overlay(caplog):
    t = np.linspace(0, 10, 101)
    inputs = {
        "left": nap.TsdFrame(t=t, d=np.column_stack((np.cos(t), np.sin(t)))),
        "right": nap.TsdFrame(t=t, d=np.column_stack((np.cos(t), np.sin(t)))),
        "epochs": nap.IntervalSet([1, 6], [3, 9]),
        "events": nap.Ts(t=[1, 2, 3]),
    }
    inputs["same"] = inputs["rest"] = nap.IntervalSet([4], [5])  # one object, two names
    with open_viewer(inputs, center=5, span=10) as viewer:
        long = "file read failed, filename = '/recordings/" + "session/" * 60 + "lfp.h5'"
        draw(viewer)
        left, right, _, events, *_ = viewer.panels
        viewer.set_state_space("left", 0, 1, reference=inputs["epochs"])
        viewer.set_state_space("right", 0, 1)
        assert left.subplot.viewport.rect[2] <= 640
        for reader in (left.state.reader, viewer.tracks[2], *viewer.tracks[4:]):
            reader.read = Mock(side_effect=OSError(long))
        left.state.reader.read_reference = left.state.reader.read
        for source in ("epochs", "rest"):
            viewer.add_layer("events", source=source)
        viewer.center = 6
        settle(viewer)
        assert viewer._problem(left) == f"OSError · {long}"
        assert viewer._problem(events) == "epochs: OSError, rest: OSError"
        assert red(viewer, left) > 14 and red(viewer, events)  # more than one line
        assert not red(viewer, right)
        viewer.figure.canvas.set_logical_size(300, 400)
        settle(viewer)
        assert left.subplot.viewport.rect[2] <= 150 and red(viewer, left) > 40
        assert sorted(logged(caplog)) == ["epochs", "left", "same"]


def test_a_viewer_closes_during_a_read_that_fails(failing):
    viewer, broken, _ = failing
    draw(viewer)
    broken.set()
    viewer.seek(20)
    with pending_read(viewer, viewer.tracks[1]):
        viewer.close()
    viewer.loader.worker.shutdown(wait=True)


def test_a_broken_movie_leaves_the_signals_alone(rgb_camera, monkeypatch, caplog):
    path, _ = rgb_camera
    reader, late = asyncvideo.AsyncVideoReader(), Future()

    get = type(reader).__getitem__

    def read(self, index):
        future = get(self, index)
        if index == 1:
            future = Future()
            future.set_exception(RuntimeError("damaged"))
        return late if index == 2 else future

    monkeypatch.setattr(type(reader), "__getitem__", read)
    camera, signal = viz.Video(path, t=[1, 1.5, 2]), nap.Tsd(t=[0, 3], d=[0, 1])
    with open_viewer({"camera": camera, "signal": signal}, center=1, span=1) as viewer:
        view = viewer.cameras["camera"]
        with monkeypatch.context() as patch:
            patch.setattr("asyncvideo.AsyncVideoReader", Mock(side_effect=OSError("away")))
            settle(viewer, lambda: viewer.error)
            assert viewer.error == "camera: OSError · away"
            assert viewer.panels[0].graphic.visible
        viewer.seek(1)
        draw(viewer)
        assert logged(caplog) == ["camera"]
        viewer.seek(1.6)
        settle(viewer, lambda: viewer.error)
        assert viewer.error == "camera: RuntimeError · damaged" and red(viewer, view)
        assert viewer.panels[0].graphic.visible and view.index == 0
        # Back at the picture on screen, or outside the recording, nothing is missing.
        for center in (1.1, 2.5):
            viewer.seek(center)
            settle(viewer)
            assert viewer._problem(view) is None and not red(viewer, view)
        viewer.seek(1.6)
        settle(viewer, lambda: viewer.error)
        plain = red(viewer, view)
        viewer.seek(2)
        for _ in range(9):
            viewer.figure.canvas.draw()
            if viewer.loader.reading == {"camera"}:
                break
            viewer.loader.pending.exception(timeout=5)  # the signals of this window
        viewer.loader.requested -= 1  # as if this frame had taken a second so far
        assert red(viewer, view) > plain  # Trying again…
        late.set_result(np.zeros((1, 12, 16, 3), dtype=np.uint8))
        settle(viewer, lambda: viewer.frame_indices["camera"] == 2)
        assert viewer.error is None and not viewer.loader.failures  # forgotten once it works
        assert logged(caplog) == ["camera"]


def test_settings_of_a_failed_source_apply_once_it_works(failing, caplog, monkeypatch, widgets):
    viewer, broken, reads = failing
    monkeypatch.setattr("tests._offscreen.draw", settle)  # the usual one stops at an error
    bad = viewer.views["bad"]
    broken.set()  # so it has never loaded
    inspect(viewer, widgets, "bad")
    count = len(reads)
    menu(viewer, widgets, "color", "swatch1")
    enter(viewer, widgets, "width", "3")
    enter(viewer, widgets, "range1", "9")
    assert viewer.error == "bad: OSError · disk gone" and red(viewer, bad)
    assert len(reads) == count and logged(caplog) == ["bad"]
    broken.clear()
    viewer.seek(20)
    draw(viewer)
    assert viewer.error is None and bad.graphic.visible
    assert bad.primary.color == viewer.palette.stack
    assert bad.graphic.thickness == 3 * viewer.views["good"].graphic.thickness
    assert bad.scale.locked and bad.scale.center + bad.scale.spacing / 2 == 9


def test_settings_of_an_image_that_failed_apply_once_it_works(caplog, monkeypatch, widgets):
    t = np.arange(0, 10, 0.1)
    waves = nap.TsdFrame(t=t, d=np.sin(t[:, None] + np.arange(3)))
    monkeypatch.setattr("tests._offscreen.draw", settle)
    with open_viewer({"waves": waves}, center=5, span=4) as viewer:
        view = viewer.views["waves"]
        with monkeypatch.context() as patch:
            patch.setattr(
                "viz.data.adapters.read_heatmap", Mock(side_effect=OSError("disk gone"))
            )
            viewer.set_heatmap("waves")
            inspect(viewer, widgets, "waves")
            assert "spread" not in widgets  # there are no values to count
            menu(viewer, widgets, "color")
            write(viewer, "magma")
            strike(viewer, "Enter")
            assert viewer.error == "waves: OSError · disk gone"
            assert logged(caplog) == ["waves"]
        viewer.seek(6)
        draw(viewer)
        refresh(viewer, widgets)
        assert view.graphic.visible and "spread" in widgets
        assert view.paint.map.name == "magma"
        assert view.paint.limits == pytest.approx((-1, 1), abs=0.01)


def test_settings_of_a_movie_that_did_not_open_apply_once_it_does(
    rgb_camera, caplog, monkeypatch, widgets
):
    path, _ = rgb_camera
    asyncvideo.AsyncVideoReader().shape = (101, 12, 16, 3)  # each frame as gray as its index
    t = np.arange(101.0)
    columns = ["paw_x", "paw_y", "nose_x", "nose_y"]
    pose = nap.TsdFrame(t=t, d=np.tile([2, 5, 8, 3], (101, 1)), columns=columns)
    video = viz.Video(path, t, pose=pose, connections=[("paw", "nose")])
    monkeypatch.setattr("tests._offscreen.draw", settle)
    with open_viewer({"camera": video}, center=60, span=1) as viewer:
        camera = viewer.cameras["camera"]
        with monkeypatch.context() as patch:
            patch.setattr("asyncvideo.AsyncVideoReader", Mock(side_effect=OSError("away")))
            inspect(viewer, widgets, "camera")
            enter(viewer, widgets, "brightness", "2")
            menu(viewer, widgets, "links")
            menu(viewer, widgets, "swatch1", "swatch1")
            assert viewer.error == "camera: OSError · away" and red(viewer, camera)
            assert logged(caplog) == ["camera"]
        viewer.seek(60)
        draw(viewer)
        assert viewer.error is None and camera.points.visible and not camera.connections.visible
        assert dots(viewer, camera)[1]["nose"] == rgb(viewer.palette.stack)
        left, top, width, height = camera.subplot.viewport.rect
        assert seen(viewer, left + width / 2, top + height / 2) == [120, 120, 120]


def test_views_hide_from_their_corner_and_return_from_the_session(widgets):
    from imgui_bundle import icons_fontawesome_6 as icons

    t = np.linspace(0, 10, 301)
    inputs = {
        "signal": nap.Tsd(t=t, d=np.cos(t)),
        "events": nap.Ts(t=[1, 2, 3]),
        "epochs": nap.IntervalSet([1, 5], [3, 9]),
    }
    with open_viewer(inputs, center=5, span=10) as viewer:
        draw(viewer)
        signal, events, epochs = viewer.panels
        height = signal.subplot.viewport.rect[3]
        # The only interval set has a row and shades the other plots.
        assert shade(signal).indices.buffer.draw_range == (0, 2)
        assert shade(events).indices.buffer.draw_range == (0, 2) and epochs.visible

        x, y, width, tall = events.subplot.viewport.rect
        point(viewer, x + width / 2, y + tall / 2)
        assert icons.ICON_FA_EXPAND in widgets  # event panels use the same tools
        click(viewer, widgets[icons.ICON_FA_XMARK])
        assert not events.visible and signal.subplot.viewport.rect[3] > height
        reads = log_reads(viewer)
        viewer.center = 6
        draw(viewer)
        assert "events" not in reads

        viewer.seek(2, span=1)
        draw(viewer)
        assert shade(signal).indices.buffer.draw_range == (0, 1)
        viewer.jump(5)
        draw(viewer)

        reads.clear()
        strike(viewer, "d", "d")
        refresh(viewer, widgets)
        reads.clear()
        menu(viewer, widgets, "view1")
        strike(viewer, "d", "d")
        draw(viewer)
        assert events.visible and reads == ["events"]
        assert events.graphic.data.buffer.draw_range == (0, 0) and not events.graphic.visible
        assert signal.subplot.viewport.rect[3] == height
        viewer.seek(2, span=4)
        draw(viewer)
        reads.clear()

        def scene_sizes():
            return [
                (len(plot.scene.children), len(plot.camera.children), len(plot.graphics))
                for plot in (signal.subplot, events.subplot)
            ]

        # Shading off and on should neither reread data nor leave extra graphics.
        before = scene_sizes()
        for _ in range(3):
            viewer.shade("epochs", False)
            draw(viewer)
            assert shade(signal) is shade(events) is None and epochs.graphic.visible
            viewer.shade("epochs")
            draw(viewer)
            assert shade(signal).visible and shade(events).visible
            assert scene_sizes() == before and not reads


def test_a_failed_pose_leaves_no_mixture_of_two_frames(movie, monkeypatch, caplog):
    path, _ = movie(3)
    t = np.arange(3.0)
    pose = nap.TsdFrame(t=t, d=np.c_[t + 1, t + 2], columns=["nose_x", "nose_y"])
    video = viz.Video(path, t, pose=pose)
    with open_viewer({"camera": video, "a": nap.Tsd(t=t, d=t)}, center=0, span=1) as viewer:
        camera = viewer.cameras["camera"]

        def shown():
            at = camera.points.data.value[0, 0]
            return camera.index, camera.graphic.data.value.max(), at, camera.graphic.visible

        settle(viewer, lambda: viewer.frame_indices["camera"] == 0)
        assert shown() == (0, 0, 1, True)
        with monkeypatch.context() as patch:
            patch.setattr("viz.views.camera.upload", Mock(side_effect=RuntimeError("upload")))
            viewer.seek(1)
            while viewer.error is None:  # the read, then its frame
                viewer.figure.canvas.draw()
                if viewer.loader.pending is not None:
                    viewer.loader.pending.result(timeout=5)
            assert viewer.error == "RuntimeError · upload"
            viewer.figure.canvas.draw()
            assert viewer.frame_indices["camera"] is None and not camera.graphic.visible
        caplog.clear()
        viewer.seek(0)
        settle(viewer, lambda: viewer.frame_indices["camera"] == 0)
        assert shown() == (0, 0, 1, True)


def test_signals_appear_while_a_movie_is_still_opening(rgb_camera, monkeypatch):
    path, _ = rgb_camera
    reader, opened, release = asyncvideo.AsyncVideoReader(), [], Event()

    def open_slowly(*args, **options):
        opened.append(options)
        assert release.wait(5)
        return reader

    monkeypatch.setattr("asyncvideo.AsyncVideoReader", open_slowly)
    camera, signal = viz.Video(path, t=[1, 1.3, 2]), nap.Tsd(t=[0, 3], d=[0, 1])
    viewer = viz.show({"camera": camera, "signal": signal}, center=1, span=1)
    try:
        viewer.figure.canvas.draw()
        viewer.loader.pending.result(timeout=2)
        viewer.figure.canvas.draw()
        assert viewer.panels[0].graphic.visible and viewer.frame_indices["camera"] is None
        release.set()
        draw(viewer)
        assert viewer.frame_indices["camera"] == 0
        assert "time" not in opened[0]  # a spawned process is slow to receive timestamps
    finally:
        release.set()
        viewer.close()
        viewer.loader.worker.shutdown(wait=True)


def test_video_reads_only_changed_visible_frames(rgb_camera):
    path, requests = rgb_camera
    video = viz.Video(path, t=[1, 1.3, 2])
    with open_viewer({0: video, 1: nap.Ts(t=[0, 3])}, center=0, span=1) as viewer:
        draw(viewer)
        assert viewer.loader.decoders[0].reader is None and viewer.frame_indices[0] is None
        for center in (1, 1.1, 1.3, 1.9):
            viewer.seek(center)
            draw(viewer)
            assert viewer.frame_indices[0] == video.index_at(center)
        assert requests == [0, 1]

        viewer.hide(0)  # the original key, not its text
        viewer.seek(1.1)
        draw(viewer)
        viewer.seek(2)
        draw(viewer)
        assert requests == [0, 1]

        camera = viewer.cameras[0]
        assert camera.points is camera.connections is None
        camera.caught_up -= 1  # as if a second passed while hidden
        reads = log_reads(viewer)
        viewer.show(0)
        assert perf_counter() - camera.caught_up < 0.4
        draw(viewer)
        # The time plot gives up width for the camera, so its pixels need another read.
        assert reads == ["1"] and viewer.frame_indices[0] == 2

        viewer.seek(3)
        draw(viewer)
        assert viewer.frame_indices[0] is None and requests == [0, 1, 2]


def test_a_video_under_a_number_has_a_row_in_the_session(rgb_camera):
    video = viz.Video(rgb_camera[0], t=[0, 1, 2])
    with open_viewer({0: video}, center=1) as viewer:
        draw(viewer)
        timeline = viewer.controls.timeline
        assert timeline.bar == "0" and viewer.frame_indices[0] == 1
        assert timeline._words(Spot("0", 1)) == "frame 1"


def test_a_hidden_frame_that_cannot_be_read_does_not_keep_the_others_from_opening(caplog):
    class Damaged(Disk):
        def __getitem__(self, rows):
            part = rows[0] if isinstance(rows, tuple) else rows
            if isinstance(part, slice) and 50 in range(*part.indices(100)):
                raise OSError("damaged chunk")
            return super().__getitem__(rows)

    t = np.arange(100.0)
    broken = nap.TsdFrame(t, Damaged(np.ones((100, 2))), load_array=False)
    data = {"good": nap.Tsd(t, t), "broken": broken}
    with open_viewer(data, center=5, span=4, layout="good") as viewer:
        draw(viewer)
        assert viewer.views["good"].primary.data is not None and viewer.error is None
        with pytest.raises(ValueError, match="Could not read broken. OSError: damaged chunk"):
            viewer.set_areas("broken")
        viewer.show("broken")
        draw(viewer)
        assert viewer.views["broken"].primary.data is not None  # what can be read is there
        viewer.seek(50)
        viewer.figure.canvas.draw()
        viewer.loader.pending.exception(timeout=5)
        viewer.figure.canvas.draw()
        assert "damaged chunk" in viewer._problem(viewer.views["broken"])
        assert viewer.views["good"].visible and not viewer.loader.busy
    caplog.clear()  # expected here, while the fixture fails on any other


def test_a_zoom_is_read_in_its_own_draw_and_shown_in_the_next():
    t = np.arange(0, 100, 0.01)
    with open_viewer({"speed": nap.Tsd(t, np.sin(t))}, center=50, span=20) as viewer:
        draw(viewer)
        canvas, loader = viewer.figure.canvas, viewer.loader
        x, y = place(viewer, "speed", 50, 0.5)
        point(viewer, x, y)

        def scroll():
            fields = {"x": x, "y": y, "dx": 0, "dy": -100, "modifiers": ()}
            canvas.submit_event({"event_type": "wheel", **fields})
            canvas._process_events()
            canvas.draw()

        scroll()
        assert viewer.span < 20 and loader.loaded.span == 20 and loader.target == viewer._window
        loader.pending.result(timeout=5)
        canvas.draw()
        assert loader.loaded == viewer._window and not loader.busy

        # Playback reads its clock at the start of a draw, also after a zoom.
        viewer.play()
        viewer._zoom(2)
        viewer._read_ahead()
        assert not loader.busy and loader.loaded != viewer._window


def read_once(viewer):
    """Draw while a frame is missing, and wait for the read that this starts."""
    viewer.figure.canvas.draw()
    viewer.loader.pending.result(timeout=5)


def test_a_drag_in_a_still_window_shows_each_frame_that_is_done(movie):
    path, requests = movie(10)
    video, trials = viz.Video(path, t=np.arange(10)), nap.IntervalSet(0, 9)
    with open_viewer({"camera": video, "trials": trials}, center=4, span=20) as viewer:
        draw(viewer)
        camera, reader = viewer.cameras["camera"], asyncvideo.AsyncVideoReader()
        reader.instant = False
        viewer.seek(5)
        read_once(viewer)
        for frame in 5, 6, 7:
            viewer.seek(frame + 1)  # goes on before the frame is there
            reader.futures[frame].set_result(np.zeros((1, 12, 16, 3), dtype=np.uint8))
            read_once(viewer)
            read_once(viewer)
            assert camera.index == frame and requests[-1] == frame + 1
        reader.futures[8].set_result(np.zeros((1, 12, 16, 3), dtype=np.uint8))
        draw(viewer)
        assert camera.index == 8 and requests == [4, 5, 6, 7, 8]


def test_a_slow_movie_holds_up_neither_another_nor_a_new_look(movie):
    path, requests = movie(20)
    t = np.arange(0, 10, 0.1)
    slow, quick = viz.Video(path, t=np.arange(20)), viz.Video(path, t=np.arange(20) / 2)
    lfp = nap.TsdFrame(t=t, d=np.sin(t[:, None] + np.arange(3)))
    with open_viewer({"slow": slow, "quick": quick, "lfp": lfp}, center=4, span=20) as viewer:
        draw(viewer)
        reader, panel = asyncvideo.AsyncVideoReader(), viewer.panels[0]
        reader.instant = False
        viewer.seek(6)
        read_once(viewer)
        reader.futures[12].set_result(np.zeros((1, 12, 16, 3), dtype=np.uint8))
        read_once(viewer)
        viewer.set_heatmap("lfp")
        assert panel.graphic is None  # no image yet
        read_once(viewer)
        read_once(viewer)
        assert viewer.frame_indices == {"slow": None, "quick": 12} and panel.graphic.visible
        reader.futures[6].set_result(np.zeros((1, 12, 16, 3), dtype=np.uint8))
        draw(viewer)
        assert viewer.frame_indices == {"slow": 6, "quick": 12} and requests == [4, 8, 6, 12]


def test_a_late_frame_never_takes_the_place_of_a_closer_one(movie, wall, monkeypatch):
    path, requests = movie(10)
    video, trials = viz.Video(path, t=np.arange(10)), nap.IntervalSet(0, 9)
    with open_viewer({"camera": video, "trials": trials}, center=4, span=2) as viewer:
        draw(viewer)
        camera, reader = viewer.cameras["camera"], asyncvideo.AsyncVideoReader()
        monkeypatch.setattr(camera, "update", Mock(wraps=camera.update))
        viewer.play()
        wall[0] += 1
        viewer.figure.canvas.draw()
        viewer.loader.pending.result(timeout=5)  # frame 5 is there
        viewer.pause()  # but not on display yet
        draw(viewer)
        assert viewer.time == 4 and camera.index == 4 and requests == [4, 5]

        reader.instant = False
        viewer.play()
        wall[0] += 1
        viewer.figure.canvas.draw()
        viewer.pause()
        viewer.loader.pending.result(timeout=5)
        reader.futures[5].set_result(np.zeros((1, 12, 16, 3), dtype=np.uint8))
        reader.instant = True
        viewer.center = 3
        draw(viewer)
        assert [call.args[0] for call in camera.update.call_args_list] == [3]


def test_refit_restores_a_zoomed_video_camera(rgb_camera, widgets):
    path, _ = rgb_camera
    video = viz.Video(path, t=[1, 1.3, 2])
    with open_viewer(
        {"camera": video, "session": nap.IntervalSet(0, 4)}, center=1, span=1
    ) as viewer:
        draw(viewer)
        view = viewer.views["camera"]
        camera = view.subplot.camera
        fitted = camera.zoom, camera.local.x
        camera.zoom = 4
        camera.local.x += 2
        corner_menu(viewer, widgets, view, "Fit to the data")
        assert (camera.zoom, camera.local.x) == fitted
        camera.zoom = 4
        camera.local.x += 2
        viewer.seek(3)
        draw(viewer)
        viewer.reset()  # the image is hidden until the camera returns to coverage
        viewer.seek(1)
        draw(viewer)
        assert (camera.zoom, camera.local.x) == fitted


def test_a_drag_moves_the_picture_of_a_camera(rgb_camera):
    path, _ = rgb_camera
    with open_viewer({"camera": viz.Video(path, t=[1, 1.3, 2])}, center=1, span=1) as v:
        draw(v)
        view = v.views["camera"]
        view.subplot.controller.damping = 0
        left, top, width, height = view.subplot.viewport.rect
        x, y, camera = left + width / 2, top + height / 2, view.subplot.camera
        before = camera.local.x
        drag(v, y, x, x + width / 4)
        assert camera.local.x < before - camera.width / 5


def test_pose_points_alone_need_no_extra_panel_or_connections(rgb_camera, widgets):
    path, requests = rgb_camera
    pose = nap.TsdFrame(t=[1, 1.3, 2], d=[[2, 5], [4, 1], [3, 7]], columns=["paw_x", "paw_y"])
    video = viz.Video(path, pose.t, pose=pose)
    with open_viewer({"camera": video}, center=1.3, span=1) as v:
        draw(v)
        cam = v.cameras["camera"]
        assert not v.panels and cam.connections is None
        assert cam.points.visible and cam.points.data.buffer.draw_range == (0, 1)
        np.testing.assert_array_equal(cam.points.data.value[0, :2], [4, 1])
        inspect(v, widgets, "camera")
        menu(v, widgets, "points")
        assert "links" not in widgets and not cam.points.visible
        menu(v, widgets, "points")
        assert cam.points.visible and requests == [1]


def test_video_pose_skips_missing_points_and_incident_lines(rgb_camera):
    path, requests = rgb_camera
    # Interleave non-coordinate data and reverse some pairs in the original frame.
    pose = nap.TsdFrame(
        t=[1, 1.3, 2],
        columns=["ear_y", "nose_x", "tail_x", "ear_x", "score", "nose_y", "tail_y"],
        d=[
            [2, 12, 6, 3, 0.5, 2, 9],
            [4, np.nan, 5, 3, 0.6, 2, 9],
            [np.inf, 16, -1, 6, 0.7, 8, 9],
        ],
    )
    video = viz.Video(path, pose.t, pose=pose, connections=[("ear", "nose"), ("tail", "ear")])
    with open_viewer({"video": video, "events": nap.Ts(t=[0, 3])}, center=1, span=1) as v:
        draw(v)
        cam = v.cameras["video"]
        points, lines = cam.points, cam.connections
        np.testing.assert_array_equal(points.data.value[:3, :2], [[3, 2], [12, 2], [6, 9]])
        assert lines.data.buffer.draw_range == (0, 6)
        assert np.isnan(lines.data.value[2, :2]).all()
        # On a 16 x 12 black frame the horizontal edge is near the top.
        _, _, width, height = cam.subplot.viewport.rect
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            image = v.figure.export_numpy()[: int(height), :, :3]
            for color in (*(palette("dark").comparisons[:3]), palette("dark").text):
                assert np.any(np.all(image == rgb(color), axis=2))
            x, y = int(width / 2), round(height / 2 + (2.5 - 6) * width / 16)
            assert image[y - 2 : y + 3, x].any()
            assert not image[
                y + 5 : round(height / 2 + 6 * width / 16) - 1, x
            ].any()  # no extra nose-to-tail line
        v.seek(1.9)
        draw(v)
        assert points.data.buffer.draw_range == (0, 2)
        assert lines.data.buffer.draw_range == (0, 3)
        np.testing.assert_array_equal(lines.data.value[:2, :2], [[5, 9], [3, 4]])
        v.seek(2)
        draw(v)
        assert cam.graphic.visible and not points.visible and not lines.visible
        v.seek(1)
        draw(v)
        assert points.visible and lines.visible
        v.seek(0)
        draw(v)
        assert not cam.graphic.visible and not points.visible and not lines.visible
        v.seek(1)
        draw(v)
        assert points.visible and lines.visible and requests == [0, 1, 2, 0]


@pytest.fixture
def tracked(rgb_camera, widgets):
    """The open inspector of a camera that follows two linked body parts, and its decodes.

    The paw is lost in the second of the three frames.
    """
    path, requests = rgb_camera
    pose = nap.TsdFrame(
        t=[1, 1.5, 2],
        d=[[2, 5, 8, 3], [np.nan, 1, 8, 4], [3, 7, 9, 2]],
        columns=["paw_x", "paw_y", "nose_x", "nose_y"],
    )
    video = viz.Video(path, pose.t, pose=pose, connections=[("paw", "nose")])
    with open_viewer({"camera": video, "trials": nap.IntervalSet(0, 4)}, center=1, span=1) as v:
        inspect(v, widgets, "camera")
        yield v, v.cameras["camera"], requests


def written(viewer):
    """What the inspector says at this moment, line by line."""
    lines = {}

    def text(widgets, x, y, words, ink, *, right=False, bold=False):
        lines.setdefault(round(y), []).append((x, words))

    viewer.figure.canvas.draw()  # shows the last change
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("viz.style.widgets.Widgets.text", text)
        viewer.figure.canvas.draw()
    return [" ".join(words for _, words in sorted(line)).strip() for line in lines.values()]


def seen(viewer, x, y):
    """The color of one pixel on the canvas."""
    return np.asarray(viewer.figure.canvas.draw())[int(y), int(x), :3].tolist()


def dots(viewer, camera):
    """Where each body part lies on the canvas and the color of its point."""
    places = {}
    for part, (x, y, *_) in zip(camera.parts, camera.points.data.value):
        x, y = camera.subplot.map_world_to_screen((x, y, 0))[:2]
        places[camera.video.parts[part]] = x, y
    return places, {part: seen(viewer, *place) for part, place in places.items()}


def test_the_inspector_of_a_video_follows_its_frames(tracked):
    v, camera, requests = tracked
    for center, frame, paw, nose in (
        (0.5, None, "paw", "nose"),
        (1, 0, "paw 2 5", "nose 8 3"),
        (1.9, 1, "paw", "nose 8 4"),
        (2, 2, "paw 3 7", "nose 9 2"),
        (2.5, None, "paw", "nose"),
    ):
        v.seek(center)
        draw(v)
        lines = written(v)
        assert paw in lines and nose in lines, center
        assert camera.graphic.visible == (frame is not None), center
        assert frame in (None, camera.index), center
    assert requests == [0, 1, 2]


def test_the_inspector_lists_the_points_of_the_frame_on_display(tracked):
    v, camera, _ = tracked
    reader = asyncvideo.AsyncVideoReader()
    reader.instant = False
    v.seek(2)
    v.figure.canvas.draw()
    v.loader.pending.result(timeout=5)  # the trials are there, the frame is not
    waiting = written(v)
    assert camera.graphic.visible and camera.index == 0
    reader.futures[2].set_result(np.zeros((1, 12, 16, 3), dtype=np.uint8))
    draw(v)
    assert camera.index == 2 and "paw 3 7" in written(v)
    assert "paw 2 5" in waiting


def test_brightness_and_contrast_change_the_picture_alone(rgb_camera, widgets):
    path, requests = rgb_camera
    asyncvideo.AsyncVideoReader().shape = (201, 12, 16, 3)  # each frame as gray as its index
    video, trials = viz.Video(path, t=np.arange(201)), nap.IntervalSet(0, 300)
    with open_viewer({"camera": video, "trials": trials}, center=100, span=10) as v:
        inspect(v, widgets, "camera")
        window, reads = v._window, log_reads(v)
        left, top, width, height = v.views["camera"].subplot.viewport.rect

        def gray():
            return seen(v, left + width / 2, top + height / 2)[0]

        assert gray() == 100
        enter(v, widgets, "brightness", "1.5")
        assert gray() == pytest.approx(150, abs=1)
        enter(v, widgets, "contrast", "2")
        assert gray() == pytest.approx(127.5 + 2 * (150 - 127.5), abs=1)
        x, y = middle(widgets["brightness"])
        drag(v, y, x, x - 20, x - 40)
        bright = 1.5 * np.exp(-40 / 80)
        assert gray() == pytest.approx(127.5 + 2 * (100 * bright - 127.5), abs=1)
        assert v._window == window and requests == [100] and not reads
        enter(v, widgets, "contrast", "0")  # would leave nothing to see
        assert v.views["camera"].marks.contrast == 2
        enter(v, widgets, "contrast", "1")
        v.seek(120)  # the next frame looks the same way
        draw(v)
        assert gray() == pytest.approx(120 * bright, abs=1) and requests == [100, 120]


class Planes(FakeReader):
    """Answer like most movies: a plane of brightness and two smaller ones of color."""

    colorspace = "yuv420p"

    def __getitem__(self, index):
        self.requests.append(index)
        frame = Future()
        gray = np.full((1, 12, 16), 102, dtype=np.uint8)  # 100, as 16 is black and 235 white
        color = np.full((1, 6, 8), 128, dtype=np.uint8)
        frame.set_result((gray, color, color))
        return frame


def test_a_movie_of_color_planes_has_an_inspector_too(monkeypatch, mp4_path, widgets):
    reader = Planes((3, 12, 16, 3))
    monkeypatch.setattr("asyncvideo.AsyncVideoReader", lambda *args, **options: reader)
    with open_viewer({"camera": viz.Video(mp4_path, t=[1, 1.5, 2])}, center=1, span=1) as v:
        draw(v)
        inspect(v, widgets, "camera")
        assert any("16 × 12" in line for line in written(v))
        left, top, width, height = v.views["camera"].subplot.viewport.rect
        center = left + width / 2, top + height / 2
        np.testing.assert_allclose(seen(v, *center), 100, atol=4)
        enter(v, widgets, "brightness", "1.5")
        np.testing.assert_allclose(seen(v, *center), 150, atol=4)


def test_points_and_links_of_a_video_switch_on_their_own(tracked, widgets):
    v, camera, requests = tracked
    window = v._window
    menu(v, widgets, "points")
    assert not camera.points.visible and camera.connections.visible
    menu(v, widgets, "links")
    assert not camera.points.visible and not camera.connections.visible
    menu(v, widgets, "points")
    assert camera.points.visible and not camera.connections.visible
    assert v._window == window and requests == [0]
    v.seek(2)
    draw(v)
    assert camera.points.visible and not camera.connections.visible


def test_the_table_of_a_video_keeps_the_positions_of_hidden_points(tracked, widgets):
    v, camera, _ = tracked
    menu(v, widgets, "points")
    assert camera.connections.visible and "paw 2 5" in written(v)


def test_points_take_one_color_or_one_each_or_a_body_part_its_own(tracked, widgets):
    v, camera, requests = tracked
    window, chosen = v._window, rgb(v.palette.stack)
    _, each = dots(v, camera)
    assert each["paw"] != each["nose"]
    menu(v, widgets, "source", "item0")
    assert len(set(map(tuple, dots(v, camera)[1].values()))) == 1
    menu(v, widgets, "color", "swatch1")
    assert dots(v, camera)[1] == {"paw": chosen, "nose": chosen}
    menu(v, widgets, "source", "item1")
    assert dots(v, camera)[1] == each
    menu(v, widgets, "swatch0", "swatch1")
    assert dots(v, camera)[1] == {"paw": chosen, "nose": each["nose"]}
    assert v._window == window and requests == [0]
    v.seek(1.5)
    draw(v)
    assert dots(v, camera)[1] == {"nose": each["nose"]}  # still, without the paw before it
    v.seek(2)
    draw(v)
    assert dots(v, camera)[1] == {"paw": chosen, "nose": each["nose"]}
    menu(v, widgets, "swatch0", "auto")
    assert dots(v, camera)[1] == each


def test_one_color_for_all_points_is_the_one_that_its_line_shows(tracked, widgets):
    v, camera, _ = tracked
    menu(v, widgets, "source")
    (_, top), (right, bottom) = widgets["item0"]
    offered = seen(v, right - 26, (top + bottom) / 2)
    menu(v, widgets, "item0")
    for color in dots(v, camera)[1].values():
        np.testing.assert_allclose(color, offered, atol=1)  # ImGui rounds in linear light


def test_a_body_part_is_selected_in_the_picture_or_in_the_table(tracked, widgets):
    v, camera, _ = tracked
    x, y = dots(v, camera)[0]["nose"]
    drag(v, y, x)
    assert v.selected is camera and camera.picked == 1
    assert "nose 8 3" in written(v)
    refresh(v, widgets)
    menu(v, widgets, "row0")
    assert camera.picked == 0 and "paw 2 5" in written(v)
    v.seek(1.5)
    draw(v)
    assert camera.picked == 0 and "paw 2 5" not in written(v)  # lost in this frame
    menu(v, widgets, "row0")
    assert v.selected is None and camera.picked is None


@pytest.mark.parametrize("x", [0.5, 8, 15.5])
def test_the_name_of_a_body_part_is_all_in_view(rgb_camera, x):
    name = "right hind paw"
    pose = nap.TsdFrame(t=[1, 1.5, 2], d=[[x, 6]] * 3, columns=[f"{name}_x", f"{name}_y"])
    video = viz.Video(rgb_camera[0], pose.t, pose=pose)
    with open_viewer({"camera": video, "trials": nap.IntervalSet(0, 4)}, center=1, span=1) as v:
        draw(v)
        camera = v.views["camera"]
        x, y = dots(v, camera)[0][name]
        point(v, x, y)
        texts = {args[-1]: args[0] for call, args in overlaid(v) if call == "add_text"}
        start, _ = texts[name]
        end, (left, _, width, _) = start + text_width(name), camera.subplot.viewport.rect
        assert left < start < end < left + width
        assert end < x - 8 or start > x + 8  # beside the point


def test_a_video_without_pose_offers_its_picture_alone(rgb_camera, widgets):
    path, _ = rgb_camera
    with open_viewer({"camera": viz.Video(path, t=[1, 1.5, 2])}, center=1, span=1) as v:
        inspect(v, widgets, "camera")
        assert {"brightness", "contrast"} <= widgets.keys()
        assert not {"source", "color", "points", "links", "column0", "row0"} & widgets.keys()
        with pytest.raises(ValueError, match="no body parts"):
            v.set_color("camera", "red")


def test_intervals_alone_and_coalesced_seeks():
    ep = nap.IntervalSet(start=[1, 4, 9], end=[3, 6, 10])
    with open_viewer({"epochs": ep}, center=2, span=1) as viewer:
        draw(viewer)
        panel = viewer.panels[0]
        assert panel.graphic.visible
        track = viewer.tracks[0]
        read = track.read
        requests = []

        def record(window):
            requests.append(window.center)
            return read(window)

        track.read = record
        viewer.seek(5)
        with pending_read(viewer, track):
            for center in (4, 6, 7, 9.5):
                viewer.seek(center)
                viewer.figure.canvas.draw()
        draw(viewer)
        assert requests == [5, 9.5]
        assert viewer.center == 9.5
        assert (panel.primary.data.first, len(panel.primary.data.bounds)) == (2, 1)
        viewer.seek(7)
        draw(viewer)
        assert not panel.graphic.visible


def test_a_long_read_stops_only_for_a_much_shorter_window():
    values = np.arange(20_000)
    signal = nap.TsdFrame(t=values / 100, d=values[:, None])
    with open_viewer({"signal": signal}, center=50, span=1) as viewer:
        draw(viewer)
        track = viewer.panels[0].track
        viewer.center, viewer.span = 50, 90
        with pending_read(viewer, track):
            viewer.center = 60  # a pan costs the same, so the read finishes and is drawn
        with pytest.raises(Abandoned), pending_read(viewer, track):
            viewer.seek(60, 1)
        draw(viewer)
        assert viewer.loader.loaded.span == 1
    stop = Event()
    stop.set()
    image = Track("image", signal).frame_reader(None, "mean")
    with pytest.raises(Abandoned):
        image.read(Window(50, 90, 100, stop))


def test_closing_the_window_stops_a_long_read():
    signal = nap.Tsd(t=np.arange(20_000) / 100, d=np.arange(20_000))
    with (
        open_viewer({"signal": signal}, center=50, span=90) as viewer,
        pytest.raises(Abandoned),
        pending_read(viewer, viewer.panels[0].track),
    ):
        viewer.close()


def test_a_look_chosen_during_a_read_waits_for_its_own():
    signals = nap.TsdFrame(t=np.arange(1000) / 100, d=np.ones((1000, 3)))
    with open_viewer({"signals": signals}, center=2, span=2) as viewer:
        draw(viewer)
        panel = viewer.panels[0]
        viewer.seek(6)
        with pending_read(viewer, panel.track):
            viewer.set_heatmap("signals")
            assert viewer._view_waiting(panel) > 0
        draw(viewer)
        assert viewer._view_waiting(panel) == 0


def test_a_fit_right_after_a_seek_waits_for_the_new_samples():
    t = np.arange(0, 60, 0.01)
    lfp = nap.Tsd(t=t, d=np.where(t < 30, 1, 100) * np.sin(9 * t))
    with open_viewer({"lfp": lfp}, center=5, span=2) as viewer:
        draw(viewer)
        quiet = viewer.panels[0].scale.span
        viewer.seek(45)
        viewer.refit("lfp")
        draw(viewer)
        assert viewer.panels[0].scale.span == pytest.approx(100 * quiet, rel=0.05)


def test_limits_that_are_chosen_while_a_fit_waits_for_its_samples_hold():
    t = np.arange(0, 60, 0.01)
    lfp = nap.TsdFrame(t=t, d=np.random.default_rng(0).normal(size=(len(t), 3)))
    objects = {"speed": nap.Tsd(t=t, d=np.sin(t)), "lfp": lfp}
    with open_viewer(objects, center=5, span=2) as viewer:
        speed, image = viewer.views["speed"], viewer.views["lfp"]
        viewer.set_heatmap("lfp")
        for leave in lambda: viewer.seek(45), viewer.reset:
            leave()
            for name in objects:
                viewer.refit(name)
            assert not speed.scale.locked
            viewer.set_scale("speed", limits=(-50, 50))
            viewer.set_color("lfp", limits=(-9, 9))
            draw(viewer)
            assert (speed.scale.center, speed.scale.spacing) == (0, 100)
            assert image.paint.limits == (-9, 9)
        viewer.refit("lfp")
        assert image.paint.limits[1] < 5


def test_another_scale_that_is_chosen_while_a_fit_waits_fits_the_new_samples():
    t = np.arange(0, 60, 0.01)
    size = np.where(t < 30, 1, 100)[:, None]
    lfp = nap.TsdFrame(t=t, d=size * np.sin(9 * t[:, None] + [0, 1, 2]))
    with open_viewer({"lfp": lfp}, center=45, span=2) as viewer:
        draw(viewer)
        scale = lambda: viewer.panels[0].scale.row(0)
        loud = scale().span
        viewer.views["lfp"].set_gain(8)
        viewer.seek(5)
        viewer.refit("lfp")
        viewer.set_scale("lfp", "independent")
        draw(viewer)
        assert scale().span == pytest.approx(loud / 100, rel=0.05) and scale().gain == 1
        viewer.views["lfp"].set_gain(8)
        viewer.seek(45)
        viewer.reset()
        viewer.set_scale("lfp")
        draw(viewer)
        assert scale().span == pytest.approx(loud, rel=0.05) and scale().gain == 1


def test_an_unknown_name_is_told():
    with open_viewer({"licks": nap.Ts([0, 1])}) as viewer:
        calls = viewer.inspect, viewer.hide, viewer.set_color, viewer.refit, viewer.maximize
        for call in calls:
            with pytest.raises(ValueError, match="No view is called 'lick'"):
                call("lick")


def test_a_name_that_is_no_name_is_told_as_well():
    laps = nap.IntervalSet([0, 2], [1, 3], metadata={"side": ["L", "R"]})
    with open_viewer({"laps": laps}) as viewer:
        color = lambda name, field: viewer.set_color(name, by=field)
        for call in viewer.show_fields, viewer.group_intervals, color:
            for wrong in ["side"], "sid", laps["side"]:
                with pytest.raises(ValueError, match="field|follow"):
                    call("laps", wrong)


def test_drag_that_seeks_every_frame_keeps_loading():
    # Controls.draw seeks during the ImGui pass, after _animate has submitted the read
    # for that frame. Each finished read must still be drawn at its own times.
    with open_viewer({"epochs": nap.IntervalSet(0, 100)}, center=10, span=2) as viewer:
        draw(viewer)
        loaded = []
        for _ in range(10):
            if viewer.loader.pending is not None:
                viewer.loader.pending.result(timeout=5)
            viewer.figure.canvas.draw()
            loaded.append(viewer.loader.loaded.center)
            viewer.center += 0.1
        # One frame submits a read and the next draws it, so the data trails by a frame.
        np.testing.assert_allclose(loaded[2:], 10 + 0.1 * np.arange(1, 9))


def test_theme_and_units_are_checked_before_opening_a_figure():
    objects = {"licks": nap.Ts(t=[0, 1])}
    with pytest.raises(ValueError, match="same as text"):
        viz.show({1: objects["licks"], "1": objects["licks"]}, center=0, span=1)
    with pytest.raises(ValueError, match="theme"):
        viz.show(objects, center=0, span=1, theme="sepia")
    with pytest.raises(ValueError, match="units.*'licks' to 'mV'"):
        viz.show(objects, center=0, span=1, units={"licks": "mV"})
    with open_viewer({1: nap.Tsd(t=[0, 1], d=[0, 1])}, units={1: "cm"}) as viewer:
        assert viewer.panels[0].unit == "cm"


def test_a_loaded_file_opens_on_its_first_seconds():
    class File(UserDict):
        """Like an NWB file in Pynapple, which builds an object when it is read by name."""

        def __getitem__(self, name):
            return nap.Ts(t=self.data[name])

        def items(self):
            return self.data.items()

    for times, given, center, span in (
        ([600, 640], {}, 605, 10),
        ([3, 5], {}, 4, 2),
        ([3, 5], {"span": 30}, 4, 30),
    ):
        with open_viewer(File(licks=times), **given) as viewer:
            draw(viewer)
            assert (viewer.center, viewer.span) == (center, span)


def test_a_notebook_shows_the_canvas_and_a_menu_names_the_public_type():
    class _LazyTsGroup(nap.TsGroup):
        """Like the units that Pynapple reads from a file."""

    with open_viewer({"units": _LazyTsGroup({3: nap.Ts(t=[0, 1])})}) as viewer:
        assert viewer.views["units"].type_name == "TsGroup"
        assert viewer._repr_mimebundle_(include=None) == {"text/plain": repr(viewer)}
        widget = {"application/vnd.jupyter.widget-view+json": {}}
        viewer.figure.canvas._repr_mimebundle_ = lambda **options: widget
        assert viewer._repr_mimebundle_(include=None) is widget


def test_viz_loads_imgui_before_a_script_loads_fastplotlib():
    names = "imgui_bundle", "fastplotlib", "pygfx"
    code = f"import sys, viz; print(*(name in sys.modules for name in {names}))"
    out = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert out.stdout.split() == ["True", "False", "False"], out.stderr


def test_guides_sit_in_the_plots_and_theme_switch_reuses_graphics(labels):
    t = np.linspace(0, 10, 301)
    inputs = {
        "signal": nap.Tsd(t=t, d=10 + np.cos(t)),
        "events": nap.Ts(t=[1, 2, 3]),
        "epochs": nap.IntervalSet([1, 5], [3, 9]),
    }
    with open_viewer(inputs, center=5, span=10, units={"signal": "mV"}) as viewer:
        draw(viewer)
        assert viewer.theme == "dark" and viewer.guides is False
        signal, events, epochs = viewer.panels
        assert signal.scale.center == pytest.approx(10, abs=0.001)
        assert signal.unit == "mV"
        assert events.unit == epochs.unit == ""
        canvas = viewer.figure.canvas

        def marked():
            """The labels in the plots."""
            labels.clear()
            canvas.draw()
            return labels

        assert not marked()
        viewer.guides = True
        for width in (940, 460):
            canvas.set_logical_size(width, 420)
            draw(viewer)
            rects = [p.subplot.viewport.rect for p in (signal, events)]
            assert {(x, w) for x, y, w, h in rects} == {(0, width)}
            assert viewer.loader.loaded.pixels == viewer._pixels == width
            # All of them at the right edge of the only plot that has values.
            top, *others = [text for text, _, y in sorted(marked(), key=lambda mark: mark[2])]
            assert top.endswith(" mV") and others and not any("mV" in text for text in others)
            bottom = signal.subplot.viewport.rect[3]
            assert all(x == width - 10 and y < bottom for _, x, y in labels)
        graphics = [p.graphic for p in viewer.panels]
        loaded = viewer.loader.loaded
        viewer.controls.switch_theme()
        draw(viewer)
        assert viewer.theme == "light"
        assert viewer.loader.loaded is loaded
        assert [p.graphic for p in viewer.panels] == graphics
        assert all(p.colors == viewer.palette for p in viewer.panels)
        assert np.asarray(canvas.draw())[40, 10, 0] > 200
        viewer.controls.switch_theme()
        draw(viewer)
        assert np.asarray(canvas.draw())[40, 10, 0] < 60
        viewer.guides = False
        draw(viewer)
        assert not marked()
        assert (viewer.center, viewer.span) == (5, 10)


def test_a_gain_stays_with_its_stack_and_reset_refits_both_panels():
    t = np.linspace(0, 1, 51)
    inputs = {
        "raw": nap.TsdFrame(t=t, d=np.column_stack([t, -t])),
        "other": nap.Tsd(t=[0, 1, 2, 3], d=[0, 1, 0, 100]),
    }
    with open_viewer(inputs, center=0.5, span=1, guides=True, theme="light") as viewer:
        draw(viewer)
        stack, other = viewer.panels
        opening = other.scale.spacing
        loaded = viewer.loader.loaded
        original = stack.graphic
        initial = stack.graphic.data.value.copy()
        stack.set_gain(2)
        assert stack.scale.gain == 2 and other.scale.gain == 1
        assert stack.graphic.data.value[50, 1] == pytest.approx(initial[50, 1] * 2)
        assert stack.graphic.data.value[52, 1] == -1  # second baseline stays put
        stack.set_gain(1)
        np.testing.assert_array_equal(initial, stack.graphic.data.value)
        assert viewer.loader.loaded is loaded and stack.graphic is original

        stack.set_gain(2)
        viewer.seek(2.5)
        draw(viewer)
        assert other.scale.spacing > 50 * opening
        assert stack.scale.gain == 2
        viewer.seek(0.5)
        viewer.reset()
        draw(viewer)
        assert stack.scale.gain == 1 and other.scale.spacing == opening


def test_themes_are_independent_between_figures():
    data = {"events": nap.Ts(t=[0, 1])}
    with (
        open_viewer(data, center=0.5, span=1) as first,
        open_viewer(data, center=0.5, span=1, theme="light") as second,
    ):
        draw(first)
        draw(second)
        for viewer in first, second:
            viewer.controls.switch_theme()
            draw(viewer)
        assert first.theme == "light" and second.theme == "dark"
        # Check both the plot and the ImGui bar after switching contexts.
        light = np.asarray(first.figure.canvas.draw())
        dark = np.asarray(second.figure.canvas.draw())
        for row in (50, -4):
            assert light[row, 180, 0] > 200
            assert dark[row, 180, 0] < 60
        # ImGui draws the bar in the very color that pygfx gives the plots.
        assert np.abs(dark[-4, 180, :3].astype(int) - dark[50, 180, :3]).max() <= 1


def test_an_overlay_is_added_hidden_and_recolored_without_seeking(widgets):
    inputs = {
        "raw": nap.Tsd(t=[0, 1, 2], d=[1, 2, 3]),
        "filtered": nap.Tsd(t=[0, 2], d=[2, 3]),
        "trials": nap.IntervalSet(0.5, 1.5),
    }
    with open_viewer(inputs, center=1, span=2) as v:
        inspect(v, widgets, "raw")  # makes the plots narrower, once
        v.hide("filtered")
        loaded = v.loader.loaded
        refresh(v, widgets)
        menu(v, widgets, "add", "filtered")
        layer = v.panels[0].layers["filtered"]
        assert layer.graphic.visible
        menu(v, widgets, "eye filtered")
        assert not layer.graphic.visible
        menu(v, widgets, "layer filtered", "swatch1")
        assert layer.color == v.palette.stack
        menu(v, widgets, "eye filtered")
        assert layer.graphic.visible
        assert v.loader.loaded is loaded and (v.center, v.span) == (1, 2)
