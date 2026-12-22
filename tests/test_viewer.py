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

import viz
from tests._offscreen import (
    click,
    drag,
    draw,
    log_reads,
    menu,
    pending_read,
    point,
    send,
    sliders,
)
from viz.adapters import Track
from viz.reductions import Abandoned, Window
from viz.viewer import FPS, IDLE_FPS

pytestmark = pytest.mark.usefixtures("offscreen")


def test_playback_reanchors_on_seek_and_speed_change(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.clock.perf_counter", lambda: now)
    viewer = viz.show({"epochs": nap.IntervalSet(0, 10)}, center=1, span=2)
    try:
        draw(viewer)
        viewer.play(speed=0.5)
        now += 2
        draw(viewer)
        assert viewer.center == 2
        viewer.seek(6)
        now += 1
        draw(viewer)
        assert viewer.center == 6.5
        viewer.play(speed=2)
        now += 2
        draw(viewer)
        assert viewer.center == 10 and not viewer.playing
    finally:
        viewer.close()


def test_clock_attributes_are_checked_and_never_make_playback_jump(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.clock.perf_counter", lambda: now)
    viewer = viz.show({"epochs": nap.IntervalSet(0, 100)}, center=1, span=2)
    try:
        draw(viewer)
        viewer.play()
        now += 10
        viewer.speed = 8
        now += 1
        draw(viewer)
        assert viewer.center == 19  # 10 s at 1x, then 1 s at 8x
        viewer.center = 50
        now += 1
        draw(viewer)
        assert viewer.center == 58
        viewer.pause()
        viewer.center, viewer.span = 500, 4
        draw(viewer)
        assert (viewer.center, viewer.span) == (100, 4)
        for name, value in ("speed", 0), ("speed", np.nan), ("span", 0), ("center", np.nan):
            with pytest.raises(ValueError):
                setattr(viewer, name, value)
    finally:
        viewer.close()


def test_playback_repeats_a_loop(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.clock.perf_counter", lambda: now)
    viewer = viz.show({"epochs": nap.IntervalSet(0, 10)}, center=5, span=2)
    try:
        draw(viewer)
        with pytest.raises(ValueError):
            viewer.loop = 6, 4
        viewer.loop = 4, 6
        viewer.play()
        now += 1.5
        draw(viewer)
        assert viewer.center == 4.5  # 0.5 s past the end comes back around
        now += 1
        draw(viewer)
        assert viewer.center == 5.5 and viewer.playing
        viewer.seek(8)  # a seek past the loop plays on to the end of the data
        now += 5
        draw(viewer)
        assert viewer.center == 10 and not viewer.playing
        viewer.play()  # from the end, start over with the loop
        now += 1
        draw(viewer)
        assert viewer.center == 5
    finally:
        viewer.close()


def test_a_closed_viewer_releases_its_data():
    signal = nap.Tsd(t=[0, 1], d=[0, 1])
    viewer = viz.show({"signal": signal}, center=0.5, span=1)
    draw(viewer)
    viewer.close()
    refs = weakref.ref(viewer), weakref.ref(signal)
    del viewer, signal
    gc.collect()
    assert [ref() for ref in refs] == [None, None]


def test_figure_draws_less_often_at_rest(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: now)
    monkeypatch.setattr("viz.clock.perf_counter", lambda: now)
    viewer = viz.show({"epochs": nap.IntervalSet(0, 10)}, center=1, span=2)
    canvas = viewer.figure.canvas
    rates = []
    monkeypatch.setattr(canvas, "set_update_mode", lambda _, max_fps: rates.append(max_fps))
    try:
        draw(viewer)
        assert not rates  # the full rate lasts for a second after opening
        now += 2
        draw(viewer)
        assert rates == [IDLE_FPS]
        canvas.submit_event({"event_type": "wheel", "x": 5, "y": 5, "dx": 0, "dy": 0})
        canvas._process_events()  # the offscreen canvas has no loop to flush them
        draw(viewer)
        assert rates == [IDLE_FPS, FPS]
        now += 2
        draw(viewer)
        viewer.play()  # playback needs no input to hold the full rate
        now += 2
        draw(viewer)
        assert rates == [IDLE_FPS, FPS, IDLE_FPS, FPS] and viewer.playing
    finally:
        viewer.close()


def press(viewer, key, *modifiers):
    viewer.controls._key({"key": key, "modifiers": modifiers})
    draw(viewer)


def test_lazy_events_inspect_loaded_data_and_jump_on_the_worker(tmp_path, monkeypatch):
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
    viewer = viz.show({"units": group}, center=5, span=0.1)
    try:
        draw(viewer)
        point(viewer, x=510, y=60)
        reads.clear()
        send(viewer, "key_down", key="Shift", modifiers=("Shift",))
        send(viewer, "key_up", key="Shift")
        assert not reads
        press(viewer, "n")
        assert viewer.center == pytest.approx(5.004)
        viewer.seek(5, 0.002)  # the next spike is outside the loaded window
        draw(viewer)
        press(viewer, "n")
        assert viewer.center == pytest.approx(5.004)
        assert reads and current_thread() not in reads

        # A completed jump can still be superseded before the next draw.
        viewer.controls._act("p")
        viewer.seek(6)
        draw(viewer)
        assert viewer.center == 6
    finally:
        viewer.close()


def test_keys_step_jump_and_loop():
    from viz.controls import KEYS

    licks = nap.Ts(t=[1, 2.5, 7])
    trials = nap.IntervalSet(start=[0, 4, 12], end=[3, 9, 15])
    viewer = viz.show({"licks": licks, "trials": trials}, center=5, span=4)
    controls = viewer.controls
    try:
        draw(viewer)
        # Every row of the help overlay is bound to an action.
        assert all(event in controls._bindings for key in KEYS for event in key.events)
        press(viewer, "ArrowRight")
        assert viewer.center == 6
        press(viewer, "ArrowLeft", "Shift")
        assert viewer.center == 2
        press(viewer, "ArrowUp")
        assert viewer.span == 2
        press(viewer, "End")
        assert viewer.center == 15
        press(viewer, "Home")
        assert viewer.center == 0

        # With no plot under the pointer, jumps follow the only IntervalSet.
        press(viewer, "n")
        press(viewer, "ArrowRight", "Control")
        assert viewer.center == 12
        press(viewer, "p")
        assert viewer.center == 4
        point(viewer)  # over the licks
        press(viewer, "n")
        assert viewer.center == 7

        press(viewer, "l")
        assert viewer.loop == (4, 9)  # the trial at the cursor
        press(viewer, "L", "Shift")
        assert viewer.loop is None
        viewer.seek(10)
        press(viewer, "l")
        assert viewer.loop == (9, 11)  # no trial here, so the visible window
        press(viewer, "]")
        press(viewer, "]")
        assert viewer.speed == 4
        press(viewer, "[")
        assert viewer.speed == 2

        # GLFW reports ? as Shift with /. Escape closes the overlay.
        press(viewer, "/", "Shift")
        assert controls.help
        press(viewer, "Escape")
        assert not controls.help
        press(viewer, "r", "Control")  # not ours
        assert viewer.center == 10
        press(viewer, "r")
        assert (viewer.center, viewer.span, viewer.loop) == (5, 4, None)
    finally:
        viewer.close()


def test_jumps_follow_the_interval_set_used_last_and_take_its_loop_along():
    objects = {
        "signal": nap.Tsd(t=[0, 30], d=[0, 1]),
        "epochs": nap.IntervalSet([0, 14], [13, 30]),
        "trials": nap.IntervalSet([5, 10, 20], [8, 12, 22]),
    }
    viewer = viz.show(objects, center=1, span=4)
    try:
        draw(viewer)
        press(viewer, "n")  # no plot is under the pointer, so the top set answers
        assert viewer.center == 14
        x, y, _, height = viewer.views["trials"].subplot.viewport.rect
        point(viewer, x + 300, y + height / 2)
        press(viewer, "p")
        press(viewer, "l")
        assert viewer.center == 10 and viewer.loop == (10, 12)
        point(viewer)  # over the signal, which has no bands
        press(viewer, "n")
        assert viewer.center == 20 and viewer.loop == (20, 22)
        viewer.loop = 20, 21
        press(viewer, "p")
        assert viewer.center == 10 and viewer.loop == (20, 21)  # not a trial, so it stays
    finally:
        viewer.close()


def test_backspace_returns_through_jumps_and_fits_the_traces_again():
    t = np.arange(0, 60, 0.01)
    lfp = nap.TsdFrame(t=t, d=np.outer(np.where(t < 30, 1, 100) * np.sin(9 * t), [1, 2]))
    trials = nap.IntervalSet([10, 35], [12, 38])
    viewer = viz.show({"lfp": lfp, "trials": trials}, center=5, span=2)
    panel = viewer.views["lfp"]

    def view():
        return viewer.center, viewer.span, viewer.loop

    try:
        viewer.loop = 4, 6
        draw(viewer)
        quiet = pytest.approx(panel.scale.span, rel=0.01)
        views = []
        for key in "nnrr":
            views.append(view())
            press(viewer, key)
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
        assert viewer.center == 6  # a refused jump leaves nothing to go back to
        viewer.seek(5)

        # A louder window that arrives after the way back must not widen the range.
        for leave in viewer.back, viewer.reset:
            viewer.jump(40, span=1)
            with pending_read(viewer, panel.track):
                leave()
                viewer.figure.canvas.draw()
            draw(viewer)
            assert (viewer.center, viewer.span) == (5, 2) and panel.scale.span == quiet

        # A gain chosen after the jump stays, and so does a locked range.
        viewer.jump(40)
        press(viewer, "+")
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

        # R takes effect even when a jump and Backspace overtake its read.
        viewer.jump(40)
        with pending_read(viewer, panel.track):
            viewer.reset()
            viewer.jump(10)
            viewer.back()
        draw(viewer)
        scale = panel.scale
        assert (viewer.center, scale.gain, scale.locked, scale.span) == (5, 1, False, quiet)
    finally:
        viewer.close()


def strike(viewer, key, *characters, modifiers=()):
    """What a window sends for a key: its place on a US keyboard, then what it types."""
    canvas = viewer.figure.canvas
    canvas.submit_event({"event_type": "key_down", "key": key, "modifiers": modifiers})
    for character in characters:
        canvas.submit_event({"event_type": "char", "data": character, "modifiers": modifiers})
    send(viewer, "key_up", key=key)


def test_printable_shortcuts_follow_the_typed_character():
    viewer = viz.show({"signal": nap.Tsd(t=[0, 10], d=[0, 1])}, center=5, span=2)
    try:
        draw(viewer)
        strike(viewer, "/", "-")  # the minus of a German keyboard
        assert viewer.panels[0].scale.gain == 0.5 and not viewer.controls.help
        strike(viewer, "-", "?", modifiers=("Shift",))
        assert viewer.controls.help
        strike(viewer, "5", "[", modifiers=("Alt",))
        assert viewer.speed == 0.5
        for key, character in ("]", "}"), ("/", "_"):  # Shift is held to read values
            strike(viewer, key, character, modifiers=("Shift",))
        assert viewer.speed == 1 and viewer.panels[0].scale.gain == 0.25
        strike(viewer, "s", "σ")  # Greek letters keep their place
        assert viewer.guides == "bars"
        strike(viewer, "t", "t", "t", "t")  # a held letter acts once
        assert viewer.theme == "light"
        send(viewer, "key_down", key="t")  # some backends send no character, or a late one
        send(viewer, "char", data="t")
        assert viewer.theme == "dark"
    finally:
        viewer.close()


def test_signs_work_with_shift_in_a_notebook():
    viewer = viz.show({"signal": nap.Tsd(t=[0, 10], d=[0, 1])}, center=5, span=2)
    canvas = viewer.figure.canvas
    try:
        draw(viewer)
        for sign in "{_":  # a browser names the sign itself and types it without modifiers
            canvas.submit_event({"event_type": "key_down", "key": sign, "modifiers": ["Shift"]})
            canvas.submit_event({"event_type": "char", "data": sign})
            send(viewer, "key_up", key=sign)
        assert viewer.speed == 0.5 and viewer.panels[0].scale.gain == 0.5
    finally:
        viewer.close()


def test_held_arrows_and_frame_keys_repeat(rgb_camera, widgets):
    path, _ = rgb_camera
    objects = {"camera": viz.Video(path, t=[1, 1.3, 2]), "epochs": nap.IntervalSet(0, 900)}
    viewer = viz.show(objects, center=1, span=4)
    try:
        draw(viewer)
        strike(viewer, ".", ".", ".")
        assert viewer.center == 2
        strike(viewer, ",", ",")
        assert viewer.center == 1.3
        strike(viewer, ",", "<", modifiers=("Shift",))
        strike(viewer, ".", ">", ">", modifiers=("Shift",))
        assert viewer.center == 2
        strike(viewer, ",", ",")

        send(viewer, "key_down", key="ArrowRight")
        assert viewer.center == 2.3
        limit = perf_counter() + 10
        while viewer.center < 5 and perf_counter() < limit:
            viewer.figure.canvas.draw()
        send(viewer, "key_up", key="ArrowRight")
        released = viewer.center
        assert released > 5
        limit = perf_counter() + 0.2
        while perf_counter() < limit:
            draw(viewer)
        assert viewer.center == released

        # GLFW gives the keypad's Enter a name of its own, which its + shares.
        for _ in range(2):
            click(viewer, widgets["##drag_Time"])
        draw(viewer)
        strike(viewer, chr(335), "+")
        for character in "45":
            send(viewer, "char", data=character)
        strike(viewer, chr(335))
        draw(viewer)
        assert viewer.center == 45
    finally:
        viewer.close()
        viewer.loader.worker.shutdown(wait=True)


def test_held_arrows_repeat_by_the_clock_at_any_frame_rate(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: now)
    viewer = viz.show({"epochs": nap.IntervalSet(0, 900)}, center=1, span=4)
    canvas = viewer.figure.canvas
    try:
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
    finally:
        viewer.close()


def test_escape_leaves_the_menus_then_the_key_list_then_a_maximized_panel(widgets):
    objects = {name: nap.Tsd(t=[0, 10], d=[0, 1]) for name in "ab"}
    viewer = viz.show(objects, center=5, span=2)
    controls = viewer.controls

    def menu_is_open():
        widgets.clear()
        draw(viewer)
        return "Quit" in widgets

    try:
        viewer.maximize("a")
        controls.help = True
        draw(viewer)
        menu(viewer, widgets, "###menu", "Speed  1×")  # the pointer rests on the submenu's row
        strike(viewer, "ArrowDown")
        strike(viewer, " ", " ")
        assert viewer.span == 2 and not viewer.playing and menu_is_open()
        strike(viewer, "Escape")
        assert not menu_is_open() and controls.help
        strike(viewer, "Escape")
        assert not controls.help and viewer.maximized
        strike(viewer, "Escape")
        assert viewer.maximized is None
        strike(viewer, "ArrowDown")
        assert viewer.span == 4

        strike(viewer, "/", "?", modifiers=("Shift",))
        assert controls.help
        drag(viewer, 60, 100)  # a click beside the list
        assert not controls.help and viewer.center == 5
    finally:
        viewer.close()


@pytest.mark.parametrize("data, span", [(nap.IntervalSet(0, 10), 30), (nap.Ts(t=[5]), 4)])
def test_zooming_out_never_shrinks_a_window_wider_than_the_data(data, span):
    viewer = viz.show({"data": data}, center=5, span=span)
    try:
        draw(viewer)
        press(viewer, "ArrowDown")
        assert viewer.span == span
        press(viewer, "ArrowUp")
        assert viewer.span == span / 2
        press(viewer, "ArrowDown")
        assert viewer.span == span
    finally:
        viewer.close()


def test_bar_scrubs_and_takes_exact_times(widgets):
    viewer = viz.show({"epochs": nap.IntervalSet(0, 20_000)}, center=100, span=10)
    try:
        draw(viewer)
        left, right = widgets["##overview"]
        row = (left.y + right.y) / 2
        drag(viewer, row, left.x + 0.9 * (right.x - left.x))
        assert 15_000 < viewer.center < 20_000

        # Dragging the Time field moves a pixel of the plots per pixel of the pointer.
        start, pixel = viewer.center, viewer.span / viewer.pixels
        left, right = widgets["##drag_Time"]
        x = (left.x + right.x) / 2
        drag(viewer, row, x, x + 4, x + 8, x + 12)
        assert viewer.center == pytest.approx(start + 12 * pixel, abs=1e-9)

        # Double-click to type. A float32 widget would return 18000.0 here.
        drag(viewer, row, x)
        drag(viewer, row, x)
        draw(viewer)
        for char in "18000.0004":
            send(viewer, "char", data=char)
        # Punctuation reaches viz even while ImGui has the keyboard.
        send(viewer, "key_down", key=".")
        assert viewer.center == pytest.approx(start + 12 * pixel, abs=1e-9)
        send(viewer, "key_down", key="Enter")
        send(viewer, "key_up", key="Enter")
        assert viewer.center == 18000.0004
    finally:
        viewer.close()


def test_a_press_on_the_thumb_of_the_strip_grabs_it(widgets):
    viewer = viz.show({"epochs": nap.IntervalSet(0, 20_000)}, center=10_000, span=10)
    try:
        draw(viewer)
        left, right = widgets["##overview"]
        row, middle = (left.y + right.y) / 2, (left.x + right.x) // 2
        pixel = 20_000 / (right.x - left.x)
        drag(viewer, row, middle + 6)
        assert viewer.center == 10_000
        drag(viewer, row, middle + 6, middle + 7, middle + 16)
        assert viewer.center == pytest.approx(10_000 + 10 * pixel)
        press(viewer, "Backspace")
        assert viewer.center == 10_000

        # A window over the whole recording leaves nothing to press beside the thumb.
        viewer.seek(10_000, 20_000)
        drag(viewer, row, middle + 100)
        assert viewer.center == pytest.approx((middle + 100 - left.x) * pixel)
    finally:
        viewer.close()


def test_bar_shows_the_visible_time_beside_a_steady_strip_and_opens_the_key_list(widgets):
    viewer = viz.show({"epochs": nap.IntervalSet(0, 20_000)}, center=100, span=10)
    try:

        def visible_time():
            draw(viewer)
            left, strip = (widgets[name] for name in ("##drag_Time", "##overview"))
            x, y = int(left[1].x), int(left[0].y)
            image = np.asarray(viewer.figure.canvas.draw())[y : y + 22, x : int(strip[0].x) - 6]
            return image.copy(), tuple(strip[0])

        ten, strip = visible_time()
        viewer.seek(100, span=0.25)
        quarter, moved = visible_time()
        assert np.ptp(ten[..., 0]) > 50 and (ten != quarter).any()
        assert moved == strip
        for shown in (True, False):
            click(viewer, widgets["?"])
            assert viewer.controls.help is shown
    finally:
        viewer.close()


def test_drag_pans_by_its_whole_distance_from_the_plot_where_it_began():
    frame = nap.TsdFrame(t=[0, 100], d=[[0, 0], [1, 1]])
    trace = nap.Tsd(t=[0, 100], d=[0, 1])
    viewer = viz.show({"xy": frame, "a": trace, "b": trace}, center=50, span=12.8)
    try:
        viewer.set_state_space("xy", 0, 1)
        draw(viewer)

        def pull(start, end):
            tops = [viewer.views[name].subplot.viewport.rect[1] + 60 for name in (start, end)]
            send(viewer, "pointer_move", x=600, y=tops[0], button=0, buttons=())
            send(viewer, "pointer_down", x=600, y=tops[0], button=1, buttons=(1,))
            # Slow at first, since ImGui recognizes a drag only after 6 px.
            for x, y in ((598, tops[0]), (595, tops[0]), (590, tops[0]), (500, tops[1])):
                send(viewer, "pointer_move", x=x, y=y, button=0, buttons=(1,))
            send(viewer, "pointer_up", x=500, y=tops[1], button=1, buttons=())

        pull("a", "b")
        assert viewer.center == pytest.approx(50 + 100 * viewer.span / viewer.pixels)
        viewer.seek(50)
        pull("xy", "a")  # a spatial drag never moves time
        assert viewer.center == 50

        # Not even when the time plots come back in the middle of it.
        pull("a", "b")
        viewer.seek(50)
        viewer.maximize("xy")
        send(viewer, "pointer_down", x=600, y=300, button=1, buttons=(1,))
        send(viewer, "pointer_move", x=560, y=300, button=0, buttons=(1,))
        viewer.maximize()
        send(viewer, "pointer_move", x=520, y=300, button=0, buttons=(1,))
        send(viewer, "pointer_up", x=520, y=300, button=1, buttons=())
        assert viewer.center == 50
    finally:
        viewer.close()


@pytest.mark.parametrize("text", ["nan", "1e999"])
def test_typed_time_must_be_finite(widgets, text):
    viewer = viz.show({"epochs": nap.IntervalSet(0, 10)}, center=4, span=2)
    try:
        draw(viewer)
        for _ in range(2):
            click(viewer, widgets["##drag_Time"])
        draw(viewer)  # the field takes the keyboard one frame after it opens
        for char in text:
            send(viewer, "char", data=char)
        send(viewer, "key_down", key="Enter")
        send(viewer, "key_up", key="Enter")
        assert viewer.center == 4 and not viewer.controls.transport._editing
    finally:
        viewer.close()


@pytest.mark.parametrize(
    "part, method",
    [("transport", "_overview"), ("controls", "_legend"), ("loader", "schedule")],
)
def test_a_failed_draw_is_logged_once_and_the_next_one_works(monkeypatch, caplog, part, method):
    viewer = viz.show({"epochs": nap.IntervalSet(0, 10)}, center=5, span=4)
    canvas = viewer.figure.canvas
    try:
        draw(viewer)
        before = np.asarray(canvas.draw()).copy()
        owner = {
            "loader": viewer.loader,
            "controls": viewer.controls,
            "transport": viewer.controls.transport,
        }[part]
        with monkeypatch.context() as patch:
            patch.setattr(owner, method, Mock(side_effect=RuntimeError("broken")))
            for _ in range(3):
                viewer.seek(5)
                canvas.draw()
            message = np.asarray(canvas.draw())[26:50, :, :3].astype(int)
        assert viewer.error == "RuntimeError · broken"
        red = list(bytes.fromhex(viewer.palette.error[1:]))
        assert (abs(message - red).max(axis=2) < 30).sum() > 50  # whichever part failed
        assert [r.name for r in caplog.records] == ["viz.viewer"]
        caplog.clear()  # expected here, while the fixture fails on any other
        viewer.seek(5)
        draw(viewer)
        np.testing.assert_array_equal(canvas.draw(), before)
    finally:
        viewer.close()


def test_partial_upload_cannot_be_reused_after_reset(monkeypatch, caplog):
    t = np.arange(101.0)
    viewer = viz.show({"a": nap.Tsd(t=t, d=t), "b": nap.Tsd(t=t, d=-t)}, center=5, span=4)
    try:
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
        viewer.reset()
        draw(viewer)
        for panel in viewer.panels:
            assert panel.primary.data.window == viewer.window
            np.testing.assert_array_equal(panel.primary.data.times, t[3:8])
    finally:
        viewer.close()


def settle(viewer, done=lambda: True):
    """Draw until the window has loaded, whether or not every source could be read."""
    for _ in range(500):
        viewer.figure.canvas.draw()
        if viewer.loader.pending is None and viewer.loader.loaded == viewer.window and done():
            return
        if viewer.loader.pending is not None:
            viewer.loader.pending.exception(timeout=5)
    pytest.fail("Window never finished loading")


@pytest.fixture
def failing(monkeypatch):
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
    color = list(bytes.fromhex(viewer.palette.error[1:]))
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
    monkeypatch.setattr("viz.loader.REST", (0, 0))  # only playback tries again by itself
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
        assert viewer.problem(bad) == "OSError · disk gone"  # below its own name
        assert viewer.problem(good) == "bad: OSError"  # short, above healthy data
        assert good.graphic.visible and not bad.graphic.visible and red(viewer, bad)
        assert (good.scale.span, bad.scale.span) == ranges
    count = len(reads)
    settle(viewer)
    assert len(reads) == count  # at rest, nothing is read again
    viewer.remove_layer("good", "bad")
    settle(viewer)
    assert viewer.problem(good) is None and not red(viewer, good)
    viewer.hide("bad")
    assert viewer.error is None
    viewer.show("bad")
    assert logged(caplog) == ["bad"]  # once
    broken.clear()
    viewer.seek(41)
    draw(viewer)
    assert bad.graphic.visible and viewer.problem(bad) is None and not red(viewer, bad)
    assert bad.scale.span == ranges[1]
    broken.set()
    viewer.seek(42)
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
    viewer = viz.show({"raw": frame, "copy": frame}, center=5, span=4)
    try:
        viewer.hide("raw")  # one object under two names, of which one is on screen
        draw(viewer)
        copy = viewer.views["copy"]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("viz.adapters.read_heatmap", Mock(side_effect=OSError("disk gone")))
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
        assert viewer.problem(copy) is None and copy.primary.data is not None
    finally:
        viewer.close()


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
    monkeypatch.setattr("viz.loader.REST", (1e9, 0))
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
        assert viewer.view_waiting(good) > 0 and viewer.view_waiting(bad) == 0
    viewer.pause()
    settle(viewer)
    assert reads == [viewer.center]  # playback had passed over this window
    monkeypatch.setattr("viz.loader.REST", (0, 0))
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
    monkeypatch.setattr("viz.loader.perf_counter", lambda: now)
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
    good, bad = viewer.panels
    draw(viewer)
    broken.set()
    viewer.seek(19)
    with pending_read(viewer, viewer.tracks[1]):
        viewer.seek(20)
    viewer.figure.canvas.draw()
    assert viewer.problem(bad)  # a drag shows it before the last read is done
    settle(viewer)
    plain = red(viewer, bad)
    viewer.seek(30)
    with pending_read(viewer, viewer.tracks[1]):
        assert viewer.error is None and red(viewer, bad) == plain
        viewer.loader.requested -= 1  # as if the read had been running for a second
        assert red(viewer, bad) > plain  # Trying again…
        viewer.seek(35)  # the read in flight fails for a window nobody wants any more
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
    viewer = viz.show(inputs, center=5, span=10)
    long = "file read failed, filename = '/recordings/" + "session/" * 60 + "lfp.h5'"
    try:
        draw(viewer)
        left, right, epochs, events, *_ = viewer.panels
        viewer.set_state_space("left", 0, 1, reference=inputs["epochs"])
        viewer.set_state_space("right", 0, 1)
        assert left.subplot.viewport.rect[2] <= 640
        for reader in (left.state.reader, viewer.tracks[2], *viewer.tracks[4:]):
            reader.read = Mock(side_effect=OSError(long))
        left.state.reader.read_reference = left.state.reader.read
        for source in ("epochs", "rest"):
            viewer.add_layer("events", source=source)
        viewer.seek(6)
        settle(viewer)
        assert viewer.problem(left) == f"OSError · {long}"
        assert viewer.problem(events) == "epochs: OSError, rest: OSError"
        assert red(viewer, left) > 14 and red(viewer, events)  # more than one line
        assert not red(viewer, right)
        viewer.figure.canvas.set_logical_size(300, 400)
        settle(viewer)
        assert left.subplot.viewport.rect[2] <= 150 and red(viewer, left) > 40
        assert sorted(logged(caplog)) == ["epochs", "left", "same"]
    finally:
        viewer.close()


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

    def read(index, get=type(reader).__getitem__):
        future = get(reader, index)
        if index == 1:
            future = Future()
            future.set_exception(RuntimeError("damaged"))
        return late if index == 2 else future

    monkeypatch.setattr(type(reader), "__getitem__", lambda self, index: read(index))
    camera, signal = viz.Video(path, t=[1, 1.5, 2]), nap.Tsd(t=[0, 3], d=[0, 1])
    viewer = viz.show({"camera": camera, "signal": signal}, center=1, span=1)
    try:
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
            assert viewer.problem(view) is None and not red(viewer, view)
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
    finally:
        viewer.close()
        viewer.loader.worker.shutdown(wait=True)


def test_views_hide_from_their_corner_and_return_from_the_menu(widgets):
    from imgui_bundle import icons_fontawesome_6 as icons

    t = np.linspace(0, 10, 301)
    inputs = {
        "signal": nap.Tsd(t=t, d=np.cos(t)),
        "events": nap.Ts(t=[1, 2, 3]),
        "epochs": nap.IntervalSet([1, 5], [3, 9]),
    }
    viewer = viz.show(inputs, center=5, span=10)
    try:
        draw(viewer)
        signal, events, epochs = viewer.panels
        height = signal.subplot.viewport.rect[3]
        # The only interval set starts as bands behind the top plot, without a row.
        assert signal.shade.indices.buffer.draw_range == (0, 2)
        assert events.shade is None and not epochs.visible

        x, y, width, tall = events.subplot.viewport.rect
        point(viewer, x + width / 2, y + tall / 2)
        assert icons.ICON_FA_SLIDERS in widgets  # event panels use the same tools
        click(viewer, widgets[icons.ICON_FA_XMARK])
        assert not events.visible and signal.subplot.viewport.rect[3] > height
        reads = log_reads(viewer)
        viewer.seek(6)
        draw(viewer)
        assert "events" not in reads and viewer.center == 6

        # Without a row, the interval set still takes jumps.
        viewer.seek(2, span=1)
        draw(viewer)
        assert signal.shade.indices.buffer.draw_range == (0, 1)
        press(viewer, "n")
        assert viewer.center == 5

        reads.clear()
        menu(viewer, widgets, "###menu", "events")
        assert events.visible and reads == ["events"]
        assert events.graphic.data.buffer.draw_range == (0, 0) and not events.graphic.visible
        assert signal.subplot.viewport.rect[3] == height
        viewer.seek(2, span=4)
        draw(viewer)
        # At a loaded window the bands are already available for their own row.
        reads.clear()
        viewer.show("epochs")
        draw(viewer)
        assert not reads

        def scene_sizes():
            return [
                (len(plot.scene.children), len(plot.camera.children), len(plot.graphics))
                for plot in (signal.subplot, events.subplot)
            ]

        # Moving the bands should neither reread data nor leave extra graphics.
        before = scene_sizes()
        for _ in range(3):
            viewer.hide("signal")
            draw(viewer)
            assert not reads
            assert events.graphic.data.buffer.draw_range == (0, 3)
            np.testing.assert_array_equal(epochs.bands.ids, [0])
            # The bands move to whichever plot of data is on top.
            assert events.shade.visible and epochs.shade is None
            viewer.show("signal")
            draw(viewer)
            assert signal.shade.visible and "epochs" not in events.layers
            assert scene_sizes() == before and not reads
    finally:
        viewer.close()


@pytest.fixture
def rgb_camera(monkeypatch, tmp_path):
    requests = []

    class Reader:
        shape = (3, 12, 16, 3)
        colorspace = "rgb24"
        closed = False

        def __getitem__(self, index):
            requests.append(index)
            ready = Future()
            ready.set_result(np.full((1, 12, 16, 3), index, dtype=np.uint8))
            return ready

        def shutdown(self, wait):
            self.closed = True

    reader = Reader()
    monkeypatch.setattr("asyncvideo.AsyncVideoReader", lambda *args, **kwargs: reader)
    path = tmp_path / "camera.mp4"
    path.touch()
    yield path, requests
    assert reader.closed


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
    viewer = viz.show({0: video, 1: nap.Ts(t=[0, 3])}, center=0, span=1)
    try:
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
        assert viewer.frame_time(True) is None
        assert viewer.frame_time(True, 0) == 1.3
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
        assert not reads and viewer.frame_indices[0] == 2

        viewer.seek(3)
        draw(viewer)
        assert viewer.frame_indices[0] is None and requests == [0, 1, 2]
    finally:
        viewer.close()
        viewer.loader.worker.shutdown(wait=True)


def test_refit_restores_a_zoomed_video_camera(rgb_camera):
    path, _ = rgb_camera
    video = viz.Video(path, t=[1, 1.3, 2])
    viewer = viz.show({"camera": video, "session": nap.IntervalSet(0, 4)}, center=1, span=1)
    try:
        draw(viewer)
        camera = viewer.views["camera"].subplot.camera
        fitted = camera.zoom, camera.local.x
        camera.zoom = 4
        camera.local.x += 2
        viewer.refit("camera")
        assert (camera.zoom, camera.local.x) == fitted
        camera.zoom = 4
        camera.local.x += 2
        viewer.seek(3)
        draw(viewer)
        viewer.reset()  # the image is hidden until the camera returns to coverage
        draw(viewer)
        assert (camera.zoom, camera.local.x) == fitted
    finally:
        viewer.close()
        viewer.loader.worker.shutdown(wait=True)


def test_pose_points_alone_need_no_extra_panel_or_connections(rgb_camera, widgets):
    path, requests = rgb_camera
    pose = nap.TsdFrame(t=[1, 1.3, 2], d=[[2, 5], [4, 1], [3, 7]], columns=["paw_x", "paw_y"])
    video = viz.Video(path, pose.t, pose=pose)
    v = viz.show({"camera": video}, center=1.3, span=1)
    try:
        draw(v)
        cam = v.cameras["camera"]
        assert not v.panels and cam.connections is None
        assert cam.points.visible and cam.points.data.buffer.draw_range == (0, 1)
        np.testing.assert_array_equal(cam.points.data.value[0, :2], [4, 1])
        drag(v, 14, 20)  # camera name
        draw(v)
        assert "Fit camera" in widgets
        menu(v, widgets, "Pose points")
        assert "Connections" not in widgets and not cam.points.visible
        menu(v, widgets, "Pose points")
        assert cam.points.visible and requests == [1]
    finally:
        v.close()
        v.loader.worker.shutdown(wait=True)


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
    v = viz.show({"video": video, "events": nap.Ts(t=[0, 3])}, center=1, span=1)
    try:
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
            for color in (v.palette.accent, v.palette.comparisons[0]):
                assert np.any(np.all(image == list(bytes.fromhex(color[1:])), axis=2))
            x, y = int(width / 2), round(2.5 * height / 12)
            assert image[y - 2 : y + 3, x].any()
            assert not image[y + 5 :, x].any()  # no extra nose-to-tail line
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
    finally:
        v.close()
        v.loader.worker.shutdown(wait=True)


def test_intervals_alone_and_coalesced_seeks():
    ep = nap.IntervalSet(start=[1, 4, 9], end=[3, 6, 10])
    viewer = viz.show({"epochs": ep}, center=2, span=1)
    try:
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
        np.testing.assert_array_equal(panel.bands.ids, [2])
        viewer.seek(7)
        draw(viewer)
        assert not panel.graphic.visible
    finally:
        viewer.close()


def test_a_long_read_stops_only_for_a_much_shorter_window():
    values = np.arange(20_000)
    signal = nap.TsdFrame(t=values / 100, d=values[:, None])
    viewer = viz.show({"signal": signal}, center=50, span=1)
    try:
        draw(viewer)
        track = viewer.panels[0].track
        viewer.seek(50, 90)
        with pending_read(viewer, track):
            viewer.seek(60)  # a pan costs the same, so the read finishes and is drawn
        with pytest.raises(Abandoned), pending_read(viewer, track):
            viewer.seek(60, 1)
        draw(viewer)
        assert viewer.loader.loaded.span == 1
    finally:
        viewer.close()
    stop = Event()
    stop.set()
    image = Track("image", signal).frame_reader(None, "mean")
    with pytest.raises(Abandoned):
        image.read(Window(50, 90, 100, stop))


def test_drag_that_seeks_every_frame_keeps_loading():
    # Controls.draw seeks during the ImGui pass, after _animate has submitted the read
    # for that frame. Each finished read must still be drawn at its own times.
    viewer = viz.show({"epochs": nap.IntervalSet(0, 100)}, center=10, span=2)
    try:
        draw(viewer)
        loaded = []
        for _ in range(10):
            if viewer.loader.pending is not None:
                viewer.loader.pending.result(timeout=5)
            viewer.figure.canvas.draw()
            loaded.append(viewer.loader.loaded.center)
            viewer.seek(viewer.center + 0.1)
        # One frame submits a read and the next draws it, so the data trails by a frame.
        np.testing.assert_allclose(loaded[2:], 10 + 0.1 * np.arange(1, 9))
    finally:
        viewer.close()


def test_theme_and_units_are_checked_before_opening_a_figure():
    objects = {"licks": nap.Ts(t=[0, 1])}
    with pytest.raises(ValueError, match="distinct"):
        viz.show({1: objects["licks"], "1": objects["licks"]}, center=0, span=1)
    with pytest.raises(ValueError, match="theme"):
        viz.show(objects, center=0, span=1, theme="sepia")
    with pytest.raises(ValueError, match="units"):
        viz.show(objects, center=0, span=1, units={"licks": "mV"})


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
        viewer = viz.show(File(licks=times), **given)
        try:
            draw(viewer)
            assert (viewer.center, viewer.span) == (center, span)
        finally:
            viewer.close()


def test_a_notebook_shows_the_canvas_and_a_menu_names_the_public_type():
    class _LazyTsGroup(nap.TsGroup):
        """Like the units that Pynapple reads from a file."""

    viewer = viz.show({"units": _LazyTsGroup({3: nap.Ts(t=[0, 1])})})
    try:
        assert viewer.views["units"].type_name == "TsGroup"
        assert viewer._repr_mimebundle_(include=None) == {"text/plain": repr(viewer)}
        widget = {"application/vnd.jupyter.widget-view+json": {}}
        viewer.figure.canvas._repr_mimebundle_ = lambda **options: widget
        assert viewer._repr_mimebundle_(include=None) is widget
    finally:
        viewer.close()


def test_viz_loads_imgui_before_a_script_loads_fastplotlib():
    code = "import sys, viz; print('imgui_bundle' in sys.modules, 'fastplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.split() == ["True", "False"], out.stderr


def test_scale_bars_sit_in_the_plots_and_theme_switch_reuses_graphics():
    t = np.linspace(0, 10, 301)
    inputs = {
        "signal": nap.Tsd(t=t, d=10 + np.cos(t)),
        "events": nap.Ts(t=[1, 2, 3]),
        "epochs": nap.IntervalSet([1, 5], [3, 9]),
    }
    viewer = viz.show(inputs, center=5, span=10, units={"signal": "mV"})
    try:
        draw(viewer)
        assert viewer.theme == "dark" and not viewer.scales
        signal, events, epochs = viewer.panels
        assert signal.scale.center == pytest.approx(10, abs=0.001)
        assert signal.unit == "mV"
        assert events.unit == epochs.unit == ""
        canvas = viewer.figure.canvas

        def bar(panel):
            """Count the pixels as bright as a scale bar in a plot's bottom-right corner."""
            left, top, width, height = (round(v) for v in panel.subplot.viewport.rect)
            corner = np.asarray(canvas.draw())[top + height - 50 : top + height]
            # A selected interval's amber outline also has a bright red channel.
            rgb = corner[:, left + width - 120 : left + width, :3]
            return np.count_nonzero(np.all(rgb > 215, axis=2))

        assert not epochs.visible and not bar(signal) and not bar(events)
        press(viewer, "s")
        assert viewer.scales
        for width in (940, 460):
            canvas.set_logical_size(width, 420)
            draw(viewer)
            rects = [p.subplot.viewport.rect for p in (signal, events)]
            assert {(x, w) for x, y, w, h in rects} == {(0, width)}
            assert viewer.loader.loaded.pixels == viewer.pixels == width
            # Amplitude beside the trace and time in the lowest plot of data.
            assert bar(signal) > 20 and bar(events) > 20
        viewer.show("epochs")
        draw(viewer)
        assert bar(events) > 20 and not bar(epochs)
        graphics = [p.graphic for p in viewer.panels]
        loaded = viewer.loader.loaded
        press(viewer, "t")
        assert viewer.theme == "light"
        assert viewer.loader.loaded is loaded
        assert [p.graphic for p in viewer.panels] == graphics
        assert all(p.colors == viewer.palette for p in viewer.panels)
        assert np.asarray(canvas.draw())[40, 10, 0] > 200
        press(viewer, "t")
        assert np.asarray(canvas.draw())[40, 10, 0] < 60
        press(viewer, "s")
        assert not viewer.scales and not any(map(bar, viewer.panels))
        assert (viewer.center, viewer.span) == (5, 10)
    finally:
        viewer.close()


def test_gain_targets_hovered_stack_and_reset_refits_both_panels():
    t = np.linspace(0, 1, 51)
    inputs = {
        "raw": nap.TsdFrame(t=t, d=np.column_stack([t, -t])),
        "other": nap.Tsd(t=[0, 1, 2, 3], d=[0, 1, 0, 100]),
    }
    viewer = viz.show(inputs, center=0.5, span=1, scales=True, theme="light")
    try:
        draw(viewer)
        stack, other = viewer.panels
        opening = other.scale.spacing
        loaded = viewer.loader.loaded
        original = stack.graphic
        initial = stack.graphic.data.value.copy()
        x, y, width, height = stack.subplot.viewport.rect
        point(viewer, x + width / 2, y + height / 3)
        press(viewer, "=", "Shift")
        assert stack.scale.gain == 2 and other.scale.gain == 1
        assert stack.graphic.data.value[50, 1] == pytest.approx(initial[50, 1] * 2)
        assert stack.graphic.data.value[52, 1] == -1  # second baseline stays put
        press(viewer, "-")
        np.testing.assert_array_equal(initial, stack.graphic.data.value)
        assert viewer.loader.loaded is loaded and stack.graphic is original

        press(viewer, "+")
        viewer.seek(2.5)
        draw(viewer)
        assert other.scale.spacing > 50 * opening
        assert stack.scale.gain == 2
        press(viewer, "r")
        assert stack.scale.gain == 1 and other.scale.spacing == opening
    finally:
        viewer.close()


def test_themes_are_independent_between_figures():
    data = {"events": nap.Ts(t=[0, 1])}
    first = viz.show(data, center=0.5, span=1)
    second = viz.show(data, center=0.5, span=1, theme="light")
    try:
        draw(first)
        draw(second)
        press(first, "t")
        press(second, "t")
        assert first.theme == "light" and second.theme == "dark"
        # Check both the plot and the ImGui bar after switching contexts.
        light = np.asarray(first.figure.canvas.draw())
        dark = np.asarray(second.figure.canvas.draw())
        for row in (50, -4):
            assert light[row, 400, 0] > 200
            assert dark[row, 400, 0] < 60
        # ImGui draws the bar in the very color that pygfx gives the plots.
        assert np.abs(dark[-4, 400, :3].astype(int) - dark[50, 400, :3]).max() <= 1
    finally:
        first.close()
        second.close()


def test_corner_add_toggle_and_recolor_without_seeking(widgets):
    inputs = {
        "raw": nap.Tsd(t=[0, 1, 2], d=[1, 2, 3]),
        "filtered": nap.Tsd(t=[0, 2], d=[2, 3]),
        "trials": nap.IntervalSet(0.5, 1.5),
    }
    v = viz.show(inputs, center=1, span=2)
    try:
        draw(v)
        v.hide("filtered")
        loaded = v.loader.loaded
        sliders(v, widgets, "Layers", "Add layer", "filtered")
        layer = v.panels[0].layers["filtered"]
        assert layer.graphic.visible
        drag(v, 14, 84)  # filtered in the legend
        draw(v)
        menu(v, widgets, "Show on raw")
        assert not layer.graphic.visible
        menu(v, widgets, "##ink", "2")
        assert layer.color == v.palette.comparisons[1]
        menu(v, widgets, "Show on raw")
        assert layer.graphic.visible
        assert v.loader.loaded is loaded and (v.center, v.span) == (1, 2)
    finally:
        v.close()
