"""Exercise the real figure and controls with synthetic data and a fake reader."""

from concurrent.futures import Future
from threading import Event
from time import perf_counter

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import click, drag, draw, measured, send
from viz.viewer import FPS, IDLE_FPS

pytestmark = pytest.mark.usefixtures("offscreen")


def test_playback_reanchors_on_seek_and_speed_change(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: now)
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


def test_playback_repeats_a_loop(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: now)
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
    finally:
        viewer.close()


def test_figure_draws_less_often_at_rest(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("viz.viewer.perf_counter", lambda: now)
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


def test_keys_step_jump_and_loop():
    from viz.controls import KEYS

    licks = nap.Ts(t=[1, 2.5, 7])
    trials = nap.IntervalSet(start=[0, 4, 12], end=[3, 9, 15])
    viewer = viz.show({"licks": licks, "trials": trials}, center=5, span=4)
    controls = viewer.controls
    try:
        draw(viewer)
        # Every row of the help overlay is bound to an action.
        assert all(event in controls._actions for row in KEYS for event in row[3])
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
        controls._row = viewer.tracks[0], 0  # the pointer is over the licks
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


def test_bar_scrubs_and_takes_exact_times(monkeypatch):
    viewer = viz.show({"epochs": nap.IntervalSet(0, 20_000)}, center=100, span=10)
    widgets = measured(monkeypatch, "button", "invisible_button")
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


def test_views_hide_from_their_corner_and_return_from_the_menu(monkeypatch):
    from imgui_bundle import icons_fontawesome_6 as icons

    t = np.linspace(0, 10, 301)
    inputs = {
        "signal": nap.Tsd(t=t, d=np.cos(t)),
        "events": nap.Ts(t=[1, 2, 3]),
        "epochs": nap.IntervalSet([1, 5], [3, 9]),
    }
    viewer = viz.show(inputs, center=5, span=10)
    widgets = measured(monkeypatch, "button", "menu_item")
    try:
        draw(viewer)
        signal, events, epochs = viewer.panels
        height = signal.subplot.viewport.rect[3]
        # The only interval set starts as bands behind the top plot, without a row.
        assert signal.shade.indices.buffer.draw_range == (0, 2)
        assert events.shade is None and not epochs.visible

        x, y, width, tall = events.subplot.viewport.rect
        send(viewer, "pointer_move", x=x + width / 2, y=y + tall / 2, button=0, buttons=())
        draw(viewer)  # the corner tools follow the pointer by one frame
        assert icons.ICON_FA_LAYER_GROUP in widgets  # interval layers on event panels
        click(viewer, widgets[icons.ICON_FA_XMARK])
        assert not events.visible and signal.subplot.viewport.rect[3] > height
        reads = []
        read = events.track.read
        events.track.read = lambda window: reads.append(window) or read(window)
        viewer.seek(6)
        draw(viewer)
        assert not reads and viewer.center == 6

        # Without a row, the interval set still takes jumps.
        viewer.seek(2, span=1)
        draw(viewer)
        assert signal.shade.indices.buffer.draw_range == (0, 1)
        press(viewer, "n")
        assert viewer.center == 5

        click(viewer, widgets["###menu"])
        draw(viewer)  # a popup takes a frame to settle where it belongs
        click(viewer, widgets["events"])
        draw(viewer)
        assert events.visible and len(reads) == 1
        assert events.graphic.data.buffer.draw_range == (0, 0) and not events.graphic.visible
        assert signal.subplot.viewport.rect[3] == height
        viewer.seek(2, span=4)
        draw(viewer)
        # At a loaded window the bands are already available for their own row.
        log = []

        def logged(track):
            read = track.read
            return lambda window: log.append(track.name) or read(window)

        for track in viewer.tracks:
            track.read = logged(track)
        viewer.show("epochs")
        draw(viewer)
        assert not log
        # Moving the bands reuses both the events and the interval selection.
        viewer.hide("signal")
        draw(viewer)
        assert not log
        assert events.graphic.data.buffer.draw_range == (0, 3)
        np.testing.assert_array_equal(epochs.bands.ids, [0])
        # The bands move to whichever plot of data is on top.
        assert events.shade.visible and epochs.shade is None
        viewer.show("signal")
        draw(viewer)
        assert signal.shade.visible and "epochs" not in events.layers
        assert not log
    finally:
        viewer.close()


def test_video_deferred_open_and_no_duplicate_requests(monkeypatch, tmp_path):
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
    video = viz.Video(path, t=[1, 1.3, 2])
    viewer = viz.show({"camera": video, "epoch": nap.IntervalSet(0, 4)}, center=0, span=1)
    try:
        draw(viewer)
        assert not requests and viewer.frame_indices["camera"] is None
        for center in (1, 1.1, 1.3, 1.9, 2, 3):
            viewer.seek(center)
            draw(viewer)
            assert viewer.frame_indices["camera"] == video.index_at(center)
        assert requests == [0, 1, 2]
    finally:
        viewer.close()
        viewer._worker.shutdown(wait=True)
    assert reader.closed


def test_intervals_alone_and_coalesced_seeks():
    ep = nap.IntervalSet(start=[1, 4, 9], end=[3, 6, 10])
    viewer = viz.show({"epochs": ep}, center=2, span=1)
    release = Event()
    try:
        draw(viewer)
        panel = viewer.panels[0]
        assert panel.graphic.visible
        track = viewer.tracks[0]
        read = track.read
        entered = Event()
        requests = []

        def slow_read(window):
            requests.append(window.center)
            entered.set()
            assert release.wait(5)
            return read(window)

        track.read = slow_read
        viewer.seek(5)
        viewer.figure.canvas.draw()
        assert entered.wait(2)
        for center in (4, 6, 7, 9.5):
            viewer.seek(center)
            viewer.figure.canvas.draw()
        release.set()
        draw(viewer)
        assert requests == [5, 9.5]
        assert viewer.center == 9.5
        np.testing.assert_array_equal(panel.bands.ids, [2])
        viewer.seek(7)
        draw(viewer)
        assert not panel.graphic.visible
    finally:
        release.set()
        viewer.close()


def test_drag_that_seeks_every_frame_keeps_loading():
    # Controls.draw seeks during the ImGui pass, after _animate has submitted the read
    # for that frame. Each finished read must still be drawn at its own times.
    viewer = viz.show({"epochs": nap.IntervalSet(0, 100)}, center=10, span=2)
    try:
        draw(viewer)
        loaded = []
        for _ in range(10):
            if viewer._pending is not None:
                viewer._pending.result(timeout=5)
            viewer.figure.canvas.draw()
            loaded.append(viewer._loaded.center)
            viewer.seek(viewer.center + 0.1)
        # One frame submits a read and the next draws it, so the data trails by a frame.
        np.testing.assert_allclose(loaded[2:], 10 + 0.1 * np.arange(1, 9))
    finally:
        viewer.close()


def test_hidden_camera_keeps_its_grace_and_takes_named_frame_steps(monkeypatch, tmp_path):
    class Reader:
        shape = (100, 12, 16, 3)
        colorspace = "rgb24"
        closed = False

        def __getitem__(self, index):
            ready = Future()
            ready.set_result(np.full((1, 12, 16, 3), index, dtype=np.uint8))
            return ready

        def shutdown(self, wait):
            self.closed = True

    monkeypatch.setattr("asyncvideo.AsyncVideoReader", lambda *args, **kwargs: Reader())
    path = tmp_path / "camera.mp4"
    path.touch()
    video = viz.Video(path, t=np.arange(100) / 10)
    licks = nap.Ts(t=[1, 2, 3])
    viewer = viz.show({0: video, 1: licks}, center=1, span=2)
    try:
        draw(viewer)
        reads = []
        track = viewer.tracks[0]
        read = track.read
        track.read = lambda window: reads.append(window) or read(window)
        viewer.hide(0)  # the original key, not its text
        camera = viewer.cameras[0]
        viewer.seek(5)
        draw(viewer)
        assert viewer.frame_time(True) is None  # no visible camera
        assert viewer.frame_time(True, 0) == pytest.approx(5.1)
        camera.caught_up -= 1  # as if a second passed while hidden
        reads.clear()
        viewer.show(0)
        assert perf_counter() - camera.caught_up < 0.4
        draw(viewer)
        assert not reads  # a camera's return needs no read of the time plots
        assert viewer.frame_indices[0] == 50
    finally:
        viewer.close()
        viewer._worker.shutdown(wait=True)


def test_theme_and_units_are_checked_before_opening_a_figure():
    objects = {"licks": nap.Ts(t=[0, 1])}
    with pytest.raises(ValueError, match="distinct"):
        viz.show({1: objects["licks"], "1": objects["licks"]}, center=0, span=1)
    with pytest.raises(ValueError, match="theme"):
        viz.show(objects, center=0, span=1, theme="sepia")
    with pytest.raises(ValueError, match="units"):
        viz.show(objects, center=0, span=1, units={"licks": "mV"})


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
            return np.count_nonzero(corner[:, left + width - 120 : left + width, 0] > 215)

        assert not epochs.visible and not bar(signal) and not bar(events)
        press(viewer, "s")
        assert viewer.scales
        for width in (940, 460):
            canvas.set_logical_size(width, 420)
            draw(viewer)
            rects = [p.subplot.viewport.rect for p in (signal, events)]
            assert {(x, w) for x, y, w, h in rects} == {(0, width)}
            assert viewer._loaded.pixels == viewer.pixels == width
            # Amplitude beside the trace and time in the lowest plot of data.
            assert bar(signal) > 20 and bar(events) > 20
        viewer.show("epochs")
        draw(viewer)
        assert bar(events) > 20 and not bar(epochs)
        graphics = [p.graphic for p in viewer.panels]
        loaded = viewer._loaded
        press(viewer, "t")
        assert viewer.theme == "light"
        assert viewer._loaded is loaded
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


def test_amplitude_targets_hovered_stack_without_a_read():
    t = np.linspace(0, 1, 51)
    inputs = {
        "raw": nap.TsdFrame(t=t, d=np.column_stack([t, -t])),
        "other": nap.Tsd(t=t, d=t),
    }
    viewer = viz.show(inputs, center=0.5, span=1, scales=True, theme="light")
    try:
        draw(viewer)
        stack, other = viewer.panels
        loaded = viewer._loaded
        original = stack.graphic
        initial = stack.graphic.data.value.copy()
        x, y, width, height = stack.subplot.viewport.rect
        canvas = viewer.figure.canvas
        canvas.submit_event(
            {
                "event_type": "pointer_move",
                "x": x + width / 2,
                "y": y + height / 3,
                "button": 0,
                "buttons": (),
                "modifiers": (),
            }
        )
        canvas._process_events()
        draw(viewer)
        press(viewer, "=", "Shift")
        assert stack.scale.gain == 2 and other.scale.gain == 1
        assert stack.graphic.data.value[50, 1] == pytest.approx(initial[50, 1] * 2)
        assert stack.graphic.data.value[52, 1] == -1  # second baseline stays put
        press(viewer, "-")
        np.testing.assert_array_equal(initial, stack.graphic.data.value)
        assert viewer._loaded is loaded and stack.graphic is original
        press(viewer, "+")
        press(viewer, "r")
        assert stack.scale.gain == 1
    finally:
        viewer.close()


def test_reset_refits_opening_samples_after_a_larger_peak():
    signal = nap.Tsd(t=[0, 1, 2, 3], d=[0, 1, 0, 100])
    viewer = viz.show({"signal": signal}, center=0.5, span=1, scales=True)
    try:
        draw(viewer)
        panel = viewer.panels[0]
        initial = panel.scale.spacing
        viewer.seek(2.5)
        draw(viewer)
        assert panel.scale.spacing > 50 * initial
        press(viewer, "+")
        press(viewer, "r")
        assert panel.scale.spacing == initial
        assert panel.scale.gain == 1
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


def test_corner_add_toggle_and_recolor_without_seeking(monkeypatch):
    from imgui_bundle import icons_fontawesome_6 as icons

    inputs = {
        "raw": nap.Tsd(t=[0, 1, 2], d=[1, 2, 3]),
        "filtered": nap.Tsd(t=[0, 2], d=[2, 3]),
        "trials": nap.IntervalSet(0.5, 1.5),
    }
    v = viz.show(inputs, center=1, span=2)
    widgets = measured(
        monkeypatch, "button", "begin_menu", "menu_item", "checkbox", "color_button"
    )
    try:
        draw(v)
        v.hide("filtered")
        send(v, "pointer_move", x=300, y=200, button=0, buttons=())
        draw(v)
        loaded = v._loaded
        sliders = icons.ICON_FA_SLIDERS
        click(v, widgets[sliders])
        draw(v)
        click(v, widgets["Add layer"])
        draw(v)
        click(v, widgets["filtered"])
        draw(v)
        layer = v.panels[0].layers["filtered"]
        assert layer.graphic.visible
        click(v, widgets[sliders])
        draw(v)
        click(v, widgets["filtered"])
        assert not layer.graphic.visible
        click(v, widgets["##ink"])
        draw(v)
        click(v, widgets["2"])
        draw(v)
        assert layer.color == v.palette.comparisons[1]
        click(v, widgets["filtered"])
        assert layer.graphic.visible
        assert v._loaded is loaded and (v.center, v.span) == (1, 2)
    finally:
        v.close()


def test_menu_changes_stack_scale_and_filters_trial_categories(monkeypatch):
    from imgui_bundle import icons_fontawesome_6 as icons

    objects = {
        "stack": nap.TsdFrame(
            t=[0, 1, 2], d=[[10, 20], [15, 35], [12, 22]], metadata={"group": [2, 1]}
        ),
        "trials": nap.IntervalSet([0, 1.2], [0.8, 2], metadata={"choice": ["left", "right"]}),
    }
    v = viz.show(objects, center=1, span=2)
    widgets = measured(monkeypatch, "button", "begin_menu", "menu_item", "checkbox")
    try:
        v.group_intervals("trials", "choice")
        draw(v)
        send(v, "pointer_move", x=300, y=200, button=0, buttons=())
        draw(v)

        def menu(*path):
            for widget in (icons.ICON_FA_SLIDERS, *path):
                click(v, widgets[widget])
                draw(v)

        panel, trials = v.panels
        loaded = v._loaded
        menu("Y scale", "Independent rows")
        assert panel.scale.independent
        menu("Sort by", "group")
        assert list(panel.labels) == [1, 0]
        menu("Color by", "group", "Categories")
        assert panel.mapping.field == "group"
        menu("trials categories", "left")
        assert trials.track.interval_at(0.5) is None
        assert panel.shade.indices.buffer.draw_range == (0, 1)
        assert v._loaded is loaded
    finally:
        v.close()
