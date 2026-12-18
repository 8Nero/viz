"""Exercise the real Figure offscreen, including local gallery data when available."""

import math
from concurrent.futures import Future
from threading import Event
from time import monotonic, sleep

import numpy as np
import pynapple as nap
import pytest

import proto04
import viz
from viz.controls import KEYS
from viz.video import Decoder
from viz.viewer import FPS, IDLE_FPS


@pytest.fixture(autouse=True)
def offscreen(monkeypatch):
    # viz imports fastplotlib only once a validated viewer is opened.
    monkeypatch.setenv("RENDERCANVAS_FORCE_OFFSCREEN", "1")


def draw(viewer):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        viewer.figure.canvas.draw()
        assert viewer.error is None, viewer.error
        if viewer._loaded is not None and viewer._pending is None:
            return
        sleep(0.005)
    pytest.fail("Window never finished loading")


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


def test_bar_scrubs_and_takes_exact_times():
    # The bar sits in the bottom 46 px: a 14 px grip, then one 24 px row of widgets.
    viewer = viz.show({"epochs": nap.IntervalSet(0, 20_000)}, center=100, span=10)
    canvas = viewer.figure.canvas
    width, height = canvas.get_logical_size()
    row = height - 20

    def send(kind, **fields):
        canvas.submit_event({"event_type": kind, "modifiers": (), **fields})
        canvas._process_events()  # the offscreen canvas has no loop to flush them
        draw(viewer)

    def drag(first, *rest):
        """Press at the first x, pass through the rest and release at the last one."""
        send("pointer_move", x=first, y=row, button=0, buttons=())
        send("pointer_down", x=first, y=row, button=1, buttons=(1,))
        for x in rest:
            send("pointer_move", x=x, y=row, button=0, buttons=())
        send("pointer_up", x=(first, *rest)[-1], y=row, button=1, buttons=())

    try:
        draw(viewer)
        # A click on the overview strip, which fills the bar to the right of the fields.
        drag(width - 60)
        assert 15_000 < viewer.center < 20_000

        # Dragging the Time field moves a pixel of the plots per pixel of the pointer.
        start, pixel = viewer.center, viewer.span / viewer.pixels
        drag(200, 204, 208, 212)
        assert viewer.center == pytest.approx(start + 12 * pixel, abs=1e-9)

        # Double-click to type. A float32 widget would return 18000.0 here.
        drag(200)
        drag(200)
        for char in "18000.0004":
            send("char", data=char)
        send("key_down", key=".")  # punctuation reaches viz even while ImGui has the keyboard
        assert viewer.center == pytest.approx(start + 12 * pixel, abs=1e-9)
        send("key_down", key="Enter")
        send("key_up", key="Enter")
        assert viewer.center == 18000.0004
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


def test_decoder_finishes_a_frame_before_starting_the_latest(monkeypatch, tmp_path):
    futures = {}

    class Reader:
        shape = (5, 2, 2, 3)
        colorspace = "rgb24"

        def __getitem__(self, index):
            futures[index] = Future()
            return futures[index]

        def shutdown(self, wait):
            pass

    monkeypatch.setattr("asyncvideo.AsyncVideoReader", lambda *args, **kwargs: Reader())
    path = tmp_path / "camera.mp4"
    path.touch()
    decoder = Decoder(viz.Video(path, t=np.arange(5.0)))
    idle = Event()
    decoder.want(1)
    decoder.want(3)  # a newer cursor position must not supersede frame 1
    assert list(futures) == [1]
    assert decoder.take(idle, wait=False) is None
    futures[1].set_result(np.zeros((1, 2, 2, 3), dtype=np.uint8))
    index, pixels = decoder.take(idle, wait=False)
    assert index == 1 and pixels.shape == (2, 2, 3)
    assert list(futures) == [1, 3]  # the latest position starts as soon as 1 is taken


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


@pytest.fixture
def session(request):
    try:
        viewer = proto04.demo(request.param)
    except FileNotFoundError as exc:
        pytest.skip(f"Prepare {request.param} in tests/data to run this check ({exc})")
    try:
        draw(viewer)
        yield viewer
    finally:
        viewer.close()
        viewer._worker.shutdown(wait=True)
        assert all(d.reader is None for d in viewer._decoders.values())


@pytest.mark.parametrize("session", ["ibl"], indirect=True)
def test_ibl_three_cameras_and_trial_clock(session):
    events, trials = session.panels
    assert events.graphic.data.buffer.draw_range == (0, 177)
    np.testing.assert_array_equal(trials.bands.ids, [0, 1, 2, 3])
    cue = trials.track.source.metadata["goCue_times"].iloc[0]
    session.seek(cue)
    session.figure.canvas.draw()
    # The previous frames stay visible, marked as trailing, until the cue's frames arrive.
    assert session.frame_indices == {"left": None, "body": None, "right": None}
    assert all(cam.graphic.visible for cam in session.cameras.values())
    draw(session)
    assert session.frame_indices == {"left": 499, "body": 247, "right": 1249}
    assert "goCue_times" in trials.track.describe(cue, 0)

    session.seek(19, span=0.4)
    draw(session)
    assert not trials.graphic.visible
    session.seek(19, span=36)
    draw(session)
    assert trials.graphic.indices.buffer.draw_range[1] == len(trials.bands.ids) > 4
    # Fixture teardown closes the window with a distant seek in flight.
    session.seek(6000)
    session.figure.canvas.draw()


@pytest.mark.parametrize("session", ["head_direction"], indirect=True)
def test_head_direction_video_ends_early(session):
    units, manifold = session.panels
    assert units.graphic.data.buffer.draw_range == (0, 2678)
    assert len(manifold.labels) == 2
    assert session.frame_indices == {"video": 375}
    session.seek(140)
    draw(session)
    assert not session.cameras["video"].graphic.visible
    assert units.graphic.visible and manifold.graphic.visible
    session.seek(15)
    draw(session)
    assert session.cameras["video"].graphic.visible


@pytest.mark.parametrize("session", ["dlc"], indirect=True)
def test_dlc_reuses_texture(session):
    original = session.cameras["video"].graphic
    assert session.frame_indices == {"video": 150}
    session.seek(39)
    draw(session)
    assert session.frame_indices == {"video": 1170}
    assert session.cameras["video"].graphic is original
    assert len(session.panels[0].labels) == 8


@pytest.mark.parametrize("session", ["lfp"], indirect=True)
def test_lfp_native_and_wide_windows(session):
    panel = session.panels[0]
    assert len(panel.labels) == 16
    # 1,251 inclusive samples plus a NaN separator for each channel.
    assert panel.graphic.data.buffer.draw_range == (0, 16 * 1252)
    session.seek(600.5, span=60)
    draw(session)
    # Two extrema for every bin that the window touches, then the separator.
    window = session._loaded
    first, last = (math.floor(edge / (window.span / window.pixels)) for edge in window.bounds)
    assert panel.graphic.data.buffer.draw_range[1] == 16 * (2 * (last - first + 1) + 1)
