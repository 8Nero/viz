"""Exercise the real Figure offscreen, including local gallery data when available."""

from concurrent.futures import Future
from threading import Event
from time import monotonic, sleep

import numpy as np
import pynapple as nap
import pytest

import proto04
import viz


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
    assert all(not cam.graphic.visible for cam in session.cameras.values())
    draw(session)
    assert session.frame_indices == {"left": 499, "body": 247, "right": 1249}
    assert all(cam.graphic.visible for cam in session.cameras.values())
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
    assert panel.graphic.data.buffer.draw_range[1] == 16 * (2 * session._loaded.pixels + 1)
