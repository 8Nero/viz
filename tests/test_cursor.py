"""Check that views follow the cursor inside a window that holds still."""

from collections import Counter
from functools import partial

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import (
    drag,
    draw,
    log_reads,
    on_ruler,
    open_viewer,
    overlaid,
    pending_read,
    place,
    rgb,
    strike,
    told,
)

pytestmark = pytest.mark.usefixtures("offscreen")
T = np.arange(0, 100, 0.1)


def uploads(graphics, *names):
    """A number for each buffer or texture of these graphics. It grows with every upload."""
    held = [getattr(getattr(g, name, None), "buffer", None) for g in graphics for name in names]
    return [part.rev for buffer in held if buffer is not None for part in np.ravel(buffer)]


@pytest.fixture
def camera(movie):
    return viz.Video(movie(200)[0], np.arange(200) / 2)


def session():
    frame = nap.TsdFrame(t=T, d=np.column_stack((T, -T)), columns=["x", "y"])
    return {
        "trace": nap.Tsd(t=T, d=np.sin(T)),
        "image": frame,
        "path": frame,
        "trail": frame,
        "units": nap.TsGroup({0: nap.Ts(T[::7]), 1: nap.Ts(T[::11])}),
        "laps": nap.IntervalSet([10, 45, 52], [20, 49, 56], metadata={"lap": ["a", "b", "c"]}),
        "licks": nap.Ts(T[::13]),
    }


@pytest.fixture
def every(camera):
    """A viewer with each kind of view, and the kinds of reads that it makes."""
    with open_viewer(session() | {"camera": camera}, center=50, span=10) as v:
        v.set_heatmap("image")
        v.set_state_space("path", "x", "y")
        v.set_state_space("trail", "x", "y", trail=2)
        v.add_layer("trace", source="laps")
        v.show("laps")
        draw(v)
        kinds, requests = [], v._requests

        def logged(kind, read, *args):
            kinds.append(kind)
            return read(*args)

        v._requests = lambda: {
            key: partial(logged, key.kind, read) for key, read in requests().items()
        }
        yield v, kinds


def test_a_cursor_in_a_still_window_reads_and_uploads_only_what_follows_it(every):
    v, kinds = every
    path, trail = v.views["path"].state, v.views["trail"].state
    image, trace = v.views["image"].primary, v.views["trace"].primary
    loaded = path.data, image.data, trace.data
    layers = [x for panel in v.panels for x in panel.layers.values() if x.data is not None]
    still = [path.graphic, path.samples, *(g for layer in layers for g in layer.graphics)]
    follows = path.marker, trail.marker, trail.graphic, trail.samples
    every_part = "data", "colors", "positions", "indices"
    kept, moved = uploads(still, *every_part), uploads(follows, "data")
    assert len(moved) == 4 and len(kept) >= len(still)
    assert {layer.name for layer in layers} == {"trace", "image", "units", "laps", "licks"}
    for time in (52.03, 47, 54.7):
        kinds.clear()
        v.time = time
        draw(v)
        assert (v.time, v.center, v.span, v._offset) == (time, 50, 10, 0)
        # Two paths over one frame share their point. A lone trail ends at the cursor.
        assert Counter(kinds) == {"now": 1, "point": 1, "state": 1}
        assert (path.data, image.data, trace.data) == loaded
        here = T[T <= time][-1]
        assert path.current == trail.current == (here, here, -here)
        assert v.frame_indices == {"camera": int(2 * time)}
        near = T[np.abs(T - time).argmin()]
        np.testing.assert_allclose(image.values_at(time), [near, -near])
        np.testing.assert_allclose(trail.data.bounds[0][0], T[T >= time - 2][0], atol=1e-5)
        np.testing.assert_allclose(trail.data.bounds[1][0], here, atol=1e-5)
        np.testing.assert_allclose(path.data.bounds[0], [45, -55], atol=1e-5)
        assert uploads(still, *every_part) == kept
        before, moved = moved, uploads(follows, "data")
        assert all(a < b for a, b in zip(before, moved))


def test_a_moved_window_reads_the_samples_but_not_the_point(every):
    v, kinds = every
    v._pan(53)
    draw(v)
    assert v.time == 50
    assert Counter(kinds) == {"trace": 1, "heatmap": 1, "state": 1, "events": 2, "intervals": 1}


def test_a_cursor_without_anything_that_follows_it_reads_nothing():
    with open_viewer({k: session()[k] for k in ("trace", "units")}, center=50, span=10) as v:
        draw(v)
        reads = log_reads(v)
        for time in (53, 47):
            v.time = time
            v.figure.canvas.draw()  # at once, without waiting for the worker
            assert not reads and not v.loader.busy
            assert v.loader.loaded == v._window
        lines = [a for n, a in overlaid(v) if n == "add_rect_filled"]
        x = np.floor(place(v, "trace", 47)[0])
        assert sum(a[0][0] == x and a[1][0] == x + 2 for a in lines) == 2


def test_the_cursor_is_drawn_at_its_time_and_not_at_all_out_of_view(every):
    v, _ = every
    ink = np.array(rgb(v.palette.bright))

    def line(name):
        """The columns in which the cursor crosses most of a time plot."""
        left, top, width, height = map(round, v.views[name].subplot.viewport.rect)
        image = np.asarray(v.figure.canvas.draw())[top : top + height, left : left + width, :3]
        near = (np.abs(image.astype(int) - ink) < 12).all(axis=2)
        return (left + np.flatnonzero(near.mean(axis=0) > 0.6)).tolist()

    for time in (50, 46.5, 54.75):
        v.time = time
        draw(v)
        x = int(v.views["trace"].x(time, v._window))
        assert x == int(place(v, "trace", time)[0])
        for name in ("trace", "image", "units", "licks"):
            assert line(name) == [x, x + 1], name
    v.time = 47
    v._pan(52)
    v._pan(56)
    draw(v)
    assert v.time == 47 and not v._window.in_view
    for name in ("trace", "image", "units", "licks"):
        assert not line(name), name
    # The path and the camera have no window, so they stay at the cursor.
    assert v.views["path"].state.current[0] == pytest.approx(47)
    assert v.frame_indices == {"camera": 94}


def test_values_at_a_cursor_out_of_view_are_blank(every):
    v, _ = every
    v._pan(60)
    draw(v)
    for name in ("trace", "image"):
        assert np.isnan(v.views[name].live("now", v.time)).all()
    v.time = 60
    draw(v)
    assert v.views["image"].live("now", v.time).tolist() == [60, -60]


def test_a_value_beside_the_cursor_is_not_the_sample_at_the_cursor(every):
    v, _ = every
    v.time = 50.04
    draw(v)
    image = v.views["image"].primary
    pixel = v.span / v._pixels
    assert 0.015 < 2 * pixel  # so near to the cursor lies the cell of another sample
    np.testing.assert_allclose(image.values_at(50.04), [50, -50])
    np.testing.assert_allclose(image.values_at(50.055), [50.1, -50.1])


def test_a_line_between_two_samples_tells_the_nearest_one():
    t = np.arange(100.0)
    support = nap.IntervalSet([0, 60], [50, 99])
    frame = nap.TsdFrame(t, np.c_[t, -t], time_support=support, columns=["a", "b"])
    objects = {"speed": nap.Tsd(t, 10 * t, time_support=support), "frame": frame}
    with open_viewer(objects, center=20.3, span=0.2) as v:
        draw(v)
        lines = v.views["speed"].primary, v.views["frame"].primary
        assert [q.values_at(20.3).tolist() for q in lines] == [[200], [20, -20]]
        assert v.views["frame"].live("now", v.time).tolist() == [20, -20]
        v.seek(20.8, span=0.8)
        v._pan(21.1)  # from 20.7 to 21.5, where only the sample at 21 lies
        draw(v)
        assert lines[0].values_at(20.8) == 210
        v.seek(20.3, span=0.8)
        v._pan(20.65)  # the same sample is in view, but one to the left is nearer
        draw(v)
        assert lines[0].values_at(20.3) == 200
        v.seek(50.4, span=0.2)
        draw(v)
        assert lines[0].values_at(50.4) is None  # a gap


def test_steps_tell_the_value_that_they_hold():
    support = nap.IntervalSet([0, 20], [10, 30])
    chance = nap.Tsd([2, 6, 8, 24], [0.5, 0.8, np.nan, 0.2], time_support=support)
    with open_viewer({"chance": chance}, center=15, span=30) as v:
        v.set_marks("chance", shape="steps")
        draw(v)
        for time, value in (2, 0.5), (5.9, 0.5), (6, 0.8), (7.9, 0.8), (29, 0.2):
            assert v.views["chance"].live("now", time) == value
            # The middle of a pixel can lie a little before the step.
            assert told(v, "chance", time + 0.05) == f"chance  {value:.3f}"
        for time in 1, 9, 15, 23:  # before a step, without a value, in a gap and before a step
            assert told(v, "chance", time) == "chance"
        v.seek(5.5, span=0.2)
        draw(v)
        panel = v.views["chance"]
        assert [*panel.samples_at(5.5, 0).values()] == [(2, 0.5)]  # what the dot marks
        assert panel.live("now", v.time) == 0.5


def test_the_rms_at_the_cursor_is_that_of_its_cell():
    t = np.arange(0, 20, 0.5)
    with open_viewer({"image": nap.TsdFrame(t, np.c_[-t, -2 * t])}, center=5, span=8) as v:
        v.set_heatmap("image", statistic="rms")
        draw(v)
        assert v.views["image"].live("now", 5).tolist() == [5, 10]
        v.set_heatmap("image", statistic="mean")
        draw(v)
        assert v.views["image"].live("now", 5).tolist() == [-5, -10]


def test_a_trail_colored_by_a_trace_reads_the_window_of_it_only_once(every, monkeypatch):
    v, kinds = every
    v.set_color("trail", by="trace")
    draw(v)
    trail, trace = v.views["trail"].state, v.views["trace"].track.source
    low, high = np.sin(T[(T >= 45) & (T <= 55)])[[0, -1]]
    assert trail.paint.span[0] < low and trail.paint.span[1] > high  # beyond a trail of 2 s
    spans, get_slice = [], nap.Tsd.get_slice

    def record(source, start, end, *args, **kwargs):
        if source is trace:
            spans.append(end - start)
        return get_slice(source, start, end, *args, **kwargs)

    monkeypatch.setattr(nap.Tsd, "get_slice", record)
    kinds.clear()
    v.time = 53
    draw(v)
    assert Counter(kinds) == {"now": 1, "point": 1, "state": 1}
    assert len(spans) == 1 and spans[0] == pytest.approx(2)  # no more than the trail


def test_playback_in_a_still_window_only_reads_for_the_cursor(every, wall):
    v, kinds = every
    v.seek(54)  # it rests at 0.8, past the middle
    v.seek(47)
    v._clock.hold = 0.8
    draw(v)
    kinds.clear()
    v.play()
    for _ in range(6):
        wall[0] += 1
        draw(v)
    assert (v.time, v.center) == (53, 50)
    assert set(kinds) == {"now", "point", "state"}
    assert v.views["path"].state.current[0] == 53 and v.frame_indices == {"camera": 106}
    kinds.clear()
    wall[0] += 2
    draw(v)
    assert (v.time, v.center) == (55, 52)  # now the data moves under the cursor
    assert {"trace", "heatmap", "events", "intervals"} <= set(kinds)
    assert v.views["trace"].primary.data.window.center == 52


def test_playback_without_reads_keeps_going_and_loops_in_view(wall):
    with open_viewer({"trace": session()["trace"]}, center=50, span=10) as v:
        draw(v)
        reads = log_reads(v)
        v.loop = 47, 53
        v.play()
        times = []
        for _ in range(5):
            wall[0] += 2
            v.figure.canvas.draw()
            times.append(v.time)
        assert times == [52, 48, 50, 52, 48] and v.center == 50 and not reads
        v.loop = 47, 60  # it reaches beyond the window, which follows and goes back
        v.seek(54)
        draw(v)
        for time, center in ((58, 54), (49, 46)):
            wall[0] += 4
            draw(v)
            assert v.time == time and v.center == pytest.approx(center)
        assert len(reads) == 2


def test_playback_ends_even_if_its_last_window_was_drawn_after_a_seek(wall):
    with open_viewer({"path": session()["path"]}, center=97, span=10) as v:
        v.set_state_space("path", "x", "y")
        draw(v)
        v.play()
        wall[0] += 60
        v.figure.canvas.draw()
        v.loader.pending.result(timeout=5)
        v._pan(v.center)  # as a drag that can go no further, while the last read runs
        draw(v)
        draw(v)
        assert v.time == v.stop and not v.playing


def test_results_that_arrive_late_keep_their_own_time():
    with open_viewer({"path": session()["path"]}, center=50, span=10) as v:
        v.set_state_space("path", "x", "y")
        draw(v)
        state = v.views["path"].state
        v.seek(52)
        v.figure.canvas.draw()
        v.loader.pending.result(timeout=5)
        v.seek(53)  # a newer seek does not hide what is ready
        v.figure.canvas.draw()
        assert state.current[0] == 52 and v.time == 53
        v.center = 70
        with pending_read(v, state.reader):
            assert state.current[0] in (52, 53)
        draw(v)
        assert state.current[0] == 70 and state.data.bounds[0][0] == 65


def test_back_restores_the_cursor_and_reset_only_its_window():
    with open_viewer({"trace": session()["trace"]}, center=50, span=10) as v:
        v.seek(53)
        v.frame(60, 70)
        assert (v.time, v.center, v.span) == (60, 65, 13)
        v.jump(68)
        assert (v.time, v.center, v.span) == (68, 65, 13)
        v.reset()
        assert (v.time, v.center, v.span) == (68, 68, 10)
        for view in ((68, 65, 13), (60, 65, 13), (53, 50, 10)):
            v.back()
            assert (v.time, v.center, v.span) == view


def test_a_span_zooms_around_the_cursor_only_while_it_is_in_view():
    with open_viewer({"trace": session()["trace"]}, center=50, span=10) as v:
        v.seek(53)
        v.span = 5
        assert (v.time, v.center) == (53, 51.5)
        v._pan(70)
        v.span = 10
        assert (v.time, v.center) == (53, 70)


def test_the_cursor_goes_from_sample_to_sample_while_each_has_a_dot():
    t = np.arange(5000) / 1000
    with open_viewer({"lfp": nap.Tsd(t=t, d=np.sin(t))}, center=2, span=0.02) as v:
        draw(v)
        for between in 2.0033, 2.0038:  # a click and a drag on the ruler
            x, y = place(v, "lfp", between)
            drag(v, y, x)
            assert v.time == t[round(between * 1000)]
            v.seek(2)
            (start, y), (stop, _) = on_ruler(v, "lfp", 2), on_ruler(v, "lfp", between)
            drag(v, y, start, (start + stop) / 2, stop)
            assert v.time == t[round(between * 1000)]
        v.seek(2)
        draw(v)
        for key, to in ("ArrowRight", 2001), ("ArrowRight", 2002), ("ArrowLeft", 2001):
            strike(v, key)
            assert v.time == t[to]
        strike(v, "Escape")  # gives the arrows back to the time
        strike(v, "ArrowRight")
        assert v.time == pytest.approx(t[2001] + 0.005)
        v.seek(2, 0.2)  # too close for dots
        draw(v)
        x, y = place(v, "lfp", 2.0335)
        drag(v, y, x)
        assert v.time == pytest.approx(2.0335, abs=0.0002)


def test_a_step_to_a_sample_far_away_stays_a_quarter_of_the_window():
    with open_viewer({"level": nap.Tsd(t=[0, 900], d=[0, 1])}, center=10, span=4) as v:
        draw(v)
        strike(v, "ArrowRight")
        assert v.time == 11


@pytest.mark.parametrize(
    ("others", "least"),
    [({}, 0.1), ({"spikes": nap.Ts(t=[1, 2])}, 0.01), ({"laps": nap.IntervalSet(1, 2)}, 0.01)],
)
def test_zooming_stops_at_ten_samples_unless_other_data_can_be_closer(others, least):
    t = np.arange(5000) / 100
    with open_viewer({"speed": nap.Tsd(t=t, d=t)} | others, center=2, span=1) as v:
        for _ in range(12):
            strike(v, "+", "+")
        assert v.span == pytest.approx(least)
