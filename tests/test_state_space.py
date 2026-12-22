"""Spatial cameras, shared-clock selections and view changes."""

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import drag, draw, pending_read, send, sliders
from viz.adapters import StateReader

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


def test_switching_preserves_time_trace_settings_and_band_placement(features):
    v = viz.show(
        {"a": features, "b": features, "epochs": nap.IntervalSet(1, 8)}, center=3.5, span=4
    )
    try:
        a, b, _ = v.panels
        v.sort_by("a", "rank")
        v.color_by("a", "rank", mode="cyclic")
        v.set_scale("a", "independent")
        draw(v)
        traces = a.graphic
        assert a.state is None and a.shade.visible
        v.set_state_space("a", "third", "first")
        draw(v)
        assert v.time_panels == [b] and b.shade.visible and a.shade is None
        assert b.primary.data is not a.state.data
        assert not traces.visible and a.subplot.camera.maintain_aspect
        assert a.state.data.current == (3, -3, 3)
        assert "3.000000 s" in a.state.describe() and "third" in a.state.describe()
        assert not a.state.reference.visible
        assert a.subplot.viewport.rect[1] < b.subplot.viewport.rect[1]
        with pytest.raises(ValueError, match="time panel"):
            v.add_layer("a", source="epochs")
        with pytest.raises(ValueError, match="column"):
            v.set_state_space("a", 0, "third")
        v.set_traces("a")
        draw(v)
        assert a.graphic is traces and traces.visible and a.shade.visible
        assert not a.subplot.controller.enabled and not a.subplot.camera.maintain_aspect
        assert list(a.labels) == ["second", "third", "first"]
        assert a.scale.independent and a.mapping.field == "rank"
        assert a.mapping.limits == (0, 2)
        assert a.primary.data is b.primary.data and len(a.subplot.graphics) == 3
        assert (v.center, v.span) == (3.5, 4)
    finally:
        v.close()


def test_hiding_the_maximized_automatic_row_restores_the_layout(features):
    v = viz.show({"path": features, "epochs": nap.IntervalSet(1, 8)}, center=3.5, span=4)
    try:
        v.set_state_space("path", "first", "second")
        v.maximize("epochs")
        draw(v)
        assert not v.views["path"].visible
        v.set_traces("path")  # the row was only there because no time plot was left
        draw(v)
        assert v.maximized is None and v.views["path"].visible
    finally:
        v.close()


def test_playback_across_a_support_gap_and_independent_axis_fit(monkeypatch):
    now = 0.0
    monkeypatch.setattr("viz.clock.perf_counter", lambda: now)
    frame = nap.TsdFrame(
        t=[0, 1, 6, 7],
        d=[[0, 90], [1000, 91], [2000, 92], [3000, 93]],
        time_support=nap.IntervalSet([0, 5], [2, 8]),
    )
    v = viz.show({"features": frame, "epochs": nap.IntervalSet(1, 7)}, center=1, span=2)
    try:
        panel, epochs = v.panels
        v.set_state_space("features", 0, 1, reference=frame.time_support, equal_aspect=False)
        draw(v)
        assert epochs.visible and panel.shade is None
        area = panel.subplot
        ranges = area.x_range, area.y_range
        assert np.ptp(ranges[0]) / np.ptp(ranges[1]) == pytest.approx(1000)
        v.play()
        for now, point in ((2, None), (4.5, None), (5, (6, 2000, 92))):
            draw(v)
            assert v.center == now + 1 and panel.state.data.current == point
            assert panel.state.marker.visible == (point is not None)
            assert (area.x_range, area.y_range) == ranges
        area.camera.local.x += 50
        v.reset()
        draw(v)
        assert not v.playing and (area.x_range, area.y_range) == ranges
        v.set_traces("features")
        draw(v)
        assert not epochs.visible and panel.shade.visible
    finally:
        v.close()


def test_menu_restores_trajectory_settings_and_fits_just_this_camera(features, widgets):
    v = viz.show({"path": features}, center=5, span=4)
    try:
        panel = v.panels[0]
        ref = nap.IntervalSet(1, 7)
        v.set_state_space(
            "path", "first", "third", reference=ref, trail=1.5, equal_aspect=False
        )
        v.seek(6)
        draw(v)
        sliders(v, widgets, "View", "Traces")
        v.set_columns("path", ["second"])
        sliders(v, widgets, "View", "Trajectory")
        reader = panel.state.reader
        assert reader.columns == ("first", "third")
        assert reader.trail == 1.5 and reader.reference is ref
        camera = panel.subplot.camera
        assert not camera.maintain_aspect
        fitted = camera.local.x
        camera.local.x += 10
        sliders(v, widgets, "Fit camera")
        assert camera.local.x == pytest.approx(fitted)
        assert (v.center, v.span) == (6, 4)
        sliders(v, widgets, "View", "Image")
        assert list(panel.labels) == ["second"]
        v.set_state_space("path", "second", "first")
        draw(v)
        reader = panel.state.reader
        assert reader.columns == ("second", "first")
        assert reader.trail is None and reader.reference is None and camera.maintain_aspect
    finally:
        v.close()


def test_export_has_equal_aspect_no_bridge_or_time_cursor_and_a_marker():
    support = nap.IntervalSet([0, 6], [2, 8])
    frame = nap.TsdFrame(
        t=[0, 2, 6, 8], d=[[-4, -4], [-2, -2], [2, 2], [4, 4]], time_support=support
    )
    v = viz.show({"xy": frame}, center=4, span=8, scales=True)
    try:
        v.set_state_space("xy", 0, 1)
        draw(v)
        panel = v.views["xy"]
        state = panel.state
        area = panel.subplot
        _, _, w, h = area.viewport.rect
        assert np.ptp(area.x_range) / w == pytest.approx(np.ptp(area.y_range) / h)
        assert not state.marker.visible and not v.time_panels
        surface = list(bytes.fromhex(v.palette.surface[1:]))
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
            assert state.marker.visible and state.data.current == (6, 2, 2)
            assert state.graphics == graphics
            image = v.figure.export_numpy()[:, :, :3]
            for color in (v.palette.accent, v.palette.trace):
                assert np.any(np.all(image == list(bytes.fromhex(color[1:])), axis=2))
        v.seek(5, span=0.01)
        draw(v)
        assert not any(g.visible for g in state.graphics)
    finally:
        v.close()


def test_reference_and_window_reads_share_by_pair_and_skip_hidden(features, monkeypatch):
    calls = []
    read = StateReader._pairs

    def record(reader, rows):
        calls.append((rows.start, rows.stop))
        return read(reader, rows)

    monkeypatch.setattr(StateReader, "_pairs", record)
    v = viz.show({"one": features, "two": features}, center=2, span=2)
    try:
        for name in v.views:
            v.set_state_space(name, "third", "second", reference=features.time_support)
        draw(v)
        one, two = [panel.state for panel in v.panels]
        assert one.data is two.data and one.cloud is two.cloud
        assert one.marker is not two.marker and one.reference is not two.reference
        assert sorted(calls) == [(0, 11), (1, 4)]
        cloud = one.cloud
        view = one.subplot.x_range, one.subplot.y_range
        calls.clear()
        v.hide("two")
        v.seek(6)
        draw(v)
        assert calls == [(5, 8)] and one.cloud is cloud
        v.show("two")
        draw(v)
        assert one.data is two.data and one.cloud is two.cloud
        assert view == (one.subplot.x_range, one.subplot.y_range)
        v.hide("one")
        v.hide("two")
        v.seek(8)
        draw(v)
        assert calls == [(5, 8)]
        v.show("two")
        draw(v)
        assert calls == [(5, 8), (7, 10)] and two.cloud is cloud
        assert two.data.current == (8, -8, 64)
    finally:
        v.close()


def test_old_read_cannot_overwrite_a_new_coordinate_pair(features):
    v = viz.show({"path": features}, center=2, span=4)
    try:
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
        assert state.data.current == (7, 49, -7)
        assert len(v.loader.results) == 1
    finally:
        v.close()


def test_corner_and_spatial_gestures_leave_the_clock_alone(features, widgets):
    v = viz.show({"path": features, "events": nap.Ts(t=[1, 7])}, center=4.5, span=4)
    try:
        panel = v.views["path"]
        draw(v)

        sliders(v, widgets, "View", "Trajectory")
        state = panel.state
        assert state.reader.columns == ("first", "second")
        sliders(v, widgets, "Y   second", "first")
        assert state.reader.columns == ("second", "first")
        sliders(v, widgets, "Y   first", "second")
        sliders(v, widgets, "X   first", "third")
        assert state.data.current == (4, -4, 16)
        sliders(v, widgets, "Reference", "Full support")
        assert len(state.cloud.xy) == len(features)
        sliders(v, widgets, "Reference", "Use visible window")
        assert state.reference.visible and len(state.cloud.xy) == 4
        sliders(v, widgets, "Trail", "Current point only")
        assert not state.graphic.visible and state.marker.visible
        sliders(v, widgets, "Trail", "Show trail")
        np.testing.assert_array_equal(state.data.xy, [[-3, 9], [-4, 16]])
        camera = panel.subplot.camera
        sliders(v, widgets, "Equal aspect")
        assert "Fit trajectory" not in widgets
        assert not camera.maintain_aspect
        x, width = camera.local.x, camera.width
        drag(v, 150, 300, 370)
        assert camera.local.x != x
        send(v, "wheel", x=370, y=150, dx=0, dy=-200)
        assert camera.width < width
        assert (v.center, v.span) == (4.5, 4)
        v.seek(8, span=2)
        draw(v)
        send(v, "key_down", key="r")
        send(v, "key_up", key="r")
        assert (v.center, v.span) == (4.5, 4)
        assert (camera.local.x, camera.width) == pytest.approx((x, width))
        assert not camera.maintain_aspect and state.reader.columns == ("third", "second")
        sliders(v, widgets, "View", "Traces")
        assert panel.state is None and panel.graphic.visible
        assert (v.center, v.span) == (4.5, 4)
    finally:
        v.close()
