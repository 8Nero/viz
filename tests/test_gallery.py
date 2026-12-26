"""Integration checks that require locally prepared recordings."""

import math

import numpy as np
import pytest

import proto
from tests._offscreen import (
    carry,
    closing_viewer,
    drag,
    draw,
    inspect,
    log_reads,
    menu,
    right_click,
    shade,
    told,
)

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def session(request):
    try:
        viewer = proto.demo(request.param)
    except FileNotFoundError as exc:
        pytest.skip(f"Prepare {request.param} in tests/data to run this check ({exc})")
    with closing_viewer(viewer):
        draw(viewer)
        yield viewer


@pytest.mark.parametrize("session", ["ibl"], indirect=True)
def test_ibl_camera_layout_keeps_frames_and_licks(session):
    left, body, right = session.cameras.values()
    events = session.views["licks"]
    frames, licks = session.frame_indices, events.primary.data
    before = left.subplot.camera.get_state()
    window, reads = session._window, log_reads(session)
    edge = body.subplot.frame.rect[0]
    start, width = (view.subplot.frame.rect[2] for view in (left, right))
    drag(session, 100, edge, edge + 80)
    assert not any(dock.tooltip.visible for dock in body.subplot.docks.values())
    assert left.subplot.frame.rect[2] == pytest.approx(start + 80)
    assert right.subplot.frame.rect[2] == pytest.approx(width)
    np.testing.assert_allclose(left.subplot.camera.get_state()["position"], before["position"])
    # The middle of another view swaps, and the sizes stay with the places.
    carry(session, left, edge + 280, 300)
    assert body.subplot.frame.rect[0] == 0
    assert body.subplot.frame.rect[2] == pytest.approx(start + 80)
    assert session.frame_indices == frames and events.primary.data is licks
    assert shade(events).visible and session._window == window and not reads


@pytest.mark.parametrize("session", ["ibl"], indirect=True)
def test_ibl_three_cameras_and_trial_clock(session, widgets):
    events, trials = session.panels
    assert events.graphic.data.buffer.draw_range == (0, 177)
    assert trials.visible and shade(events).indices.buffer.draw_range == (0, 4)
    assert (trials.primary.data.first, len(trials.primary.data.bounds)) == (0, 4)
    assert trials.lanes == 1 and trials.track.groups is None
    epochs = trials.track.source
    assert len(epochs) == 569 and not len(epochs.metadata_columns)
    session.center = epochs.start[0]
    session.figure.canvas.draw()
    # The previous frames stay visible until the first trial's frames arrive.
    assert session.frame_indices == {"left": None, "body": None, "right": None}
    assert all(cam.graphic.visible for cam in session.cameras.values())
    draw(session)
    assert session.frame_indices == {"left": 456, "body": 226, "right": 1141}
    assert told(session, "trials", session.time) == "trials  0  2.72 s"

    # Fit the first trial and check the three recording clocks at its midpoint.
    _, top, width, height = trials.subplot.viewport.rect
    right_click(session, width * 0.55, top + height * 0.55)
    menu(session, widgets, "Fit interval")
    assert session.center == pytest.approx(epochs.values[0].mean())
    session.seek(session.center)
    draw(session)
    assert session.frame_indices == {"left": 538, "body": 267, "right": 1346}
    assert trials.primary.data is events.tints["trials"].data

    session.seek(19, span=0.4)
    draw(session)
    assert not trials.graphic.visible
    session.seek(19, span=36)
    draw(session)
    assert trials.graphic.indices.buffer.draw_range[1] == len(trials.primary.data.bounds) > 4
    # Fixture teardown closes the window with a distant seek in flight.
    session.seek(6000)
    session.figure.canvas.draw()


@pytest.mark.parametrize("session", ["head_direction"], indirect=True)
def test_head_direction_video_ends_early(session):
    units, manifold = session.panels
    assert units.graphic.data.buffer.draw_range == (0, 2678)
    metadata = units.track.source.metadata
    assert list(units.labels) == list(metadata.sort_values("order", kind="stable").index)
    paint = units.primary.paint
    assert paint.by == "preferred_direction" and paint.map.kind == "cyclic"
    assert paint.limits == (0, 2 * np.pi)
    assert f"units  {units.labels[0]}  " in told(session, "units", 15)
    state = manifold.state
    assert state.reference.data.buffer.draw_range == (0, 11952)
    assert state.graphic.data.buffer.draw_range == (0, 100)
    assert state.current[0] == pytest.approx(14.95)
    # The pictures share a column beside the raster.
    camera = session.cameras["video"].subplot.viewport.rect
    assert manifold.subplot.viewport.rect[0] == camera[0] < units.subplot.viewport.rect[0]
    cloud = state.cloud
    view = manifold.subplot.x_range, manifold.subplot.y_range
    assert session.frame_indices == {"video": 375}
    session.seek(140)
    draw(session)
    assert not session.cameras["video"].graphic.visible
    assert units.graphic.visible and manifold.graphic.visible
    assert state.current[0] == pytest.approx(139.95)
    assert state.cloud is cloud and view == (manifold.subplot.x_range, manifold.subplot.y_range)
    session.seek(15)
    draw(session)
    assert session.cameras["video"].graphic.visible


@pytest.mark.parametrize("session", ["dlc"], indirect=True)
def test_dlc_reuses_texture_and_pose_graphics(session, widgets):
    panel = session.panels[0]
    assert panel.scale.independent
    # An offset coordinate should use most of its row at the opening fit.
    count = panel.graphic.data.buffer.draw_range[1]
    y = panel.graphic.data.value[:count, 1].reshape(len(panel.labels), -1)
    snout = y[list(panel.labels).index("snout_y")]
    assert 0.85 < np.nanmax(snout) - np.nanmin(snout) < 1
    camera = session.cameras["video"]
    original, points, lines = camera.graphic, camera.points, camera.connections
    assert session.frame_indices == {"video": 150}
    assert points.visible and lines.visible
    assert lines.data.buffer.draw_range == (0, 12)
    assert points.data.buffer.draw_range == (0, 4)
    # DLC traces are y-up. Check the image-space snout at the opening frame.
    np.testing.assert_allclose(points.data.value[0, :2], [620.18787, 84.67725], atol=1e-4)
    inspect(session, widgets, "video")
    menu(session, widgets, "points")
    assert not points.visible and lines.visible
    menu(session, widgets, "links", "points")
    assert points.visible and not lines.visible
    session.seek(39)
    draw(session)
    assert session.frame_indices == {"video": 1170}
    assert (
        camera.graphic is original and points is camera.points and lines is camera.connections
    )
    assert points.visible and not lines.visible
    expected = panel.track.source.d[1170].reshape(4, 2).copy()
    expected[:, 1] = 480 - expected[:, 1]
    np.testing.assert_allclose(points.data.value[:4, :2], expected)
    menu(session, widgets, "links")
    assert lines.visible
    np.testing.assert_allclose(lines.data.value[0:2, :2], expected[[0, 1]])
    assert len(session.panels[0].labels) == 8


@pytest.mark.parametrize("session", ["lfp"], indirect=True)
def test_lfp_native_and_wide_windows(session):
    panel = session.panels[0]
    assert len(panel.labels) == 16
    assert "10" in told(session, "lfp", 600.5, 10)
    colors = panel.primary.paint.table
    assert not np.array_equal(colors[0], colors[10])
    # 1,251 inclusive samples plus a NaN separator for each channel.
    assert panel.graphic.data.buffer.draw_range == (0, 16 * 1252)
    session.seek(600.5, span=60)
    draw(session)
    # Two extrema for every bin that the window touches, then the separator.
    window = session.loader.loaded
    first, last = (math.floor(edge / (window.span / window.pixels)) for edge in window.bounds)
    assert panel.graphic.data.buffer.draw_range[1] == 16 * (2 * (last - first + 1) + 1)
    traces = panel.graphic
    session.set_heatmap("lfp", statistic="rms")
    draw(session)
    heatmap = panel.heatmap
    assert heatmap.data.times is None and heatmap.data.limits[0] >= 0
    assert session._window == window
    texture = panel.graphic.data
    session.seek(600.5, span=1)
    draw(session)
    assert len(heatmap.data.times) == 1251 and panel.graphic.data is texture
    session.set_traces("lfp")
    draw(session)
    assert panel.graphic is traces and traces.visible
    assert panel.primary.paint.by == panel.sort_field == "group"


@pytest.mark.parametrize("session", proto.PRESETS, indirect=True)
def test_every_view_of_a_recording_has_an_inspector(session, widgets):
    shown = [name for name, view in session.views.items() if view.visible]
    inspect(session, widgets, shown[0])  # makes the plots narrower, once
    window, reads = session._window, log_reads(session)
    for name in shown:
        inspect(session, widgets, name)
        assert "close" in widgets
    assert session._window == window and not reads
