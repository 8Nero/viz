"""Integration checks that require locally prepared recordings."""

import numpy as np
import pytest

import viz
from tests._offscreen import (
    carry,
    closing_viewer,
    drag,
    draw,
    inspect_all,
    log_reads,
    menu,
    right_click,
    shade,
    told,
)
from tests.data import gallery

pytestmark = pytest.mark.usefixtures("offscreen")

WINDOWS = {
    "ibl": {"center": 19, "span": 14},
    "head_direction": {"center": 15, "span": 10},
}


def show(recording, inputs):
    """Open a recording. That of head direction has a path and sorted units."""
    if recording == "head_direction":
        manifold, direction = inputs["manifold"], "preferred_direction"
        path = viz.Path(manifold, *manifold.columns[:2], reference=manifold.time_support)
        units = viz.Raster(inputs["units"], sort_by=direction, color_by=direction)
        inputs = inputs | {"manifold": path, "units": units}
    return viz.show(inputs, **WINDOWS[recording])


@pytest.fixture
def session(request):
    try:
        inputs = getattr(gallery, request.param)()
    except FileNotFoundError as exc:
        pytest.skip(f"Prepare {request.param} in tests/data to run this check ({exc})")
    # Only a missing recording skips. A file that is missing later is an error.
    with closing_viewer(show(request.param, inputs)) as viewer:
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
    assert units.primary.data.crowd.sum() == 2678  # every spike, in fewer ticks
    assert units.graphic.data.buffer.draw_range == (0, len(units.primary.data.crowd))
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


@pytest.mark.parametrize("session", WINDOWS, indirect=True)
def test_every_view_of_a_recording_has_an_inspector(session, widgets):
    inspect_all(session, widgets)
