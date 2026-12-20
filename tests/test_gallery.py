"""Integration checks that require locally prepared recordings."""

import math

import numpy as np
import pytest

import proto04
from tests._offscreen import draw

pytestmark = pytest.mark.usefixtures("offscreen")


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
    assert events.shade.indices.buffer.draw_range == (0, 4) and not trials.visible
    session.show("trials")
    draw(session)
    np.testing.assert_array_equal(trials.bands.ids, [0, 1, 2, 3])
    bands = trials.bands
    assert trials.track.groups.field == "choice"
    session.group_intervals("trials", "choice", separate=True)
    draw(session)
    assert trials.lanes == 3 and trials.bands is bands
    session.group_intervals("trials", "choice")
    draw(session)
    assert trials.lanes == 1 and trials.bands is bands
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
    metadata = units.track.source.metadata
    assert list(units.labels) == list(metadata.sort_values("order", kind="stable").index)
    assert units.mapping.field == "peak" and units.mapping.limits == (0, 2 * np.pi)
    assert f"units {units.labels[0]}" in units.describe(15, 0)
    state = manifold.state
    assert state.reference.data.buffer.draw_range == (0, 11952)
    assert state.graphic.data.buffer.draw_range == (0, 100)
    assert state.data.current[0] == pytest.approx(14.95)
    assert (
        manifold.subplot.viewport.rect[1] == session.cameras["video"].subplot.viewport.rect[1]
    )
    cloud = state.cloud
    view = manifold.subplot.x_range, manifold.subplot.y_range
    assert session.frame_indices == {"video": 375}
    session.seek(140)
    draw(session)
    assert not session.cameras["video"].graphic.visible
    assert units.graphic.visible and manifold.graphic.visible
    assert state.data.current[0] == pytest.approx(139.95)
    assert state.cloud is cloud and view == (manifold.subplot.x_range, manifold.subplot.y_range)
    session.seek(15)
    draw(session)
    assert session.cameras["video"].graphic.visible


@pytest.mark.parametrize("session", ["dlc"], indirect=True)
def test_dlc_reuses_texture(session):
    panel = session.panels[0]
    assert panel.scale.independent
    # An offset coordinate should use most of its row at the opening fit.
    count = panel.graphic.data.buffer.draw_range[1]
    y = panel.graphic.data.value[:count, 1].reshape(len(panel.labels), -1)
    snout = y[list(panel.labels).index("snout_y")]
    assert 0.85 < np.nanmax(snout) - np.nanmin(snout) < 1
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
    assert "channel   10" in panel.describe(600.5, 10)
    assert not np.array_equal(panel.row_colors[0], panel.row_colors[10])
    # 1,251 inclusive samples plus a NaN separator for each channel.
    assert panel.graphic.data.buffer.draw_range == (0, 16 * 1252)
    session.seek(600.5, span=60)
    draw(session)
    # Two extrema for every bin that the window touches, then the separator.
    window = session._loaded
    first, last = (math.floor(edge / (window.span / window.pixels)) for edge in window.bounds)
    assert panel.graphic.data.buffer.draw_range[1] == 16 * (2 * (last - first + 1) + 1)
