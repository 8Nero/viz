"""Where the rows of a view lie below its name, and that all that depends on it agrees."""

import numpy as np
import pynapple as nap
import pytest

from tests._offscreen import (
    drag,
    draw,
    open_viewer,
    overlaid,
    place,
    point,
    release,
    rgb,
    shade,
    sweep,
    told,
)

pytestmark = pytest.mark.usefixtures("offscreen")

NAME, FOOT = 28, 4  # pixels above and below the rows


@pytest.fixture
def session():
    """Three units that fire at each whole second, three channels, a trace and a set."""
    t = np.arange(1001) / 100
    span = nap.IntervalSet(0, 10)
    objects = {
        "units": nap.TsGroup({i: nap.Ts(np.arange(1.0, 10)) for i in (4, 7, 9)}, span),
        "signals": nap.TsdFrame(t=t, d=np.tile([1.0, 2.0, 4.0], (len(t), 1)), columns=[*"abc"]),
        "speed": nap.Tsd(t=t, d=np.full(len(t), 5.0)),
        "laps": nap.IntervalSet([2.5], [3.5]),
    }
    with open_viewer(objects, center=5, span=10) as viewer:
        draw(viewer)
        yield viewer


def ink(viewer, name, t):
    """The first and the last pixel of a view, from its top, that has data at a time."""
    x, _ = place(viewer, name, t)
    _, top, _, height = map(round, viewer.views[name].subplot.viewport.rect)
    column = viewer.figure.export_numpy()[top : top + height, round(x), :3].astype(int)
    lit = np.flatnonzero(abs(column - rgb(viewer.palette.surface)).max(axis=1) > 60)
    return lit[0], lit[-1]


def test_the_number_of_a_row_lets_the_spikes_below_it_through(session):
    v = session
    v.shade("laps", False)
    v.guides = True
    view = v.views["units"]
    left, top, width, height = view.subplot.viewport.rect
    v.center = 6 - 18.5 / width * v.span  # the spikes at 1 s are just right of the numbers
    draw(v)
    x, _ = place(v, "units", 1)
    assert x == pytest.approx(left + 18.5)
    assert [args[2] for name, args in overlaid(v) if name == "add_text"].count("4") == 1
    image = np.asarray(v.figure.canvas.draw())[..., :3].astype(int)
    for row in range(3):
        y = round(top + view.row_center(row) * height)
        assert abs(image[y, int(x)] - rgb(v.palette.surface)).max() > 40


def test_rows_begin_below_the_name_where_every_mark_and_click_expects_them(session, labels):
    v = session
    v.shade("laps", False)
    v.seek(0.5)
    view = v.views["units"]
    _, top, _, height = view.subplot.viewport.rect
    row = (height - NAME - FOOT) / 3
    draw(v)
    first, last = ink(v, "units", 3)
    assert (
        NAME <= first < NAME + 0.25 * row and height - FOOT - 0.25 * row < last <= height - FOOT
    )
    for i, unit in enumerate(view.track.labels):
        y = top + NAME + (i + 0.5) * row
        labels.clear()
        point(v, place(v, "units", 3)[0], y)
        assert told(v, "units").startswith(f"units  {unit}")
        assert any(text == str(unit) and at == pytest.approx(y) for text, _, at in labels)
        for away in -0.45, 0.45:  # up to the next row
            drag(v, y + away * row, place(v, "units", 3)[0])
            assert view.picked == unit or view.track.labels[view.picked] == unit
            assert v.time == 3
    # Beside the name there is no row to select, only a time to go to.
    drag(v, top + 14, place(v, "units", 6)[0])
    assert v.selected is None and v.time == 6


def test_a_low_view_and_a_picture_of_cells_use_their_whole_height(session):
    v = session
    v.seek(0.5)
    v.set_layout([0.2, "units", "signals", "speed"])
    draw(v)
    height = v.views["units"].subplot.viewport.rect[3]
    first, last = ink(v, "units", 3)
    assert height < 100 and first < 0.15 * height and last > 0.85 * height
    v.set_heatmap("signals")
    v.set_color("signals", cmap="viridis", limits=(-1, 5))
    draw(v)
    view = v.views["signals"]
    height = view.subplot.viewport.rect[3]
    assert ink(v, "signals", 6) == (0, round(height) - 1)
    assert [view.row_at(6, y) for y in (0.01, 0.34, 0.99)] == [0, 1, 2]


def test_a_range_by_hand_fits_the_rows_and_what_goes_beyond_shows_beside_the_name(session):
    v = session
    v.set_scale("speed", limits=(0, 5))
    v.seek(1)
    draw(v)
    assert ink(v, "speed", 6)[0] == pytest.approx(NAME, abs=2)
    v.set_scale("speed", limits=(0, 4.8))
    draw(v)
    _, top, _, height = v.views["speed"].subplot.viewport.rect
    beyond = NAME - (height - NAME - FOOT) * 0.2 / 4.8
    assert beyond < NAME - 4 and ink(v, "speed", 6)[0] == pytest.approx(beyond, abs=2)
    told(v, "speed", 1)  # the pointer has a dot on the line
    dots = [args[0][1] - top for name, args in overlaid(v) if name == "add_circle_filled"]
    assert any(y == pytest.approx(beyond, abs=1) for y in dots)


def test_a_line_over_a_raster_shares_its_rows_and_a_tint_covers_the_whole_view(session):
    v = session
    v.add_layer("units", source="speed")
    v.set_scale("speed", limits=(0, 5))
    draw(v)
    view = v.views["units"]
    line = view.layers["speed"]
    line.own = type(line.own).fixed(0, 5)
    view._plot_traces()
    v.seek(0.5)
    draw(v)
    assert ink(v, "units", 6.5)[0] == pytest.approx(NAME, abs=2)
    _, top, _, height = map(round, view.subplot.viewport.rect)
    v.remove_layer("units", "speed")
    draw(v)
    assert shade(view).visible
    image = v.figure.export_numpy()[top + 1 : top + height - 1, :, :3].astype(int)
    inside, outside = (image[:, round(place(v, "units", t)[0])] for t in (3.2, 3.8))
    assert (inside.sum(axis=1) > outside.sum(axis=1)).all()


def test_the_rows_stay_in_place_while_playing_and_follow_the_height(session, wall):
    v = session
    view = v.views["units"]
    before = view.subplot.y_range
    v.play(4)
    for _ in range(5):
        wall[0] += 0.04
        v.figure.canvas.draw()
    assert v.playing and view.subplot.y_range == before
    v.pause()
    draw(v)
    _, top, _, height = view.subplot.viewport.rect
    x = 200
    sweep(v, (x, top + height), (x, top + height + 60))
    release(v, x, top + height + 60)
    _, _, _, taller = view.subplot.viewport.rect
    assert taller == pytest.approx(height + 60, abs=2)
    row = (taller - NAME - FOOT) / 3
    low, high = view.subplot.y_range
    assert (high - 0.5) * row == pytest.approx(NAME) and (-2.5 - low) * row == pytest.approx(
        FOOT
    )
