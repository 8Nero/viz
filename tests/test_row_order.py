"""Displayed rows, source positions and loaded columns, without a figure."""

import numpy as np
import pynapple as nap
import pytest

from viz.data.adapters import Track
from viz.data.reductions import Window
from viz.style.scales import Axis
from viz.views.rows import arrange, arrange_units


@pytest.mark.parametrize("shown", [[0, 1, 2], [2, 0], [1], [2, 1, 0], []])
def test_a_row_finds_its_label_and_its_values_in_a_shared_read(shown):
    frame = nap.TsdFrame(t=[0, 1, 2], d=np.tile([10, 11, 12], (3, 1)), columns=[*"abc"])
    track = Track("q", frame)
    rows = arrange(track.row_order(None, columns=shown), 3)
    if shown:
        data = track.frame_reader(tuple(shown), "mean").read(Window(1, 2, 3))
        labels = [track.labels[i] for i in rows.source]
        assert labels == ["abc"[i] for i in shown]
        assert data.values[0, rows.loaded].tolist() == [10 + i for i in shown]
    assert [rows.find(i) for i in range(3)] == [
        shown.index(i) if i in shown else None for i in range(3)
    ]


def test_units_lie_in_rows_of_their_own_or_as_given():
    assert arrange_units(np.arange(3), 3).places is None
    # Events carry the position in the source, so a hidden unit keeps its place in the array.
    assert arrange_units(np.array([3, 0, 2]), 4).places.tolist() == [1, -1, 2, 0]


def test_units_on_a_scale_lie_at_their_values_and_without_one_below_it():
    axis, values = Axis(0, 10, margin=0.1), np.array([0, 10, np.nan, 5])
    places = arrange_units(np.array([1, 3, 0, 2]), 4, axis, values).places
    # From the top, in rows: 10 at the upper edge, 0 where the margin begins.
    np.testing.assert_allclose(places, 4 * (1 - np.array([0.1, 1, 0.05, 0.55])) - 0.5)
    # A row that is hidden takes no share of the height.
    places = arrange_units(np.array([1, 0]), 4, axis, values).places
    np.testing.assert_allclose(places, [2 * 0.9 - 0.5, -0.5, -1, -1])
