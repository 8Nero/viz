"""The range of a whole session, also of one that is too long to look at every value."""

import numpy as np
import pynapple as nap
import pytest

from viz.data import ranges
from viz.data.ranges import RangeReader
from viz.data.reductions import Window

WINDOW = Window(1, 2, 100)


def waves(seconds=100):
    t = np.arange(0, seconds, 0.001)
    return t, np.sin(9 * t[:, None] + np.arange(4)) * [1, 2, 3, np.nan]


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("statistic", [None, "mean"])
def test_artifacts_do_not_set_the_range_and_a_row_without_values_has_none(
    monkeypatch, sampled, statistic
):
    t, values = waves()
    values[50_000:50_100] = 1e4, 1e4, -1e4, np.nan
    if sampled:
        monkeypatch.setattr(ranges, "WHOLE", 1000)
        monkeypatch.setattr(ranges, "SAMPLED", 200_000)
    found = RangeReader(nap.TsdFrame(t=t, d=values), None, statistic, cell=0.01).read(WINDOW)
    if statistic:
        assert 2.9 < min(np.abs(found)) and max(np.abs(found)) < 6.1
        return
    low, high, _ = found
    np.testing.assert_array_less(high[:3], [3, 5, 7])  # an artifact leaves some room
    np.testing.assert_array_less([0.99, 1.98, 2.97], high[:3])
    np.testing.assert_array_less(low[:3], [-0.99, -1.98, -2.97])
    assert low[3] > high[3]


def test_rare_values_of_a_trace_that_stands_still_are_its_signal():
    pulses = np.zeros(10_000)
    pulses[5000] = 5
    low, high, _ = RangeReader(nap.Tsd(t=np.arange(10_000.0), d=pulses)).read(WINDOW)
    assert (low[0], high[0]) == (0, 5)


def test_an_angle_has_the_range_of_its_turn():
    t = np.arange(0, 20, 0.01)
    low, high, _ = RangeReader(nap.Tsd(t=t, d=100 * t % 360), turn=360).read(WINDOW)
    assert (low[0], high[0]) == (0, 360)


class Damaged:
    """A file that cannot be read in its middle."""

    def __init__(self, values):
        self.values, self.shape, self.dtype = values, values.shape, values.dtype
        self.ndim = values.ndim

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, rows):
        first = rows[0] if isinstance(rows, tuple) else rows
        if isinstance(first, slice) and 40_000 < first.start < 60_000:
            raise OSError("damaged chunk")
        return self.values[rows]


@pytest.mark.parametrize("statistic", [None, "mean"])
def test_a_damaged_piece_leaves_the_range_to_the_others(monkeypatch, statistic):
    monkeypatch.setattr(ranges, "SAMPLED", 20_000)
    t, values = waves()
    frame = nap.TsdFrame(t=t, d=Damaged(values[:, :3]), load_array=False)
    found = RangeReader(frame, None, statistic, cell=0.01).read(WINDOW)[:2]
    assert np.max(found) == pytest.approx(3, rel=0.05)
