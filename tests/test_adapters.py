"""Numerical checks that require neither graphics nor the gallery files."""

import numpy as np
import pynapple as nap

from viz.adapters import (
    Track,
    Window,
    interval_window,
    neighbor,
    runs,
    spike_window,
    trace_window,
    union,
)


def test_interval_overlap_clipping_and_metadata():
    ep = nap.IntervalSet(start=[0, 4, 10], end=[2, 9, 11], metadata={"type": ["a", "b", "c"]})
    track = Track("trials", ep)
    assert track.bounds == (0, 11)
    bands = track.read(Window(6, 2, 10))
    np.testing.assert_array_equal(bands.ids, [1])
    np.testing.assert_array_equal(bands.bounds, [[-1, 1]])
    info = track.describe(6, 0)
    assert "#1" in info and "4.00000" in info and "9.00000" in info and "type   b" in info
    assert not len(interval_window(ep, Window(3, 1, 10)).ids)
    clipped = interval_window(ep, Window(3, 4, 10))
    np.testing.assert_array_equal(clipped.bounds, [[-2, -1], [1, 2]])


def test_spikes_preserve_duplicates_endpoints_and_silent_rows():
    ts = nap.Ts(t=[0, 1, 1, 3])
    group = nap.TsGroup({4: ts, 7: nap.Ts(t=[2, 3]), 31: nap.Ts(t=[1, 2])})
    window = Window(0.5, 1, 1)
    np.testing.assert_array_equal(Track("units", group).labels, [4, 7, 31])
    np.testing.assert_array_equal(spike_window(ts, window)[:, 0], [-0.5, 0.5, 0.5])
    xy = spike_window(group, window)
    np.testing.assert_array_equal(xy[:, 0], [-0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(np.sort(xy[:, 1]), [-2, 0, 0, 0])


def test_trace_rebases_before_float32_and_splits_support():
    start = 1e6
    ep = nap.IntervalSet(start=[start, start + 3], end=[start + 1, start + 4])
    signal = nap.Tsd(t=start + np.array([0, 0.0008, 3, 4]), d=[1, 2, 3, 4], time_support=ep)
    xy = trace_window(signal, Window(start + 2, 4, 100))
    assert xy.shape == (1, 5, 2)
    assert xy[0, 1, 0] > xy[0, 0, 0]
    assert np.isnan(xy[0, 2]).all()
    assert trace_window(signal, Window(start + 2, 1, 100)).shape == (1, 0, 2)


def test_dense_channels_keep_both_extrema_in_time_order():
    frame = nap.TsdFrame(
        t=[0, 0.1, 0.4, 0.7, 0.8, 1.0],
        d=[[1, 3], [7, 0], [-1, 1], [1, 5], [0, 3], [8, -9]],
    )
    xy = trace_window(frame, Window(0.5, 1, 2))
    # Bins start at multiples of 0.5 s, so the sample at 1.0 s opens a partial third bin.
    np.testing.assert_array_equal(xy[:, :, 1], [[7, -1, 1, 0, 8, 8], [3, 0, 5, 3, -9, -9]])
    assert (np.diff(xy[:, :, 0], axis=1) >= 0).all()
    assert (xy[:, -1, 0] == 0.5).all()


def test_dense_bins_stay_put_while_panning():
    rng = np.random.default_rng(0)
    signal = nap.Tsd(t=np.arange(20_000) / 1000, d=rng.standard_normal(20_000))

    def points(center):
        xy = trace_window(signal, Window(center, 4, 100))[0].astype(np.float64)
        xy[:, 0] += center
        # Compare the bins that both windows hold in full.
        return xy[(xy[:, 0] > 8.1) & (xy[:, 0] < 11.9)]

    # A third of a 40 ms bin would shift every edge if bins followed the window.
    np.testing.assert_allclose(points(10), points(10.013), atol=1e-6)


def test_steps_land_on_recorded_times():
    times = np.array([1.0, 2.0, 2.0, 5.0])
    assert [neighbor(times, t, True) for t in (0, 2, 4.9, 5)] == [1, 5, 5, None]
    assert [neighbor(times, t, False) for t in (1, 2, 2.5, 6)] == [None, 1, 2, 5]

    trials = Track("trials", nap.IntervalSet(start=[0, 4, 10], end=[2, 9, 11]))
    assert trials.interval_at(5) == (4, 9) and trials.interval_at(3) is None
    assert trials.neighbor(5, True) == 10 and trials.neighbor(5, False) == 4
    units = Track("units", nap.TsGroup({4: nap.Ts(t=[0.1, 1, 3]), 7: nap.Ts(t=[2, 3.5])}))
    assert units.neighbor(1, True, row=0) == 3 and units.neighbor(1, True, row=1) == 2
    assert units.interval_at(1) is None
    assert Track("lfp", nap.Tsd(t=[0, 1], d=[0, 1])).neighbor(0, True) is None


def test_overview_merges_supports_and_reduces_them_to_columns():
    spans = [[[0, 2], [5, 6]], [(1, 3)], np.empty((0, 2)), [[3, 4], [10, 11]]]
    np.testing.assert_array_equal(union(spans), [[0, 4], [5, 6], [10, 11]])
    assert union([np.empty((0, 2))]).shape == (0, 2)
    np.testing.assert_array_equal(runs([[0, 2], [5, 6]], 0, 10, 10), [[0, 3], [5, 7]])
    # Many short epochs cost at most one run per column.
    dense = np.column_stack([np.arange(1000), np.arange(1000) + 0.5])
    np.testing.assert_array_equal(runs(dense, 0, 1000, 50), [[0, 50]])
    assert runs(np.empty((0, 2)), 0, 10, 10).shape == (0, 2)


def test_visible_range_excludes_nonfinite_values_and_empty_windows():
    signal = nap.Tsd(t=[0, 1, 2, 3, 4], d=[np.nan, 99, 101, np.inf, -40])
    track = Track("signal", signal)
    data = track.read(Window(1.5, 3, 100))
    assert (data.low, data.high) == (99, 101)
    empty = track.read(Window(0.5, 0.25, 100))
    assert empty.low > empty.high
