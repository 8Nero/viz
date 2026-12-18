"""Numerical checks that require neither graphics nor the gallery files."""

import numpy as np
import pynapple as nap
import pytest

from viz import Video
from viz.adapters import Track, Window, interval_window, spike_window, trace_window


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
    np.testing.assert_array_equal(xy[:, :, 1], [[7, -1, 0, 8], [3, 0, 5, -9]])
    assert (np.diff(xy[:, :, 0], axis=1) >= 0).all()
    assert (xy[:, -1, 0] == 0.5).all()


def test_video_uses_presentation_times_and_hides_outside_coverage(tmp_path):
    path = tmp_path / "movie.mp4"
    path.touch()  # Constructing a Video must not try to decode the file.
    movie = Video(path, t=[10, 10.03, 10.03, 10.1])
    assert [movie.index_at(t) for t in (9, 10, 10.02, 10.03, 10.1, 11)] == [
        None,
        0,
        0,
        2,
        3,
        None,
    ]
    for bad_times in ([], [[1]], [1, np.nan], [2, 1]):
        with pytest.raises(ValueError):
            Video(path, t=bad_times)
