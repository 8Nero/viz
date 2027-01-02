"""Numerical checks that require neither graphics nor the gallery files."""

from threading import Event

import h5py
import numpy as np
import pynapple as nap
import pytest

from viz import Probe, Traces, Video
from viz.data import reductions
from viz.data.adapters import (
    FrameReader,
    PoseReader,
    StateReader,
    Track,
    interval_window,
    neighbor,
    runs,
    spike_window,
    values_at,
)
from viz.data.reductions import Abandoned, Window, read_heatmap, read_trace
from viz.data.session import Session
from viz.style.scales import TraceScale


def test_session_keeps_original_keys_and_combines_support_with_frame_times(mp4_path):
    support = nap.IntervalSet([1, 7], [3, 9])
    trace = nap.Tsd(t=[2, 8], d=[10, 20], time_support=support)
    movie = Video(mp4_path, [5, 10.125])
    session = Session({8: Traces(trace, unit="mV"), 2: movie}, units={8: "µV"})
    assert session.keys == {"8": 8, "2": 2}
    assert session.videos == {2: movie}
    assert session.tracks[0].source is trace and session.inputs["8"].data is trace
    assert session.units == {"8": "µV"}
    assert session.bounds == (1, 10.125)


def test_probe_selection_belongs_to_one_session_even_with_the_same_inputs():
    probe = Probe("A", [10, 20], [(0, 0), (0, 20)])
    frame = nap.TsdFrame(t=[0, 1], d=[[1, 2], [3, 4]], columns=[20, 10])
    inputs = {"lfp": Traces(frame, probe=probe), "copy": frame}
    one, two = (Session(inputs, probes={"copy": probe}) for _ in range(2))
    link = one.probe_for["lfp"]
    assert link is one.probe_for["copy"]
    link.select(np.array([True, False]), 1, {"lfp", "copy"})
    assert link.source_rows("copy") == (1,)
    assert two.probe_for["copy"].source_rows("copy") == (0, 1)


def test_interval_overlap_clipping_and_metadata():
    ep = nap.IntervalSet(start=[0, 4, 10], end=[2, 9, 11], metadata={"type": ["a", "b", "c"]})
    track = Track("trials", ep)
    assert track.bounds == (0, 11)
    bands = track.read(Window(6, 2, 10))
    assert bands.first == 1 and len(bands.bounds) == 1
    np.testing.assert_array_equal(bands.bounds, [[-1, 1]])
    assert not len(interval_window(ep, Window(3, 1, 10)).bounds)
    clipped = interval_window(ep, Window(3, 4, 10))
    np.testing.assert_array_equal(clipped.bounds, [[-2, -1], [1, 2]])


def test_dense_bands_reduce_only_the_paint_geometry():
    starts = np.arange(10000) / 1000
    ep = nap.IntervalSet(np.r_[starts, 12], np.r_[starts + 0.0005, 18])
    bands = interval_window(ep, Window(10, 20, 200))
    assert len(bands.bounds) == 10001
    np.testing.assert_array_equal(bands.wide, [10000])
    np.testing.assert_allclose(bands.painted()[0], [[2, 8], [-10, 0]])
    assert bands.active(0) is None and bands.active(2) == 10000
    assert bands.active(-8.0009) == 1999
    assert bands.active(-8.0001) is None


def test_spikes_preserve_duplicates_endpoints_and_silent_rows():
    ts = nap.Ts(t=[0, 1, 1, 3])
    group = nap.TsGroup({4: ts, 7: nap.Ts(t=[2, 3]), 31: nap.Ts(t=[1, 2])})
    window = Window(0.5, 1, 1)
    np.testing.assert_array_equal(Track("units", group).labels, [4, 7, 31])
    np.testing.assert_array_equal(spike_window(ts, window).xy[:, 0], [-0.5, 0.5, 0.5])
    xy = spike_window(group, window).xy
    np.testing.assert_array_equal(xy[:, 0], [-0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(np.sort(xy[:, 1]), [-2, 0, 0, 0])


def test_trace_rebases_before_float32_and_splits_support():
    start = 1e6
    ep = nap.IntervalSet(start=[start, start + 3], end=[start + 1, start + 4])
    signal = nap.Tsd(t=start + np.array([0, 0.0008, 3, 4]), d=[1, 2, 3, 4], time_support=ep)
    xy = read_trace(signal, Window(start + 2, 4, 100)).xy
    assert xy.shape == (1, 5, 2)
    assert xy[0, 1, 0] > xy[0, 0, 0]
    assert np.isnan(xy[0, 2]).all()
    assert read_trace(signal, Window(start + 2, 1, 100)).xy.shape == (1, 0, 2)


@pytest.mark.parametrize("pixels", [2, 100])
def test_trace_preserves_small_variations_on_a_large_baseline(pixels):
    t = np.arange(10.0)
    data = read_trace(nap.Tsd(t=t, d=1e9 + t), Window(4.5, 8, pixels))
    assert (data.low, data.high) == (1e9 + 0.5, 1e9 + 8.5)
    scale = TraceScale()
    scale.fit([data.extent], stacked=False)
    xy = scale.project(data.xy, np.array([0]))
    assert xy.dtype == np.float32
    assert np.ptp(xy[0, :-1, 1]) == pytest.approx(1 / 1.1)
    assert data.xy[0, 0, 1] == data.low  # another placement can use the same data


def test_one_wrong_number_changes_a_dense_angle_only_where_it_stands():
    t = np.arange(20_000) / 1000
    angle = 60 * np.sin(200 * t) % 360
    window = Window(10, 20, 400)
    clean = read_trace(nap.Tsd(t=t, d=angle), window, turn=360).xy[0]
    angle[10_000] = -999
    spoiled = read_trace(nap.Tsd(t=t, d=angle), window, turn=360).xy[0]
    assert spoiled[:, 1].min() == -999
    assert np.count_nonzero((clean != spoiled).any(axis=1)) <= 2


def test_an_angle_that_rests_keeps_its_number_at_the_edges_of_the_window():
    lowest = np.random.default_rng(0).uniform(1, 350, 2000)  # and no usual numbers above it
    rest = nap.TsdFrame(t=[0, 1, 2], d=[lowest, lowest, lowest + 359])
    xy = read_trace(rest, Window(1, 1, 100), turn=360).xy
    np.testing.assert_array_equal(xy[:, :2, 1], np.column_stack([lowest] * 2))


def test_a_dense_angle_goes_its_own_way_up_to_the_edges_of_the_window():
    t = np.arange(0, 200, 0.02)
    heading = nap.Tsd(t=t, d=180 + 120 * np.sin(2 * np.pi * t / 0.9))  # from 60 to 300
    reader = Track("heading", heading).frame_reader(None, turn=360)
    for center in np.arange(100, 104, 0.07):
        trace = reader.read(Window(center, 150, 100))  # each pixel holds more than one swing
        assert trace.reduced and trace.low > 59 and trace.high < 301


def test_a_whole_turn_of_float32_numbers_is_no_step_beyond_it():
    turn = 2 * np.pi
    phase = nap.TsdFrame(t=[0, 1, 2], d=np.float32([[0, 1], [turn, turn], [0, 1]]))
    assert float(phase.d[1, 0]) > turn
    trace = read_trace(phase, Window(1, 1, 100), turn=turn)
    assert np.isfinite(trace.xy).all() and trace.high < 1.001 * turn


def test_trace_crossings_preserve_interpolated_values_between_float32_samples():
    values = np.array([1e9, 1e9 + 64], dtype=np.float32)
    data = read_trace(nap.Tsd(t=[0, 1], d=values), Window(0.5, 0.5, 100))
    assert (data.low, data.high) == (1e9 + 16, 1e9 + 48)


def test_trace_reaches_the_window_edges_but_never_across_a_gap():
    signal = nap.Tsd(
        t=np.arange(10.0),
        d=10 * np.arange(10.0),
        time_support=nap.IntervalSet([0, 5], [4, 9]),
    )
    track = Track("a", signal)
    between = track.read(Window(2.5, 0.5, 100))
    np.testing.assert_allclose(between.xy[0], [[-0.25, 22.5], [0.25, 27.5]])
    assert between.dots == slice(1, 1) and not len(between.times)
    assert (between.low, between.high) == (22.5, 27.5)
    gap = track.read(Window(4.5, 0.5, 100))
    assert gap.xy.shape == (1, 0, 2) and gap.low > gap.high
    ends = track.read(Window(4.75, 2.5, 100))
    np.testing.assert_allclose(ends.xy[0, :, 1], [35, 40, np.nan, 50, 60])
    np.testing.assert_allclose(ends.xy[0, ends.dots, 0], [-0.75, np.nan, 0.25, 1.25])


def test_state_space_keeps_original_pairs_and_breaks_at_gaps():
    support = nap.IntervalSet([0, 7], [4, 10])
    frame = nap.TsdFrame(
        t=[0, 0.3, 0.3, 1, 2, 3, 4, 8, 9],
        d=[
            [3, 0, 0],
            [0, 1, 2],
            [9, 2, 1],
            [np.nan, 3, 8],
            [4, 4, 3],
            [7, 5, np.inf],
            [6, 6, 4],
            [1, 7, 9],
            [2, 8, 5],
        ],
        columns=[42, 11, 7],
        time_support=support,
    )
    track = Track("coordinates", frame)
    reader = StateReader(track, 7, 42, reference=nap.IntervalSet([0.3, 8], [1, 8.5]))
    data = reader.read(Window(4, 10, 1))  # even at one pixel, never pair independent extrema
    np.testing.assert_array_equal(
        data.xy,
        [
            [0, 3],
            [2, 0],
            [1, 9],
            [np.nan, np.nan],
            [3, 4],
            [np.nan, np.nan],
            [4, 6],
            [np.nan, np.nan],
            [9, 1],
            [5, 2],
        ],
    )
    assert reader.read_point(Window(4, 10, 1)) == (4, 4, 6)
    assert reader.read_point(Window(0.3, 1, 10)) == (0.3, 1, 9)
    # Invalid samples and a narrow window can put the last valid state off screen.
    sparse = Window(1.9, 0.01, 100)
    assert not len(reader.read(sparse).xy) and reader.read_point(sparse) == (0.3, 1, 9)
    for t in (5, 7.8):
        assert reader.read_point(Window(t, 10, 100)) is None
    cloud = reader.read_reference(Window(6, 1, 10))
    np.testing.assert_array_equal(cloud.xy, [[2, 0], [1, 9], [9, 1]])
    assert np.isinf(frame.d[5, 2])  # separators never mutate the input


def test_state_space_trail_current_only_and_original_labels():
    t = np.array([0, 0.09, 0.1, 1, 1.01]) + 1e6
    frame = nap.TsdFrame(t=t, d=np.arange(15).reshape(5, 3), columns=["u", "v", "w"])
    track = Track("features", frame)
    window = Window(1e6 + 1, 20, 2)
    path = StateReader(track, "v", "w", trail=0.9).read(window)
    np.testing.assert_array_equal(path.xy, [[7, 8], [10, 11]])
    point = StateReader(track, "v", "w", trail=0)
    assert not len(point.read(window).xy)
    assert point.read_point(window) == (1e6 + 1, 10, 11)
    for x, y in [(0, 1), ("u", "u"), ("u", "absent")]:
        with pytest.raises(ValueError, match="column"):
            StateReader(track, x, y)
    for duration in (-0.1, np.inf, np.nan):
        with pytest.raises(ValueError, match="trail"):
            StateReader(track, "u", "v", trail=duration)
    with pytest.raises(TypeError, match="IntervalSet"):
        StateReader(track, "u", "v", reference=True)


def logged_values(rows, columns):
    reads = []

    class LoggedArray(np.ndarray):
        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

        def take(self, columns, axis):
            """Log the columns that are taken from a view together with its rows."""
            reads[-1] = reads[-1], list(columns)
            return super().take(columns, axis)

    return np.arange(rows * columns).reshape(rows, columns).view(LoggedArray), reads


def test_state_space_slices_only_the_requested_rows_and_columns():
    values, reads = logged_values(1000, 7)
    frame = nap.TsdFrame(t=np.arange(len(values)), d=values, load_array=False)
    track = Track("data", frame)
    window = Window(834.5, 5, 2)
    reader = StateReader(track, 5, 1, reference=nap.IntervalSet([2, 8], [4, 10]))
    assert not reads
    reader.read(window)
    assert reads == [(slice(832, 838), [1, 5])]
    reads.clear()
    reader.read_reference(window)
    assert reads == [(slice(2, 5), [1, 5]), (slice(8, 11), [1, 5])]
    reads.clear()
    point = StateReader(track, 5, 1, trail=0)
    point.read(window)
    assert not reads
    point.read_point(window)
    assert reads == [(slice(834, 835), [1, 5])]


def test_the_trace_behind_a_path_gives_its_nearest_sample_and_none_in_a_gap():
    times = np.array([0.4, 0.6, 1.9, 3.4, 3.6, 5.2])
    trace = nap.Tsd(
        t=[0, 1, 2, 5, 6], d=[0, 10, 20, 50, 60], time_support=nap.IntervalSet([0, 5], [2, 6])
    )
    np.testing.assert_array_equal(values_at(trace, times), [0, 10, 20, np.nan, np.nan, 50])
    with pytest.warns(UserWarning, match="no duration"):
        alone = nap.Tsd(t=[1.0], d=[10])  # pynapple gives it a support without an epoch
    assert np.isnan(values_at(alone, times)).all()


def test_the_nearest_sample_is_sought_in_the_epoch_of_each_time():
    support = nap.IntervalSet([0, 1.1], [1, 2.1])
    trace = nap.Tsd(t=[0, 0.7, 1.11, 2.1], d=[0, 7, 11, 21], time_support=support)
    # Next to the gap the sample across it is closer, on either side.
    found = values_at(trace, np.array([0.94, 1.0, 1.05, 1.1]))
    np.testing.assert_array_equal(found, [7, 7, np.nan, 11])
    trace = nap.Tsd(t=[0, 0.99, 1.5, 2.1], d=[0, 9, 15, 21], time_support=support)
    np.testing.assert_array_equal(values_at(trace, np.array([1.1, 1.2])), [15, 15])


def test_steps_behind_a_path_give_the_value_that_they_hold():
    support = nap.IntervalSet([0, 5], [3, 9])
    trace = nap.Tsd(t=[1, 2, 6], d=[10, 20, 60], time_support=support)
    found = values_at(trace, np.array([0.5, 1, 1.9, 2.9, 4, 5.9, 8.9]), stepped=True)
    np.testing.assert_array_equal(found, [np.nan, 10, 10, 20, np.nan, np.nan, 60])


def test_complex_samples_are_refused_and_their_magnitude_is_drawn():
    wave = nap.TsdFrame(t=np.arange(4), d=np.exp(1j * np.arange(8).reshape(4, 2)))
    with pytest.raises(TypeError, match=r"Power .*np\.abs"):
        Track("Power", wave)
    assert Track("Power", np.abs(wave)).kind == "trace"


@pytest.mark.filterwarnings("ignore")  # Pynapple tells about most of them too
def test_a_time_that_is_not_finite_is_refused():
    epoch, endless = nap.IntervalSet(0, 5), nap.IntervalSet(0, np.inf)
    for data in (
        nap.Ts([0.4, np.nan, 2]),
        nap.Ts([0.4, np.nan, 2], time_support=epoch),
        nap.Ts([-np.inf, 1]),
        nap.Tsd([0, 1, np.nan], [1, 2, 3]),
        nap.TsdFrame([0, 1], np.zeros((2, 2)), time_support=endless),
        nap.TsGroup({3: nap.Ts([1, 3]), 5: nap.Ts([1, np.nan])}, time_support=epoch),
        endless,
    ):
        with pytest.raises(ValueError, match="licks has a time that is NaN or infinite"):
            Track("licks", data)
    silent = nap.TsGroup({3: nap.Ts([]), 5: nap.Ts([1, 3])}, time_support=epoch)
    assert Track("units", silent).bounds == (0, 5)


def test_samples_that_are_no_numbers_are_refused():
    for samples in (["left", "right"], np.array([1, 2], "datetime64[s]"), [None, "left"]):
        with pytest.raises(TypeError, match="choice holds .* samples instead of numbers"):
            Track("choice", nap.Tsd([0, 1], np.asarray(samples)))
    assert Track("lick", nap.Tsd([0, 1], np.array([True, False]))).kind == "trace"


def test_dense_channels_keep_both_extrema_in_time_order():
    frame = nap.TsdFrame(
        t=[0, 0.1, 0.4, 0.7, 0.8, 1.0],
        d=[[1, 3], [7, 0], [-1, 1], [1, 5], [0, 3], [8, -9]],
    )
    xy = read_trace(frame, Window(0.5, 1, 2)).xy
    # Bins start at multiples of 0.5 s, so the sample at 1.0 s opens a partial third bin.
    np.testing.assert_array_equal(xy[:, :, 1], [[7, -1, 1, 0, 8, 8], [3, 0, 5, 3, -9, -9]])
    assert (np.diff(xy[:, :, 0], axis=1) >= 0).all()
    assert (xy[:, -1, 0] == 0.5).all()


def test_many_short_epochs_are_reduced_like_a_continuous_signal():
    starts = np.arange(50) * 2.0
    t = np.arange(10_000) / 100
    noise = nap.Tsd(t=t, d=np.random.default_rng(0).standard_normal(len(t)))
    epochs = nap.IntervalSet(starts, starts + 0.995)
    (points,) = read_trace(noise.restrict(epochs), Window(50, 100, 100)).xy
    # A minimum and a maximum per bin, bins shared by an epoch's end, and 49 breaks.
    assert len(points) <= 2 * (102 + 50) + 49
    peaks = [np.nanmax(noise.restrict(epochs[i]).d) for i in range(50)]
    drawn = np.split(points[:, 1], np.flatnonzero(np.isnan(points[:, 1])))
    np.testing.assert_allclose([np.nanmax(y) for y in drawn], peaks, rtol=1e-6)
    # Five samples per epoch are copied, because a search for their extrema costs more.
    few = noise.restrict(nap.IntervalSet(starts, starts + 0.045))
    assert read_trace(few, Window(50, 100, 100)).xy.shape[1] == 50 * 5 + 49


def test_dense_bins_stay_put_while_panning():
    rng = np.random.default_rng(0)
    signal = nap.Tsd(t=np.arange(20_000) / 1000, d=rng.standard_normal(20_000))

    def points(center):
        xy = read_trace(signal, Window(center, 4, 100)).xy[0].astype(np.float64)
        xy[:, 0] += center
        # Compare the bins that both windows hold in full.
        return xy[(xy[:, 0] > 8.1) & (xy[:, 0] < 11.9)]

    # A third of a 40 ms bin would shift every edge if bins followed the window.
    np.testing.assert_allclose(points(10), points(10.013), atol=1e-6)


def test_dense_bins_ignore_nonfinite_extrema_and_inspect_original_samples():
    frame = nap.TsdFrame(
        t=[0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 1],
        d=[
            [np.nan, 2],
            [8, 4],
            [5, 3],
            [1, np.inf],
            [np.inf, 6],
            [np.nan, 2],
            [-np.inf, 0],
            [4, np.nan],
        ],
    )
    track = Track("signals", frame)
    result = track.read(Window(0.5, 1, 2))
    np.testing.assert_array_equal(
        result.xy[:, :, 1], [[8, 1, np.nan, np.nan, 4, 4], [2, 4, 6, 0, np.nan, np.nan]]
    )
    assert (result.low, result.high) == (0, 8)
    assert track.sample_at(result, 0.19, 0) == (0.2, 5)
    assert track.sample_at(result, 0.5, 0) is None

    native = track.read(Window(0.15, 0.3, 100))
    assert (native.low, native.high) == (1, 8)
    empty = track.read(Window(0.4, 0.1, 100))
    assert empty.low > empty.high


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


def test_supports_are_reduced_to_columns():
    np.testing.assert_array_equal(runs([[0, 2], [5, 6]], 0, 10, 10), [[0, 3], [5, 7]])
    # Many short epochs cost at most one run per column.
    dense = np.column_stack([np.arange(1000), np.arange(1000) + 0.5])
    np.testing.assert_array_equal(runs(dense, 0, 1000, 50), [[0, 50]])
    assert runs(np.empty((0, 2)), 0, 10, 10).shape == (0, 2)


def test_subpixel_coverage_stays_separate_by_category():
    starts = np.arange(1000) / 100
    intervals = nap.IntervalSet(
        starts,
        starts + 0.003,
        metadata={"state": np.arange(1000) % 2},
    )
    track = Track("states", intervals)
    track.group_intervals("state")
    data = track.read(Window(5, 10, 10))
    bounds, codes, samples = data.painted()
    np.testing.assert_array_equal(bounds, [[-5, 5], [-5, 5]])
    np.testing.assert_array_equal(codes, [0, 1])
    # A second field can still give different colors to adjacent pixels in a run.
    np.testing.assert_array_equal(samples, np.r_[0:1000:100, 1:1000:100])
    track.show_label(track.groups.field.code_for(1), False)
    assert track.interval_at(0.011) is None
    assert track.neighbor(0, True) == 0.02


def test_native_cells_clip_to_support_and_read_only_selected_columns():
    values, reads = logged_values(7, 4)
    start = 1e6
    frame = nap.TsdFrame(
        t=start + np.array([0, 1, 2, 5, 6, 7, 8]),
        d=values,
        columns=[40, 11, 3, 25],
        time_support=nap.IntervalSet([start, start + 5], [start + 2, start + 8]),
        load_array=False,
    )
    track = Track("measurements", frame)
    reader = track.frame_reader((1, 3), "mean")
    assert not reads
    data = reader.read(Window(start + 3.5, 5, 100))
    assert reads == [(slice(1, 5), [1, 3])]
    np.testing.assert_array_equal(data.times - start, [1, 2, 5, 6])
    np.testing.assert_array_equal(data.values, [[5, 7], [9, 11], [13, 15], [17, 19]])
    assert data.cell_at(start + 1.49, 1) == 0
    assert data.cell_at(start + 1.51, 1) == 1
    assert data.cell_at(start + 2.01, 0) is None
    assert data.cell_at(start + 4.99, 0) is None
    # Even a window between adjacent timestamps can intersect a sample cell.
    data = reader.read(Window(start + 6.25, 0.1, 10))
    # With the next one, because the outline of an area goes on to it.
    assert reads[-1] == (slice(4, 6), [1, 3])
    assert data.cell_at(start + 6.25, 0) == 0 and data.times[0] == start + 6


def test_heatmap_bins_are_fixed_finite_and_include_partial_edges(monkeypatch):
    monkeypatch.setattr("viz.data.reductions.BLOCK_VALUES", 4)  # split a bin between blocks
    frame = nap.TsdFrame(
        t=[0, 0.1, 0.15, 0.5, 0.5, 0.8, 1, 1.05, 1.6],
        d=[
            [99, 9],
            [0, np.inf],
            [np.nan, np.nan],
            [-3, 1],
            [3, 2],
            [np.inf, 3],
            [4, -np.inf],
            [6, 5],
            [9, 9],
        ],
    )
    track = Track("data", frame)
    reader = track.frame_reader(None, "mean")
    data = reader.read(Window(0.6, 1, 2))
    assert data.times is None
    np.testing.assert_allclose(data.values, [[0, np.nan], [0, 2], [5, 5]])
    np.testing.assert_array_equal(data.valid, [[True, False], [True, True], [True, True]])
    assert data.cell_at(0.12, 1) is None and data.cell_at(0.12, 0) == 0
    np.testing.assert_allclose(data.bounds, [[0.1, 0.5], [0.5, 1], [1, 1.1]])
    panned = reader.read(Window(0.7, 1, 2))
    np.testing.assert_array_equal(panned.bounds[1], data.bounds[1])
    np.testing.assert_array_equal(panned.values[1], data.values[1])
    rms = track.frame_reader(None, "rms").read(Window(0.6, 1, 2))
    np.testing.assert_allclose(
        rms.values, [[0, np.nan], [3, np.sqrt(14 / 3)], [np.sqrt(26), 5]]
    )
    assert np.isinf(frame.d[1, 1])
    assert reader.read(Window(0.5, 1, 2)).values[-1, 0] == 4


def test_irregular_heatmap_leaves_unobserved_bins_empty():
    frame = nap.TsdFrame(t=[0, 0.15, 0.3, 0.32, 0.44, 0.9], d=[[1], [0], [2], [4], [2], [3]])
    reader = Track("a", frame).frame_reader(None, "mean")
    data = reader.read(Window(0.5, 1, 10))
    np.testing.assert_array_equal(np.flatnonzero(data.valid[:, 0]), [0, 1, 3, 4, 9])
    assert data.cell_at(0.15, 0) == 1
    assert data.cell_at(0.3, 0) == 3 and data.values[3, 0] == 3
    assert data.cell_at(0.53, 0) is None
    empty = reader.read(Window(5, 1, 10))
    assert not empty.valid.any() and empty.limits is None


def test_rows_that_are_alike_share_the_range_that_decides_their_decimals():
    slopes = np.array([80, 100, 120, 1, 2000, 0, 0, 0, np.nan])
    steady = np.array([0, 0, 0, 0, 0, 0, 300, 2, 0])  # the first of them is alike, not the last
    track = Track("a", nap.TsdFrame(t=np.arange(5), d=np.arange(5)[:, None] * slopes + steady))
    for reader in (track, track.frame_reader(None, "mean")):
        spans = reader.read(Window(2, 4, 100)).spans
        assert spans.tolist() == [400, 400, 400, 4, 8000, 400, 400, 0, -np.inf]


def test_cells_of_a_jittered_clock_meet_and_a_dropped_frame_leaves_a_gap():
    jitter = np.random.default_rng(0).uniform(-1e-4, 1e-4, 300)
    t = np.delete(np.arange(300) / 30 + jitter, 150)
    frame = nap.TsdFrame(t=t, d=np.arange(len(t))[:, None])
    data = Track("a", frame).frame_reader(None, "mean").read(Window(5, 8, 800))
    np.testing.assert_array_equal(data.times, t[(t > 0.99) & (t < 9.01)])
    gaps = data.bounds[1:, 0] - data.bounds[:-1, 1]
    assert np.flatnonzero(gaps > 1e-9).tolist() == [data.times.searchsorted(5) - 1]
    assert gaps.max() == pytest.approx(1 / 30, abs=1e-3)
    # One frame at 10 ms per pixel. The last column lies past the window.
    assert np.count_nonzero(data.pixels[:-1] < 0) in (3, 4)


def test_cells_follow_the_clock_and_not_the_few_steps_in_view():
    t = np.delete(np.arange(3000) / 30, np.arange(4, 3000, 5))  # every fifth frame is lost
    frame = nap.TsdFrame(t=t, d=np.arange(len(t))[:, None])
    reader = Track("a", frame).frame_reader(None, "mean")
    for span in (0.02, 0.3, 10):
        for center in 50.003 + np.arange(5) / 30:
            data = reader.read(Window(center, span, 800))
            x = center + (np.arange(800) + 0.5) * span / 800 - span / 2
            nearest = abs(x[:, None] - t).min(axis=1)
            shown = data.valid.any(axis=1) if data.pixels is None else data.pixels >= 0
            np.testing.assert_array_equal(shown[:800], nearest < 0.5 / 30)


def test_samples_of_one_time_share_the_cell_of_a_single_one():
    frame = nap.TsdFrame(t=[0, 1, 2, 2, 3, 4], d=np.arange(12).reshape(6, 2))
    data = Track("signals", frame).frame_reader(None, "mean").read(Window(2, 4, 100))
    edges = [0, 0.5, 1.5, 2, 2.5, 3.5, 4]
    np.testing.assert_allclose(data.bounds, np.column_stack((edges[:-1], edges[1:])))
    np.testing.assert_array_equal(data.values, frame.d)


def test_the_sample_at_the_cursor_is_read_beside_the_cells_of_an_image():
    t = np.arange(10_000) / 1000
    recorded = nap.IntervalSet([0, 5.5], [5, 10])
    frame = nap.TsdFrame(t=t, d=np.column_stack((t, -t))).restrict(recorded)
    reader = Track("signals", frame).frame_reader(None, "rms")
    window = Window(5, 8, 100, time=3.0004)
    assert reader.read(window).times is None  # a cell of 80 ms has many samples
    time, values = reader.read_now(window)
    assert time == 3.0004
    np.testing.assert_allclose(values, [3, -3])
    assert reader.read_now(Window(5.25, 8, 100)) is None  # nothing was recorded here


def test_the_mean_of_angles_goes_the_short_way_around():
    t = np.arange(4000) / 1000
    around = np.tile([350.0, 10.0], 2000)
    signed = np.where(around > 180, around - 360, around)
    right = np.tile([80.0, 100.0], 2000)
    right[2010:2050] = np.nan  # these count for nothing
    frame = nap.TsdFrame(t=t, d=np.column_stack((around, signed, around / 2 + 90, right)))
    means = read_heatmap(frame, Window(2, 3, 10), None, "mean", 360).values[1:-1]
    away = (means - [0, 0, 180, 90] + 180) % 360 - 180
    assert abs(away).max() < 1e-6
    plain = read_heatmap(frame, Window(2, 3, 10), None, "mean").values[1:-1]
    np.testing.assert_allclose(plain[:, 0], 180)


def test_no_cell_is_narrower_than_a_pixel():
    jitter = np.random.default_rng(0).uniform(-0.1, 0.1, 3000)
    frame = nap.TsdFrame(t=(np.arange(3000) + jitter) / 30, d=np.ones((3000, 1)))
    reader = Track("a", frame).frame_reader(None, "mean")
    kinds = [reader.read(Window(50, 800 / 30 / size, 800)).pixels for size in (1.02, 1.5)]
    assert kinds[0] is None and (kinds[1][:-1] >= 0).all()


@pytest.mark.parametrize("name", ["unit", "units"])
def test_only_text_is_the_unit_of_the_values(name):
    lists = np.empty(2, dtype=object)
    lists[:] = [3, 5], [8]
    for given, unit in ((["µV", "µV"], "µV"), (["µV", "cm"], ""), ([3, 3], ""), (lists, "")):
        frame = nap.TsdFrame(t=[0, 1], d=np.zeros((2, 2)), metadata={name: given})
        assert Track("LFP", frame).unit == unit
        # The units that take part in a ripple, for one, are not what it is measured in.
        ripples = nap.IntervalSet([0, 2], [1, 3], metadata={name: given})
        assert Track("ripples", ripples).unit == unit


@pytest.fixture
def filed(tmp_path, monkeypatch):
    """A recording in a file with chunks of 400 rows, the same in memory and the reads of it."""
    values = np.random.default_rng(0).normal(0, 100, (1000, 4)).astype("i2")
    names, times = ["a_x", "a_y", "b", "c"], np.arange(len(values)) / 100
    reads, read = [], h5py.Dataset.__getitem__
    monkeypatch.setattr(
        h5py.Dataset, "__getitem__", lambda d, key: reads.append(key) or read(d, key)
    )
    with h5py.File(tmp_path / "lfp.h5", "w") as file:
        data = file.create_dataset("lfp", data=values, chunks=(400, 2), compression="gzip")
        frame = nap.TsdFrame(times, data, columns=names, load_array=False)
        yield frame, nap.TsdFrame(times, values, columns=names), reads


@pytest.mark.parametrize("statistic", ["mean", "rms"])
def test_an_image_decodes_each_chunk_of_a_file_once(filed, monkeypatch, statistic):
    monkeypatch.setattr("viz.data.reductions.BLOCK_VALUES", 100)
    frame, loaded, reads = filed
    readers = [Track("LFP", f).frame_reader(None, statistic) for f in (frame, loaded)]
    reads.clear()
    image, want = (reader.read(Window(5, 9, 20)) for reader in readers)
    np.testing.assert_allclose(image.values, want.values)
    assert [(rows.start, rows.stop) for rows in reads] == [(50, 400), (400, 800), (800, 951)]


def test_traces_decode_a_large_chunk_of_a_file_once(filed, monkeypatch):
    monkeypatch.setattr("viz.data.reductions.BLOCK_VALUES", 100)
    monkeypatch.setattr("viz.data.reductions.CHUNK_VALUES", 400)
    frame, loaded, reads = filed
    tracks = [Track("LFP", f) for f in (frame, loaded)]
    reads.clear()
    traces, want = (track.read(Window(5, 9, 20)) for track in tracks)
    np.testing.assert_array_equal(traces.xy, want.xy)
    assert len(reads) == 3


class Lazy:
    """A signal that Pynapple reads through Neo, whose dtype is a text."""

    def __init__(self, values):
        self.values, self.shape, self.ndim = values, values.shape, values.ndim
        self.dtype = str(values.dtype)

    def __getitem__(self, key):
        return self.values[key]

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)


@pytest.mark.parametrize("make, shape", [(nap.Tsd, (100,)), (nap.TsdFrame, (100, 3))])
def test_a_signal_with_a_text_for_its_dtype_reads_like_any_other(make, shape):
    values = np.random.default_rng(0).normal(size=shape).astype("float32")
    signals = make(np.arange(100), Lazy(values), load_array=False), make(np.arange(100), values)
    lazy, plain = (Track("LFP", signal).read(Window(50, 20, 100)) for signal in signals)
    np.testing.assert_array_equal(lazy.xy, plain.xy)


def test_a_newer_seek_stops_a_long_read_of_traces_from_a_file(filed, monkeypatch):
    monkeypatch.setattr("viz.data.reductions.BLOCK_VALUES", 100)
    frame, loaded, reads = filed
    traces, want = (Track("LFP", f).read(Window(5, 9, 20)) for f in (frame, loaded))
    np.testing.assert_array_equal(traces.xy, want.xy)
    reads.clear()
    abandoned, read = Event(), h5py.Dataset.__getitem__
    monkeypatch.setattr(
        h5py.Dataset, "__getitem__", lambda d, key: abandoned.set() or read(d, key)
    )
    with pytest.raises(Abandoned):
        Track("LFP", frame).read(Window(5, 9, 20, abandoned))
    assert len(reads) == 1 and reads[0].stop <= 400


def test_a_file_hands_over_all_columns_up_to_the_last_one(filed):
    frame, loaded, reads = filed
    for statistic, part in ((None, "xy"), ("mean", "values")):
        readers = [Track("LFP", f).frame_reader((0, 1, 3), statistic) for f in (frame, loaded)]
        reads.clear()
        read, want = (getattr(reader.read(Window(5, 9, 20)), part) for reader in readers)
        np.testing.assert_allclose(read, want)
        assert reads and all(columns == slice(0, 4) for _, columns in reads)
    # A pose reads the single row of a video frame.
    poses = [PoseReader(f, frame.t, []).read(7, (400, 400)) for f in (frame, loaded)]
    for read, want in zip(*poses):
        np.testing.assert_array_equal(read, want)


def test_frame_selection_preserves_mixed_labels_and_rejects_ambiguous_ones():
    frame = nap.TsdFrame(t=[0, 1], d=np.arange(8).reshape(2, 4), columns=[5, "x", "x", "5"])
    track = Track("mixed", frame)
    assert track.column_indices(None) == (0, 1, 2, 3)
    assert track.column_indices(["5", 5]) == (3, 0)
    with pytest.raises(ValueError, match="Ambiguous column 'x'"):
        track.column_indices(["x"])
    with pytest.raises(ValueError, match="Unknown column"):
        track.column_indices([(5, "x", "x", "5")])
    numbered = Track("pair", nap.TsdFrame(t=[0, 1], d=np.ones((2, 2))))
    with pytest.raises(ValueError, match="mask"):
        numbered.column_indices(np.array([False, True]))  # not the columns 0 and 1
    a = track.frame_reader((3, 0), "mean")
    b = track.frame_reader((0, 3), "mean")
    assert a.read_key == b.read_key
    np.testing.assert_array_equal(a.read(Window(0.5, 1, 50)).values, [[0, 3], [4, 7]])


@pytest.mark.parametrize("dtype", ["<i2", ">i2", "u2", "i4", "f4", "f8"])
@pytest.mark.parametrize("columns", [None, (1, 2, 3), (0, 5, 39)])
@pytest.mark.parametrize("statistic", ["mean", "rms"])
def test_compiled_bins_hold_the_same_sums(monkeypatch, dtype, columns, statistic):
    t = 1e6 + np.arange(60_000) / 30_000
    values = np.random.default_rng(2).normal(0, 900, (len(t), 40)).astype(dtype)
    values[:500, 1] = np.iinfo(dtype).min if values.dtype.kind in "iu" else np.nan
    if values.dtype.kind == "f":
        values[7000:7400, 2] = np.inf
    support = nap.IntervalSet([1e6, 1e6 + 1.2], [1e6 + 0.9, 1e6 + 2])
    frame = nap.TsdFrame(t=t, d=values, time_support=support)
    window = Window(1e6 + 1.00013, 1.7, 223)
    monkeypatch.setattr(reductions, "COMPILED_VALUES", 1)
    actual = read_heatmap(frame, window, columns, statistic)
    monkeypatch.setattr(reductions, "COMPILED_VALUES", np.inf)
    expected = read_heatmap(frame, window, columns, statistic)
    assert actual.cuts is not None and np.isnan(actual.values).any()
    # Sums of integers are exact. Those of floats can differ in the order of their additions.
    exact = values.dtype.kind in "iu"
    np.testing.assert_allclose(
        actual.values, expected.values, rtol=0 if exact else 1e-12, atol=0 if exact else 1e-10
    )
    np.testing.assert_array_equal(actual.counts, expected.counts)


@pytest.mark.parametrize("dtype", ["<i2", ">i2", "u1", "i8", "f4", "f8"])
@pytest.mark.parametrize("columns", [None, (0, 2), (1,)])
def test_compiled_traces_keep_the_same_samples(monkeypatch, dtype, columns):
    t = 1e6 + np.arange(60_000) / 30_000
    values = np.random.default_rng(2).normal(100, 30, (len(t), 4)).astype(dtype)
    if dtype == "i8":
        values += 1 << 60  # neighbors here are the same number as floats
    if values.dtype.kind == "f":
        values[::7, 1], values[::11, 2] = np.nan, -np.inf
        values[20_000:21_000, 0] = np.nan
    support = nap.IntervalSet([1e6, 1e6 + 1.2], [1e6 + 0.9, 1e6 + 2])
    frame = nap.TsdFrame(t=t, d=values, time_support=support)
    window = Window(1e6 + 1.00013, 1.7, 223)
    monkeypatch.setattr(reductions, "COMPILED_VALUES", 1)
    actual = read_trace(frame, window, columns)
    monkeypatch.setattr(reductions, "COMPILED_VALUES", np.inf)
    expected = read_trace(frame, window, columns)
    assert actual.reduced
    np.testing.assert_array_equal(actual.extremes.rows, expected.extremes.rows)
    np.testing.assert_array_equal(actual.xy, expected.xy)


def test_heatmap_pixel_ties_keep_regular_samples():
    t = 1e6 + np.arange(1001) / 1000
    frame = nap.TsdFrame(t=t, d=np.arange(len(t))[:, None])
    data = Track("a", frame).frame_reader(None, "mean").read(Window(1e6 + 0.5, 1, 1000))
    np.testing.assert_array_equal(data.pixels[:-1], np.arange(1, 1001))


def _pans(frame, statistic, windows, indices=None, turn=None):
    """Read each window with the result before it, and compare it with a full read."""
    reader = FrameReader(frame, indices, statistic, turn)
    last = None
    for window in windows:
        want = reader.read(window)
        if statistic is None:
            last = reader.read(window, last)
            for name in ("xy", "times", "extent", "course"):
                np.testing.assert_array_equal(getattr(last, name), getattr(want, name), name)
            continue
        kept = None if last is None else (last.values.copy(), last.counts)
        data = reader.read(window, last)
        for name in ("values", "counts", "cuts", "valid", "bounds", "pixels", "times"):
            np.testing.assert_array_equal(getattr(data, name), getattr(want, name), name)
        assert (data.limits, data.origin) == (want.limits, want.origin)
        if kept is not None:  # the image before may still be on display
            np.testing.assert_array_equal(last.values, kept[0])
        last = data


@pytest.mark.parametrize(
    "statistic, turn",
    [("mean", None), ("rms", None), ("mean", 360), (None, None), (None, 360)],
)
@pytest.mark.parametrize("indices", [None, (0, 2)])
def test_a_pan_gives_the_same_as_a_full_read(statistic, turn, indices):
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 60, 60_000).round(3))  # many samples share a timestamp
    d = rng.normal(0, 100, (len(t), 3))
    d[rng.random(d.shape) < 0.05] = np.nan
    d[(t > 24) & (t < 25), 1] = np.nan
    support = nap.IntervalSet([0, 21.3, 30.05], [20, 30, 60])
    frame = nap.TsdFrame(t=t, d=d).restrict(support)
    steps = [0, 0.03, -0.03, 0.0123, 0.1, 5, -9.9, 10, 25, -20, 1e-9, -40, 70]
    windows = [Window(center, 10, 100) for center in 15 + np.cumsum(steps)]
    zooms = [Window(15, 10, 100), Window(15, 9, 100), Window(15, 9, 90), Window(15, 0.01, 90)]
    _pans(frame, statistic, [*windows, *zooms, *zooms[::-1]], indices, turn)


def test_a_pan_of_traces_searches_only_new_pixels(monkeypatch):
    t = np.arange(20_000) / 1000
    frame = nap.TsdFrame(t=t, d=np.random.default_rng(0).normal(size=(len(t), 2)))
    last = read_trace(frame, Window(5, 8, 100))
    searched, search = [], reductions._extremes
    monkeypatch.setattr(
        reductions,
        "_extremes",
        lambda values, starts, *rest: (
            searched.append(len(starts)) or search(values, starts, *rest)
        ),
    )
    read_trace(frame, Window(5.4, 8, 100), previous=last)
    assert 5 <= searched[0] <= 7  # five pixels came into view, and the edges cut two


def test_a_pan_reads_only_new_samples_and_no_chunk_twice(tmp_path, monkeypatch):
    t = np.arange(20_000) / 1000
    d = np.random.default_rng(0).normal(size=(len(t), 2))
    rows, read = [], reductions.values_for

    def logged(frame, wanted, indices):
        rows.append((wanted.start, wanted.stop))
        return read(frame, wanted, indices)

    first, second = Window(5, 8, 100), Window(5.2, 8, 100)
    with h5py.File(tmp_path / "signals.h5", "w") as file:
        chunks = file.create_dataset("d", data=d, chunks=(10_000, 2), compression="gzip")
        plain = nap.TsdFrame(t=t, d=d)
        stored = nap.TsdFrame(t=t, d=chunks, load_array=False)
        for frame, most, reads in ((plain, 500, 2), (stored, 8001, 1)):
            last = read_heatmap(frame, first, None, "mean")
            want = read_heatmap(frame, second, None, "mean")
            with monkeypatch.context() as patch:
                patch.setattr(reductions, "values_for", logged)
                data = read_heatmap(frame, second, None, "mean", None, last)
            np.testing.assert_allclose(data.values, want.values, atol=1e-12)
            assert len({start // 10_000 for start, _ in rows}) <= len(rows) <= reads
            assert sum(stop - start for start, stop in rows) <= most
            rows.clear()
