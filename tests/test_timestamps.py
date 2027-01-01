"""Where timestamps lie along a session, without graphics."""

from time import perf_counter

import numpy as np
import pynapple as nap
import pytest

from viz import Video
from viz.data.adapters import Track
from viz.data.timestamps import Timestamps, crowd


def stamps(data, start=0, stop=10):
    return Timestamps(Track("data", data), start, stop)


def on_disk(folder, group):
    """The same units one after the other in a file, as in the units table of an NWB file."""
    trains = [group[unit].t for unit in group.index]
    times = np.memmap(folder / "times", dtype="f8", mode="w+", shape=sum(map(len, trains)))
    times[:] = np.concatenate(trains)
    return nap.TsGroup.from_concatenated_arrays(
        times, np.cumsum(list(map(len, trains))), group.index
    )


def test_columns_count_every_event_up_to_the_end_of_the_session():
    events = stamps(nap.Ts(t=[0, 1, 1, 2, 9.99, 10]))
    counts, top = events.columns(10)
    np.testing.assert_array_equal(counts, [1, 2, 1, 0, 0, 0, 0, 0, 0, 2])
    assert (events.kind, events.count, top) == ("events", 6, 2)
    # Late in a long recording, too, where a column is not a round number.
    t = np.sort(np.random.default_rng(0).uniform(1e6, 1e6 + 7, 1000))
    counts = crowd(t, t[0], t[-1], 333)
    np.testing.assert_array_equal(counts, np.histogram(t, 333, (t[0], t[-1]))[0])
    # One event alone is a session without a length.
    assert crowd(np.array([5.0, 5.0]), 5, 5, 4).sum() == 2


def test_units_count_together_or_alone_and_keep_silent_ones():
    group = nap.TsGroup(
        {4: nap.Ts(t=[1, 1, 3]), 7: nap.Ts(t=[]), 31: nap.Ts(t=[1, 10])},
        time_support=nap.IntervalSet(0, 10),
    )
    units = stamps(group)
    assert units.ready and units.count == 3
    np.testing.assert_array_equal(units.times(), [1, 1, 1, 3, 10])
    np.testing.assert_array_equal(units.times(2), [1, 10])
    np.testing.assert_array_equal(units.columns(5)[0], [3, 1, 0, 0, 1])
    np.testing.assert_array_equal(units.columns(5, 0)[0], [2, 1, 0, 0, 0])
    silent, top = units.columns(5, 1)
    assert not silent.any() and top == 1  # to divide by
    assert units.columns(5) is units.columns(5)
    assert units.nearest(1, 5) is None  # a spike of which unit?


def test_a_time_that_is_missing_in_a_file_is_refused(tmp_path):
    group = nap.TsGroup({4: nap.Ts(t=[1, 2, 3]), 7: nap.Ts(t=[5, 6])})
    units = stamps(on_disk(tmp_path, group))
    np.memmap(tmp_path / "times", dtype="f8", mode="r+")[1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        units.read()


def test_few_events_are_drawn_one_by_one():
    events = stamps(nap.Ts(t=[1, 1, 3]))
    assert events.few(10) and not events.few(9)  # fewer than a third of the columns
    assert not stamps(nap.Ts(t=[1, 1, 1])).few(100)
    assert stamps(nap.Ts(t=[])).few(100)


def test_a_group_in_a_file_is_read_once_and_then_answers_like_a_loaded_one(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(1)
    trains = {unit: nap.Ts(t=np.sort(rng.uniform(0, 10, n))) for unit, n in ((9, 50), (2, 80))}
    support = nap.IntervalSet(0, 10)
    trains[5] = nap.Ts(t=[])
    group = nap.TsGroup(trains, time_support=support)
    lazy = on_disk(tmp_path, group)
    reads, read = [], lazy._source.read
    monkeypatch.setattr(lazy._source, "read", lambda *a, **k: reads.append(a) or read(*a, **k))
    units, loaded = stamps(lazy), stamps(group)
    assert (units.kind, units.count, units.ready, len(units.spans)) == ("events", 3, False, 1)
    assert not reads
    units.read()
    assert units.ready
    for row in (None, 0, 1, 2):
        np.testing.assert_array_equal(units.times(row), loaded.times(row))
        np.testing.assert_array_equal(units.columns(40, row)[0], loaded.columns(40, row)[0])
        assert units.few(300, row) == loaded.few(300, row)
    assert len(reads) == 1


def test_samples_and_frames_show_where_the_recording_has_gaps(mp4_path):
    support = nap.IntervalSet([0, 6], [4, 10])
    signal = nap.TsdFrame(t=np.r_[0:4.5:0.5, 6:10.5:0.5], d=np.ones((18, 3)))
    signal = signal.restrict(support)
    samples = stamps(signal)
    assert (samples.kind, samples.count) == ("samples", 3)
    np.testing.assert_array_equal(samples.spans, [[0, 4], [6, 10]])
    trace = stamps(nap.Tsd(t=[5], d=[1]))
    assert trace.count is None
    np.testing.assert_array_equal(trace.spans, [[5, 5]])

    # A dropped frame and two at once are no gaps. A camera that stops for a while is one.
    t = np.r_[np.delete(np.arange(100), 50), 99, 200:300, 500] / 25
    movie = Timestamps(Video(mp4_path, t=t), 0, 20)
    assert (movie.kind, movie.count, movie.ready) == ("samples", len(t), True)
    np.testing.assert_allclose(movie.spans, [[0, 3.96], [8, 11.96], [20, 20]])
    np.testing.assert_array_equal(Timestamps(Video(mp4_path, t=[3]), 0, 9).spans, [[3, 3]])
    pairs = np.repeat(np.arange(20), 2)  # two frames a time are one run, too
    np.testing.assert_array_equal(Timestamps(Video(mp4_path, t=pairs), 0, 19).spans, [[0, 19]])


def test_empty_inputs_have_nothing_to_draw_or_point_at():
    empty = nap.IntervalSet([], [])
    for data in (nap.Ts(t=[]), nap.Tsd(t=[], d=[]), empty):
        row = stamps(data)
        assert row.ready and row.spans.shape == (0, 2) and row.nearest(5, 5) is None
    bounds, positions = stamps(empty).interval_blocks(100)
    assert bounds.shape == (0, 2) and positions.shape == (0,)


def test_pointing_finds_the_event_or_the_interval_next_to_it():
    events = stamps(nap.Ts(t=[1, 3, 3, 8]))
    assert events.nearest(2.8, 0.5) == (1, 3) == events.nearest(3.2, 0.5)
    assert events.nearest(5, 0.5) is None
    assert events.nearest(0, 1) == (0, 1) and events.nearest(10, 2) == (3, 8)

    data = nap.IntervalSet([0, 2, 6], [2, 4, 6.5], metadata={"label": ["a", "b", "a"]})
    track = Track("trials", data)
    trials = Timestamps(track, 0, 10)
    assert trials.nearest(1, 0.1) == (0, 1)  # inside, so the time itself
    assert trials.nearest(2.05, 0.1) == (1, data.start[1])  # close to its start
    assert trials.nearest(6.55, 0.1) == (2, 6.5)  # its end is the last time inside
    assert trials.nearest(5, 0.1) is None
    track.show_label(track.groups.field.code_for("b"), False)
    assert trials.nearest(3, 0.1) is None
    assert trials.nearest(2.05, 0.1)[0] == 0
    assert trials.nearest(6.2, 0.1)[0] == 2  # still the position in the source


def test_blocks_keep_long_intervals_and_every_label_of_the_short_ones():
    # Ten a pixel, nine of "n" and one of "r", then a long one and a single short one.
    start = np.r_[np.arange(100) * 0.01, 3, 7.012]
    end = np.r_[np.arange(100) * 0.01 + 0.005, 5.01, 7.015]
    label = np.array([*"nnnnnnnnnr" * 10, "n", "s"])
    track = Track("states", nap.IntervalSet(start, end, metadata={"label": label}))
    states = Timestamps(track, 0, 10)
    bounds, positions = states.interval_blocks(100)
    assert states.count == 102 and len(bounds) == 12
    np.testing.assert_allclose(bounds[0], [3, 5.01])  # with its own ends
    np.testing.assert_allclose(bounds[1:], [[i / 10, (i + 1) / 10] for i in (*range(10), 70)])
    assert positions[0] == 100 and positions[-1] == 101
    # "n" takes most of every pixel, but "r" is not lost.
    assert sorted(label[positions[1:11]]) == ["n"] * 9 + ["r"]
    for (low, high), position in zip(bounds, positions):
        assert start[position] < high and end[position] > low
    assert states.interval_blocks(100)[0] is bounds


def test_blocks_follow_the_labels_and_lengths_on_show():
    start = np.arange(1000) / 100
    names = np.array(["a", "b"])[np.arange(1000) % 2]
    data = nap.IntervalSet(
        start, start + np.where(names == "a", 0.006, 0.003), metadata={"label": names}
    )
    track = Track("states", data)
    states = Timestamps(track, 0, 10)

    def drawn():
        return set(names[states.interval_blocks(50)[1]])

    assert drawn() == {"a", "b"}
    code = track.groups.field.code_for("a")
    track.show_label(code, False)
    assert drawn() == {"b"}
    track.filter("length", (0.005, 1))
    assert drawn() == set()
    track.show_label(code, True)
    assert drawn() == {"a"}
    track.filter("length", None)
    assert drawn() == {"a", "b"}
    track.group_intervals(None)  # without labels the longest one stands for its pixel
    assert drawn() == {"a"}


def test_a_label_moves_to_make_room_for_one_that_has_no_other_pixel():
    data = nap.IntervalSet(
        [0, 0.7, 1, 1.4, 2], [0.6, 0.9, 1.2, 1.9, 2.9], metadata={"label": [*"xyxzz"]}
    )
    bounds, positions = Timestamps(Track("states", data), 0, 3).interval_blocks(3)
    np.testing.assert_array_equal(bounds, [[0, 1], [1, 2], [2, 3]])
    np.testing.assert_array_equal(positions, [1, 2, 4])


@pytest.mark.parametrize("seed", range(5))
def test_no_label_is_lost_in_dense_intervals(seed):
    rng = np.random.default_rng(seed)
    cuts = np.unique(np.round(1e6 + np.cumsum(rng.lognormal(-4, 2, 4001)), 6))
    codes = np.minimum(rng.geometric(0.5, len(cuts) - 1), 9)
    data = nap.IntervalSet(cuts[:-1], cuts[1:], metadata={"state": codes})
    track = Track("states", data)
    track.group_intervals("state")
    bounds, positions = Timestamps(track, cuts[0], cuts[-1]).interval_blocks(300)
    assert set(codes[positions]) == set(codes)
    # Side by side they cover the session as the intervals do.
    low, high = bounds[bounds[:, 0].argsort()].T
    np.testing.assert_allclose(low[1:], high[:-1], rtol=0, atol=2e-6)
    np.testing.assert_allclose([low[0], high[-1]], cuts[[0, -1]], rtol=0, atol=2e-6)
    # None is far from the interval that gives it its color.
    assert (cuts[positions] < bounds[:, 1]).all() and (cuts[positions + 1] > bounds[:, 0]).all()


def test_ten_million_spikes_take_no_noticeable_time():
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0, 7200, 10_000_000))
    units = stamps(nap.TsGroup.from_sorted_arrays(times, np.arange(len(times)) % 300), 0, 7200)
    start = perf_counter()
    counts, _ = units.columns(1200)
    assert perf_counter() - start < 0.02  # 0.1 ms here
    assert counts.sum() == len(times)


def test_pointing_at_many_filtered_intervals_does_not_filter_them_again():
    start = np.arange(300_000.0)
    labels = np.array(["a", "b"])[np.arange(len(start)) % 2]
    track = Track("e", nap.IntervalSet(start, start + 0.5, metadata={"label": labels}))
    track.show_label(track.groups.field.code_for("a"), False)
    states = Timestamps(track, 0, len(start))
    assert states.nearest(1000.1, 5)[0] % 2 == 1
    begin = perf_counter()
    for t in range(100):
        states.nearest(t, 5)
    assert perf_counter() - begin < 0.05  # 0.3 ms here, and 100 ms if it filters each time


def test_pointing_finds_only_what_is_in_view():
    events = stamps(nap.Ts(t=[1, 3, 3, 8]))
    events.look(3.01, 7.99)
    assert events.nearest(3.02, 0.5) is None and events.nearest(7.98, 0.5) is None
    events.look(3, 8)
    assert events.nearest(3.02, 0.5) == (1, 3) and events.nearest(7.98, 0.5) == (3, 8)

    trials = stamps(nap.IntervalSet([0, 4], [2, 6]))
    trials.look(2.01, 3.99)
    assert trials.nearest(2.02, 0.5) is None and trials.nearest(3.98, 0.5) is None
    trials.look(4.1, 5)
    assert trials.nearest(4.2, 0.5) == (1, 4.2)  # its start is out of view


def test_the_rate_of_samples_holds_still_in_narrow_columns_and_changes_with_theirs():
    fast, slow = np.arange(0, 40, 1 / 30), np.arange(60, 100.1, 0.2)
    data = nap.Tsd(np.r_[fast, slow], np.zeros(len(fast) + len(slow)))
    epochs = nap.IntervalSet([0, 60], [40, 100])
    samples = stamps(data.restrict(epochs), 0, 100)
    rates = samples.rates(
        1000
    )  # columns of 0.1 s hold 3 samples, or every second one holds one
    np.testing.assert_allclose(rates[:395], 30, rtol=1e-6)
    np.testing.assert_allclose(rates[605:995], 5, rtol=1e-6)
    assert not rates[402:598].any()  # and the gap makes nothing slower at its sides
    assert rates[395:400].min() > 29 and rates[600:605].min() > 4.9


def test_samples_without_a_step_have_a_low_rate_but_still_show():
    for t in [5.0], [5.0, 5.0], [2.0, 5.0]:
        rates = stamps(nap.Tsd(t, np.zeros(len(t))), 0, 10).rates(100)
        assert np.isfinite(rates).all() and 0 < rates.max() < 1


def test_the_edges_are_those_of_epochs_or_of_the_intervals_on_show():
    support = nap.IntervalSet([0, 6], [4, 10])
    samples = stamps(nap.Tsd(np.arange(11.0), np.zeros(11), time_support=support), 0, 10)
    assert [samples.edge(t, True) for t in (0, 3.9, 4, 10)] == [
        (4, None),
        (4, None),
        (6, None),
        None,
    ]
    assert [samples.edge(t, False) for t in (10, 6, 0)] == [(6, None), (4, None), None]
    track = Track("laps", nap.IntervalSet([1, 3, 8], [3, 5, 9], metadata={"side": [*"LRL"]}))
    laps = Timestamps(track, 0, 10)
    # Where two laps meet, the later one begins.
    assert [laps.edge(t, True) for t in (0, 1, 3, 5)] == [(1, 0), (3, 1), (5, 1), (8, 2)]
    assert [laps.edge(t, False) for t in (8, 5, 3)] == [(5, 1), (3, 1), (1, 0)]
    track.filter("length", (1.5, np.inf))
    assert laps.edge(5, True) is None


def test_a_part_of_the_session_is_drawn_like_a_session_of_its_own():
    rng = np.random.default_rng(0)
    ends = np.sort(rng.uniform(0, 100, 400)).reshape(-1, 2)
    label = np.array(list("abc"))[rng.integers(0, 3, len(ends))]
    epochs = nap.IntervalSet([0, 40, 80], [30, 60, 100])
    laps = nap.IntervalSet(ends[:, 0], ends[:, 1], metadata={"label": label})
    events = nap.Ts(np.sort(rng.uniform(0, 100, 5000)))
    signal = nap.Tsd(np.arange(0, 100, 0.01), np.zeros(10_000), time_support=epochs)
    for low, high in (20, 45), (31, 39), (99, 100), (50.001, 50.002):
        rows = [stamps(data, 0, 100) for data in (events, signal, laps)]
        steps = [row.edge(50, True) for row in rows[1:]]
        for row in rows:
            row.look(low, high)
        counts, _ = rows[0].columns(50)
        seen = events.t[(events.t >= low) & (events.t <= high)]
        np.testing.assert_array_equal(counts, np.histogram(seen, 50, (low, high))[0])
        np.testing.assert_array_equal(rows[0].times_in_view(), seen)

        middles = low + (np.arange(50) + 0.5) * (high - low) / 50
        inside = ((epochs.start <= middles[:, None]) & (middles[:, None] <= epochs.end)).any(1)
        rates = rows[1].rates(50)
        np.testing.assert_allclose(rates[inside], 100, rtol=0.02)
        assert (rates > 0).sum() <= inside.sum() + 2  # an epoch can end within a column

        bounds, positions = rows[2].interval_blocks(500)
        assert (bounds >= low - 1e-9).all() and (bounds <= high + 1e-9).all()
        touched = (laps.start < high) & (laps.end > low)
        assert set(positions) <= set(np.flatnonzero(touched))
        assert len(positions) or not touched.any()
        # The keys still step through all of the session.
        assert [row.edge(50, True) for row in rows[1:]] == steps
        rows[0].look(0, 100)
        assert rows[0].columns(50)[0].sum() == 5000
