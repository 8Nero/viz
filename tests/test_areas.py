"""Shares of one, the outlines of their stack and held values, without graphics."""

import numpy as np
import pynapple as nap
import pytest

from viz.data.reductions import Window, adds_up, read_heatmap, read_trace, stack
from viz.style.scales import column_axis


class Disk:
    """An array in a file that remembers which rows were read."""

    ndim = 2

    def __init__(self, values):
        self.values, self.shape, self.dtype = values, values.shape, values.dtype
        self.reads = []

    def __getitem__(self, rows):
        self.reads.append(rows)
        return self.values[rows]


def frame(values, **options):
    return nap.TsdFrame(t=np.arange(values.shape[0]) / 10, d=values, **options)


def test_a_decoder_over_one_variable_gives_shares_along_a_scale():
    rng = np.random.default_rng(0)
    t = np.arange(0, 60, 0.01)
    heading = nap.Tsd(t=t, d=(40 * t + 60 * np.sin(t)) % 360)
    tuning = np.cos(np.radians(heading.d[:, None] - np.arange(0, 360, 30)))
    spikes = rng.random(tuning.shape) < 0.3 * np.exp(4 * (tuning - 1))
    cells = nap.TsGroup({i: nap.Ts(t=t[fired]) for i, fired in enumerate(spikes.T)})
    curves = nap.compute_tuning_curves(cells, heading, bins=36, range=(0, 360))
    _, posterior = nap.decode_bayes(curves, cells, heading.time_support, bin_size=0.1)
    assert adds_up(posterior)
    axis = column_axis(posterior.columns, "deg")
    assert (axis.low, axis.high, axis.turn) == (0, 360, 360)


def test_shares_are_told_from_other_values():
    rng = np.random.default_rng(0)
    states = np.eye(3)[np.arange(600) // 50 % 3]  # one state at a time
    missing = states.copy()
    missing[250:350] = np.nan  # including the rows read first
    partly = states.copy()
    partly[::2, 1] = np.nan
    rounded = rng.dirichlet(np.ones(3), 600).round(2)  # add up to 0.99, 1 or 1.01
    posterior = rng.dirichlet(np.ones(72), 600).round(3).astype(np.float32)
    half = rng.dirichlet(np.ones(40), 600).astype(np.float16, order="F")
    for shares in (states, missing, partly, rounded, posterior, half):
        assert adds_up(frame(shares))

    late = states.copy()
    late[-8:] *= 2
    signals = rng.standard_normal((600, 3))
    negative = signals - signals.mean(axis=1, keepdims=True) + 1 / 3  # adds up all the same
    nothing = np.full((600, 3), np.nan)
    near = 0.96 * states
    others = late, signals, negative, near, nothing, states.astype(int), np.ones((600, 1))
    for other in others:
        assert not adds_up(frame(other))


def test_a_few_rows_of_a_file_tell_whether_it_holds_shares():
    signals = Disk(np.random.default_rng(0).standard_normal((100_000, 4)))
    shares = Disk(np.full((100_000, 4), 0.25))
    for disk, expected in ((signals, False), (shares, True)):
        data = frame(disk, load_array=False)
        disk.reads.clear()  # pynapple looks at the first row
        assert adds_up(data) is expected
    assert signals.reads == [slice(49_996, 50_004)]
    assert shares.reads[0] == signals.reads[0] and len(shares.reads) <= 8
    assert all(rows.stop - rows.start == 8 for rows in shares.reads)
    assert min(rows.start for rows in shares.reads) == 0
    assert max(rows.stop for rows in shares.reads) == 100_000


def test_shares_of_many_rounded_bins_or_of_short_events_are_recognized():
    shares = np.random.default_rng(0).dirichlet(np.ones(40), 20_000)
    assert adds_up(frame(np.round(shares, 2)))
    # A decoder that ran for 40 samples out of 1000.
    events = np.arange(len(shares))[:, None] % 1000 < 40
    assert adds_up(frame(np.where(events, shares, np.nan)))
    assert not adds_up(frame(np.where(events, 0.8 * shares, np.nan)))


def test_steps_hold_a_value_until_the_next_sample_but_not_across_a_gap():
    nan = np.nan
    signal = nap.TsdFrame(
        t=[0, 1, 3, 6, 7, 8],
        d=np.array([[1, 5], [2, 6], [3, 7], [4, 8], [nan, 9], [5, 0]], dtype=np.float32),
        time_support=nap.IntervalSet([0, 6], [3, 8]),
    )
    data = read_trace(signal, Window(4, 10, 100))
    held = data.steps
    assert held.dtype == data.xy.dtype and held.shape == (2, 2 * data.xy.shape[1] - 1, 2)
    first = [[0, 1], [1, 1], [1, 2], [3, 2], [3, 3], [nan, 3], [nan, nan]]
    first += [[6, nan], [6, 4], [7, 4], [7, nan], [8, nan], [8, 5]]
    np.testing.assert_array_equal(held[0] + [4, 0], first)
    np.testing.assert_array_equal(held[1, -5:, 1], [8, 8, 9, 9, 0])

    # An edge of the window cuts a line halfway and leaves a step at the sample before.
    data = read_trace(signal, Window(1, 1, 100))
    np.testing.assert_array_equal(data.xy[0, :, 1], [1.5, 2, 2.25])
    np.testing.assert_array_equal(
        data.steps[0], [[-0.5, 1], [0, 1], [0, 2], [0.5, 2], [0.5, 2]]
    )
    assert read_trace(signal, Window(4.5, 1, 100)).steps.shape == (2, 0, 2)


@pytest.fixture
def states():
    """Shares of three states at 1 Hz with a pause and one missing value at 7 s."""
    values = np.random.default_rng(0).dirichlet(np.ones(3), 10)
    values[6, 1] = np.nan
    return nap.TsdFrame(
        t=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10],
        d=values,
        time_support=nap.IntervalSet([0, 5.8], [4.2, 10]),
    )


def outline(frame, center, span, order=(0, 1, 2)):
    return stack(read_heatmap(frame, Window(center, span, 100), None, "mean"), np.array(order))


def totals(frame):
    """Heights at every sample, from the last column up to the first."""
    return np.cumsum(np.c_[np.zeros(len(frame)), frame.d[:, ::-1]], axis=1)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0)])
def test_samples_are_stacked_from_the_last_column_up_to_the_first(states, order):
    areas = outline(states, 5, 12, order)
    # Midpoints between samples and the ends of the recording bound each run. The sample
    # at 6 s stands alone between the pause and the missing value.
    x = [0, 0, 1, 2, 3, 4, 4.2, 5.8, 6, 6.5, 7.5, 8, 9, 10, 10]
    np.testing.assert_allclose(areas.x, np.array(x) - 5, 1e-6)
    np.testing.assert_array_equal(areas.starts, [0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13])
    shares = states.d[[0, 0, 1, 2, 3, 4, 4, 5, 5, 5, 7, 7, 8, 9, 9]][:, order]
    assert areas.x.dtype == areas.heights.dtype == np.float32
    assert (areas.heights[:, 0] == 0).all()
    np.testing.assert_allclose(np.diff(areas.heights)[:, ::-1], shares, atol=1e-7)
    if len(order) == 3:
        assert (areas.heights[:, -1] == 1).all()


def test_a_value_that_is_missing_in_a_hidden_column_leaves_no_gap(states):
    areas = outline(states, 5, 12, order=(2, 0))
    np.testing.assert_allclose(areas.x[7:], np.array([5.8, 6, 7, 8, 9, 10, 10]) - 5, 1e-6)
    np.testing.assert_allclose(areas.heights[9], np.cumsum([0, *states.d[6, [0, 2]]]))


@pytest.mark.parametrize(
    "first, step, center, span",
    [
        (0.005, 0.1, 4.5, 9),  # the first two cells are 7e-18 s apart
        (-9.78, 0.5, -0.03, 0.005),  # between the samples at -0.28 and 0.22 s, from close up
        (1e6, 1e-4, 1e6 + 0.0045, 0.009),
    ],
)
def test_cells_that_meet_up_to_rounding_are_joined(first, step, center, span):
    t = np.round(first + np.arange(90) * step, 9)
    areas = outline(nap.TsdFrame(t=t, d=np.full((90, 3), 1 / 3)), center, span)
    np.testing.assert_array_equal(areas.starts, np.arange(len(areas.x) - 1))
    near = abs(t - center) < (span + step) / 2
    np.testing.assert_allclose(areas.x[1:-1], (t - center)[near], atol=1e-9)


def test_dense_shares_are_stacked_by_the_mean_of_each_pixel():
    t = np.arange(10_000) / 1000
    values = np.random.default_rng(0).dirichlet(np.ones(3), len(t))
    recorded = nap.IntervalSet([0, 5.5], [4.99, 10])
    shares = nap.TsdFrame(t=t, d=values).restrict(recorded)
    areas, moved = outline(shares, 5.013, 4), outline(shares, 5.026, 4)
    for q in (areas, moved):
        assert (np.diff(q.x) >= 0).all() and (q.heights[:, -1] == 1).all()

    # Pixels of 40 ms. The run ends with the one that holds the last sample before the pause.
    x = areas.x.astype(float) + 5.013
    (end, _) = np.setdiff1d(np.arange(len(x)), areas.starts)
    np.testing.assert_allclose(x[end - 1 : end + 3], [4.98, 5, 5.48, 5.5], atol=1e-6)
    mean = values[4960:4991].mean(axis=0)
    np.testing.assert_allclose(areas.heights[end], np.cumsum([0, *mean[::-1]]), 1e-6)
    # A third of a pixel further, every pixel that both windows hold in full is the same.
    there = moved.x.astype(float) + 5.026
    inside, same = (abs(q - 5) < 1.95 for q in (x, there))
    np.testing.assert_allclose(x[inside], there[same], atol=1e-6)
    np.testing.assert_allclose(areas.heights[inside], moved.heights[same], atol=1e-6)


def test_heights_are_read_between_points_and_never_in_a_gap(states):
    areas, known = outline(states, 5, 12), totals(states)
    np.testing.assert_allclose(areas.at(1.25 - 5), 0.75 * known[1] + 0.25 * known[2], 1e-6)
    # Both ends belong to a run. Alone, the sample at 6 s has the same heights all along.
    for t, i in {0: 0, 2: 2, 4.2: 4, 5.8: 5, 6.1: 5, 6.5: 5, 7.5: 7, 10: 9}.items():
        np.testing.assert_allclose(areas.at(t - 5), known[i], 1e-6)
    for t in (-0.5, 4.5, 5.5, 7, 10.5):
        assert areas.at(t - 5) is None

    pause = outline(states, 5, 1)
    assert pause.x.shape == pause.starts.shape == (0,) and pause.heights.shape == (0, 4)
    assert pause.at(0) is None


def test_zoomed_in_the_outline_does_not_move_with_the_window(states):
    """At the first three places neither sample is inside, and at the others only one is."""
    before, after = totals(states)[2:4]
    for center in (2.4, 2.5, 2.6, 2.05, 2.95):
        areas = outline(states, center, 1.12 if center in (2.05, 2.95) else 0.4)
        heights = areas.at(2.55 - center)
        np.testing.assert_allclose(heights, 0.45 * before + 0.55 * after, 1e-5)


@pytest.mark.parametrize("pixels", [100, 640, 1111])
def test_the_mean_in_view_counts_every_sample_once_at_any_width(pixels):
    # A burst of one state and a single sample of another, which has a pixel of its own.
    burst = 0.5 + np.arange(9) * 1e-4
    values = np.eye(2)[[0] * 9 + [1]]
    values[2] = np.nan
    states = nap.TsdFrame(t=np.r_[burst, 0.875], d=values, time_support=nap.IntervalSet(0, 1))
    data = read_heatmap(states, Window(0.5, 1, pixels), None, "mean")
    np.testing.assert_allclose(data.mean(), [8 / 9, 1 / 9])
    empty = read_heatmap(states, Window(0.2, 0.2, pixels), None, "mean")
    assert np.isnan(empty.mean()).all()

    regular = frame(np.random.default_rng(0).dirichlet(np.ones(3), 50))
    data = read_heatmap(regular, Window(2.5, 10, pixels), None, "mean")
    np.testing.assert_allclose(data.mean(), regular.d.mean(axis=0))
