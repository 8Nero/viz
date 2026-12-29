"""Scale geometry independent of a canvas, Pynapple inputs and display DPI."""

import math

import numpy as np
import pandas as pd
import pytest

from viz.style.scales import (
    Axis,
    TraceScale,
    between,
    column_axis,
    nice_distance,
    number,
    ticks,
    visible_time,
    within,
)


def test_ticks_stay_on_session_time_at_high_zoom():
    center = 40000.0
    pairs = list(ticks(center, 0.001, 1000, 76))
    assert (500, "40000.0000") in pairs
    assert len({label for _, label in pairs}) == len(pairs)
    for x, label in pairs:
        assert float(label) - center == pytest.approx((x - 500) * 1e-6, abs=1e-10)
    shifted = {s: x for x, s in ticks(center + 0.00002, 0.001, 1000, 76)}
    assert shifted["40000.0000"] == pytest.approx(480)
    assert not list(ticks(0, 1, 40, 76))


def test_ticks_of_huge_values_are_short_and_still_differ():
    assert [s for _, s in ticks(2e15, 2.2e15, 300, 90)] == ["1e+15", "2e+15", "3e+15"]
    labels = [s for _, s in ticks(123456789012345, 1e12, 300, 90)]
    assert len(set(labels)) == len(labels) > 1 and max(map(len, labels)) <= 12


def test_unlocked_stack_expands_around_the_manual_midpoint():
    scale = TraceScale.fixed(0, 100)
    scale.locked = False
    scale.include(-20, 11, stacked=True)
    assert scale.center == 50
    assert scale.center - scale.spacing / 2 <= -20


def test_float32_samples_can_have_a_midpoint_between_representable_values():
    low, high = 1e9, 1e9 + 64
    data = np.array([[[0, low], [1, high]]], dtype=np.float32)
    scale = TraceScale.fixed(low, high)
    xy = scale.project(data, [0])
    np.testing.assert_array_equal(xy[0, :2, 1], [-0.5, 0.5])


def test_y_ticks_use_data_values_at_the_drawn_positions():
    scale = TraceScale.fixed(90, 110)
    for gain in (0.5, 1, 4):
        scale.gain = gain
        marks = list(ticks(scale.center, scale.spacing, 240, 40))
        assert len(marks) >= 4
        for offset, label in marks:
            assert scale.screen_y(float(label), 120, 240) == pytest.approx(240 - offset)


@pytest.mark.parametrize(
    "limit, distance",
    [(0.00075, 0.0005), (0.001, 0.001), (0.2, 0.2), (0.6, 0.5), (1.9, 1), (6100, 5000)],
)
def test_the_length_of_a_scale_bar_rounds_down(limit, distance):
    assert nice_distance(limit) == pytest.approx(distance)


@pytest.mark.parametrize(
    "span, text",
    [
        (0.0005, "500 µs"),
        (0.001, "1 ms"),
        (0.25, "250 ms"),
        (0.99961, "1 s"),
        (10, "10 s"),
        (13.3333, "13.3 s"),
        (120, "2 min"),
        (5400, "90 min"),
        (42_400, "11.8 h"),
        (5e6, "1390 h"),
    ],
)
def test_visible_time_takes_three_digits(span, text):
    assert visible_time(span) == text


@pytest.mark.parametrize(
    "value, text",
    [
        (np.int64(1723456789), "1723456789"),
        (101324.9657726447, "101324.966"),
        (np.float32(0.1), "0.1"),
        (np.float32(338.32617), "338.326"),
        (np.float32(123456792), "123456792"),
        (np.float16(10008), "10008"),
        (np.True_, "1"),
    ],
)
def test_readouts_keep_the_digits_of_a_value(value, text):
    assert number(value) == text


@pytest.mark.parametrize(
    "middle, span", [(0, 2e-5), (-0.065, 8e-5), (1.5, 2e-6), (100, 3), (5e8, 2e7)]
)
def test_values_a_hundredth_of_their_range_apart_have_different_texts(middle, span):
    values = middle + span * np.linspace(-0.5, 0.5, 101)
    assert len({within(value, span) for value in values}) == 101


def test_a_text_leaves_out_digits_that_are_only_rounding():
    assert within(0.1 + 0.2, 1e-16) == "0.3" and within(-0.0, 1e-6) == "0"
    assert within(1.5, -np.inf) == "1.5"  # nothing of its row is in view


def test_single_trace_centers_on_its_values_and_keeps_limits_across_gaps():
    scale = TraceScale()
    scale.include(17, 17, stacked=False)
    assert scale.center == 17 and scale.spacing > 0
    scale.include(99, 101, stacked=False)
    assert scale.center == 100 and scale.spacing == pytest.approx(2.2)
    scale.include(math.inf, -math.inf, stacked=False)
    scale.include(99.5, 100, stacked=False)
    assert scale.center == 100 and scale.spacing == pytest.approx(2.2)
    scale.include(100, 105, stacked=False)
    assert scale.center - scale.spacing / 2 <= 99
    assert scale.center + scale.spacing / 2 >= 105


def test_a_signal_that_drifts_does_not_push_the_other_end_of_its_range_away():
    for sign in 1, -1:
        scale = TraceScale()
        for start in np.arange(0, 90.5, 0.5):  # the windows of playback along a ramp to 100
            scale.include(*sorted((sign * start, sign * (start + 10))), stacked=False)
        assert (scale.center, scale.spacing) == pytest.approx((sign * 50, 110))


def test_stack_bar_uses_row_height_and_current_gain():
    scale = TraceScale()
    scale.include(-20, 40, stacked=True)
    assert scale.center == 0 and scale.spacing == pytest.approx(88)
    for gain, height in [(1, 45), (2, 45), (0.5, 90), (1, 1.5)]:
        scale.gain = gain
        distance, pixels = scale.bar(height, 56)
        assert 0 < pixels <= 56
        assert distance == pytest.approx(pixels / height * 88 / gain)


def fitted(*extents, scale=None):
    """A stack that was fitted to the (low, high) of its rows."""
    scale = scale or TraceScale()
    low, high = np.array(extents, dtype=float).T
    scale.fit([(low, high)], True)
    return scale


def test_rows_far_from_zero_lie_on_their_own_middle_with_one_range():
    scale = fitted((999, 1001), (1999, 2003), (math.inf, -math.inf))
    assert scale.centered and scale.span == pytest.approx(4.4)
    assert [scale.row(i).center for i in range(2)] == [1000, 2001]
    assert scale.row(0).spacing == scale.row(1).spacing == scale.spacing
    xy = scale.project(np.array([[[0, 1001]], [[0, 2003]]]), [1, 0])  # the second row on top
    np.testing.assert_allclose(xy[:, 0, 1], [2 / 4.4, -1 + 1 / 4.4], rtol=1e-6)
    fitted((990, 1001), (1999, 2003), (5, 6), scale=scale)  # they grow like a single trace
    assert scale.span == pytest.approx(12.1) and scale.row(2).center == 5.5


@pytest.mark.parametrize("rows", [[(-1, 1), (-3, 2)], [(0, 1), (0, 10)], [(8, 16), (1, 2)]])
def test_other_stacks_share_a_zero_baseline(rows):
    scale = fitted(*rows)
    assert not scale.centered and scale.center == 0


def test_rows_that_stand_still_show_where_they_are_until_one_moves():
    scale = fitted((5, 5), (3, 3))
    assert not scale.centered and scale.span == 11
    fitted((5, 5.2), (3, 3), scale=scale)
    assert scale.centered and scale.span == pytest.approx(0.22)


def test_a_lock_holds_the_range_of_centered_rows_and_places_new_ones():
    scale = fitted((999, 1001), (1999, 2001))
    scale.locked = True
    other = fitted((1990, 2010), (299, 301), scale=scale.select((0, 1), (1, 2)))
    assert other.span == scale.span
    assert [other.row(i).center for i in range(2)] == [2000, 300]
    scale.locked = False
    low, high = np.array([(-1.0, 1.0), (-2.0, 2.0)]).T
    scale.fit([(low, high)], True, refit=True)
    assert not scale.centered and scale.span == pytest.approx(4.4)


@pytest.mark.parametrize(
    "limits, text",
    [
        ((-53936, 53936), "-53936 to 53936"),
        ((0, 0.5), "0.000 to 0.500"),
        ((-4, 4), "-4.00 to 4.00"),
        ((0, 1e6), "0 to 1000000"),
    ],
)
def test_the_ends_of_a_range_are_written_one_way(limits, text):
    assert between(limits) == text


@pytest.mark.parametrize(
    "labels, unit, low, high, turn",
    [
        (np.arange(5, 360, 10), "deg", 0, 360, 360),
        (np.arange(-174, 181, 12.0), "°", -180, 180, 360),
        ((np.arange(60) + 0.5) * math.tau / 60, "rad", 0, math.tau, math.tau),
        (np.arange(360), "deg", -0.5, 359.5, 360),
        (np.linspace(-180, 180, 13), "deg", -195, 195, None),  # both ends are the same angle
        (np.arange(5, 180, 10), "deg", 0, 180, None),
        (np.arange(5, 360, 10), "cm", 0, 360, None),
        (np.arange(2.5, 100, 5), "cm", 0, 100, None),
        (np.array([0.5, 1.5, 2.5], dtype=object), "", 0, 3, None),
        ([3, 4, 5], "", 2.5, 5.5, None),
        ([0, 1.0004, 2], "", -0.5, 2.5, None),
        (np.array([30, 20, 10], dtype=np.uint16), "", 5, 35, None),
    ],
)
def test_even_numbers_put_columns_on_a_scale(labels, unit, low, high, turn):
    axis = column_axis(pd.Index(labels), unit)
    assert (axis.low, axis.high) == pytest.approx((low, high), abs=1e-12)
    assert (axis.unit, axis.turn) == (unit, turn)
    quarters = np.linspace(low, high, 5)
    np.testing.assert_allclose(axis.fraction(quarters), [0, 0.25, 0.5, 0.75, 1], atol=1e-12)


@pytest.mark.parametrize(
    "labels",
    [
        [0, 1, 2],
        [1, 2, 3, 4, 5],
        [0.0, 1.0, 2.0, 3.0],
        [10, 30, 20],
        [10, 20, 40],
        [0, 1.0011, 2],
        [7, 7, 7],
        [0.5, 1.5],
        [2.5, math.nan, 7.5],
        ["run", "rest", "sleep"],
        ["0.5", "1.5", "2.5"],
        [5, "x", 15],
        [(1, 2), (1, 4), (1, 6)],
        [True, 3, 5],
    ],
)
def test_names_and_uneven_numbers_are_no_scale(labels):
    assert column_axis(pd.Index(labels)) is None
    assert column_axis(pd.Index(labels), "deg") is None


@pytest.mark.parametrize(
    "pixels, degrees, radians",
    [
        (260, "-180 -135 -90 -45 0 45 90 135 180", "-π -3π/4 -π/2 -π/4 0 π/4 π/2 3π/4 π"),
        (259, "-180 -90 0 90 180", "-π -π/2 0 π/2 π"),
        (90, "-180 -90 0 90 180", "-π -π/2 0 π/2 π"),
        (89, "-180 0 180", "-π 0 π"),
    ],
)
def test_an_angle_is_marked_at_parts_of_a_turn(pixels, degrees, radians):
    for unit, half, labels in ("deg", 180, degrees), ("rad", math.pi, radians):
        marks = Axis(-half, half, unit, 2 * half).ticks(pixels)
        assert [label for _, label in marks] == labels.split()
        values = [value for value, _ in marks]
        np.testing.assert_allclose(values, np.linspace(-half, half, len(marks)), atol=1e-12)


def test_axis_marks_reach_the_ends_of_the_scale_and_not_beyond():
    edges = np.linspace(0, math.tau, 25)
    turn = column_axis(edges[:-1] + np.diff(edges) / 2, "rad")
    assert turn.low > 0 and turn.high < math.tau  # by their rounding
    assert [label for _, label in turn.ticks(200)] == ["0", "π/2", "π", "3π/2", "2π"]
    later = column_axis(np.arange(10, 370, 10), "deg")  # from 5 to 365 degrees
    assert later.ticks(200) == [(90, "90"), (180, "180"), (270, "270"), (360, "360")]

    lane = Axis(-0.6, 0.6, "m")  # 0.6 / 0.2 is just below 3
    assert [value for value, _ in lane.ticks(300)] == [-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6]
    track = Axis(-2.5, 102.5, "cm")
    # At 94.5 pixels steps of 20 are exactly 18 apart, as close as labels can be.
    for pixels, values in (
        (210, [0, 20, 40, 60, 80, 100]),
        (94.5, [0, 20, 40, 60, 80, 100]),
        (94, [0, 50, 100]),
        (17, []),
    ):
        assert track.ticks(pixels) == [(value, str(value)) for value in values]


@pytest.mark.parametrize("pixels", [132, 160, 200, 300])
def test_two_marks_or_more_are_always_clear_of_the_tools_and_the_lower_edge(pixels):
    for high in np.geomspace(1, 10, 60):
        axis = Axis(0, high, "cm")
        places = [pixels * (1 - axis.fraction(value)) for value, _ in axis.ticks(pixels)]
        assert sum(34 <= y <= pixels - 8 for y in places) >= 2
