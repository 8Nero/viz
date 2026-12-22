"""Scale geometry independent of a canvas, Pynapple inputs and display DPI."""

import math

import numpy as np
import pytest

from viz.scales import TraceScale, duration, nice_distance, number, ticks, visible_time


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
    "limit, distance, label",
    [
        (0.00075, 0.0005, "500 µs"),
        (0.001, 0.001, "1 ms"),
        (0.2, 0.2, "200 ms"),
        (0.6, 0.5, "500 ms"),
        (1.9, 1, "1 s"),
        (6100, 5000, "5000 s"),
    ],
)
def test_time_bar_rounds_down_and_labels_the_distance(limit, distance, label):
    rounded = nice_distance(limit)
    assert rounded == pytest.approx(distance)
    assert duration(rounded) == label


@pytest.mark.parametrize(
    "span, text",
    [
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


def test_stack_bar_uses_row_height_and_current_gain():
    scale = TraceScale()
    scale.include(-20, 40, stacked=True)
    assert scale.center == 0 and scale.spacing == pytest.approx(88)
    for gain, height in [(1, 45), (2, 45), (0.5, 90), (1, 1.5)]:
        scale.gain = gain
        distance, pixels = scale.bar(height, 56)
        assert 0 < pixels <= 56
        assert distance == pytest.approx(pixels / height * 88 / gain)
