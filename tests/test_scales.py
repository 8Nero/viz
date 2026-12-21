"""Scale geometry independent of a canvas, Pynapple inputs and display DPI."""

import math

import pytest

from viz.scales import TraceScale, duration, nice_distance, ticks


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
