"""Scale geometry independent of a canvas, Pynapple inputs and display DPI."""

import math

import pytest

from viz.scales import TraceScale, duration, nice_distance


@pytest.mark.parametrize(
    "limit, expected", [(0.00075, 0.0005), (0.2, 0.2), (1.9, 1), (20, 20), (6100, 5000)]
)
def test_bar_uses_round_distances(limit, expected):
    assert nice_distance(limit) == pytest.approx(expected)


@pytest.mark.parametrize(
    "seconds, expected",
    [(0.0001, "100 µs"), (0.0005, "500 µs"), (0.001, "1 ms"), (0.5, "500 ms"), (1, "1 s")]
    + [(nice_distance(0.6), "500 ms"), (20, "20 s"), (5000, "5000 s")],
)
def test_time_bar_names_a_round_duration(seconds, expected):
    assert duration(seconds) == expected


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
