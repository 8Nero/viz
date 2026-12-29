"""Check the cursor, its window, playback and the history without a figure."""

import numpy as np
import pytest

from viz.clock import Clock
from viz.data.reductions import Window


def view(clock):
    return clock.time, clock.center, clock.span


def share(clock):
    """Where the cursor lies in the window, from 0 at the left to 1 at the right."""
    return 0.5 + (clock.time - clock.center) / clock.span


def advance(clock, wall, seconds):
    """Let one frame of playback arrive after these seconds."""
    wall[0] += seconds
    clock.time, clock.center = clock.sample()
    return clock.time, clock.center


def test_a_seek_moves_the_window_only_when_it_has_to():
    clock = Clock(0, 100, 50, 10)
    assert view(clock) == (50, 50, 10) and clock.hold == 0.5
    for time, hold in ((53, 0.8), (54.8, 0.8), (45.2, 0.2), (48, 0.3)):
        clock.seek(time)
        assert view(clock) == (time, 50, 10) and clock.hold == pytest.approx(hold)
    clock.seek(70)  # beyond the edge, so the window comes and keeps the place of the cursor
    assert clock.time == 70 and share(clock) == pytest.approx(0.3)
    clock.seek(71, clock.span)  # and so it does whenever it gets a span
    assert clock.center == pytest.approx(73) and share(clock) == pytest.approx(0.3)
    clock.seek(20, 4)
    assert clock.span == 4 and share(clock) == pytest.approx(0.3)


def test_the_cursor_moves_aside_at_the_ends_of_the_session():
    clock = Clock(0, 100, 50, 10)
    for time, center, place in ((0, 4.8, 0.02), (100, 95.2, 0.98), (-5, 4.8, 0.02)):
        clock.seek(time)
        assert clock.center == pytest.approx(center) and share(clock) == pytest.approx(place)
        assert clock.time == min(100, max(0, time))
    clock.seek(50)
    assert view(clock) == (50, 50, 10)  # back at its usual place
    clock.put(100)  # the middle itself may be at an end
    assert view(clock) == (100, 100, 10)


@pytest.mark.parametrize("start", [0, 1.7e9])
def test_a_cursor_at_an_edge_stays_in_view_while_zooming(start):
    for span in np.linspace(1, 50, 30):
        clock = Clock(start, start + 1000, start + 500 + span / 7, span)
        for edge in clock.bounds:
            clock.point(edge)
            for factor in [0.5] * 14 + [2] * 14:
                clock.zoom(factor, clock.time)
                window = Window(clock.center, clock.span, 1280, time=clock.time)
                assert clock.in_view and window.in_view


def test_a_session_shorter_than_the_window_stays_in_its_middle(wall):
    clock = Clock(10, 14, 12, 10)
    for time in (10, 14, 12.5):
        clock.seek(time, 10)
        assert view(clock) == (time, 12, 10)
    clock.play()
    assert advance(clock, wall, 1) == (13.5, 12) and advance(clock, wall, 9) == (14, 12)


def test_the_window_moves_and_zooms_without_the_cursor():
    clock = Clock(0, 100, 50, 10)
    clock.move(80)
    assert view(clock) == (50, 80, 10) and not clock.in_view
    clock.move(-3)
    assert clock.center == 0
    clock.put(50)
    clock.zoom(0.5, 52)
    assert view(clock) == (50, 51, 5)  # 52 keeps its share of 0.7
    clock.zoom(1e-9, 50)
    assert clock.span == 0.001 and clock.in_view
    clock.zoom(1e9, 50)
    assert clock.span == 100
    for bad in ("move", "seek", "put", "jump"):
        with pytest.raises(ValueError, match="must be finite"):
            getattr(clock, bad)(np.nan)


def test_a_range_is_framed_with_room_and_keeps_a_cursor_inside():
    clock = Clock(0, 100, 50, 10)
    clock.frame(45, 65)
    assert view(clock) == (50, 55, 26)
    clock.frame(70, 80)
    assert view(clock) == (70, 75, 13)
    with pytest.raises(ValueError, match="start before its end"):
        clock.frame(5, 5)
    assert clock.back() and view(clock) == (50, 55, 26)
    assert clock.back() and view(clock) == (50, 50, 10) and not clock.back()


def test_back_restores_the_cursor_the_window_and_the_loop(wall):
    clock = Clock(0, 100, 50, 10)
    clock.move(80)
    clock.loop = 78, 82
    clock.jump(20, 4)
    clock.loop = None
    clock.play()
    advance(clock, wall, 3)
    assert clock.back() and not clock.playing
    assert view(clock) == (50, 80, 10) and clock.loop == (78, 82)
    with pytest.raises(ValueError):
        clock.jump(3, -1)
    assert not clock.back()  # a refused jump leaves nothing to go back to
    clock.reset()
    assert view(clock) == (50, 50, 10) and clock.loop is None
    assert clock.back() and view(clock) == (50, 80, 10) and clock.loop == (78, 82)


def test_a_reset_restores_the_window_and_keeps_the_cursor(wall):
    clock = Clock(0, 100, 3, 10)
    clock.seek(6)
    clock.move(60, 2)
    clock.reset()
    assert view(clock) == (6, 3, 10)  # exactly as it opened, although it begins before zero
    clock.seek(40, 2)
    clock.loop = 39, 41
    clock.play()
    advance(clock, wall, 0.5)
    clock.reset()
    assert view(clock) == (40.5, 40.5, 10) and not clock.playing and clock.loop is None
    clock.seek(100, 2)
    clock.reset()
    assert clock.time == 100 and clock.in_view and clock.span == 10


def test_playback_moves_the_cursor_and_then_the_window(wall):
    clock = Clock(0, 100, 50, 10)
    clock.seek(48)
    clock.seek(52)  # it rests at 0.7 of the window
    clock.seek(46)
    clock.hold = 0.7
    clock.play(2)
    assert advance(clock, wall, 2) == (50, 50)
    assert advance(clock, wall, 2) == (54, 52)  # past its place at 52 for the last 2 s
    assert share(clock) == pytest.approx(0.7)
    assert advance(clock, wall, 10) == (74, 72)
    assert advance(clock, wall, 11) == (96, 94)
    # The window stops with a margin beyond the end, and the cursor goes on.
    time, center = advance(clock, wall, 1.9)
    assert time == pytest.approx(99.8) and center == pytest.approx(95.2)
    assert advance(clock, wall, 1) == (100, pytest.approx(95.2))
    clock.pause()
    clock.play()
    assert clock.time == 0 and share(clock) == pytest.approx(0.02)


def test_playback_from_beyond_the_usual_place_never_pulls_the_window_ahead(wall):
    clock = Clock(0, 100, 50, 10)
    clock.seek(54.5)
    clock.play()
    assert advance(clock, wall, 1) == (55.5, 51)


def test_the_window_comes_to_a_cursor_out_of_view_when_playback_starts(wall):
    clock = Clock(0, 100, 50, 10)
    clock.move(80)
    clock.play()
    assert view(clock) == (50, 50, 10)
    wall[0] += 2
    clock.move(90)  # playback goes on beside a window that is moved away
    assert view(clock) == (52, 90, 10) and clock.playing
    assert advance(clock, wall, 1) == (53, 90)


def test_a_loop_in_view_keeps_the_window_still(wall):
    clock = Clock(0, 100, 50, 10)
    clock.loop = 46, 54
    clock.seek(52)
    clock.play()
    assert [advance(clock, wall, 1.5) for _ in range(4)] == [
        (53.5, 50),
        (47, 50),
        (48.5, 50),
        (50, 50),
    ]


def test_a_loop_across_the_window_takes_it_back(wall):
    clock = Clock(0, 100, 50, 10)
    clock.loop = 40, 60
    clock.play()
    assert advance(clock, wall, 9) == (59, 59)
    assert advance(clock, wall, 2) == (41, 41)  # both 18 s back
    clock.seek(59, 10)
    clock.move(58)
    assert advance(clock, wall, 2) == (41, 41)  # never with the cursor past its place
    # A loop at the very start of the session leaves a margin.
    clock.loop = 0, 60
    clock.seek(59.5, 10)
    assert advance(clock, wall, 1) == (0.5, pytest.approx(4.8))
    # Past the end of a loop playback runs on.
    clock.seek(70, 10)
    assert advance(clock, wall, 5) == (75, 75)


@pytest.mark.parametrize("gesture", ["zoom", "pan"])
def test_a_loop_that_starts_over_during_a_gesture_takes_the_window_back(gesture, wall):
    clock = Clock(0, 100, 50, 10)
    clock.loop = 40, 60
    clock.play()
    assert advance(clock, wall, 9.9) == pytest.approx((59.9, 59.9))
    wall[0] += 0.2  # it starts over between two frames
    if gesture == "zoom":
        clock.zoom(0.9, clock.time)
    else:
        clock.move(clock.center + 0.1)
    assert advance(clock, wall, 0.1)[0] == pytest.approx(40.2) and clock.in_view


def test_a_loop_behind_the_cursor_does_not_take_playback_back(wall):
    clock = Clock(0, 100, 5, 10)
    clock.play()
    advance(clock, wall, 45)
    clock.loop = 10, 20
    assert advance(clock, wall, 1)[0] == 51
    clock.loop = 40, 60
    assert advance(clock, wall, 10)[0] == 41
    clock.loop = None
    assert advance(clock, wall, 30)[0] == 71


def test_a_loop_is_checked_and_playback_from_the_end_starts_over_with_it(wall):
    clock = Clock(0, 10, 5, 2)
    for wrong in (6, 4), (np.nan, 5), (3, np.nan), (11, 12):
        with pytest.raises(ValueError, match="A loop needs a start before its end"):
            clock.loop = wrong
    clock.loop = 4, 6
    clock.seek(10)
    clock.play()
    assert clock.time == 4 and advance(clock, wall, 1)[0] == 5
