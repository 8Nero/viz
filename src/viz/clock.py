"""The cursor, the window around it, playback and the history of explicit jumps."""

import math
from collections import deque
from time import perf_counter

MARGIN = 0.02  # of the window, where the cursor takes it along and beyond the session
RESTS = 0.2, 0.8  # shares of the window between which the cursor can rest
AROUND = 0.15  # of a range that is framed, on each side
SHORTEST = 0.001  # seconds that zooming leaves in view, unless the data asks for others


def _finite(value, name):
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


class Clock:
    """The cursor at `time` in a window of `span` seconds around `center`.

    `hold` is the share of the window at which the cursor rests while the data moves under it.
    The time and the center change on seeks and when a playback window arrives.
    """

    def __init__(self, start, stop, center, span, shortest=SHORTEST):
        self.start, self.stop, self._shortest = start, stop, shortest
        self._anchor = None  # while playing: a time on the wall clock and where the cursor was
        self._speed = 1.0
        self._loop = None
        self._past = deque(maxlen=50)
        self.span = self._positive(span)
        self.put(center)
        self._opening = self.center, self.span

    @property
    def opening(self):
        """The span of the window that the figure opened with."""
        return self._opening[1]

    @property
    def playing(self):
        return self._anchor is not None

    @property
    def speed(self):
        return self._speed

    @speed.setter
    def speed(self, speed):
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Playback speed must be positive and finite")
        self._start_over()
        self._speed = float(speed)

    @property
    def loop(self):
        return self._loop

    @loop.setter
    def loop(self, bounds):
        bounds = None if bounds is None else self.checked(bounds, "loop")
        self._start_over()  # else a loop that ends behind the cursor could take it back
        self._loop = bounds

    def _start_over(self):
        """Let playback go on from where the cursor is now."""
        if self.playing:
            now = perf_counter()
            self._anchor = now, self.sample(now)[0]

    @property
    def bounds(self):
        return self.center - self.span / 2, self.center + self.span / 2

    @property
    def in_view(self):
        """Whether the cursor is in the window. A zoom can round one at an edge to just outside."""
        return abs(self.time - self.center) <= 0.501 * self.span

    def checked(self, bounds, noun):
        """The part of a loop or a range that lies in the session."""
        lo, hi = map(float, bounds)
        bounds = max(self.start, lo), min(self.stop, hi)
        if not (lo < hi and bounds[0] < bounds[1]):  # NaN fails here too
            raise ValueError(f"A {noun} needs a start before its end, within the data")
        return bounds

    def _clamp(self, time):
        return min(self.stop, max(self.start, time))

    def _positive(self, span):
        if not math.isfinite(span) or span <= 0:
            raise ValueError("Span must be positive and finite")
        return float(span)

    def _on_session(self, center):
        """Keep the window on the session with a margin, or around all of a shorter one."""
        reach = (0.5 - MARGIN) * self.span
        lo, hi = self.start + reach, self.stop - reach
        return min(hi, max(lo, center)) if lo <= hi else (self.start + self.stop) / 2

    def _come(self):
        """Bring the window to the cursor. Near the ends of the session the cursor moves aside."""
        self.center = self._on_session(self.time - (self.hold - 0.5) * self.span)

    def _rest_here(self):
        share = 0.5 + (self.time - self.center) / self.span
        self.hold = min(RESTS[1], max(RESTS[0], share))

    def _go(self, time):
        self.time = self._clamp(time)
        if self.playing:
            self._anchor = perf_counter(), self.time

    def put(self, center):
        """Move the window, with the cursor in its middle."""
        self._go(_finite(center, "Center"))
        self.center, self.hold = self.time, 0.5

    def seek(self, time, span=None):
        """Move the cursor. The window comes along when it gets a span or loses the cursor."""
        time = _finite(time, "Time")
        if span is not None:
            self.span = self._positive(span)
        self._go(time)
        away = abs(self.time - self.center) / self.span
        if span is None and away <= 0.5 - MARGIN + 1e-9:
            self._rest_here()
        else:
            self._come()

    def point(self, time):
        """Move the cursor alone, wherever the window is."""
        self._go(_finite(time, "Time"))
        self._rest_here()

    def move(self, center, span=None):
        """Move the window alone. The cursor may be out of view, and playback goes on."""
        center = _finite(center, "Center")
        span = self.span if span is None else self._positive(span)
        if self.playing:  # reads for the window before no longer bring the time
            # When a loop has just started over, the next frame takes cursor and window back.
            self.time = max(self.time, self.sample()[0])
        self.center, self.span = self._clamp(center), span

    def resize(self, span, about):
        """Another span, in which the time `about` keeps its share of the window."""
        self.move(about + (self.center - about) * (self._positive(span) / self.span), span)

    def zoom(self, factor, about):
        # A window opened outside these limits may stay there or move back towards them.
        lo = min(self._shortest, self.span)
        hi = max(self.stop - self.start, self._opening[1], self.span)
        self.resize(max(lo, min(hi, self.span * factor)), about)

    def frame(self, start, stop):
        """Show a range with some room around it. A cursor outside of it goes to its start."""
        start, stop = _finite(start, "Start"), _finite(stop, "Stop")
        if start >= stop:
            raise ValueError("A range needs a start before its end")
        self.remember()
        self.move((start + stop) / 2, (1 + 2 * AROUND) * (stop - start))
        if not start <= self.time <= stop:
            self._go(start)

    @property
    def _view(self):
        return self.time, self.center, self.span, self.loop

    def remember(self):
        """Keep the present view for back()."""
        self._past.append(self._view)

    def jump(self, time, span=None):
        here = self._view
        self.seek(time, span)  # a refused value leaves nothing to go back to
        self._past.append(here)

    def reset(self):
        """Pause and restore the window without a loop. The cursor stays. back() can undo it.

        It is the opening window, or one of that length around a cursor that lies outside of it.
        """
        self.pause()
        self.remember()
        self.center, self.span = self._opening
        if self.in_view:
            self._rest_here()
        else:
            self.hold = 0.5
            self._come()
        self.loop = None

    def back(self):
        """Restore the last distinct view. Return whether the clock moved."""
        while self._past:
            view = self._past.pop()
            if view != self._view:
                self.pause()
                self.time, self.center, self.span, self.loop = view
                if self.in_view:
                    self._rest_here()
                return True
        return False

    def play(self, speed=1.0):
        self.speed = speed
        if self.start == self.stop:
            return
        if self.time == self.stop:
            self.time = self.loop[0] if self.loop else self.start
        if not self.in_view:
            self._come()
        self._anchor = perf_counter(), self.time

    def pause(self):
        self._anchor = None

    def sample(self, now=None):
        """Where playback puts the cursor and the middle of the window now.

        Reaching the end of a loop returns to its start.
        """
        if now is None:
            now = perf_counter()
        wall, start = self._anchor
        t = start + self.speed * (now - wall)
        looping = self.loop is not None and start < self.loop[1]
        if looping and self.loop[1] <= t:
            lo, hi = self.loop
            t = lo + (t - hi) % (hi - lo)
            self._anchor = now, t
        t = min(self.stop, t)
        return t, self._follow(t, looping)

    def _follow(self, t, looping):
        """The middle of the window once the cursor has gone on to t."""
        lo, hi = self.bounds
        inside = looping and lo <= self.loop[0] and self.loop[1] <= hi
        # A loop inside of the window keeps it still. So does a user who has moved it elsewhere.
        if inside or not self.in_view:
            return self.center
        aside = (self.hold - 0.5) * self.span
        if t < self.time:  # a loop took the cursor back, and the window by the same amount
            return self._on_session(max(self.center - (self.time - t), t - aside))
        # It stays until the cursor gets to its place, and at the end of the session.
        travel = max(0.0, t - max(self.time, self.center + aside))
        last = self._on_session(math.inf)
        return max(self.center, min(self.center + travel, last))
