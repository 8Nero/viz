"""Session time, playback anchors and the history of explicit jumps."""

import math
from collections import deque
from time import perf_counter


class Clock:
    """The displayed time changes on seeks and when a playback window arrives."""

    def __init__(self, start, stop, center, span):
        self.start, self.stop = start, stop
        self._anchor = None
        self._speed = 1.0
        self._loop = None
        self._past = deque(maxlen=50)
        self.seek(center, span)

    @property
    def playing(self):
        return self._anchor is not None

    @property
    def speed(self):
        """Playback speed as a multiple of real time. Assigning it never moves the cursor."""
        return self._speed

    @speed.setter
    def speed(self, speed):
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Playback speed must be positive and finite")
        if self.playing:
            now = perf_counter()
            self._anchor = now, self.sample(now)
        self._speed = float(speed)

    @property
    def loop(self):
        """The (start, end) session times that playback repeats, or None."""
        return self._loop

    @loop.setter
    def loop(self, bounds):
        if bounds is not None:
            lo, hi = (min(self.stop, max(self.start, float(t))) for t in bounds)
            if not lo < hi:
                raise ValueError("A loop needs a start before its end, within the data")
            bounds = lo, hi
        self._loop = bounds

    def seek(self, center, span=None):
        """Move the cursor to a session time, optionally changing the visible duration."""
        if not math.isfinite(center):
            raise ValueError("Center must be finite")
        if span is not None:
            if not math.isfinite(span) or span <= 0:
                raise ValueError("Span must be positive and finite")
            self.span = float(span)
        self.center = min(self.stop, max(self.start, float(center)))
        if self.playing:
            self._anchor = perf_counter(), self.center

    def jump(self, center, span=None):
        """Seek, and keep the present view for back()."""
        here = self.center, self.span, self.loop
        self.seek(center, span)  # a refused value leaves nothing to go back to
        self._past.append(here)

    def back(self):
        """Restore the last distinct view. Return whether the clock moved."""
        while self._past:
            view = self._past.pop()
            if view != (self.center, self.span, self.loop):
                center, span, self.loop = view
                self.pause()
                self.seek(center, span)
                return True
        return False

    def play(self, speed=1.0):
        """Play at a multiple of real time. At the end, restart from the loop or the start."""
        self.speed = speed
        if self.start == self.stop:
            return
        if self.center == self.stop:
            self.center = self.loop[0] if self.loop else self.start
        self._anchor = perf_counter(), self.center

    def pause(self):
        self._anchor = None

    def sample(self, now=None):
        """Session time of playback now. Reaching the end of a loop returns to its start."""
        if now is None:
            now = perf_counter()
        wall, start = self._anchor
        t = start + self.speed * (now - wall)
        if self.loop and start < self.loop[1] <= t:
            lo, hi = self.loop
            t = lo + (t - hi) % (hi - lo)
            self._anchor = now, t
        return min(self.stop, t)
