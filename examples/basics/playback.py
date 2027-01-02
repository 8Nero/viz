"""Move through a session and play a part of it."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """A signal with a burst every few seconds."""
    t = np.arange(0, 300, 0.005)
    bursts = np.cumsum(np.random.default_rng(0).uniform(3, 9, 48))
    near = np.exp(-((t - bursts[abs(t[:, None] - bursts).argmin(axis=1)]) ** 2) / 0.1)
    return {
        "signal": nap.Tsd(t=t, d=near * np.sin(2 * np.pi * 6 * t)),
        "bursts": nap.IntervalSet(bursts - 0.6, bursts + 0.6),
    }


def demo():
    return viz.show(session(), center=20, span=20)


def steps(viewer):
    viewer.seek(25)  # only the cursor
    yield
    burst = viewer.data("bursts")[10]
    viewer.jump(burst.start[0])  # the cursor and the window
    yield
    viewer.frame(burst.start[0], burst.end[0])  # fit the window to it
    yield
    viewer.back()  # to the window before
    yield
    viewer.span = 6
    yield
    viewer.loop = burst.start[0], burst.end[0]
    viewer.play(speed=0.5)
    yield
    viewer.speed = 1
    yield
    viewer.pause()
    viewer.loop = None
    yield
    viewer.range = burst.start[0], burst.end[0]  # measure a time
    yield
    viewer.reset()
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
