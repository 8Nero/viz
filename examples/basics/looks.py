"""Draw one TsdFrame as areas, an image, traces or a path."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """How likely an animal rests, walks or runs, and a noisy signal of eight channels."""
    t = np.arange(0, 60, 0.02)
    pace = 1 + np.sin(0.7 * t) + 0.5 * np.sin(1.9 * t)
    odds = np.exp(-3 * (pace[:, None] - [0, 1, 2]) ** 2)
    odds /= odds.sum(axis=1, keepdims=True)
    t_lfp = np.arange(0, 60, 0.002)
    noise = np.random.default_rng(0).normal(0, 1, (len(t_lfp), 8))
    state = nap.TsdFrame(t=t, d=odds, columns=["rest", "walk", "run"])
    return {
        "state": viz.Areas(state, color={"rest": "slategray"}),
        "lfp": nap.TsdFrame(t=t_lfp, d=noise * np.interp(t_lfp, t, pace)[:, None]),
    }


def demo():
    return viz.show(session(), center=20, span=16)


def steps(viewer):
    viewer.set_heatmap("state")
    yield
    viewer.set_traces("state")
    yield
    viewer.set_state_space("state", "rest", "run", equal_aspect=False)
    yield
    viewer.set_state_space("state", "rest", "walk", "run")  # all three add up to one
    yield
    viewer.set_areas("state")
    yield
    viewer.set_heatmap("lfp")  # opposite signs cancel in the mean
    yield
    viewer.set_heatmap("lfp", statistic="rms")
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
