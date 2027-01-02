"""Scale, sort and color the channels of a signal."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """Eight channels of one rhythm. The deeper ones are weaker, and they are out of order."""
    t = np.arange(0, 60, 0.002)
    depth = np.array([300, 0, 500, 100, 700, 200, 600, 400])
    wave = np.sin(2 * np.pi * 7 * t[:, None] - depth / 150) * (1 + np.sin(t[:, None]))
    wave = 200 * np.exp(-depth / 300) * wave
    wave += np.random.default_rng(0).normal(0, 5, wave.shape)
    return {"lfp": nap.TsdFrame(t=t, d=wave, metadata={"depth": depth})}


def demo():
    return viz.show(session(), center=20, span=4, units={"lfp": "µV"})


def steps(viewer):
    viewer.sort_by("lfp", "depth")
    yield
    viewer.set_color("lfp", by="depth")
    yield
    viewer.set_scale("lfp", "independent")  # each row for itself
    yield
    viewer.set_scale("lfp", "shared", limits=(-200, 200))
    yield
    viewer.set_scale("lfp", gain=3)
    yield
    viewer.set_columns("lfp", [1, 3, 5])
    viewer.refit("lfp")  # to what is in view
    yield
    viewer.set_marks("lfp", width=2, opacity=0.7)
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
