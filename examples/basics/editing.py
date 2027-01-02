"""Correct intervals by hand or from code, and save them for Pynapple."""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """A signal with two states, and a first guess at them that is not quite right."""
    t = np.arange(0, 60, 0.005)
    fast = (t > 20) & (t < 32)
    signal = np.where(fast, 0.4 * np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 0.5 * t))
    guess = nap.IntervalSet(
        [0, 23, 40], [18, 38, 60], metadata={"state": ["NREM", "REM", "NREM"]}
    )
    model = nap.IntervalSet(
        [0, 21, 34], [19, 33, 60], metadata={"state": ["NREM", "REM", "NREM"]}
    )
    labels = {"label_by": "state", "labels": ["Wake", "NREM", "REM"]}
    return {
        "lfp": nap.Tsd(t=t, d=signal),
        "states": viz.Intervals(guess, **labels),
        "model": viz.Intervals(model, **labels),
    }


def demo():
    return viz.show(session(), center=30, span=60)


def steps(viewer):
    viewer.editing = "states"  # as the key E does
    yield
    viewer.move_interval("states", 1, start=20)
    yield
    viewer.paint_interval("states", 32, 40, "NREM")  # whatever was there
    yield
    viewer.add_interval("states", 18, 20)
    viewer.label_interval("states", 1, "Wake")
    yield
    viewer.clear_intervals("states", 50, 55)
    yield
    viewer.remove_interval("states", 4)
    yield
    viewer.undo()
    viewer.undo()
    yield
    viewer.redo()
    yield
    viewer.save("states", Path(mkdtemp()) / "states.npz")  # for nap.load_file
    yield
    viewer.take_intervals("states", "model")  # a copy of what a model found
    viewer.editing = None
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
