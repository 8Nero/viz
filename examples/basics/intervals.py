"""Label intervals, color them by something else and show only some."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """Trials with a choice, an outcome and different lengths."""
    rng = np.random.default_rng(3)
    start = np.arange(0, 200, 5.0)
    table = {
        "choice": rng.choice(["left", "right"], 40),
        "outcome": rng.choice(["correct", "error"], 40, p=[0.7, 0.3]),
    }
    t = np.arange(0, 200, 0.02)
    trials = nap.IntervalSet(start, start + rng.uniform(1, 4.5, 40), metadata=table)
    return {
        "wheel": nap.Tsd(t=t, d=np.cumsum(rng.normal(0, 1, len(t)))),
        "trials": viz.Intervals(trials, label_by="choice", named=False),
    }


def demo():
    return viz.show(session(), center=50, span=50)


def steps(viewer):
    viewer.group_intervals("trials", "outcome")
    yield
    viewer.group_intervals("trials", "choice", separate=True)  # a row for each
    yield
    viewer.set_color("trials", {"correct": "seagreen", "error": "tomato"}, by="outcome")
    yield
    viewer.set_category_visible("trials", "left", False)
    yield
    viewer.show_categories("trials")
    viewer.filter_rows("trials", "outcome", labels=["error"])
    yield
    viewer.filter_rows("trials", "outcome")
    viewer.show_lengths("trials", shortest=3)  # seconds
    yield
    viewer.show_lengths("trials")
    viewer.add_layer("wheel", source="trials")
    viewer.select_interval("wheel", "trials")  # what L loops here
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
