"""Find the times above a threshold, and let a detector of your own follow it."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """A speed with runs and rests."""
    t = np.arange(0, 120, 0.02)
    speed = (10 + 12 * np.sin(0.6 * t) + 6 * np.sin(2.3 * t) + np.sin(9 * t)).clip(0)
    return {
        "speed": viz.Traces(
            nap.Tsd(t=t, d=speed), unit="cm/s", threshold=3, threshold_method="below"
        ),
        "bouts": nap.IntervalSet([], []),
    }


def demo():
    viewer = viz.show(session(), center=40, span=40)

    def detect(change=("thresholds",)):
        """Join bouts that are close and leave out short ones, each time the line moves."""
        if "thresholds" in change or "threshold_methods" in change:
            found = viewer.threshold_intervals("speed")
            viewer.replace("bouts", found.merge_close_intervals(1).drop_short_intervals(1))

    viewer.on_change(detect)
    detect()
    return viewer


def steps(viewer):
    viewer.set_threshold("speed", 18, "above")
    yield
    viewer.set_threshold("speed", 14)
    yield
    viewer.set_threshold("speed", 8)
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
