"""Find the neurons that fire when a rat runs, and watch it run from three sides.

The recording is rat 1 on 16 February 2026 by Kiah Hardcastle in the Ölveczky lab, from
https://dandiarchive.org/dandiset/001771 (100 MB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from download import rat_1
from scipy.ndimage import gaussian_filter1d

import viz


def session():
    data = rat_1()
    trunk = data["trunk"]

    # The tracking sometimes jumps by half the arena from one frame to the next, and a jump
    # looks like a run. Leave out what is close to one.
    jumps = np.flatnonzero(np.hypot(*np.diff(trunk.d[:, :2], axis=0).T) > 3)  # cm in 20 ms
    near = nap.IntervalSet(trunk.t[jumps] - 0.6, trunk.t[jumps] + 0.6)
    trunk = trunk.restrict(trunk.time_support.set_diff(near).drop_short_intervals(1))
    steps = []
    for part in map(trunk.restrict, trunk.time_support):
        floor = gaussian_filter1d(part.d[:, :2], 7, axis=0, mode="nearest")  # 0.14 s
        steps.append(np.hypot(*np.gradient(floor, part.t, axis=0).T))
    speed = nap.Tsd(t=trunk.t, d=np.concatenate(steps), time_support=trunk.time_support)

    runs = speed.threshold(15).time_support.merge_close_intervals(0.3)
    runs = runs.intersect(speed.time_support).drop_short_intervals(0.5)
    still = speed.threshold(3, "below").time_support.drop_short_intervals(1)

    # How many times faster each unit fires in runs than at rest. A unit that follows runs
    # does so in the odd runs and in the even ones.
    units = data["units"][data["units"]["rate"] > 0.5]
    units["run_gain"] = np.minimum(*(gain(units, runs[i::2], still[i::2]) for i in (0, 1)))
    follow = units["run_gain"] > 2
    print(f"{follow.sum()} of {len(units)} units fire at least twice as fast in runs")
    best = units["run_gain"].nlargest(20).index.sort_values()
    return {
        "camera 1": viz.Video(data["camera 1"], data["frames"].t),
        "camera 3": viz.Video(data["camera 3"], data["frames"].t),
        "camera 5": viz.Video(data["camera 5"], data["frames"].t),
        "rat": viz.Path(trunk, "x", "y", "z", unit="cm", trail=10),
        "speed": viz.Traces(speed, unit="cm/s"),
        "units": viz.Raster(units[best], sort_by="run_gain", color_by="run_gain"),
        "runs": viz.Intervals(runs),
    }


def gain(units, runs, still):
    fast, slow = (units.restrict(epochs)["rate"] for epochs in (runs, still))
    return fast / (slow + 0.05)  # Hz, so that a unit silent at rest stays finite


def demo():
    cameras = ("camera 1", "camera 3", "camera 5")
    layout = [2, cameras, 3, (1, "rat", 2, [2, "speed", 3, "units", "runs"])]
    return viz.show(session(), center=1210, span=30, layout=layout)


if __name__ == "__main__":
    viewer = demo()
    viz.run()
