"""See in the motor cortex of a monkey where its hand will go.

After Churchland et al. 2012, https://doi.org/10.1038/nature11129. The recording is MC_Maze_Small
of the Neural Latents Benchmark by Churchland and Kaufman, from
https://doi.org/10.48324/dandi.000140/0.220113.0408 (29 MB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from download import recording

import viz

STEP = 0.01  # seconds
BEFORE = np.arange(-0.3, 0.001, STEP)  # the start of each movement


def session():
    data = nap.load_file(recording("Jenkins-small.nwb"), lazy_loading=False)
    hand, onsets = data["hand_pos"] / 10, data["trials"]["move_onset_time"].to_numpy()  # cm
    plans = nap.IntervalSet(onsets + BEFORE[0], onsets)
    reaches = nap.IntervalSet(onsets, onsets + 0.4)

    def at(signal, times):
        return np.column_stack([np.interp(times, signal.t, column) for column in signal.d.T])

    x, y = (at(hand, onsets + 0.4) - at(hand, onsets - 0.05)).T
    direction = np.arctan2(y, x) % (2 * np.pi)
    reaches["direction"] = direction

    # The square root keeps the busiest units from standing for all others.
    rates = data["units"].count(STEP, ep=hand.time_support).smooth(0.06) / STEP
    rates = nap.TsdFrame(t=rates.t, d=np.sqrt(rates.d.clip(0)))
    times = onsets[:, None] + BEFORE
    states = at(rates, times.ravel()).reshape(*times.shape, -1)

    # What all reaches share says nothing about the direction. Learn it, and the three axes
    # along which the directions differ most, from every second reach.
    learn = np.arange(len(onsets)) % 2 == 0
    states -= states[learn].mean(axis=0)
    eighth = (direction // (np.pi / 4)).astype(int)
    means = [states[learn & (eighth == i)].mean(axis=0) for i in np.unique(eighth[learn])]
    axes = np.linalg.svd(np.concatenate(means), full_matrices=False)[2][:3]
    states = states @ axes.T

    # Tell the direction of the other reaches from the state 0.1 s before they begin.
    before = np.column_stack((states[:, -11], np.ones(len(onsets))))
    circle = np.column_stack((np.cos(direction), np.sin(direction)))
    weights = np.linalg.lstsq(before[learn], circle[learn])[0]
    told = np.arctan2(*(before @ weights).T[::-1])
    error = np.degrees(abs((told - direction + np.pi) % (2 * np.pi) - np.pi))[~learn]
    print(f"Median error {np.median(error):.0f}° in the {len(error)} reaches left out")

    # From one reach to the next, the direction of the second.
    following = np.searchsorted(reaches.end, hand.t).clip(max=len(reaches) - 1)
    next_direction = nap.Tsd(t=hand.t, d=direction[following])
    points = {"t": times.ravel(), "time_support": plans}
    return {
        "cortex": viz.Path(
            nap.TsdFrame(d=states.reshape(-1, 3), columns=["A", "B", "C"], **points),
            "A",
            "B",
            "C",
            reference=plans,
        ),
        "hand": viz.Path(hand.restrict(reaches), "x", "y", unit="cm", reference=reaches),
        "direction": viz.Traces(next_direction, unit="rad"),
        "units": viz.Raster(data["units"]),
        "reaches": viz.Intervals(reaches, color_by="direction"),
    }


def demo():
    layout = [5, ("cortex", "hand"), 2, "units", 1, "direction", "reaches"]
    viewer = viz.show(session(), center=147, span=294, layout=layout)
    for name in ("cortex", "hand"):
        viewer.set_color(name, by="direction")
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
