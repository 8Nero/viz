"""Watch a mouse choose a side with a wheel and lick its reward, and read both from its spikes.

After the Pynapple tutorial https://pynapple.org/examples/tutorial_ibl_choice_decoding.html, which
decodes the choice. The recording is session 001 of MFD_09 on 2023-10-19 from the brain-wide map
of the International Brain Laboratory 2025, https://doi.org/10.1038/s41586-025-09235-0
(130 MB of 110 GB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from download import mfd_09

import viz

LEARN = nap.IntervalSet(0, 330)  # seconds, before the movie
STEP = 0.05


def session():
    data = mfd_09()
    units = data["units"]
    units = units[units.restrict(LEARN)["rate"] > 0.1]  # Hz, enough spikes to learn from
    counts = units.count(STEP)
    wheel = np.interp(counts.t, data["wheel"].t, data["wheel"].d)
    velocity = nap.Tsd(t=counts.t, d=np.gradient(wheel, counts.t))
    licking = data["licks"].count(STEP, ep=counts.time_support) / STEP

    # The same smoothing on both sides, so that neither comes before the other.
    counts = counts.smooth(0.1)
    turning, licking = np.abs(velocity).smooth(0.1), licking.smooth(0.1)
    decoded = {
        name: decode(name, counts, truth)
        for name, truth in (
            ("turning", turning),
            ("licking", licking),
            ("which way", velocity.smooth(0.1)),  # only for its r
        )
    }

    # The units that follow each of the two most in the first minutes.
    rates = counts.restrict(LEARN).d
    follows = {
        name: np.corrcoef(rates.T, truth.restrict(LEARN).d)[-1, :-1]
        for name, truth in (("turning", turning), ("licking", licking))
    }
    units["follows"] = np.where(follows["turning"] > follows["licking"], "turning", "licking")
    units["r"] = np.fmax(follows["turning"], follows["licking"])
    best = units.metadata.groupby("follows")["r"].nlargest(12).index.get_level_values(1)
    return {
        "camera": viz.Video(data["movie"], data["paws"].t, pose=data["paws"]),
        "turning": viz.Traces(turning, unit="rad/s"),
        "turning decoded": viz.Traces(decoded["turning"], unit="rad/s"),
        "licking": viz.Traces(licking, unit="licks/s"),
        "licking decoded": viz.Traces(decoded["licking"], unit="licks/s"),
        "units": viz.Raster(units[best.sort_values()], sort_by="follows", color_by="follows"),
        "trials": viz.Intervals(data["trials"], label_by="outcome"),
    }


def decode(name, counts, truth):
    """The weighted sum of all units that comes closest to the truth in the first minutes."""
    learn = counts.restrict(LEARN).d
    rates = (counts.d - learn.mean(axis=0)) / learn.std(axis=0)
    known = counts.t <= LEARN.end[0]
    x, mean = rates[known], truth.d[known].mean()
    # The penalty of this ridge regression keeps the weights small.
    weights = np.linalg.solve(
        x.T @ x + 1000 * np.eye(x.shape[1]), x.T @ (truth.d[known] - mean)
    )
    decoded = rates @ weights + mean
    r = np.corrcoef(decoded[~known], truth.d[~known])[0, 1]
    print(f"{name}: r = {r:.2f} in the two minutes after those that it learned from")
    return nap.Tsd(t=counts.t, d=decoded)


def demo():
    plots = ["turning + turning decoded", "licking + licking decoded", 2, "units", "trials"]
    return viz.show(session(), center=360, span=9, layout=[(3, "camera", 4, plots)])


if __name__ == "__main__":
    viewer = demo()
    viz.run()
