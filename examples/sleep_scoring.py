"""Correct the sleep states of a rat by hand, as after a scoring algorithm.

The LFP is from CA1 of the left hippocampus. The recording is Achilles_10252013 of Grosmark & Buzsáki 2016,
https://doi.org/10.1126/science.aad1935, from
https://doi.org/10.48324/dandi.000044/0.261106.0236 (75 MB of 9.75 GB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from recordings import achilles

import viz

STATES = ["Wake", "Drowsy", "NREM", "Intermediate", "REM"]  # the keys 1 to 5
BIN = 0.5  # seconds


def without_gaps(states):
    """Let states meet halfway. The file has the first and the last second of each one."""
    starts, ends = states.start.copy(), states.end.copy()
    near = np.flatnonzero(starts[1:] - ends[:-1] < 1.5)
    starts[near + 1] = (ends[near] + starts[near + 1]) / 2
    ends[near] = starts[near + 1] - 1e-6  # the least that Pynapple needs
    return nap.IntervalSet(starts, ends, metadata={"state": states["state"]})


def session():
    data = achilles()
    lfp = data["LFP"]
    frequencies = np.arange(1, 20.5, 0.5)
    # For 20 Hz every tenth sample is enough, once what is faster is gone. All of them would take
    # five times as long and 2 GB of memory.
    slower = nap.apply_lowpass_filter(lfp, 50, fs=1250)[::10]
    amplitude = np.abs(nap.compute_wavelet_transform(slower, frequencies, fs=125))
    amplitude = amplitude.bin_average(BIN)

    # Theta stands out in REM sleep and in a moving rat, slow waves in NREM sleep.
    theta = (frequencies >= 5) & (frequencies <= 10)
    slow = frequencies <= 4
    ratio = amplitude.d[:, theta].mean(axis=1) / amplitude.d[:, slow].mean(axis=1)

    # Low frequencies are the strongest at all times. Relative to its median each one shows when
    # it is stronger than usual.
    relative = amplitude / np.median(amplitude.d, axis=0)
    return {
        "spectrogram": viz.Image(relative, scale=True),
        "theta / slow": nap.Tsd(t=amplitude.t, d=ratio, time_support=amplitude.time_support),
        "LFP": viz.Traces(lfp, unit="µV"),
        "states": viz.Intervals(without_gaps(data["sleep"]), label_by="state", labels=STATES),
    }


def demo():
    layout = ["spectrogram", "theta / slow", "LFP", "states"]
    viewer = viz.show(session(), center=17850, span=460, layout=layout, guides=True)
    viewer.editing = "states"
    viewer.inspect("states")
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
