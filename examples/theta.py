"""Follow the theta rhythm of a running rat and see at which phase its interneurons fire.

The LFP and the units are from CA1 of the hippocampus. After two Pynapple tutorials, https://pynapple.org/examples/tutorial_wavelet_decomposition.html
and https://pynapple.org/examples/tutorial_phase_preferences.html. The recording is
Achilles_10252013 of Grosmark & Buzsáki 2016, https://doi.org/10.1126/science.aad1935, from
https://doi.org/10.48324/dandi.000044/0.261106.0236 (75 MB of 9.75 GB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from recordings import achilles

import viz


def session():
    data = achilles()
    laps = data["laps"]
    lfp = data["LFP"].restrict(data["LFP"].time_support[1])  # the track, without the nap before

    # Even steps in frequency can be drawn on a scale. For 25 Hz every fifth sample is enough,
    # once what is faster is gone. The amplitude changes slowly enough for half of those, which
    # is 125 Hz. It has no unit, as it depends on the wavelet too.
    frequencies = np.arange(2, 25.5, 0.5)
    slower = nap.apply_lowpass_filter(lfp, 100, fs=1250)[::5]
    wavelets = np.abs(nap.compute_wavelet_transform(slower, frequencies, fs=250))[::2]
    theta = nap.apply_bandpass_filter(lfp, (6, 10), fs=1250)
    phase = nap.compute_hilbert_phase(theta)  # 0 at the peaks of theta, pi at its troughs

    # Interneurons fire often enough to see their phase in a single lap. The mean of an angle is
    # the angle of the mean vector, whose length tells how closely the spikes keep to it.
    units = data["units"]
    units = units[units["cell_type"] == "interneuron"]
    vectors = [
        np.exp(1j * unit.value_from(phase).d).mean() for unit in units.restrict(laps).values()
    ]
    units["preferred_phase"] = np.angle(vectors) % (2 * np.pi)
    units["phase_locking"] = np.abs(vectors)
    return {
        "spectrogram": viz.Image(wavelets, scale=True),
        "LFP": viz.Traces(lfp, unit="µV"),
        "theta": viz.Traces(theta, unit="µV"),
        "phase": viz.Traces(phase, unit="rad", color_by="value"),
        "units": viz.Raster(units, sort_by="preferred_phase", color_by="preferred_phase"),
        "position": viz.Traces(data["position"], unit="m"),
        "laps": viz.Intervals(laps, label_by="direction"),
    }


def demo():
    layout = ["spectrogram", "LFP + theta", "phase", 2, "units", "position", "laps"]
    viewer = viz.show(session(), center=18241.9, span=3, layout=layout)
    viewer.refit("LFP")  # the waves of sleep are several times larger than theta
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
