"""Detect sharp-wave ripples in the hippocampus of a sleeping rat and see which cells take part.

After the Pynapple tutorial https://pynapple.org/examples/tutorial_ripple_detection.html. The
recording is Achilles_10252013 of Grosmark & Buzsáki 2016,
https://doi.org/10.1126/science.aad1935, from
https://doi.org/10.48324/dandi.000044/0.261106.0236 (75 MB of 9.75 GB, CC BY 4.0).
"""

import pynapple as nap
from recordings import achilles

import viz


def session():
    data = achilles()
    lfp, sleep = data["LFP"], data["sleep"]
    nrem = sleep[sleep["state"] == "NREM"]

    # The values of the tutorial: 3 to 15 standard deviations above the mean of the envelope for
    # 30 to 300 ms. Ripples less than 20 ms apart are one.
    ripples = nap.detect_oscillatory_events(
        lfp,
        nrem,
        frequency_band=(120, 250),
        threshold_band=(3, 15),
        duration_band=(0.03, 0.3),
        min_interval=0.02,
        fs=1250,
        sliding_window_size=10,
    )
    band = nap.apply_bandpass_filter(lfp.restrict(nrem), (120, 250), fs=1250)
    return {
        "LFP": viz.Traces(lfp, unit="µV"),
        "ripple band": viz.Traces(band, unit="µV"),
        "envelope": viz.Traces(nap.compute_hilbert_envelope(band), unit="µV"),
        "units": viz.Raster(data["units"], sort_by="cell_type", color_by="cell_type"),
        "ripples": ripples,
        "sleep": viz.Intervals(sleep, label_by="state"),
    }


def demo():
    layout = ["LFP", "ripple band + envelope", 2, "units", "ripples", "sleep"]
    viewer = viz.show(session(), center=17918.95, span=1, layout=layout)
    viewer.set_marks("units", width=3)  # single spikes of 137 units are small
    for name in ("LFP", "ripple band"):
        viewer.refit(name)  # ripples are rare and the waves of sleep are large
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
