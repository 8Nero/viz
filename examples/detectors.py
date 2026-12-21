"""Measure a rotating beam with a ring of photon counters wired out of order."""

import numpy as np
import pynapple as nap

import viz


def demo():
    rng = np.random.default_rng(42)
    dt = 0.01
    t = (np.arange(1000) + 0.5) * dt
    azimuth = rng.permutation(np.arange(0, 360, 10))
    # Two illuminated sweeps in opposite directions, with background counts throughout.
    sweeps = nap.IntervalSet(
        start=[0.5, 5.5], end=[4.5, 9.5], metadata={"direction": ["Forward", "Reverse"]}
    )
    phase = np.minimum(t, 10 - t)
    angle = 180 * (phase - 0.5)
    beam = np.where((phase >= 0.5) & (phase < 4.5), 60 + 35 * np.sin(np.pi * phase), 0)
    offset = np.deg2rad(angle[:, None] - azimuth)
    rates = 0.5 + beam[:, None] * np.exp(10 * (np.cos(offset) - 1))
    counts = rng.poisson(rates * dt)

    # Each 10 ms bin can contain several photons at the same timestamp.
    events = nap.TsGroup(
        {101 + 2 * i: nap.Ts(t=np.repeat(t, row)) for i, row in enumerate(counts.T)},
        time_support=nap.IntervalSet(0, 10),
        metadata={"azimuth": azimuth},
    )
    # Compare the measured total in 100 ms bins to the expected rate at 10 ms resolution.
    measured = np.sum(events.count(0.1), axis=1) / 0.1
    viewer = viz.show(
        {
            "Detectors": events,
            "Measured": measured,
            "Expected": nap.Tsd(t=t, d=rates.sum(axis=1)),
            "Sweeps": sweeps,
        },
        center=5,
        span=10,
        units={"Measured": "counts/s", "Expected": "counts/s"},
        scales=True,
    )
    viewer.sort_by("Detectors", "azimuth")
    viewer.color_by("Detectors", "azimuth", mode="cyclic", limits=(0, 360))
    viewer.add_layer("Measured", source="Expected")
    viewer.hide("Expected")
    viewer.group_intervals("Sweeps", "direction")
    viewer.add_layer("Measured", source="Sweeps")
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
