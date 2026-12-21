"""Follow an outgoing wave and its reflection along a line of receivers."""

import numpy as np
import pynapple as nap

import viz


def packet(delay):
    """A 5 Hz pulse, with delay in seconds from the predicted arrival."""
    return np.cos(2 * np.pi * 5 * delay) * np.exp(-0.5 * (delay / 0.16) ** 2)


def demo():
    rng = np.random.default_rng(17)
    t = np.arange(0, 8, 1 / 250)
    km = np.arange(61) / 10
    # The wave starts at 1 s and travels at 2 km/s in both directions.
    elapsed = t[:, None] - 1
    direct = packet(elapsed - km / 2)
    echo = packet(elapsed - (2 * km[-1] - km) / 2)
    signal = direct - 0.65 * echo + rng.normal(0, 0.025, direct.shape)
    signal[(t >= 2) & (t < 3), 29:32] = np.nan  # three receivers drop out

    stations = [f"S{i:02d}" for i in range(len(km))]
    frame = nap.TsdFrame(t=t, d=signal, columns=stations, metadata={"distance_km": km})
    viewer = viz.show(
        {"Array": frame, "Five stations": frame},
        center=4,
        span=8,
        theme="light",
        scales=True,
    )
    viewer.set_heatmap("Array", palette="coolwarm", limits=(-1, 1))
    viewer.set_columns("Five stations", stations[::15])
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
