"""Explore one synthetic session with every Pynapple type that viz draws, and every look."""

import numpy as np
import pynapple as nap

import viz


def session():
    """A flight in figure eights at a changing speed. Everything else depends on it."""
    rng = np.random.default_rng(0)
    dt = 0.004
    t = np.arange(0, 120, dt)
    phase = 0.7 * t + 0.6 * np.sin(0.9 * t)
    size = 2.4 + 0.25 * np.sin(0.23 * t)
    x, y = size * np.sin(phase), 0.6 * size * np.sin(2 * phase)
    z = 1.3 + np.sin(phase + 0.02 * t) * np.cos(0.05 * t)
    position = nap.TsdFrame(t=t, d=np.column_stack((x, y, z)), columns=["x", "y", "z"])
    speed = np.linalg.norm(np.gradient(position.d, dt, axis=0), axis=1)

    # Six channels carry a rhythm of 8 Hz that grows with speed and comes later with depth.
    wave = 60 * speed[:, None] * np.sin(2 * np.pi * 8 * t[:, None] - 0.4 * np.arange(6))
    lfp = nap.TsdFrame(t=t, d=wave + rng.normal(0, 40, wave.shape))
    spectrogram = np.abs(nap.compute_wavelet_transform(lfp[:, 0], freqs=np.arange(4.0, 21)))

    # Each unit prefers one part of the eight, so the spikes tell where the flight is.
    preferred = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rate = 30 * np.exp(6 * (np.cos(phase[:, None] - preferred) - 1))
    units = nap.TsGroup(
        {
            i: nap.Ts(t=t[fired])
            for i, fired in enumerate((rng.random(rate.shape) < rate * dt).T)
        },
        metadata={"preferred_phase": preferred},
    )
    along = nap.Tsd(t=t, d=phase % (2 * np.pi))
    curves = nap.compute_tuning_curves(units, along, bins=36, range=(0, 2 * np.pi))
    _, decoded = nap.decode_bayes(curves, units, position.time_support, bin_size=0.2)

    # How likely it glides, cruises or races at each speed.
    scores = np.exp(-4 * (speed[::10, None] - [1, 2.2, 3.4]) ** 2)
    states = nap.TsdFrame(
        t=t[::10],
        d=scores / scores.sum(axis=1, keepdims=True),
        columns=["glide", "cruise", "race"],
    )

    crossings = t[1:][np.diff(np.sign(x)) != 0]
    start, end = crossings[:-1] + 0.2, crossings[1:] - 0.2
    side = np.where(np.interp((start + end) / 2, t, x) > 0, "Right", "Left")
    return {
        # Columns against each other are a path. With a third one it lies in a box that turns.
        "position": viz.Path(
            position,
            "x",
            "y",
            "z",
            unit="m",
            trail=4,
            reference=position.time_support,
            color_by="speed",  # another input
        ),
        "speed": viz.Traces(nap.Tsd(t=t, d=speed), unit="m/s"),
        "lfp": viz.Traces(lfp, unit="µV"),
        # Columns that are even steps of a number, such as frequencies, can lie on a scale.
        "spectrogram": viz.Image(spectrogram, scale=True),
        # Colors can follow a metadata field. A phase gets a cyclic map by itself.
        "units": viz.Raster(units, color_by="preferred_phase"),
        # Without settings viz chooses. Columns that add up to one are probabilities: an image
        # on a scale for steps of a number, and areas for a few names.
        "decoded": decoded,
        "states": states,
        "crossings": nap.Ts(t=crossings),
        "sides": nap.IntervalSet(start, end, metadata={"label": side}),
    }


def demo():
    layout = (
        [3, "position", "decoded", "states"],
        ["speed", "lfp", "spectrogram", 2, "units", "crossings", "sides"],
    )
    return viz.show(session(), center=20, span=12, units={"decoded": "rad"}, layout=layout)


if __name__ == "__main__":
    viewer = demo()
    viz.run()
