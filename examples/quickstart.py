"""Explore one synthetic session that uses every Pynapple type viz can draw."""

import numpy as np
import pynapple as nap

import viz


def session():
    """Follow a figure-eight path at a changing speed. Everything else depends on it."""
    rng = np.random.default_rng(0)
    dt = 0.002
    t = np.arange(0, 120, dt)
    phase = 0.7 * t + 0.6 * np.sin(0.9 * t)
    size = 40 + 6 * np.sin(0.23 * t)
    x, y = size * np.sin(phase), size * np.sin(2 * phase) / 2
    speed = np.hypot(np.gradient(x, dt), np.gradient(y, dt))

    # Six channels carry the same rhythm with a delay. It grows with speed.
    delay = np.arange(6) * 0.4
    signals = speed[:, None] * np.sin(2 * np.pi * 6 * t[:, None] - delay)
    signals += rng.normal(0, 6, signals.shape)

    # Each unit prefers one part of the path.
    preferred = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    rate = 25 * np.exp(6 * (np.cos(phase[:, None] - preferred) - 1))
    spikes = rng.random(rate.shape) < rate * dt

    position = nap.TsdFrame(t=t, d=np.column_stack((x, y)), columns=["x", "y"])
    units = nap.TsGroup(
        {i: nap.Ts(t=t[fired]) for i, fired in enumerate(spikes.T)},
        metadata={"preferred_phase": preferred},
    )

    crossings = t[1:][np.diff(np.sign(x)) != 0]
    start, end = crossings[:-1] + 0.2, crossings[1:] - 0.2
    side = np.where(np.interp((start + end) / 2, t, x) > 0, "Right", "Left")
    return {
        # Draw x against y: the last four seconds over the path of the whole session. Its colors
        # follow another input.
        "position": viz.Path(
            position,
            "x",
            "y",
            unit="cm",
            trail=4,
            reference=position.time_support,
            color_by="speed",
        ),
        "speed": viz.Traces(nap.Tsd(t=t, d=speed), unit="cm/s"),
        # Without settings viz chooses how to draw it.
        "signals": nap.TsdFrame(t=t, d=signals),
        # Colors can follow a metadata field. A phase gets a cyclic map by itself.
        "units": viz.Raster(units, color_by="preferred_phase"),
        "crossings": nap.Ts(t=crossings),
        "sides": nap.IntervalSet(start, end, metadata={"label": side}),
    }


def demo():
    return viz.show(session(), center=20, span=12, guides="bars")


if __name__ == "__main__":
    viewer = demo()
    viz.run()
