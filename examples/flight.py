"""Turn a flight through a room and find the places where units fire."""

import numpy as np
import pynapple as nap

import viz


def session():
    """Fly a figure eight whose heights drift. Each unit fires around one place in the room."""
    rng = np.random.default_rng(0)
    dt = 0.01
    t = np.arange(0, 180, dt)
    phase = 0.7 * t + 0.5 * np.sin(0.4 * t)
    size = 2.4 + 0.25 * np.sin(0.23 * t)
    x, y = size * np.sin(phase), 0.6 * size * np.sin(2 * phase)
    z = 1.3 + np.sin(phase + 0.02 * t) * np.cos(0.017 * t)
    places = np.column_stack((x, y, z))
    speed = np.linalg.norm(np.gradient(places, dt, axis=0), axis=1)

    # The places that the units prefer are spread along the flight.
    preferred = places[rng.choice(len(t), 16, replace=False)]
    away = np.linalg.norm(places[:, None] - preferred, axis=2)
    fired = rng.random(away.shape) < 30 * np.exp(-((away / 0.5) ** 2)) * dt

    position = nap.TsdFrame(t=t, d=places, columns=["x", "y", "z"])
    units = nap.TsGroup(
        {i: nap.Ts(t=t[spikes]) for i, spikes in enumerate(fired.T)},
        metadata={"height": preferred[:, 2]},
    )
    return {
        # With a third column the path lies in a box that turns.
        "flight": viz.Path(
            position,
            "x",
            "y",
            "z",
            unit="m",
            trail=6,
            reference=position.time_support,
            color_by="speed",
        ),
        "speed": viz.Traces(nap.Tsd(t=t, d=speed), unit="m/s"),
        "units": viz.Raster(units, sort_by="height", color_by="height"),
    }


def demo():
    return viz.show(session(), center=60, span=24, guides="bars")


if __name__ == "__main__":
    viewer = demo()
    viz.run()
