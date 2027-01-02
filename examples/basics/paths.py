"""Draw a flight from above and in 3D, and follow it."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """Figure eights whose height drifts."""
    t = np.arange(0, 120, 0.01)
    phase = 0.7 * t + 0.5 * np.sin(0.4 * t)
    x, y = 2.4 * np.sin(phase), 1.4 * np.sin(2 * phase)
    z = 1.3 + np.sin(phase + 0.02 * t) * np.cos(0.03 * t)
    flight = nap.TsdFrame(t=t, d=np.column_stack((x, y, z)), columns=["x", "y", "z"])
    speed = np.linalg.norm(np.gradient(flight.d, 0.01, axis=0), axis=1)
    return {
        "flight": viz.Path(flight, "x", "y", unit="m"),
        "speed": viz.Traces(nap.Tsd(t=t, d=speed), unit="m/s"),
    }


def demo():
    return viz.show(session(), center=60, span=12)


def steps(viewer):
    whole = viewer.data("flight").time_support
    viewer.set_state_space("flight", "x", "y", trail=4, reference=whole)  # the rest is faint
    yield
    viewer.set_color("flight", by="speed")
    yield
    viewer.set_state_space("flight", "x", "y", "z", trail=4, reference=whole)
    yield
    viewer.set_state_space("flight", "x", "y", "z", trail=4, reference=whole, angle=(20, 15))
    yield
    viewer.set_state_space(
        "flight", "x", "y", "z", trail=4, reference=whole, angle=(20, 15), follow=True
    )
    viewer.play(speed=2)
    yield
    viewer.pause()


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
