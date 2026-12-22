"""Track a Lorenz trajectory in two projections and the original coordinates."""

import numpy as np
import pynapple as nap

import viz


def velocity(point):
    x, y, z = point
    return np.array([10 * (y - x), x * (28 - z) - y, x * y - (8 / 3) * z])


def trajectory():
    # Fourth-order Runge-Kutta. Map one model time unit to one viewer second.
    dt = 0.01
    points = np.empty((12000, 3))
    points[0] = [1, 1, 1]
    for i in range(1, len(points)):
        p = points[i - 1]
        k1 = velocity(p)
        k2 = velocity(p + dt * k1 / 2)
        k3 = velocity(p + dt * k2 / 2)
        k4 = velocity(p + dt * k3)
        points[i] = p + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    points = points[2000:]  # discard the initial transient
    return nap.TsdFrame(t=np.arange(len(points)) * dt, d=points, columns=["x", "y", "z"])


def demo():
    xyz = trajectory()
    positive = xyz["x"].threshold(0).time_support
    viewer = viz.show(
        {"x × z": xyz, "x × y": xyz, "Coordinates": xyz, "x > 0": positive},
        center=21,
        span=10,
        guides="bars",
    )
    # Both projections show the same recent path against the full simulation.
    for axis in ("z", "y"):
        viewer.set_state_space(f"x × {axis}", "x", axis, reference=xyz.time_support, trail=3)
    viewer.set_scale("Coordinates", "independent")
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
