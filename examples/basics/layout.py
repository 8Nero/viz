"""Arrange views, put one on top of another and keep their values in sight."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """An animal runs back and forth on a track, with a raw signal and its filtered one."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 60, 0.005)
    slow = np.sin(2 * np.pi * 0.8 * t)
    start = np.arange(1, 58, 4.0)
    way = np.where(np.arange(len(start)) % 2, "left", "right")
    return {
        "position": nap.Tsd(t=t, d=50 - 50 * np.cos(np.pi * t / 4)),
        "raw": nap.Tsd(t=t, d=slow + rng.normal(0, 0.3, len(t))),
        "filtered": nap.Tsd(t=t, d=slow),
        "units": nap.TsGroup({i: nap.Ts(t=np.sort(rng.uniform(0, 60, 300))) for i in range(6)}),
        "runs": nap.IntervalSet(start, start + 2.5, metadata={"label": way}),
    }


def demo():
    return viz.show(session(), center=20, span=12)


def steps(viewer):
    viewer.add_layer("raw", source="filtered")
    viewer.hide("filtered")
    yield
    viewer.add_layer("raw", source="runs")
    yield
    viewer.set_layer_visible("raw", "filtered", False)
    yield
    viewer.remove_layer("raw", "runs")
    viewer.shade("runs", False)  # nor faint bands behind the others
    yield
    viewer.set_layout(["position", 2, ("raw + filtered", "units"), "runs"])  # side by side
    yield
    viewer.guides = True
    yield
    viewer.show_guides("units", False)
    yield
    viewer.maximize("raw")
    yield
    viewer.maximize()
    viewer.show("filtered")
    yield
    viewer.theme = "light"
    yield
    viewer.theme = "dark"
    viewer.reset_layout()
    print(viewer.code())  # what would bring this look back
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
