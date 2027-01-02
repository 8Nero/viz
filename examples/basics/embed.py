"""Use the plots alone in an app of your own, which moves them and hears what happens."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    t = np.arange(0, 60, 0.01)
    beats = np.arange(0.5, 60, 0.8)
    return {"pulse": nap.Tsd(t=t, d=np.sin(2 * np.pi * t / 0.8) ** 5), "beats": nap.Ts(t=beats)}


def demo():
    viewer = viz.show(session(), center=20, span=8, controls=False)

    def changed(change):
        """Your app would move its slider and its play button here."""
        if "playing" in change:
            print("playing" if change["playing"] else f"paused at {viewer.time:.2f} s")
        if change.get("selection"):
            print("selected", *change["selection"])  # the view and what was clicked in it

    viewer.on_change(changed)
    return viewer


def steps(viewer):
    viewer.play()  # as your play button would
    yield
    viewer.pause()
    yield
    viewer.time = 21  # a slider for the cursor
    yield
    viewer.center = 40  # and one for the window
    yield
    viewer.span = 3
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
