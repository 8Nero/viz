"""Color, sort and filter units by what you know about them."""

import numpy as np
import pynapple as nap
from tour import play

import viz


def session():
    """Thirty units of two regions, each with a depth."""
    rng = np.random.default_rng(1)
    rates = rng.uniform(1, 15, 30)
    spikes = {
        i: nap.Ts(t=np.sort(rng.uniform(0, 60, int(60 * r)))) for i, r in enumerate(rates)
    }
    depth = rng.uniform(0, 1000, 30).round()
    region = np.where(depth < 450, "CA1", "DG")
    return {"units": nap.TsGroup(spikes, metadata={"region": region, "depth": depth})}


def demo():
    return viz.show(session(), center=20, span=8)


def steps(viewer):
    viewer.set_color("units", by="region")
    yield
    viewer.set_color("units", {"CA1": "orchid"}, by="region")  # only this label
    yield
    viewer.sort_by("units", "depth")
    yield
    viewer.sort_by("units", "depth", scale=True, descending=False)  # each at its depth
    yield
    viewer.set_color("units", by="depth", cmap="viridis", limits=(0, 1000))
    yield
    viewer.filter_rows("units", "rate", low=8)
    yield
    viewer.set_marks("units", height=2, width=2)
    yield
    viewer.inspect("units")
    viewer.show_fields("units", "region", "depth")
    yield
    viewer.inspect()
    viewer.reset_style()
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
