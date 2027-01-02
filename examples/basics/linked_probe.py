"""Pick a region of a four-shank probe and compare a traveling burst across views."""

import numpy as np
import pynapple as nap

import viz


def session():
    """A burst travels up the shanks of a probe. Units fire with it on every fourth contact."""
    rng = np.random.default_rng(2013)
    # Synthetic contact IDs are unique across shanks. The stored frame is
    # deliberately shuffled so file order cannot stand in for probe geometry.
    contacts = np.arange(384)
    shank, site = divmod(contacts, 96)
    row, side = divmod(site, 2)
    depth_order = shank * 96 - site
    xy = np.column_stack((shank * 250 + side * 32, row * 15))
    probe = viz.Probe("Probe A", contacts, xy, shank)

    t = np.arange(6000) / 1000
    phase = 0.11 * shank + row * 0.006
    local = (t[:, None] - phase + 0.6) % 1.2 - 0.6
    envelope = np.exp(-((local / 0.068) ** 2))
    voltage = 24 * np.sin(2 * np.pi * 8 * local)
    voltage += 85 * envelope * np.sin(2 * np.pi * 94 * local)
    voltage += rng.normal(0, 7, voltage.shape)
    order = rng.permutation(contacts)
    lfp = nap.TsdFrame(
        t=t,
        d=voltage[:, order],
        metadata={"contact_id": order, "depth_order": depth_order[order]},
    )

    peaks = contacts[::4]
    spikes = {}
    for i, peak in enumerate(peaks):
        bursts = np.arange(0, 6, 1.2) + phase[peak]
        times = rng.normal(np.repeat(bursts, 8), 0.038)
        background = rng.uniform(0, 6, rng.poisson(18))
        spikes[7 + 3 * i] = nap.Ts(t=np.sort(np.r_[times[times >= 0], background]))
    units = nap.TsGroup(
        spikes,
        time_support=nap.IntervalSet(0, 6),
        metadata={"peak_contact": peaks, "depth_order": depth_order[peaks]},
    )
    look = {"probe": probe, "sort_by": "depth_order", "color_by": "shank"}
    return {
        "LFP": viz.Traces(lfp, unit="µV", **look),
        "units": viz.Raster(units, **look),
    }


def demo():
    inputs = session()
    viewer = viz.show(inputs, center=2.1, span=2.4)
    probe = inputs["LFP"].probe
    places = zip(probe.contact_ids, probe.positions)
    viewer.select_contacts(probe, [i for i, (_, y) in places if 120 <= y < 600], step=8)  # µm
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
