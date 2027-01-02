"""Find the hippocampus along a Neuropixels probe by its theta rhythm.

The recording is session 001 of MFD_09 on 2023-10-19 from the brain-wide map of the International
Brain Laboratory 2025, https://doi.org/10.1038/s41586-025-09235-0 (50 MB of 110 GB, CC BY 4.0).
The names of the areas come from the track of the probe in slices of the brain.
"""

import numpy as np
import pynapple as nap
from download import mfd_09_probe

import viz


def session():
    data = mfd_09_probe()
    lfp, units = data["LFP"], data["units"]
    positions = np.column_stack((lfp["x"], lfp["depth"]))
    probe = viz.Probe("probe", contact_ids=np.arange(384), positions=positions)
    units["peak_contact"] = units["contact"]

    # Contact 191 is the reference of the chip and has no signal of its own.
    lfp = lfp[:, lfp.d.std(axis=0) > 50]
    theta = nap.apply_bandpass_filter(lfp, (6, 10), fs=250)
    strength = theta.d.std(axis=0)
    lfp.set_info(strength=strength)
    theta.set_info(lfp.metadata)

    strong = strength > strength.max() / 2
    depths = lfp["depth"].to_numpy()[strong]
    areas = sorted(set(lfp["region"][strong]))
    print(f"Theta is strong from {depths.min():.0f} to {depths.max():.0f} µm, in {areas}")
    top = {"sort_by": "depth", "descending": True}  # the surface is at the top
    return {
        "LFP": viz.Traces(lfp, unit="µV", probe=probe, color_by="strength", **top),
        "theta": viz.Image(theta, unit="µV", **top),
        "units": viz.Raster(units, probe=probe, color_by="region", **top),
    }


def demo():
    layout = [("probe", 5, [3, "LFP", 4, "theta", 4, "units"])]
    viewer = viz.show(session(), center=360, span=3, layout=layout)
    viewer.select_contacts("probe", step=24)  # all units, but fewer traces
    viewer.set_scale("LFP", gain=4)
    viewer.sort_by("units", "depth", scale=True)  # each one at its depth
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
