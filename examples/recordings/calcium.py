"""Decode where a mouse faces from the calcium signals of its cells.

After the Pynapple tutorial https://pynapple.org/examples/tutorial_calcium_imaging.html. The
recording is A0670-221213 of Skromne Carrasco et al., https://doi.org/10.1101/2024.06.13.598909,
from https://doi.org/10.48324/dandi.001676/0.251205.2137 (87 MB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from download import recording

import viz


def session():
    data = nap.load_file(recording("A0670-20221213.nwb"), lazy_loading=False)
    cells, heading = data["ROI_fluorescence"], data["head-direction"]
    cells = cells.restrict(heading.time_support)

    # Learn how bright each cell is for each heading in the first half. Decode the second half,
    # which is a fair test: the heading whose pattern over all cells is most like the present one.
    middle = cells.time_support.get_intervals_center().t[0]
    first = nap.IntervalSet(cells.t[0], middle)
    second = nap.IntervalSet(middle, cells.t[-1])
    curves = nap.compute_tuning_curves(
        cells, heading, bins=60, range=(0, 2 * np.pi), epochs=first, feature_names=["heading"]
    )
    decoded, distance = nap.decode_template(
        curves, cells.bin_average(0.2), second, bin_size=0.2, metric="correlation"
    )
    likeness = nap.TsdFrame(t=distance.t, d=1 - distance.d, columns=distance.columns)

    error = decoded.d - decoded.value_from(heading).d
    error = np.degrees(abs((error + np.pi) % (2 * np.pi) - np.pi))
    print(f"Median error {np.nanmedian(error):.0f}°")

    # A few cells are far brighter than the others. Give each one the same range.
    cells = cells / np.percentile(cells.d, 99, axis=0)
    cells.set_info(preferred_direction=curves.idxmax("heading").values)
    tuning = curves.std("heading") / curves.mean("heading")
    tuned = cells[:, tuning.values >= np.sort(tuning)[-12]]
    up = {"sort_by": "preferred_direction", "descending": True}  # as the headings below
    return {
        "cells": viz.Image(cells, **up),
        "12 cells": viz.Traces(tuned, color_by="preferred_direction", **up),
        "likeness": viz.Image(likeness, scale=True),
        "heading": viz.Traces(heading, unit="rad"),
    }


def demo():
    layout = ["cells", "12 cells", "likeness + heading"]
    viewer = viz.show(session(), center=670, span=40, layout=layout)
    viewer.set_scale("12 cells", gain=4)
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
