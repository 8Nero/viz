"""Decode where a mouse faces from its head-direction cells, awake and in REM sleep.

After the Pynapple tutorial https://pynapple.org/examples/tutorial_HD_dataset.html. The
recording is Mouse32-140822 of Peyrache et al. 2015, https://doi.org/10.1038/nn.3968, from
https://doi.org/10.48324/dandi.000056/0.261106.1949 (26 MB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from recordings import recording
from scipy.ndimage import gaussian_filter1d

import viz


def session():
    data = nap.load_file(recording("Mouse32-140822.nwb"), lazy_loading=False)
    epochs, sleep = data["epochs"], data["sleep_states_buzcode"]
    wake = epochs[epochs["lab_epoch"] == "wakeEp"]

    # The angle of the line from the blue to the red LED on the head, in the camera image. It
    # differs from where the nose points by a constant. Where the camera lost an LED it stays
    # NaN, so that no spike counts there.
    x, y = (data["red_led_position_pixels"].d - data["blue_led_position_pixels"].d).T
    heading = nap.Tsd(t=data["red_led_position_pixels"].t, d=np.arctan2(y, x) % (2 * np.pi))
    heading = heading.restrict(wake)

    # Learn how the cells fire in the first half of the wake epoch. Decode the second half,
    # which is a fair test, and REM sleep, where the mouse faces nowhere.
    middle = wake.start[0] + wake.tot_length() / 2
    first = nap.IntervalSet(wake.start[0], middle)
    second = nap.IntervalSet(middle, wake.end[0])
    units = data["units"]
    units = units[units["location"] == "Anterodorsal nucleus"]
    curves = nap.compute_tuning_curves(
        units,
        heading,
        bins=61,
        range=(0, 2 * np.pi),
        epochs=first,
        feature_names=["heading"],
    )
    # As in the tutorial, keep the 20 units that tell most about the heading.
    best = nap.compute_mutual_information(curves)["bits/sec"].nlargest(20).index.sort_values()
    curves, units = curves.sel(unit=best), units[best]
    curves.values = gaussian_filter1d(curves.values, sigma=3, axis=1, mode="wrap")
    rem = sleep[sleep["label"] == "REMstate"]
    _, posterior = nap.decode_bayes(curves, units, second.union(rem), bin_size=0.1)

    units["preferred_direction"] = curves.idxmax("heading").values
    direction = {"sort_by": "preferred_direction", "color_by": "preferred_direction"}
    return {
        "units": viz.Raster(units, scale=True, **direction),
        "decoded": viz.Image(posterior, unit="rad"),
        "heading": viz.Traces(heading, unit="rad"),
        "sleep": viz.Intervals(sleep, label_by="label"),
    }


def demo():
    layout = ["units", "decoded + heading", "sleep"]
    return viz.show(session(), center=10330, span=40, layout=layout, guides="bars")


if __name__ == "__main__":
    viewer = demo()
    viz.run()
