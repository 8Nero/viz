"""See the activity of head-direction cells run around a ring, awake and in REM sleep.

After Chaudhuri et al. 2019, https://doi.org/10.1038/s41593-019-0460-x. The recording is
Mouse32-140822 of Peyrache et al. 2015, https://doi.org/10.1038/nn.3968, from
https://doi.org/10.48324/dandi.000056/0.261106.1949 (26 MB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from recordings import recording

import viz


def session():
    data = nap.load_file(recording("Mouse32-140822.nwb"), lazy_loading=False)
    epochs, sleep = data["epochs"], data["sleep_states_buzcode"]
    wake = epochs[epochs["lab_epoch"] == "wakeEp"]
    units = data["units"]
    units = units[units["location"] == "Anterodorsal nucleus"]

    # The rates of 49 units are a point in 49 dimensions. Show it on the three axes along which
    # it varies most while the mouse explores. The square root keeps the busiest units from
    # hiding the others.
    rates = np.sqrt(units.count(0.1).smooth(0.2))
    awake = rates.restrict(wake).d
    mean = awake.mean(axis=0)
    axes = np.linalg.svd(awake - mean, full_matrices=False).Vh[:3]
    # Either sign of an axis is right. Fix it, so that the angle below shows the same side.
    axes *= np.sign(axes[range(3), abs(axes).argmax(axis=1)])[:, None]
    names = ["PC1", "PC2", "PC3"]
    activity = nap.TsdFrame(t=rates.t, d=(rates.d - mean) @ axes.T, columns=names)

    # The angle of the line between two LEDs on the head, as in head_direction.py. The axes know
    # nothing of it. It colors the path, and it orders the 20 units that tell most about it.
    x, y = (data["red_led_position_pixels"].d - data["blue_led_position_pixels"].d).T
    heading = nap.Tsd(t=data["red_led_position_pixels"].t, d=np.arctan2(y, x) % (2 * np.pi))
    curves = nap.compute_tuning_curves(
        units, heading, bins=61, range=(0, 2 * np.pi), epochs=wake, feature_names=["heading"]
    )
    units["preferred_direction"] = curves.idxmax("heading").values
    best = nap.compute_mutual_information(curves)["bits/sec"].nlargest(20).index.sort_values()
    direction = {"sort_by": "preferred_direction", "color_by": "preferred_direction"}
    return {
        "activity": viz.Path(
            activity, *names, reference=wake, color_by="heading", angle=(120, 20)
        ),
        "heading": viz.Traces(heading, unit="rad", color_by="value"),
        "units": viz.Raster(units[best], **direction),
        "sleep": viz.Intervals(sleep, label_by="label"),
    }


def demo():
    layout = [(4, "activity", 5, ["heading", 2, "units", "sleep"])]
    return viz.show(session(), center=10624, span=100, layout=layout, guides="bars")


if __name__ == "__main__":
    viewer = demo()
    viz.run()
