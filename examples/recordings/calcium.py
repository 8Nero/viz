"""Watch the compass in the brain of a fly turn with it, in the images of the microscope.

The recording is fly 25 of Basnak et al., https://doi.org/10.1101/2021.12.17.473253, from
https://doi.org/10.48324/dandi.000289/0.240801.1040 (220 MB of 8.7 GB, CC BY 4.0). The heading
is decoded as in https://pynapple.org/examples/tutorial_calcium_imaging.html.
"""

import numpy as np
import pynapple as nap
from download import fly_25

import viz

FILM = nap.IntervalSet(65, 125)


def session():
    data = fly_25()
    bridge, heading = data["bridge"], data["heading"]

    # Learn how bright each part of the bridge is for each heading, outside the movie. Decode
    # the movie, which is a fair test: the heading whose pattern is most like the present one.
    curves = nap.compute_tuning_curves(
        bridge,
        heading,
        bins=24,
        range=(0, 2 * np.pi),
        epochs=heading.time_support.set_diff(FILM),
        feature_names=["heading"],
    )
    decoded, distance = nap.decode_template(
        curves, bridge.bin_average(0.2), FILM, bin_size=0.2, metric="correlation"
    )
    likeness = nap.TsdFrame(t=distance.t, d=1 - distance.d, columns=distance.columns)

    error = decoded.d - decoded.value_from(heading).d
    error = np.degrees(abs((error + np.pi) % (2 * np.pi) - np.pi))
    print(f"Median error {np.median(error):.0f}°")
    return {
        "microscope": viz.Video(data["movie"], data["frames"].t),
        "bridge": viz.Image(bridge),
        "likeness": viz.Image(likeness, scale=True),
        "heading": viz.Traces(heading, unit="rad"),
    }


def demo():
    layout = [4, "microscope", 3, "bridge", 3, "likeness + heading"]
    viewer = viz.show(session(), center=82, span=30, layout=layout)
    viewer.set_color("bridge", cmap="viridis", limits=(0, 3))
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
