"""See where grid cells fire in a square arena, and which of them tell most about the place.

After two Pynapple tutorials, https://pynapple.org/examples/tutorial_pynapple_dandi.html and
https://pynapple.org/examples/tutorial_null_distributions.html. The recording is 10884-03080402
of Sargolini et al. 2006, https://doi.org/10.1126/science.1125572, from
https://doi.org/10.48324/dandi.000582/0.251111.2151 (16 MB, CC BY 4.0).
"""

import numpy as np
import pynapple as nap
from recordings import recording

import viz


def session():
    data = nap.load_file(recording("10884-03080402.nwb"), lazy_loading=False)
    units, position = data["units"], data["SpatialSeriesLED1"]  # stored in cm

    def information(units):
        """What a spike tells about the place, in squares of 5 cm."""
        curves = nap.compute_tuning_curves(units, position, bins=20, range=[(-50, 50)] * 2)
        return nap.compute_mutual_information(curves)["bits/spike"].to_numpy()

    # Few spikes in many squares look informative by chance alone. Shift the spikes against the
    # path to measure how much, and count only what is above.
    np.random.seed(0)  # Pynapple draws the shifts from NumPy's global generator
    shifted = [nap.shift_timestamps(units, min_shift=20.0, mode="wrap") for _ in range(100)]
    chance = np.mean([information(spikes) for spikes in shifted], axis=0)
    units["bits_above_chance"] = information(units) - chance

    rank = {"sort_by": "bits_above_chance", "descending": True}
    return {
        "position": viz.Path(
            position, "x", "y", unit="cm", trail=10, reference=position.time_support
        ),
        "units": viz.Raster(units, color_by="unit_name", **rank),
    }


def demo():
    # A window over the whole session puts every spike of a selected unit on the path.
    return viz.show(session(), center=300, span=600, guides="bars")


if __name__ == "__main__":
    viewer = demo()
    viz.run()
