"""Open a session of a NeuroBlueprint project by its numbers."""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pynapple as nap

import viz


def project():
    """Save a small project, as your pipeline would."""
    root = Path(mkdtemp()) / "my_project"
    t = np.arange(0, 60, 0.02)
    rng = np.random.default_rng(0)
    for day in 1, 2:
        session = root / f"derivatives/sub-023/ses-{day:02}_date-2026101{day}"
        name = f"sub-023_ses-{day:02}"
        (session / "behav").mkdir(parents=True)
        (session / "ephys").mkdir()
        speed = nap.Tsd(t=t, d=10 + 8 * np.sin(day * t / 3))
        speed.save(session / f"behav/{name}_data-speed.npz")
        units = nap.TsGroup(
            {i: nap.Ts(t=np.sort(rng.uniform(0, 60, 200))) for i in range(12)},
            metadata={"region": ["CA1"] * 7 + ["CA3"] * 5},
        )
        units.save(session / f"ephys/{name}_probe-A_data-units.npz")
    return root


def demo():
    root = project()
    print(f"viz 23 2 --project {root}  # does the same in a terminal")
    print("sessions:", *viz.load_subject(root, 23))
    data = viz.load_session(root, 23, 2)
    print("inputs:", *data)
    data["probe-A_units"] = viz.Raster(data["probe-A_units"], color_by="region")
    return viz.show(data)


if __name__ == "__main__":
    viewer = demo()
    viz.run()
