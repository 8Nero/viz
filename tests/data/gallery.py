"""Offline inputs for the pynaviz gallery. All times are in seconds."""

from pathlib import Path

import numpy as np
import pynapple as nap

from viz import Video

ROOT = Path(__file__).resolve().parent


def head_direction(*, include_video=True):
    session = ROOT / "head_direction" / "A5044-240404A_wake"
    # This NWB is small enough to detach both objects from the open HDF5 file.
    data = nap.load_file(session.with_suffix(".nwb"), lazy_loading=False)
    try:
        inputs = {"units": data["units"], "manifold": data["manifold"]}
    finally:
        data.close()
    units = inputs["units"]
    units["preferred_direction"] = units["peak"]  # viz knows an angle by its name
    units.drop_info("peak")
    if include_video:
        inputs["video"] = Video(session.with_name("seekable.mp4"), np.arange(3003) / 25)
    return inputs


def ibl(*, videos_only=False):
    """Use the same session clock for all three cameras, licks and trials."""
    folder = ROOT / "ibl"
    inputs = {
        label: Video(
            folder / f"_iblrig_{label}Camera.raw.mp4",
            np.load(folder / f"_ibl_{label}Camera.times.npy", mmap_mode="r"),
        )
        for label in ("left", "body", "right")
    }
    if not videos_only:
        inputs["licks"] = nap.Ts(t=np.load(folder / "licks.times.npy"))
        # Older prepared files also contain trial metadata. Read only the bounds.
        with np.load(folder / "trials.npz") as trials:
            inputs["trials"] = nap.IntervalSet(start=trials["start"], end=trials["end"])
    return inputs
