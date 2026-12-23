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


def lfp():
    """Archived 1,250 Hz EEG from A2929, with the XML channel groups."""
    traces = nap.load_binary_file(
        ROOT / "lfp" / "A2929-200711.eeg", n_channels=16, frequency=1250
    )
    traces.set_info(channel=np.arange(16), group=np.repeat([0, 1], [10, 6]))
    return {"lfp": traces}


def dlc():
    folder = ROOT / "dlc"
    pose = nap.load_file(folder / "skeleton.npz")
    # Keep the traces y-up. The original DLC image has its origin at the top left.
    pixels = pose.copy()
    y = pixels.columns.str.endswith("_y")
    pixels[:, y] = 480 - pixels.d[:, y]
    video = Video(
        folder / "seekable.mp4",
        pose.t,
        pose=pixels,
        connections=[
            ("snout", "leftear"),
            ("snout", "rightear"),
            ("leftear", "tailbase"),
            ("rightear", "tailbase"),
        ],
    )
    return {"skeleton": pose, "video": video}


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
