"""Watch a mouse with the body parts that DeepLabCut tracked, and the path of its snout.

After the pynaviz example https://pynapple-org.github.io/pynaviz/examples.html. The movie is from
DeepLabCut, Mathis et al. 2018, https://doi.org/10.1038/s41593-018-0209-y, whose repository is under
LGPL 3.0. Its tracking is from the repository of pynaviz, which is under GPL 3.0 (2.4 MB in all).
"""

import h5py
import numpy as np
import pynapple as nap
from recordings import recording

import viz

TRACKING = "m3v1mp4DLC_Resnet50_openfieldOct30shuffle1_snapshot_best-70.h5"
PARTS = "snout", "leftear", "rightear", "tailbase"
LINKS = [
    ("snout", "leftear"),
    ("snout", "rightear"),
    ("leftear", "tailbase"),
    ("rightear", "tailbase"),
]
HEIGHT = 480  # pixels


def session():
    # One row per frame with x, y and likelihood of each part. pandas.read_hdf reads the same
    # table, with the names of the parts, once PyTables is installed.
    with h5py.File(recording(TRACKING)) as file:
        table = file["df_with_missing/table"]["values_block_0"].reshape(-1, len(PARTS), 3)
    t = np.arange(len(table)) / 30  # 30 frames per second

    # NaN hides a point and its links. DeepLabCut too leaves out what is less likely than 0.6.
    x, y, likelihood = np.moveaxis(table, 2, 0)
    x, y = (np.where(likelihood < 0.6, np.nan, values) for values in (x, y))

    # Pixels of a movie count downwards. The path and the traces go up.
    columns = [f"{part}_{axis}" for part in PARTS for axis in "xy"]
    pixels, pose = (
        nap.TsdFrame(t=t, d=np.stack((x, up), axis=2).reshape(len(t), -1), columns=columns)
        for up in (y, HEIGHT - y)
    )
    video = viz.Video(recording("m3v1mp4.mp4"), t, pose=pixels, connections=LINKS)
    snout = {"x": "snout_x", "y": "snout_y"}
    return {
        "video": video,
        "snout": viz.Path(pose, **snout, unit="px", trail=5, reference=pose.time_support),
        "pose": viz.Traces(pose, unit="px", scale="independent"),
    }


def demo():
    return viz.show(session(), center=41, span=10)


if __name__ == "__main__":
    viewer = demo()
    viz.run()
