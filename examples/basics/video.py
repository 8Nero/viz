"""Show a movie with the points that were tracked on it."""

from pathlib import Path
from tempfile import mkdtemp

import av
import numpy as np
import pynapple as nap
from tour import play

import viz

WIDTH, HEIGHT = 320, 240


def session():
    """Film a dark blob that walks around in a circle, and know where its ends are."""
    t = np.arange(0, 20, 1 / 30)
    angle = 0.6 * t
    middle = np.column_stack((160 + 80 * np.cos(angle), 120 + 60 * np.sin(angle)))
    ahead = np.column_stack((-np.sin(angle), np.cos(angle)))
    path = Path(mkdtemp()) / "arena.mp4"
    grid = np.stack(np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT)), axis=-1)
    with av.open(path, "w") as movie:
        stream = movie.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for place, way in zip(middle, ahead):
            away = grid - place
            along, across = away @ way, away @ (-way[1], way[0])
            gray = 200 - 160 * ((along / 26) ** 2 + (across / 12) ** 2 < 1)
            picture = np.repeat(gray[..., None], 3, axis=2).astype(np.uint8)
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(picture)))
        movie.mux(stream.encode(None))

    # One row per frame, in pixels from the top left.
    pose = nap.TsdFrame(
        t=t,
        d=np.column_stack((middle + 22 * ahead, middle - 22 * ahead)),
        columns=["nose_x", "nose_y", "tail_x", "tail_y"],
    )
    return {
        "camera": viz.Video(path, t, pose=pose, connections=[("nose", "tail")]),
        "pose": viz.Traces(pose, unit="px"),
    }


def demo():
    return viz.show(session(), center=6, span=8)


def steps(viewer):
    viewer.play()
    yield
    viewer.pause()
    viewer.show_pose("camera", links=False)
    yield
    viewer.show_pose("camera")
    viewer.set_color("camera", {"nose": "deepskyblue"})
    yield
    viewer.set_marks("camera", brightness=0.6, contrast=1.3)
    yield
    viewer.maximize("camera")
    yield
    viewer.maximize()
    yield


if __name__ == "__main__":
    viewer = demo()
    play(steps(viewer))
    viz.run()
