"""Presentation times and decode scheduling without a figure or a real movie."""

from concurrent.futures import Future
from threading import Event

import numpy as np
import pytest

from viz import Video
from viz.video import Decoder
from viz.viewer import frame_step


def test_video_uses_presentation_times_and_hides_outside_coverage(tmp_path):
    path = tmp_path / "movie.mp4"
    path.touch()  # Constructing a Video must not try to decode the file.
    movie = Video(path, t=[10, 10.03, 10.03, 10.1])
    assert [movie.index_at(t) for t in (9, 10, 10.02, 10.03, 10.1, 11)] == [
        None,
        0,
        0,
        2,
        3,
        None,
    ]
    for bad_times in ([], [[1]], [1, np.nan], [2, 1]):
        with pytest.raises(ValueError):
            Video(path, t=bad_times)


def test_steps_across_cameras(tmp_path):
    path = tmp_path / "movie.mp4"
    path.touch()
    slow, fast = Video(path, t=[0, 1, 2]), Video(path, t=[0.5, 1.5])
    # Every frame of either camera is a stop. The fast camera is hidden after 1.5 s.
    assert frame_step([slow, fast], 0.2, True) == 0.5 and frame_step([fast], 9, True) is None
    stops, t = [], 1.7
    while (t := frame_step([slow, fast], t, False)) is not None:
        stops.append(t)
    assert stops == [1.5, 1, 0.5, 0]
    # From the middle of a frame, the previous frame is the one before it.
    assert frame_step([slow], 1.7, False) == 0


def test_decoder_finishes_a_frame_before_starting_the_latest(monkeypatch, tmp_path):
    futures = {}

    class Reader:
        shape = (5, 2, 2, 3)
        colorspace = "rgb24"

        def __getitem__(self, index):
            futures[index] = Future()
            return futures[index]

        def shutdown(self, wait):
            pass

    monkeypatch.setattr("asyncvideo.AsyncVideoReader", lambda *args, **kwargs: Reader())
    path = tmp_path / "camera.mp4"
    path.touch()
    decoder = Decoder(Video(path, t=np.arange(5.0)))
    idle = Event()
    decoder.want(1)
    decoder.want(3)  # a newer cursor position must not supersede frame 1
    assert list(futures) == [1]
    assert decoder.take(idle, wait=False) is None
    futures[1].set_result(np.zeros((1, 2, 2, 3), dtype=np.uint8))
    index, pixels = decoder.take(idle, wait=False)
    assert index == 1 and pixels.shape == (2, 2, 3)
    assert list(futures) == [1, 3]  # the latest position starts as soon as 1 is taken
