"""Presentation times, decode scheduling and decoder threads, without a figure."""

from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pynapple as nap
import pytest
from asyncvideo import vr_async

from viz import Video
from viz.video import Decoder, _threaded, frame_step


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


def _note_threads(**kwargs):
    """Stand in for asyncvideo's reader process, and leave a note beside the movie."""
    from asyncvideo import VideoHandler, _vr_process

    with VideoHandler(kwargs["path"]) as movie:
        threads = movie.stream.codec_context.thread_type.name
    Path(kwargs["path"]).with_suffix(".txt").write_text(threads)
    _vr_process._reader_process(**kwargs)


def test_movies_decode_on_several_cores(monkeypatch, tmp_path):
    path = tmp_path / "movie.mp4"
    with av.open(path, "w") as movie:
        stream = movie.add_stream("mpeg4", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 32, 16, "yuv420p"
        for level in (50, 100, 150):
            picture = np.full((16, 32, 3), level, dtype=np.uint8)
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        movie.mux(stream.encode())
    # viz wraps this private name. If a new asyncvideo drops it, decoding is slow again.
    monkeypatch.setattr("asyncvideo.vr_async._reader_process", _note_threads)
    decoder = Decoder(Video(path, t=[0, 0.1, 0.2]))
    try:
        decoder.want(2)
        assert vr_async._reader_process is _note_threads
        index, planes, _ = decoder.take(Event(), wait=True)
    finally:
        decoder.close()
    assert index == 2 and planes[0].shape == (16, 32)
    assert path.with_suffix(".txt").read_text() == "AUTO"


def test_a_stream_without_a_decoder_does_not_stop_the_others(monkeypatch):
    streams = [SimpleNamespace(codec_context=codec) for codec in (SimpleNamespace(), None)]
    movie = SimpleNamespace(streams=SimpleNamespace(video=streams))
    monkeypatch.setattr("av.open", lambda path: movie)
    _threaded(lambda path: av.open(path), path="movie.mkv")
    assert streams[0].codec_context.thread_type == "AUTO"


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


def test_pose_requires_frame_alignment_and_named_pairs(tmp_path):
    path = tmp_path / "movie.mp4"
    path.touch()
    pose = nap.TsdFrame(t=[1, 2], d=[[0, 1], [2, 3]], columns=["eye_x", "eye_y"])
    with pytest.raises(TypeError, match="TsdFrame"):
        Video(path, pose.t, pose=pose.d)
    for times in ([1], [1, 2.01]):
        with pytest.raises(ValueError, match="timestamps"):
            Video(path, times, pose=pose)
    for columns in (["x", "y"], ["a_x", "b_y"], ["eye_x", "eye_x"]):
        with pytest.raises(ValueError, match="column"):
            Video(path, pose.t, pose=nap.TsdFrame(t=pose.t, d=pose.d, columns=columns))
    with pytest.raises(ValueError, match="require"):
        Video(path, pose.t, connections=[("eye", "nose")])
    for edge in [("eye", "nose"), ("eye", "eye"), ("eye",)]:
        with pytest.raises(ValueError, match="pose parts|pair"):
            Video(path, pose.t, pose=pose, connections=[edge])


def test_playback_catches_up_to_the_requested_frame(tmp_path):
    class Reader:
        colorspace = "rgb24"

        def __getitem__(self, index):
            frame = Future()
            frame.set_result(np.full((1, 2, 2, 3), index, dtype=np.uint8))
            return frame

    path = tmp_path / "camera.mp4"
    path.touch()
    decoder = Decoder(Video(path, t=[0, 1]))
    decoder.reader = Reader()
    decoder.want(0)
    decoder.want(1)
    index, pixels, _ = decoder.take(Event(), wait=True)
    assert index == 1 and (pixels == 1).all()


def test_decoder_pairs_pose_with_completed_frame_before_starting_latest(monkeypatch, tmp_path):
    futures = {}

    class Reader:
        shape = (5, 2, 2, 3)
        colorspace = "rgb24"

        def __getitem__(self, index):
            futures[index] = Future()
            return futures[index]

        def shutdown(self, wait):
            pass

    opened = 0

    def open_reader(*args, **kwargs):
        nonlocal opened
        opened += 1
        return Reader()

    monkeypatch.setattr("asyncvideo.AsyncVideoReader", open_reader)
    path = tmp_path / "camera.mp4"
    path.touch()
    times = np.arange(5.0)
    pose = nap.TsdFrame(
        t=times, d=np.column_stack([times / 5, times / 4]), columns=["eye_x", "eye_y"]
    )
    decoder = Decoder(Video(path, t=times, pose=pose))
    idle = Event()
    decoder.want(1)
    decoder.want(3)  # a newer cursor position must not supersede frame 1
    assert list(futures) == [1]
    assert decoder.take(idle, wait=False) is None
    futures[1].set_result(np.zeros((1, 2, 2, 3), dtype=np.uint8))
    index, pixels, overlay = decoder.take(idle, wait=False)
    assert index == 1 and pixels.shape == (2, 2, 3)
    points, lines = overlay
    np.testing.assert_allclose(points, [[0.2, 0.25]])
    assert not len(lines)
    assert list(futures) == [1, 3]  # the latest position starts as soon as 1 is taken

    # A damaged frame matters only while it is the wanted one.
    decoder.want(2)
    futures[3].set_exception(RuntimeError("damaged"))
    assert decoder.take(idle, wait=False) is None and list(futures) == [1, 3, 2]
    futures[2].set_exception(RuntimeError("damaged"))
    with pytest.raises(RuntimeError, match="damaged"):
        decoder.take(idle, wait=False)

    # Playback has always moved on when a frame fails, yet a damaged movie is reported.
    damaged = Future()
    damaged.set_exception(RuntimeError("damaged"))
    with monkeypatch.context() as patch:
        patch.setattr(Reader, "__getitem__", lambda *_: damaged)
        decoder.want(0)
        decoder.want(1)
        with pytest.raises(RuntimeError, match="damaged"):
            decoder.take(idle, wait=True)

    # asyncvideo never answers once its process has ended. The next try starts another.
    decoder.reader._worker = SimpleNamespace(is_alive=lambda: False)
    decoder.want(4)
    with pytest.raises(RuntimeError, match="camera.mp4 has ended"):
        decoder.take(idle, wait=True)
    decoder.want(4)
    assert opened == 2 and decoder.take(idle, wait=False) is None

    decoder = Decoder(Video(path, t=times[:4]))
    for _ in range(2):
        with pytest.raises(ValueError, match="5 frames but 4 timestamps"):
            decoder.want(0)
    assert opened == 3  # another try would fail the same way

    # A file that was away can come back.
    decoder = Decoder(Video(path, t=times))
    original = vr_async._reader_process
    with monkeypatch.context() as patch:
        patch.setattr("asyncvideo.AsyncVideoReader", Mock(side_effect=FileNotFoundError))
        with pytest.raises(FileNotFoundError):
            decoder.want(0)
        assert vr_async._reader_process is original
    decoder.want(0)
    assert opened == 4
