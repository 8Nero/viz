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

from tests._offscreen import FakeReader
from viz import Video
from viz.data.video import Decoder, _threaded


def test_video_uses_presentation_times_and_hides_outside_coverage(mp4_path):
    movie = Video(mp4_path, t=[10, 10.03, 10.03, 10.1])
    assert [movie.index_at(t) for t in (9, 10, 10.02, 10.03, 10.1, 11)] == [
        None,
        0,
        0,
        2,
        3,
        None,
    ]
    # The values of a Tsd, such as frame numbers, are no times.
    for times in nap.Ts([5, 6]), nap.Tsd([5, 6], [0, 1]):
        assert Video(mp4_path, t=times).t.tolist() == [5, 6]
    for bad_times in ([], [[1]], [1, np.nan], [2, 1]):
        with pytest.raises(ValueError):
            Video(mp4_path, t=bad_times)


def test_a_video_keeps_its_file_after_a_change_of_directory(mp4_path, tmp_path, monkeypatch):
    monkeypatch.chdir(mp4_path.parent)
    movie = Video(mp4_path.name, t=[0, 1])
    monkeypatch.chdir(tmp_path.parent)
    assert movie.path == mp4_path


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


def test_a_movie_of_rgb_pixels_is_right_or_refused(tmp_path):
    path = tmp_path / "movie.mov"
    picture = np.arange(16 * 32 * 3, dtype=np.uint8).reshape(16, 32, 3)
    with av.open(path, "w") as movie:
        stream = movie.add_stream("png", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 32, 16, "rgb24"
        for _ in range(3):
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        movie.mux(stream.encode())
    decoder = Decoder(Video(path, t=[0, 0.1, 0.2]))
    try:
        decoder.want(1)
        try:
            _, pixels, _ = decoder.take(Event(), wait=True)
        except ValueError as reason:
            assert "RGB" in str(reason)
        else:  # once asyncvideo can read them
            np.testing.assert_array_equal(pixels, picture)
    finally:
        decoder.close()


def test_a_movie_of_full_range_keeps_black_white_and_colors(tmp_path):
    path = tmp_path / "movie.mov"
    picture = np.zeros((32, 64, 3), dtype=np.uint8)
    picture[:, 16:32], picture[:, 32:48], picture[:, 48:] = 255, 8, (200, 60, 30)
    with av.open(path, "w") as movie:
        stream = movie.add_stream("mjpeg", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 32, "yuvj420p"
        for _ in range(3):
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        movie.mux(stream.encode())
    decoder = Decoder(Video(path, t=[0, 0.1, 0.2]))
    try:
        decoder.want(1)
        _, pixels, _ = decoder.take(Event(), wait=True)
        assert str(decoder.reader.colorspace) == "yuvj420p"
    finally:
        decoder.close()
    assert pixels.shape == (32, 64, 4) and (pixels[:, :, 3] == 255).all()
    for x in (8, 24, 40, 56):  # in the middle of each stripe
        np.testing.assert_allclose(pixels[16, x, :3], picture[16, x], atol=4)


def test_a_stream_without_a_decoder_does_not_stop_the_others(monkeypatch):
    streams = [SimpleNamespace(codec_context=codec) for codec in (SimpleNamespace(), None)]
    movie = SimpleNamespace(streams=SimpleNamespace(video=streams))
    monkeypatch.setattr("av.open", lambda path: movie)
    _threaded(lambda path: av.open(path), path="movie.mkv")
    assert streams[0].codec_context.thread_type == "AUTO"


def test_a_camera_steps_from_frame_to_frame(mp4_path):
    movie = Video(mp4_path, t=[0, 1, 2])
    assert [movie.step(t, True) for t in (-1, 0.2, 2, 9)] == [0, 1, None, None]
    # From the middle of a frame, the previous frame is the one before it.
    assert [movie.step(t, False) for t in (1.7, 1, 0, 9)] == [0, 0, None, 2]


def test_pose_requires_frame_alignment_and_named_pairs(mp4_path):
    pose = nap.TsdFrame(t=[1, 2], d=[[0, 1], [2, 3]], columns=["eye_x", "eye_y"])
    with pytest.raises(TypeError, match="TsdFrame"):
        Video(mp4_path, pose.t, pose=pose.d)
    for times in ([1], [1, 2.01]):
        with pytest.raises(ValueError, match="timestamps"):
            Video(mp4_path, times, pose=pose)
    for columns in (["x", "y"], ["a_x", "b_y"], ["eye_x", "eye_x"]):
        with pytest.raises(ValueError, match="column"):
            Video(mp4_path, pose.t, pose=nap.TsdFrame(t=pose.t, d=pose.d, columns=columns))
    with pytest.raises(ValueError, match="require"):
        Video(mp4_path, pose.t, connections=[("eye", "nose")])
    for edge in [("eye", "nose"), ("eye", "eye"), ("eye",)]:
        with pytest.raises(ValueError, match="pose parts|pair"):
            Video(mp4_path, pose.t, pose=pose, connections=[edge])


def test_playback_catches_up_to_the_requested_frame(mp4_path):
    decoder = Decoder(Video(mp4_path, t=[0, 1]))
    decoder.reader = FakeReader((2, 2, 2, 3))
    decoder.want(0)
    decoder.want(1)
    index, pixels, _ = decoder.take(Event(), wait=True)
    assert index == 1 and (pixels == 1).all()


def test_a_decode_that_never_ends_is_given_up_during_a_drag(monkeypatch, mp4_path):
    now = [0]
    monkeypatch.setattr("viz.data.video.monotonic", lambda: now[0])
    decoder = Decoder(Video(mp4_path, t=[0, 1, 2]))
    decoder.reader = reader = FakeReader((3, 2, 2, 3), instant=False)
    reader.shutdown = Mock()
    for index in range(3):
        now[0] = 14 * index
        decoder.want(index)
        assert decoder.take(Event(), wait=False) is None
    now[0] = 31
    with pytest.raises(TimeoutError, match="camera.mp4"):
        decoder.take(Event(), wait=False)
    reader.shutdown.assert_called_once_with(wait=False)  # the process may hang on
    assert decoder.reader is None  # so another try opens the movie again


def test_decoder_pairs_pose_with_completed_frame_before_starting_latest(monkeypatch, mp4_path):
    opened = []

    def open_reader(*args, **kwargs):
        opened.append(FakeReader((5, 2, 2, 3), instant=False))
        return opened[-1]

    monkeypatch.setattr("asyncvideo.AsyncVideoReader", open_reader)
    times = np.arange(5.0)
    pose = nap.TsdFrame(
        t=times, d=np.column_stack([times / 5, times / 4]), columns=["eye_x", "eye_y"]
    )
    decoder = Decoder(Video(mp4_path, t=times, pose=pose))
    idle = Event()
    decoder.want(1)
    decoder.want(3)  # a newer cursor position must not supersede frame 1
    requests, futures = decoder.reader.requests, decoder.reader.futures
    assert requests == [1]
    assert decoder.take(idle, wait=False) is None
    futures[1].set_result(np.zeros((1, 2, 2, 3), dtype=np.uint8))
    index, pixels, overlay = decoder.take(idle, wait=False)
    assert index == 1 and pixels.shape == (2, 2, 3)
    points, parts, lines = overlay
    np.testing.assert_allclose(points, [[0.2, 0.25]])
    assert list(parts) == [0] and not len(lines)
    assert requests == [1, 3]  # the latest position starts as soon as 1 is taken

    # A damaged frame matters only while it is the wanted one.
    decoder.want(2)
    futures[3].set_exception(RuntimeError("damaged"))
    assert decoder.take(idle, wait=False) is None and requests == [1, 3, 2]
    futures[2].set_exception(RuntimeError("damaged"))
    with pytest.raises(RuntimeError, match="damaged"):
        decoder.take(idle, wait=False)

    # Playback has always moved on when a frame fails, yet a damaged movie is reported.
    damaged = Future()
    damaged.set_exception(RuntimeError("damaged"))
    with monkeypatch.context() as patch:
        patch.setattr(FakeReader, "__getitem__", lambda *_: damaged)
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
    assert len(opened) == 2 and decoder.take(idle, wait=False) is None

    decoder = Decoder(Video(mp4_path, t=times[:4]))
    for _ in range(2):
        with pytest.raises(ValueError, match="5 frames but 4 timestamps"):
            decoder.want(0)
    assert len(opened) == 3  # another try would fail the same way

    # A file that was away can come back.
    decoder = Decoder(Video(mp4_path, t=times))
    original = vr_async._reader_process
    with monkeypatch.context() as patch:
        patch.setattr("asyncvideo.AsyncVideoReader", Mock(side_effect=FileNotFoundError))
        with pytest.raises(FileNotFoundError):
            decoder.want(0)
        assert vr_async._reader_process is original
    decoder.want(0)
    assert len(opened) == 4
