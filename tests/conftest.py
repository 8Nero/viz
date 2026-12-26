"""Fixtures for the whole suite. `offscreen` configures rendercanvas before the first figure."""

import logging

import pytest


@pytest.fixture
def mp4_path(tmp_path):
    """An empty file. A Video only checks that its path exists until a frame is needed."""
    path = tmp_path / "camera.mp4"
    path.touch()
    return path


@pytest.fixture
def widgets(monkeypatch):
    """Record the real hit target of each widget by its label and by its role.

    The role is what follows ### in the label, such as "row3" for a row of a table.
    """
    from imgui_bundle import imgui

    widgets = {}

    def measure(method):
        def wrapped(label, *args):
            result = method(label, *args)
            # ImGui stops showing a widget label at ##. Keep the ID for bare icons.
            visible = label.partition("##")[0].replace("\u200b", "")
            _, _, role = label.partition("###")
            place = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            widgets[visible or label] = place
            if role:
                widgets[role] = place
            return result

        return wrapped

    for name in (
        "button",
        "invisible_button",
        "menu_item",
        "input_double",
        "input_text_with_hint",
    ):
        monkeypatch.setattr(imgui, name, measure(getattr(imgui, name)))
    return widgets


@pytest.fixture
def labels(monkeypatch):
    """The text and the place of every label beside an axis or a scale bar."""
    from viz.style import overlays

    labels, original = [], overlays._tick_label

    def record(draw, colors, text, x, y, *args, **options):
        labels.append((text, x, y))
        original(draw, colors, text, x, y, *args, **options)

    monkeypatch.setattr(overlays, "_tick_label", record)
    return labels


@pytest.fixture
def movie(monkeypatch, mp4_path):
    """Give every movie so many small frames. Return its path and the list of the decoded ones."""
    from tests._offscreen import FakeReader

    readers = []

    def make(count):
        readers.append(FakeReader((count, 12, 16, 3)))
        monkeypatch.setattr("asyncvideo.AsyncVideoReader", lambda *args, **kwargs: readers[-1])
        return mp4_path, readers[-1].requests

    yield make
    assert all(reader.closed for reader in readers)


@pytest.fixture
def rgb_camera(movie):
    """The path of a movie of three frames and the list of the decoded ones."""
    return movie(3)


@pytest.fixture
def wall(monkeypatch):
    """The time on the wall, which a test moves by hand."""
    wall = [1000.0]
    monkeypatch.setattr("viz.clock.perf_counter", lambda: wall[0])
    return wall


@pytest.fixture
def offscreen(monkeypatch, caplog):
    monkeypatch.setenv("RENDERCANVAS_FORCE_OFFSCREEN", "1")
    yield
    # Rendercanvas and viz catch draw and input exceptions. A successful data read
    # alone is no guarantee that the overlays were ever drawn.
    errors = [
        record.getMessage()
        for phase in ("setup", "call", "teardown")
        for record in caplog.get_records(phase)
        if record.name.partition(".")[0] in ("rendercanvas", "viz")
        and record.levelno >= logging.ERROR
    ]
    assert not errors, errors
