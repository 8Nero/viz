"""Configure rendercanvas before any test opens the first fastplotlib figure."""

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
    """Record the real hit target of each widget by label, whatever the font or layout."""
    from imgui_bundle import imgui

    widgets = {}

    def measure(name, method):
        def wrapped(label, *args):
            result = method(label, *args)
            if name == "begin_combo" and result:
                return result  # Already inside the list, away from the combo's frame.
            # ImGui stops showing a widget label at ##. Keep the ID for bare icons.
            visible = label.partition("##")[0].replace("\u200b", "")
            if name == "selectable":
                visible = visible.lstrip()  # space reserved for the colormap preview
            widgets[visible or label] = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            return result

        return wrapped

    for name in (
        "button",
        "invisible_button",
        "menu_item",
        "begin_menu",
        "begin_combo",
        "selectable",
        "tree_node",
        "checkbox",
        "color_button",
        "input_double",
        "input_text_with_hint",
    ):
        monkeypatch.setattr(imgui, name, measure(name, getattr(imgui, name)))
    return widgets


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
