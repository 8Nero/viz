"""The standalone selector needs only an ImGui context to exercise its gestures."""

import numpy as np
import pytest
from imgui_bundle import imgui

from examples import probe_selector as probe


def test_depth_selection_uses_physical_rows_and_separate_shanks():
    sample = probe.sample({0, 3}, 14, 75, 2, "Right")
    np.testing.assert_array_equal(probe.CHANNEL[sample], [3, 7, 11, 291, 295, 299])
    assert probe.sample(range(4), 0, 9999, 1, "Both").sum() == 384
    assert not probe.sample({2}, 706, 900, 1, "Left").any()


@pytest.fixture
def picker(offscreen, widgets):
    previous = imgui.get_current_context()
    ctx = imgui.create_context()
    imgui.set_current_context(ctx)
    io = imgui.get_io()
    io.set_ini_filename(None)
    io.display_size = probe.SIZE
    io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
    selector = probe.Selector()
    selector.load_fonts()
    selector.style()

    def draw():
        imgui.new_frame()
        selector.draw()
        imgui.render()

    def point(target):
        if isinstance(target, str):
            a, b = widgets[target]
            return (a.x + b.x) / 2, (a.y + b.y) / 2
        xs, ys, _ = selector.positions
        return xs[target], ys[target]

    def click(target, end=None, key=None):
        io.add_mouse_pos_event(*point(target))
        if key:
            io.add_key_event(key, True)
        draw()
        io.add_mouse_button_event(0, True)
        draw()
        if end is not None:
            io.add_mouse_pos_event(*point(end))
            draw()
        io.add_mouse_button_event(0, False)
        draw()
        if key:
            io.add_key_event(key, False)
        draw()

    try:
        draw()
        draw()
        yield selector, click, draw
    finally:
        imgui.destroy_context(ctx)
        if previous is not None:
            imgui.set_current_context(previous)


def test_site_click_drag_and_zoom(picker):
    selector, click, draw = picker
    click(328, key=imgui.Key.mod_alt)
    np.testing.assert_array_equal(np.flatnonzero(selector.selected), [328])
    click(328)
    assert not selector.selected.any()
    click(4, 9)
    np.testing.assert_array_equal(np.flatnonzero(selector.selected), np.arange(4, 10))
    click(101, 98, imgui.Key.mod_shift)
    # macOS reserves Control-click for the secondary mouse button.
    modifier = (
        imgui.Key.mod_super
        if imgui.get_io().config_mac_osx_behaviors
        else imgui.Key.mod_ctrl
    )
    click(4, 7, modifier)
    np.testing.assert_array_equal(
        np.flatnonzero(selector.selected), [8, 9, 98, 99, 100, 101]
    )
    imgui.get_io().add_mouse_wheel_event(0, 2)
    draw()
    assert selector.hover == 7
    assert np.ptp(selector.bounds) < np.ptp(probe.FIT)
    click("Full probe")
    assert selector.bounds == probe.FULL
    click("Fit recorded")
    assert selector.bounds == probe.FIT


def test_range_shank_preview_and_compact_layout(picker):
    selector, click, draw = picker
    click("Clear")
    for label in ("S0", "S1", "S2", "4", "Left"):
        click(label)
    assert not selector.selected.any()
    click("Select 2")
    np.testing.assert_array_equal(np.flatnonzero(selector.selected), [324, 332])
    click("##trace324")
    assert selector.selected.sum() == 1 and selector.selected[332]
    click("S3  ·  1")
    assert selector.selected.sum() == 96
    click("Invert")
    assert selector.selected.sum() == 288
    imgui.get_io().display_size = (360, 620)
    draw()
    click("Controls")
    click("Remove")
    click("Add")
    click("Map")
    assert selector.selected.sum() == 290 and selector.positions is not None
    click("Reset")
    assert selector.selected.sum() == 48


def test_copy_uses_selected_columns_only(picker, monkeypatch):
    selector, click, _ = picker
    copied = []
    monkeypatch.setattr(imgui, "set_clipboard_text", copied.append)
    for label in ("Full range", "16", "Right", "Select 12", "Copy IDs"):
        click(label)
    assert copied == [", ".join(map(str, range(1, 384, 32)))]
    assert selector.selected.sum() == 12
