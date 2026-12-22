"""Interactions with user-supplied names and the current panel's controls."""

from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

import viz
from tests._offscreen import click, drag, draw, log_reads, menu, point, send, sliders

pytestmark = pytest.mark.usefixtures("offscreen")


def search(viewer, widgets, query):
    click(viewer, widgets["##filter"])
    for char in query:
        send(viewer, "char", data=char)
    widgets.clear()
    draw(viewer)


def move_panel(viewer, widgets, view, x, y, *, cancel=False):
    left, top, width, height = view.subplot.viewport.rect
    point(viewer, left + width / 2, top + height / 2)
    a, b = widgets[icons.ICON_FA_GRIP_VERTICAL]
    start = {"x": (a.x + b.x) / 2, "y": (a.y + b.y) / 2}
    point(viewer, **start)
    send(viewer, "pointer_down", **start, button=1, buttons=(1,))
    assert viewer.controls._moving is view
    order = viewer.layout.order.copy()
    send(viewer, "pointer_move", x=x, y=y, button=0, buttons=(1,))
    assert viewer.layout.order == order
    if cancel:
        send(viewer, "key_down", key="Escape")
        send(viewer, "key_up", key="Escape")
    send(viewer, "pointer_up", x=x, y=y, button=1, buttons=())
    draw(viewer)
    assert viewer.controls._moving is None


def test_grip_inserts_without_seeking_or_moving_hidden_panels(widgets):
    objects = {name: nap.Tsd(t=[0, 1, 2], d=[1, 2, 1]) for name in "abcd"}
    objects["epochs"] = nap.IntervalSet(0.25, 1.5)
    v = viz.show(objects, center=1, span=2)
    try:
        v.hide("b")
        draw(v)
        a, b, c, d, epochs = v.panels
        window, reads = v.window, log_reads(v)
        move_panel(v, widgets, a, 200, 735, cancel=True)
        assert v.time_panels == [a, c, d]
        move_panel(v, widgets, a, 200, 735)
        assert v.time_panels == [c, d, a] and v.layout.order[1] is b
        assert c.shade.visible and a.shade is None and not epochs.visible
        move_panel(v, widgets, a, 250, 40)
        assert v.time_panels == [a, c, d] and a.shade.visible
        assert v.window == window and not reads
    finally:
        v.close()


def test_grip_center_adds_one_layer_and_keeps_both_panels(widgets):
    a = nap.Tsd(t=[0, 1, 2], d=[1, 2, 1])
    b = nap.Tsd(t=[0, 1, 2], d=[0, 1, 3])
    v = viz.show({"a": a, "b": b}, center=1, span=2, units={"a": "V"})
    try:
        draw(v)
        source, dest = v.time_panels
        window, reads = v.window, log_reads(v)
        move_panel(v, widgets, source, 500, 580, cancel=True)
        assert "a" not in dest.layers
        move_panel(v, widgets, source, 500, 580)
        layer = dest.layers["a"]
        assert layer.data is source.primary.data and dest.unit == "V"
        move_panel(v, widgets, source, 500, 580)
        assert dest.layers["a"] is layer
        v.set_layer_visible("b", "a", False)
        move_panel(v, widgets, source, 500, 580)
        assert layer.enabled and v.time_panels == [source, dest]
        assert v.window == window and not reads
    finally:
        v.close()


def test_center_drop_checks_units_and_pins_automatic_bands(widgets):
    data = {
        "a": nap.Tsd(t=[0, 2], d=[2, 3]),
        "b": nap.Tsd(t=[0, 2], d=[4, 6]),
        "trials": nap.IntervalSet(0.2, 1.3),
    }
    v = viz.show(data, center=1, span=2, units={"a": "V", "b": "Hz"})
    try:
        v.show("trials")
        draw(v)
        a, b, trials = v.time_panels
        _, y, _, h = b.subplot.viewport.rect
        move_panel(v, widgets, a, 300, y + 0.6 * h)
        assert "a" not in b.layers and v.time_panels == [a, b, trials]
        move_panel(v, widgets, trials, 300, y + 0.5 * h)
        assert "trials" not in a.layers and not b.layers["trials"].automatic
        assert trials.visible and b.layers["trials"].data is trials.primary.data
    finally:
        v.close()


def test_single_trace_menu_only_offers_usable_controls(widgets):
    trace = nap.Tsd(t=[0, 1, 2], d=[0, 1, 2])
    objects = {"voltage": trace, "rate": trace, "trials": nap.IntervalSet(0.2, 0.8)}
    v = viz.show(objects, center=1, span=2, units={"voltage": "V", "rate": "Hz"})
    try:
        draw(v)
        sliders(v, widgets, "Layers")
        assert "Scale" in widgets and "Scale    Shared" not in widgets
        assert "Add layer" not in widgets  # rate is incompatible and trials already present
        assert "trials categories" not in widgets
        menu(v, widgets, "trials colors", "Field", "Duration")
        assert v.views["trials"].interval_colors.limits == pytest.approx((0.6, 0.6))
    finally:
        v.close()


def test_grip_reorders_tiles_and_moves_the_row_as_one(widgets):
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 100], [2, 102], [3, 101]])
    v = viz.show(dict.fromkeys("abc", frame), center=1, span=2)
    try:
        a, b, c = v.panels
        for p in (a, b):
            v.set_state_space(p.name, 0, 1)
        draw(v)
        position = a.subplot.camera.local.position.copy()
        window, reads = v.window, log_reads(v)
        move_panel(v, widgets, a, 1200, 110)
        assert v.tiles == [b, a]
        move_panel(v, widgets, a, 420, 730)
        assert v.spatial_below and c.subplot.frame.rect[1] == 0 and v.tiles == [b, a]
        move_panel(v, widgets, b, 500, 20)
        assert not v.spatial_below and v.tiles == [b, a]
        move_panel(v, widgets, c, 200, 30)
        assert v.spatial_below and c.subplot.frame.rect[1] == 0
        sliders(v, widgets, "Layout", "Spatial views above")
        assert not v.spatial_below and v.tiles == [b, a]
        np.testing.assert_allclose(a.subplot.camera.local.position, position)
        assert v.window == window and not reads
    finally:
        v.close()


def test_resize_reorder_and_maximize_keep_time_and_hidden_views(widgets):
    objects = {
        "a": nap.Tsd(t=[0, 1, 2], d=[1, 2, 1]),
        "b": nap.Tsd(t=[0, 1, 2], d=[4, 1, 3]),
        "hidden": nap.Ts(t=[0, 2]),
        "trials": nap.IntervalSet(0.5, 1.5),
    }
    v = viz.show(objects, center=1, span=2)
    try:
        v.hide("hidden")
        draw(v)
        a, b, hidden, trials = v.panels
        window, loaded = v.window, a.primary.data
        reads = log_reads(v)
        original = b.subplot.frame.rect[1]
        for cancel in (True, False):
            point(v, 200, original)
            send(v, "pointer_down", x=200, y=original, button=1, buttons=(1,))
            send(v, "pointer_move", x=400, y=original + 80, button=0, buttons=(1,))
            assert b.subplot.frame.rect[1] == pytest.approx(original + 80)
            if cancel:
                send(v, "key_down", key="Escape")
                send(v, "key_up", key="Escape")
                assert b.subplot.frame.rect[1] == pytest.approx(original)
            send(v, "pointer_up", x=400, y=original + 80, button=1, buttons=())

        sliders(v, widgets, "Layout", "Move down")
        assert v.time_panels == [b, a] and a.subplot.frame.rect[3] == pytest.approx(
            original + 80
        )
        assert b.shade.visible and a.shade is None
        point(v, 250, original + 70)
        menu(v, widgets, icons.ICON_FA_EXPAND)
        assert v.time_panels == [a] and a.shade is None
        assert "trials" in b.layers and not hidden.visible and not trials.visible
        point(v)
        menu(v, widgets, icons.ICON_FA_COMPRESS)
        assert v.time_panels == [b, a] and b.shade.visible and not hidden.visible
        sliders(v, widgets, "Layout", "Reset layout")
        assert v.time_panels == [a, b] and a.shade.visible and not trials.visible
        assert b.subplot.frame.rect[1] == pytest.approx(original)
        assert v.window == window and a.primary.data is loaded and not reads
    finally:
        v.close()


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_lock_holds_fit_across_large_peaks_but_allows_gain(mode):
    data = nap.TsdFrame(t=[0, 1, 2, 3], d=[[1, 0], [2, 4], [100, 400], [200, 800]])
    v = viz.show({"signal": data}, center=0.5, span=1)
    try:
        v.set_scale("signal", mode, locked=True)
        draw(v)
        panel = v.panels[0]

        def ranges():
            return [(panel.scale.row(i).center, panel.scale.row(i).span) for i in (0, 1)]

        opening = ranges()
        spacing = panel.scale.row(0).spacing
        v.seek(2.5)
        draw(v)
        assert ranges() == opening
        panel.amplitude(1)
        assert ranges() == opening and panel.scale.row(0).spacing == spacing / 2
        v.set_scale("signal", mode, locked=False)
        assert all(after[1] > before[1] for after, before in zip(ranges(), opening))
    finally:
        v.close()


def test_a_locked_stack_keeps_its_ranges_when_columns_change():
    loud = np.r_[np.ones(10), np.full(10, 10)] * (-1) ** np.arange(20)
    data = nap.TsdFrame(t=np.arange(20), d=loud[:, None] * [1, 2, 3], columns=list("abc"))
    v = viz.show({"signal": data}, center=4, span=6)
    try:
        v.set_scale("signal", "independent", locked=True)
        v.set_columns("signal", ["b", "c"])
        draw(v)
        panel = v.panels[0]
        v.seek(15)
        v.set_columns("signal", ["a", "b"])
        draw(v)
        # Column b keeps its range. Column a is new, so it fits once and then holds.
        assert panel.scale.locked
        assert [row.span for row in panel.scale._rows] == pytest.approx([22, 4.4])
        v.seek(4)
        draw(v)
        assert [row.span for row in panel.scale._rows] == pytest.approx([22, 4.4])
    finally:
        v.close()


def test_gain_lock_and_fit_follow_the_selected_scale(widgets):
    data = nap.TsdFrame(t=[0, 1, 2], d=[[1, 100], [2, 102], [3, 101]])
    v = viz.show({"coordinates": data}, center=1, span=2)
    try:
        draw(v)
        panel = v.panels[0]
        loaded = panel.primary.data
        sliders(v, widgets, "Scale    Shared")
        assert "Low" not in widgets and "Manual limits" in widgets
        menu(v, widgets, "Per row")
        widgets.clear()
        sliders(v, widgets, "Scale    Per row")
        assert "Manual limits" not in widgets
        menu(v, widgets, "Lock range", "###more")
        assert panel.scale.locked and panel.scale.gain == 2
        menu(v, widgets, "Fit")
        assert not panel.scale.locked and panel.scale.gain == 1
        assert panel.scale.independent and panel.primary.data is loaded
    finally:
        v.close()


def test_widgets_use_the_palette_and_tooltips_have_room(monkeypatch):
    padding = {}
    tooltip = imgui.set_item_tooltip

    def record(text):
        padding[text.partition(" (")[0]] = tuple(imgui.get_style().window_padding)
        tooltip(text)

    monkeypatch.setattr(imgui, "set_item_tooltip", record)
    v = viz.show({"signal": nap.Tsd(t=[0, 1], d=[0, 1])}, center=0.5, span=1, theme="light")
    try:
        draw(v)
        point(v)
        assert padding["Panel settings"] == padding["Play or pause"] == (8, 8)

        def color(style, slot):
            return tuple(style.color_(getattr(imgui.Col_, slot)))

        style, default = imgui.get_style(), imgui.Style()
        for slot in (
            "input_text_cursor",
            "text_selected_bg",
            "checkbox_selected_bg",
            "scrollbar_bg",
            "scrollbar_grab",
            "resize_grip",
            "resize_grip_active",
            "separator_active",
            "nav_cursor",
        ):
            assert color(style, slot) != color(default, slot)
        # Selected text shows that typing replaces the time.
        assert color(style, "text_selected_bg") != color(style, "frame_bg")
    finally:
        v.close()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_quiet_and_amber_words_are_readable_on_every_menu_surface(theme):
    from viz.theme import mesh_colors, palette

    colors = palette(theme)
    words = colors.hint, colors.accent_text
    surfaces = colors.surface, colors.raised, colors.hover
    light = mesh_colors([*words, *surfaces])[:, :3] @ [0.2126, 0.7152, 0.0722] + 0.05
    ratios = light[:2, None] / light[2:]
    assert np.maximum(ratios, 1 / ratios).min() >= 4.5  # WCAG AA for small text


def test_palette_selects_mapping_and_preserves_missing_rows():
    from viz.theme import rgba

    data = nap.TsdFrame(
        t=[0, 1],
        d=np.arange(10).reshape(2, 5),
        metadata={"angle": [-np.pi, 0, np.pi, 2 * np.pi, np.nan]},
    )
    v = viz.show({"angles": data}, center=0.5, span=1)
    try:
        draw(v)
        panel = v.panels[0]
        loaded = panel.primary.data
        v.color_by("angles", "angle", palette="twilight")
        assert panel.mapping.limits == (0, 2 * np.pi)
        colors = panel.row_colors
        np.testing.assert_array_equal(colors[:2], colors[2:4])
        np.testing.assert_allclose(colors[-1], rgba([v.palette.muted])[0])
        v.color_by("angles", "angle", palette="viridis", limits=(0, np.pi))
        np.testing.assert_array_equal(panel.row_colors[[0, 2]], panel.row_colors[[1, 3]])
        assert not np.array_equal(panel.row_colors[0], panel.row_colors[2])
        original = panel.mapping
        for invalid in (
            {"palette": "missing"},
            {"palette": "phase", "mode": "linear"},
            {"palette": "tab10", "limits": (0, 1)},
        ):
            with pytest.raises(ValueError):
                v.color_by("angles", "angle", **invalid)
        assert panel.mapping is original and panel.primary.data is loaded
    finally:
        v.close()


def test_literal_names_in_view_menu_and_corner(widgets):
    # A double hash hides text in ImGui and a triple hash resets the widget ID.
    names = ("A##probe", "A###second", "B###second")
    v = viz.show({name: nap.Ts(t=[0, 2]) for name in names}, center=1, span=2)
    try:
        draw(v)
        menu(v, widgets, "###menu")
        for name in names:
            menu(v, widgets, name)
            assert not v.views[name].visible
            assert sum(p.visible for p in v.panels) == 2
            menu(v, widgets, name)
            assert v.views[name].visible
        click(v, ((200, 100), (200, 100)))
        point(v)
        menu(v, widgets, icons.ICON_FA_SLIDERS, "Layers", names[0])
        assert not v.panels[0].primary.visible
        assert v.panels[1].primary.visible
    finally:
        v.close()


def test_interval_menu_keeps_active_mixed_field_and_row_layout(widgets):
    mixed = np.array(["left", 1], dtype=object)
    epochs = nap.IntervalSet([0, 2], [1, 3], metadata={"mixed": mixed, "other": ["a", "b"]})
    v = viz.show({"Periods": epochs}, center=1.5, span=3)
    try:
        track = v.panels[0].track
        assert "mixed" not in track.interval_fields
        v.group_intervals("Periods", "mixed", separate=True)
        draw(v)
        sliders(v, widgets, "Category")
        assert "mixed" in widgets
        menu(v, widgets, "other")
        assert track.groups.field == "other" and track.groups.separate
        assert "mixed" not in track.interval_fields
    finally:
        v.close()


def test_missing_category_and_literal_missing_toggle_independently(widgets):
    epochs = nap.IntervalSet(
        [0, 2, 4],
        [1, 3, 5],
        metadata={"mode": ["Missing", None, "kept"], "other": ["a", "b", "c"]},
    )
    v = viz.show({"Periods": epochs}, center=2.5, span=5)
    try:
        v.group_intervals("Periods", "mode")
        draw(v)
        point(v)
        track = v.panels[0].track
        names = track.groups.names
        assert len(set(names)) == 3
        menu(v, widgets, icons.ICON_FA_SLIDERS, "Filter", names[1])
        np.testing.assert_array_equal(track.groups.shown, [True, False, True])
        assert "#0" in track.describe(0.5, 0) and "#1" not in track.describe(2.5, 0)
        assert track.neighbor(0.5, True) == 4
        assert track.interval_at(2.5) is None
        menu(v, widgets, "Show all")
        assert track.interval_at(2.5) == (2, 3)
        v.set_category_visible("Periods", "Missing", False)
        np.testing.assert_array_equal(track.groups.shown, [False, True, True])
        v.group_intervals("Periods", "other")
        draw(v)
        assert track.groups.shown.all()
        assert track.neighbor(0.5, True) == 2
    finally:
        v.close()


@pytest.mark.filterwarnings("ignore:Metadata name 'angle##' contains a special character")
def test_row_color_range_edits_and_view_switches(widgets):
    frame = nap.TsdFrame(
        t=[0, 1, 2],
        d=np.arange(9).reshape(3, 3),
        metadata={"angle##": [15, 160, 315], "type": ["a", "a", "b"]},
    )
    v = viz.show({"Compass": frame}, center=1, span=2)
    try:
        v.color_by("Compass", "angle##", mode="cyclic", limits=(0, 360))
        draw(v)
        point(v)
        panel = v.panels[0]
        data, graphic, original = panel.primary.data, panel.graphic, panel.mapping
        sliders(v, widgets, "Color by", "Field", "angle##", "Colormap", "phase")
        assert panel.mapping is original and original.limits == (0, 360)
        menu(v, widgets, "Colormap", "viridis")
        assert panel.mapping.mode == "linear" and panel.mapping.limits == (15, 315)
        assert not panel.mapping.fixed and "Manual limits" in widgets
        menu(v, widgets, "Manual limits")

        def enter(field, number):
            click(v, widgets[field])
            for char in number:
                send(v, "char", data=char)
            send(v, "key_down", key="+")
            send(v, "key_up", key="+")
            send(v, "key_down", key="Enter")
            send(v, "key_up", key="Enter")

        enter("High", "10")
        menu(v, widgets, "Apply limits")  # disabled while High is below Low
        assert panel.mapping.limits == (15, 315)
        enter("Low", "-5")
        menu(v, widgets, "Apply limits")
        assert panel.mapping.fixed and panel.mapping.limits == (-5, 10)
        assert panel.scale.gain == 1
        assert panel.primary.data is data and panel.graphic is graphic
        colors = panel.row_colors.copy()
        v.set_heatmap("Compass", limits=(0, 8))
        draw(v)
        v.set_traces("Compass")
        draw(v)
        assert panel.mapping.limits == (-5, 10) and panel.graphic is graphic
        np.testing.assert_array_equal(panel.row_colors, colors)
        widgets.clear()
        sliders(v, widgets, "Color by", "Colormap", "twilight")
        assert panel.mapping.mode == "cyclic" and panel.mapping.limits == (0, 360)
        menu(v, widgets, "Colormap", "magma")
        assert panel.mapping.fixed and panel.mapping.limits == (-5, 10)
        menu(v, widgets, "Use data range")
        assert panel.mapping.limits == (15, 315) and not panel.mapping.fixed
        sliders(v, widgets, "Color by", "Field", "type")
        widgets.clear()
        draw(v)
        menu(v, widgets, "Colormap")
        assert "Set2" in widgets and "viridis" not in widgets and "Low" not in widgets
        menu(v, widgets, "Set2")
        assert panel.mapping.mode == "categorical"
        np.testing.assert_array_equal(panel.row_colors[0], panel.row_colors[1])
    finally:
        v.close()


def test_menu_puts_a_check_mark_on_the_shown_views(widgets):
    v = viz.show({name: nap.Ts(t=[0, 1, 2]) for name in "ab"}, center=1, span=2)

    def checked(name):
        image = np.asarray(v.figure.canvas.draw())[:, :, 0].astype(int)
        (_, top), (right, bottom) = widgets[name]
        return np.ptp(image[int(top) : int(bottom), int(right) - 26 : int(right) - 7]) > 20

    try:
        v.hide("b")
        draw(v)
        menu(v, widgets, "###menu")
        assert checked("a") and not checked("b")
        menu(v, widgets, "b", "a")
        assert checked("b") and not checked("a")
    finally:
        v.close()


def test_view_menu_and_help_follow_active_views_and_visibility(widgets, monkeypatch, tmp_path):
    from imgui_bundle import imgui

    entries, tips, help_text = {}, [], []
    menu_item = imgui.menu_item

    def record(label, hint, *args):
        entries[label.partition("##")[0]] = hint
        return menu_item(label, hint, *args)

    monkeypatch.setattr(imgui, "menu_item", record)
    monkeypatch.setattr(imgui, "set_item_tooltip", tips.append)
    monkeypatch.setattr(imgui, "text_wrapped", help_text.append)
    path = tmp_path / "later.mp4"
    path.touch()
    objects = {
        "East": viz.Video(path, t=[10, 11]),
        "Compass": nap.TsdFrame(t=[0, 1, 2], d=[[1, 2], [2, 3], [3, 4]]),
        "Pulses": nap.Ts(t=[0, 2]),
    }
    v = viz.show(objects, center=1, span=2)
    try:
        draw(v)
        menu(v, widgets, "###menu")
        assert entries["East"] == "Video" and entries["Pulses"] == "Events"
        assert entries["Compass"] == "Traces" and "TsdFrame" in tips
        v.set_heatmap("Compass")
        draw(v)
        assert entries["Compass"] == "Image"
        v.set_state_space("Compass", 0, 1)
        draw(v)
        assert entries["Compass"] == "Trajectory"
        menu(v, widgets, "Compass", "East", "Shortcuts")
        assert not v.views["Compass"].visible and not v.views["East"].visible
        assert v.controls.help

        def shortcuts():
            help_text.clear()
            draw(v)
            return set(help_text)

        frame = "Previous or next video frame"
        gain = "Adjust amplitude over a trace"
        jump = "Previous or next interval or event"
        assert shortcuts() & {frame, gain, jump} == {jump}
        assert "Drag to move a panel. Esc cancels" not in shortcuts()
        v.show("East")
        v.show("Compass")
        v.hide("Pulses")
        assert shortcuts() & {frame, gain, jump} == {frame}
        assert "Drag to move a panel. Esc cancels" in shortcuts()
        v.set_traces("Compass")
        assert shortcuts() & {frame, gain, jump} == {frame, gain}
        v.set_layer_visible("Compass", "Compass", False)
        assert gain not in shortcuts()
        send(v, "key_down", key="+")
        assert v.views["Compass"].scale.gain == 1
    finally:
        v.close()


def test_column_search_keeps_original_positions_and_skips_reads(widgets, monkeypatch, tmp_path):
    count = 360
    names = [f"Sensor {i}" for i in range(count)]
    names[0] = names[-1] = "pair"
    frame = nap.TsdFrame(t=[0, 1, 2], d=np.arange(3 * count).reshape(3, count), columns=names)
    path = tmp_path / "outside.mp4"
    path.touch()
    video = viz.Video(path, t=[5, 6])
    v = viz.show({"Readings": frame, "Later": video}, center=1, span=2)
    try:
        panel = v.panels[0]
        v.set_scale("Readings", "independent")
        draw(v)
        read = Mock(wraps=viz.loader._read)
        monkeypatch.setattr(viz.loader, "_read", read)
        sliders(v, widgets, "Columns", y=600)
        first, last = "pair  ·  column 0", "pair  ·  column 359"
        assert first in widgets and last not in widgets
        assert 0 < sum(label.startswith("Sensor") for label in widgets) < 20
        search(v, widgets, "PAIR")
        assert first in widgets and last in widgets
        read.assert_not_called()
        send(v, "key_down", key="Alt", modifiers=("Alt",))
        menu(v, widgets, last)
        send(v, "key_up", key="Alt")
        assert panel.columns == (359,) and last in panel.describe(1, 0)
        read.assert_called_once()
        assert not read.call_args.args[2]  # no camera requests
        v.set_scale("Readings", "independent", locked=True)
        assert panel.scale.locked
        menu(v, widgets, "Show all")
        assert panel.columns == tuple(range(count))
        v.set_heatmap("Readings")
        v.figure.canvas.set_logical_size(380, 280)
        draw(v)
        # The column list now overlaps the parent menu opened from the name.
        drag(v, panel.subplot.viewport.rect[1] + 14, 20)
        draw(v)
        menu(v, widgets, "Columns")
        search(v, widgets, "pair")
        menu(v, widgets, first)
        assert panel.columns == tuple(range(1, count))
        assert (v.center, v.span) == (1, 2)
    finally:
        v.close()


def test_category_search_and_scroll_in_a_narrow_panel(widgets):
    starts = np.arange(569)
    names = [f"Phase {i}" for i in starts]
    epochs = nap.IntervalSet(starts, starts + 0.5, metadata={"state": names})
    frame = nap.TsdFrame(t=[0, 1, 4], d=[[1, 2], [2, 3], [3, 4]])
    v = viz.show({"Readings": frame, "Cycles": epochs}, center=2, span=4, theme="light")
    try:
        v.figure.canvas.set_logical_size(380, 280)
        v.group_intervals("Cycles", "state")
        draw(v)
        bands = v.views["Readings"].layers["Cycles"]
        data = bands.data
        sliders(v, widgets, "Layers", "Cycles categories", x=50)
        controls = "Show on Readings", "Show all"
        positions = [widgets[key][0].y for key in controls]
        assert names[0] in widgets and names[-1] not in widgets
        menu(v, widgets, names[0])
        assert not bands.track.groups.shown[0]
        assert bands.graphic.indices.buffer.draw_range == (0, 4)
        first_page = set(widgets).intersection(names)
        (x, y), _ = widgets[names[3]]
        point(v, x + 5, y + 5)
        widgets.clear()
        send(v, "wheel", x=x + 5, y=y + 5, dx=0, dy=300)
        draw(v)
        assert set(widgets).intersection(names) - first_page
        assert [widgets[key][0].y for key in controls] == positions
        assert 0 < positions[0] < positions[1] < widgets["##filter"][0].y
        assert v.span == 4
        search(v, widgets, "568")
        assert names[-1] in widgets and names[0] not in widgets
        menu(v, widgets, names[-1])
        np.testing.assert_array_equal(np.flatnonzero(~bands.track.groups.shown), [0, 568])
        assert bands.track.neighbor(567, True) is None
        menu(v, widgets, "Show all")
        assert bands.track.groups.shown.all() and bands.data is data
        assert bands.track.neighbor(567, True) == 568
    finally:
        v.close()


def test_axis_search_uses_unambiguous_original_columns(widgets):
    names = [5, "x", "x", *range(6, 24), "5"]
    frame = nap.TsdFrame(t=[0, 1], d=np.arange(44).reshape(2, 22), columns=names)
    v = viz.show({"Path": frame}, center=0.5, span=1)
    try:
        v.set_state_space("Path", 5, 6)
        v.figure.canvas.set_logical_size(380, 280)
        draw(v)
        drag(v, 14, 20)
        draw(v)
        menu(v, widgets, "X   5  ·  column 0")
        assert "x  ·  column 1" not in widgets
        search(v, widgets, "5")
        menu(v, widgets, "5  ·  column 21")
        assert v.panels[0].state.reader.columns == ("5", 6)
        assert "column 21" in v.panels[0].state.describe()
        widgets.clear()
        draw(v)
        assert "##filter" not in widgets
    finally:
        v.close()
