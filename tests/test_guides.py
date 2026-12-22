"""In-plot axes, amplitude bars and transient inspection on a real canvas."""

from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

import viz
from tests._offscreen import draw, log_reads, menu, point, send, sliders
from viz import overlays

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def labels(monkeypatch):
    result = []
    original = overlays._tick_label

    def record(draw, colors, text, x, y, *args):
        result.append((text, x, y))
        original(draw, colors, text, x, y, *args)

    monkeypatch.setattr(overlays, "_tick_label", record)
    return result


def test_cursor_stands_out_on_an_image_and_hides_no_spike_event_or_short_band():
    t = np.arange(10_000) / 1000
    data = {
        "image": nap.TsdFrame(t=t, d=np.ones((len(t), 2))),
        "trace": nap.Tsd(t=t, d=np.where(t == 5, -1.0, 0.0)),
        "events": nap.Ts(t=[5]),
        "pulse": nap.IntervalSet(5, 5.004),  # 2.6 pixels
    }
    v = viz.show(data, center=5, span=2)
    try:
        v.set_heatmap("image", palette="viridis", limits=(0, 1))
        v.add_layer("image", source="pulse")
        v.show("pulse")
        draw(v)
        x = v.pixels // 2
        columns = [x - 3, x - 1, x, x + 1, x + 3]
        frame = np.asarray(v.figure.canvas.draw())[:, columns, :3].max(axis=2)

        def across(name, part):
            _, top, _, height = v.views[name].subplot.viewport.rect
            return frame[round(top + part * height)]

        # A dark edge on both sides of the amber line, but only in the image.
        assert (across("image", 0.5) > 200).tolist() == [True, False, True, False, True]
        assert across("trace", 0.7)[[1, 3]].min() > 100 > across("trace", 0.7)[[0, 4]].max()
        assert across("events", 0.5)[1] > 100
        # The band begins at the line and ends before the last column.
        *_, beside, after = across("pulse", 0.6)
        assert beside > 100 > after
        # The edge also spares the strip of bands at the bottom of an image.
        _, top, _, height = v.views["image"].subplot.viewport.rect
        assert frame[round(top + height) - 4].min() > 100
    finally:
        v.close()


@pytest.mark.parametrize("theme, veiled", [("dark", (100, 160)), ("light", (150, 178))])
def test_plates_cover_pale_data_and_shift_dims_the_other_rows(theme, veiled):
    t = np.arange(100) / 10
    data = {"image": nap.TsdFrame(t=t, d=np.ones((100, 2)))}
    data["stack"] = nap.TsdFrame(t=t, d=np.zeros((100, 2)))
    v = viz.show(data, center=5, span=2, theme=theme)
    try:
        v.set_heatmap("image", palette="viridis", limits=(0, 1))
        draw(v)
        image = np.asarray(v.figure.canvas.draw())
        x, y = overlays.LABEL
        plate = image[y + 7, x - 3, :3].astype(int)
        assert abs(plate - image[-1, -1, :3]).max() < 60  # the bar has the same surface
        _, top, _, height = v.panels[1].subplot.viewport.rect
        point(v, 300, top + height / 4)
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        other = np.asarray(v.figure.canvas.draw())[round(top + 0.75 * height), 900, 0]
        assert veiled[0] < other < veiled[1]
    finally:
        v.close()


def test_scale_bars_hide_little_of_what_is_behind_them():
    data = {"trace": nap.Tsd(t=[0, 10], d=[0, 1]), "epoch": nap.IntervalSet(0, 10)}
    v = viz.show(data, center=5, span=4, guides="bars")
    try:
        draw(v)
        bottom = round(v.panels[0].subplot.viewport.rect[3])
        # Both bars are in this corner of the band, away from the trace.
        corner = np.asarray(v.figure.canvas.draw())[bottom - 130 : bottom, -220:]
        assert np.all(corner == corner[0, 0], axis=2).mean() > 0.8
    finally:
        v.close()


def test_switch_guides_in_place_and_label_time_only_once(widgets, labels):
    data = nap.Tsd(t=[0, 1, 2], d=[-1, 0, 1])
    with pytest.raises(ValueError, match="guides"):
        viz.show({"a": data}, center=1, span=2, guides="grid")
    v = viz.show({"a": data, "b": data}, center=1, span=2, scales=True, units={"a": "V"})
    try:
        draw(v)
        assert v.guides == "bars"
        rects = [p.subplot.viewport.rect for p in v.panels]
        window, reads = v.window, log_reads(v)
        send(v, "key_down", key="a")
        assert v.guides == "axes" and not v.scales
        assert any(text.endswith(" V") for text, _, _ in labels)
        assert all(y > rects[1][1] for text, _, y in labels if text.endswith(" s"))
        assert any(text.endswith(" s") for text, _, _ in labels)
        # All four edges of the upper box, including both vertical edges.
        image = np.asarray(v.figure.canvas.draw())
        _, _, w, h = map(round, rects[0])
        for edge in (image[0, :w], image[h - 1, :w], image[:h, 0], image[:h, w - 1]):
            assert np.median(edge[:, 0]) > 45
        send(v, "key_down", key="s")
        assert v.scales
        menu(v, widgets, "###menu", "Guides", "Boxed axes")
        assert v.guides == "axes"
        send(v, "key_down", key="a")
        assert v.guides == "none"
        v.scales = True
        assert v.guides == "bars"
        assert rects == [p.subplot.viewport.rect for p in v.panels]
        assert v.window == window and not reads
    finally:
        v.close()


def test_units_are_display_labels_only(widgets):
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 2], [3, 4], [5, 6]], metadata={"unit": ["V", "V"]})
    trace = nap.Tsd(t=[0, 1, 2], d=[1, 2, 3])
    v = viz.show({"a": trace, "b": trace, "c": frame}, center=1, span=2, units={"b": "px"})
    try:
        draw(v)
        a, b, c = v.panels
        assert "2 a.u." in a.describe(1, 0) and "2 px" in b.describe(1, 0)
        v.add_layer("a", source="b")
        assert "2 px" in a.describe(1, 0)
        v.remove_layer("a", "b")
        assert "2 a.u." in a.describe(1, 0)
        assert "3 V" in c.describe(1, 0)
        v.set_heatmap("c")
        draw(v)
        assert "3 V" in c.describe(1, 0)
        sliders(v, widgets)
        assert "Y unit" not in widgets
    finally:
        v.close()


def test_shift_follows_sorted_subset_with_one_reading_and_no_new_reads(monkeypatch, labels):
    data = nap.TsdFrame(
        t=[0, 1, 2],
        d=[[1, 15, 100], [2, 12, 105], [3, 30, 110]],
        columns=["a", "b", "c"],
        metadata={"rank": [2, 1, 0]},
    )
    tips, markers, bars = [], [], []
    monkeypatch.setattr(imgui, "set_tooltip", tips.append)
    monkeypatch.setattr(overlays, "marker", lambda draw, pt, colors: markers.append(pt))
    v = viz.show({"raw": data}, center=1, span=2, guides="bars")
    try:
        v.set_columns("raw", ["a", "c"])
        v.sort_by("raw", "rank")
        v.color_by("raw", "rank")
        v.set_scale("raw", "independent")
        draw(v)
        panel = v.panels[0]
        original = overlays.amplitude_bar

        def record(panel, draw, rect, lift, row=None):
            if row is not None:
                bars.append((row, panel.scale.row(panel.data_order[row]).center))
            original(panel, draw, rect, lift, row)

        monkeypatch.setattr(overlays, "amplitude_bar", record)
        rect = panel.subplot.viewport.rect
        _, _, width, height = rect
        point(v, width * 0.56, height * 0.25)
        before = np.asarray(v.figure.canvas.draw()).copy()
        assert not bars
        line = panel.graphic.data.value.copy()
        reads = log_reads(v)
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        assert markers[-1] == pytest.approx((width / 2, height / 4))
        assert tips[-1] == "raw c  ·  1.00000 s  ·  105 a.u.\nrank   0"
        assert bars[-1] == (0, 105) and not labels
        assert not np.array_equal(before, v.figure.canvas.draw())
        point(v, width * 0.12, height * 0.75)
        assert "raw a" in tips[-1] and "rank   2" in tips[-1]
        assert bars[-1] == (1, 2)
        send(v, "key_up", key="Shift")
        point(v, width * 0.56, height * 0.25)
        np.testing.assert_array_equal(before, v.figure.canvas.draw())
        np.testing.assert_array_equal(line, panel.graphic.data.value)
        bars.clear()
        v.guides = "axes"
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        assert not bars
        assert [(s, y) for s, x, y in labels if x < 20] == [
            ("c", height / 4),
            ("a", 3 * height / 4),
        ]
        assert panel.scale.row(0).spacing != panel.scale.row(1).spacing
        assert panel.subplot.viewport.rect == rect and not reads
    finally:
        v.close()


def test_isolating_one_channel_switches_to_numeric_y_ticks(labels):
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[0, 90], [1, 100], [2, 110]], columns=["x", "y"])
    v = viz.show({"coords": frame}, center=1, span=2, guides="axes")
    try:
        v.set_scale("coords", "independent")
        draw(v)
        rect = v.panels[0].subplot.viewport.rect
        assert {s for s, x, _ in labels if x < 20} == {"x", "y"}
        labels.clear()
        v.set_columns("coords", ["y"])
        draw(v)
        assert any(s == "100 a.u." and y == pytest.approx(rect[3] / 2) for s, _, y in labels)
        labels.clear()
        v.set_columns("coords")
        draw(v)
        assert {s for s, x, _ in labels if x < 20} == {"x", "y"}
        assert v.panels[0].subplot.viewport.rect == rect
    finally:
        v.close()


def test_shift_picks_the_displayed_segment_and_breaks_at_gaps(monkeypatch):
    support = nap.IntervalSet([0, 3], [1, 4])
    t = [0, 1, 3, 4]
    objects = {
        "slope": nap.Tsd(t=t, d=[0, 10, 1, 2], time_support=support),
        "flat": nap.Tsd(t=t, d=[6, 6, 6, np.nan], time_support=support),
    }
    tips = []
    monkeypatch.setattr(imgui, "set_tooltip", tips.append)
    v = viz.show(objects, center=2, span=4, guides="axes")
    try:
        v.add_layer("slope", source="flat")
        v.hide("flat")
        draw(v)
        panel = v.views["slope"]
        _, _, w, h = panel.subplot.viewport.rect
        point(v, w / 8, h / 2)
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        # At t=0.5, the slope passes through 5 but both endpoints are far away.
        assert tips[-1].startswith("• slope") and "flat" in tips[-1]
        point(v, w / 8, panel.scale.screen_y(6, h / 2, h))
        assert tips[-1].startswith("• flat")
        point(v, w / 2, h / 2)
        assert tips[-1] == "slope  ·  2.00000 s"
        point(v, 0.98 * w, h / 2)
        assert "flat" not in tips[-1]
    finally:
        v.close()


def test_heatmap_row_ids_and_sparse_event_inspection(monkeypatch, labels):
    values = np.arange(9.0).reshape(3, 3)
    values[1, 0] = np.nan
    frame = nap.TsdFrame(t=[0, 1, 2], d=values, columns=list("abc"))
    events = nap.TsGroup(
        {4: nap.Ts(t=[0, 2]), 8: nap.Ts(t=[0.75, 0.75], time_support=nap.IntervalSet(0, 2))}
    )
    tips = []
    monkeypatch.setattr(imgui, "set_tooltip", tips.append)
    v = viz.show({"image": frame, "spikes": events}, center=1, span=2, guides="axes")
    try:
        v.set_heatmap("image", columns=["c", "a", "b"])
        draw(v)
        assert [s for s, _, _ in labels if s in frame.columns][-3:] == ["c", "a", "b"]
        _, _, w, h = v.panels[0].subplot.viewport.rect
        point(v, 0.52 * w, h / 6)
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        heat = v.panels[0].heatmap
        heat.cell_at = Mock(wraps=heat.cell_at)
        v.figure.canvas.draw()
        heat.cell_at.assert_called_once()
        assert "image c" in tips[-1] and "1.000000 s  ·  5" in tips[-1]
        point(v, 0.52 * w, h / 2)
        heat.cell_at.reset_mock()
        v.figure.canvas.draw()
        heat.cell_at.assert_called_once()
        assert "image a" in tips[-1] and "Mean" not in tips[-1]
        point(v, 0.4 * w, h * 1.75)
        assert tips[-1].startswith("spikes 8  ·  0.75000 s")
        assert len(v.panels[1].primary.data.times) == 4
    finally:
        v.close()


def test_dense_stack_bar_follows_gain_without_a_gutter(labels, monkeypatch):
    stack = nap.TsdFrame(t=[0, 1, 2], d=np.tile([-10, 0, 10], (60, 1)).T)
    v = viz.show({"channels": stack}, center=1, span=2, guides="bars")
    try:
        v.figure.canvas.set_logical_size(350, 250)
        draw(v)
        panel = v.panels[0]
        rect = panel.subplot.viewport.rect
        assert rect[0] == 0 and rect[2] == 350
        calls = []
        original = panel.scale.bar

        def record(row_height, limit):
            result = original(row_height, limit)
            calls.append((row_height, *result))
            return result

        monkeypatch.setattr(panel.scale, "bar", record)
        point(v, 100, 100)
        dy, distance, pixels = calls[-1]
        assert dy == pytest.approx(rect[3] / 60)
        assert distance / pixels == pytest.approx(22 / dy)
        send(v, "key_down", key="+")
        assert calls[-1][1] / calls[-1][2] == pytest.approx(11 / dy)
        calls.clear()
        v.guides = "axes"
        draw(v)
        assert not calls and any(s.isdigit() for s, _, _ in labels)
        assert rect == v.panels[0].subplot.viewport.rect
    finally:
        v.close()


def test_trajectory_axes_follow_the_spatial_camera_and_current_point(labels, monkeypatch):
    data = nap.TsdFrame(t=[0, 1, 2], d=[[1, 1], [2, 2], [3, 4]])
    v = viz.show({"xy": data}, center=1, span=2, guides="axes")
    try:
        v.set_state_space("xy", 0, 1)
        draw(v)
        area = v.panels[0].subplot
        area.camera.local.x += 2
        markers = []
        monkeypatch.setattr(overlays, "marker", lambda draw, pt, *args: markers.append(pt))
        point(v, 100, 100)
        labels.clear()
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        assert markers[-1] == pytest.approx(area.map_world_to_screen((2, 2, 0)))
        h = area.viewport.rect[3]
        bottom = [(s, x) for s, x, y in labels if y > h - 20]
        assert bottom
        for text, x in bottom:
            assert x == pytest.approx(area.map_world_to_screen((float(text), 0, 0))[0])
    finally:
        v.close()
