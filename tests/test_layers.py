"""Layer placement, shared reads and scene geometry on a real offscreen figure."""

from collections import Counter
from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    drag,
    draw,
    log_reads,
    menu,
    pending_read,
    point,
    right_click,
    send,
    sliders,
)
from viz.theme import u32

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def comparison():
    support = nap.IntervalSet([0, 6], [2, 10])
    objects = {
        "raw": nap.Tsd(
            t=[0, 1, 2, 6, 7, 8, 9, 10], d=[0, 1, 2, 3, 4, 5, 6, 7], time_support=support
        ),
        "filtered": nap.Tsd(t=[0.5, 1.5, 6.5, 8.5], d=[1, 8, 3, 6], time_support=support),
        "licks": nap.Ts(t=[1, 1, 8]),
        "trials": nap.IntervalSet([0, 7], [6, 9], metadata={"choice": ["left", "right"]}),
    }
    viewer = viz.show(objects, center=4, span=8, units={"raw": "mV"})
    try:
        yield viewer, log_reads(viewer)
    finally:
        viewer.close()


def test_same_scale_native_times_and_one_band_read(comparison):
    v, reads = comparison
    raw, filtered, licks, trials = v.panels
    v.add_layer("raw", source="filtered", kind="trace")
    v.hide("filtered")
    v.add_layer("raw", source="trials", kind="bands")
    v.add_layer("licks", source="trials", kind="bands")
    draw(v)
    assert Counter(reads) == Counter(["raw", "filtered", "licks", "trials"])
    assert not trials.visible and not filtered.visible
    assert set(raw.layers) == {"raw", "filtered", "trials"}
    assert raw.shade is not licks.shade
    assert raw.layers["trials"].data is licks.layers["trials"].data
    other = raw.layers["filtered"]
    assert raw.scale.center == 4 and raw.scale.spacing == pytest.approx(8.8)
    assert other.color != raw.layers["raw"].color
    xy = other.graphic.data.value[:4, :2]
    np.testing.assert_allclose(xy[:, 0], [-3.5, -2.5, np.nan, 2.5])
    np.testing.assert_allclose(xy[:, 1], (np.array([1, 8, np.nan, 3]) - 4) / 8.8)
    assert raw.graphic.data.value[1, 1] == xy[0, 1]
    assert np.isnan(raw.graphic.data.value[3, :2]).all()
    np.testing.assert_array_equal(licks.graphic.data.value[:3, 0], [-3, -3, 4])
    assert "1.50000 s" in raw.describe(1.6, 0) and "8 mV" in raw.describe(1.6, 0)
    assert "1.50000 s" not in raw.describe(4, 0)  # no nearest sample across a gap

    reads.clear()
    raw.amplitude(1)
    assert raw.scale.gain == 2
    assert raw.graphic.data.value[1, 1] == pytest.approx(-6 / 8.8)
    assert other.graphic.data.value[0, 1] == raw.graphic.data.value[1, 1]
    graphics = raw.graphic, other.graphic, raw.shade
    v.add_layer("raw", source="filtered", kind="trace")
    v.add_layer("raw", source="trials", kind="bands")
    v.set_layer_color("raw", "filtered", "#00ff00")
    v.theme = "light"
    v.show("filtered")
    draw(v)
    assert other.data is filtered.layers["filtered"].data
    assert graphics == (raw.graphic, other.graphic, raw.shade)
    assert other.color == "#00ff00"
    v.set_layer_visible("raw", "filtered", False)
    draw(v)
    assert filtered.graphic.visible and not other.graphic.visible
    assert raw.scale.gain == 2 and raw.scale.center == 2.5
    v.set_layer_visible("raw", "filtered", True)
    v.hide("filtered")
    v.hide("raw")
    draw(v)
    assert licks.shade.visible
    v.show("raw")
    draw(v)
    assert raw.shade.visible and other.graphic.visible and not reads
    v.set_layer_visible("raw", "filtered", False)
    v.set_layer_visible("raw", "trials", False)
    v.hide("licks")
    v.seek(3, 1)
    draw(v)
    assert reads == ["raw"] and not raw.graphic.visible
    v.set_layer_visible("raw", "trials", True)
    draw(v)
    assert reads == ["raw", "trials"]
    np.testing.assert_array_equal(raw.layers["trials"].data.bounds, [[-0.5, 0.5]])
    assert "0.00000 – 6.00000" in raw.describe(3, 0)
    v.show("trials")
    v.show("licks")
    draw(v)
    assert reads == ["raw", "trials", "licks"]
    assert trials.bands is licks.layers["trials"].data


def test_overlay_name_opens_local_visibility_and_shared_filter(comparison, widgets):
    v, reads = comparison
    raw, _, licks, trials = v.panels
    v.add_layer("raw", source="trials")
    v.add_layer("licks", source="trials")
    v.group_intervals("trials", "choice")
    v.seek(4, 2)
    draw(v)
    original = v.window
    rect = raw.subplot.viewport.rect
    reads.clear()
    drag(v, 14, 84)  # trials in the raw panel's legend
    draw(v)
    assert "Show on raw" in widgets and "Layers" not in widgets
    menu(v, widgets, "left")
    assert trials.track.interval_at(4) is None
    assert trials.track.neighbor(0, True) == 7
    assert not raw.shade.visible and not licks.shade.visible
    menu(v, widgets, "Show on raw", "Show all")
    assert not raw.shade.visible and licks.shade.visible
    sliders(v, widgets, "Layers", "trials categories")
    widgets.clear()
    draw(v)
    assert "Show on raw" in widgets and "Layers" not in widgets
    menu(v, widgets, "Show on raw")
    assert raw.shade.visible and licks.shade.visible
    drag(v, 100, 300)
    assert v.window == original and raw.subplot.viewport.rect == rect and not reads

    # Fitting an overlay uses the original interval, even with both ends clipped.
    right_click(v, rect[2] / 2, rect[3] / 2)
    menu(v, widgets, "Fit interval")
    assert v.center == 3 and v.span == pytest.approx(6 * 1.16)


def test_explicit_destination_replaces_default_and_removal_detaches(comparison):
    v, reads = comparison
    draw(v)
    raw, filtered, _, _ = v.panels
    auto = raw.shade
    reads.clear()
    v.add_layer("licks", source="trials")
    assert "trials" not in raw.layers and auto not in raw.subplot.graphics
    v.hide("licks")
    draw(v)
    assert "trials" not in raw.layers
    v.add_layer("raw", source="filtered")
    line = raw.layers["filtered"].graphic
    v.remove_layer("raw", "filtered")
    draw(v)
    assert line not in raw.subplot.graphics and filtered.graphic.visible and not reads
    with pytest.raises(ValueError, match="primary"):
        v.remove_layer("raw", "raw")


def test_claiming_automatic_bands_is_idempotent_and_pins_destination(comparison, widgets):
    v, reads = comparison
    draw(v)
    raw, filtered, _, _ = v.panels
    mesh = raw.shade
    reads.clear()
    sliders(v, widgets, "Layers", "Pin here")
    v.hide("raw")  # also dismiss the open corner popup
    widgets.clear()
    draw(v)
    assert "Layers" not in widgets and "trials" not in filtered.layers
    menu(v, widgets, "###menu", "raw")
    bands = raw.layers["trials"]
    bands.plot = Mock(wraps=bands.plot)
    v.add_layer("raw", source="trials", kind="bands")
    draw(v)
    bands.plot.assert_not_called()
    assert raw.visible and raw.shade is mesh and len(raw.layers) == 2 and not reads
    v.add_layer("raw", source="trials", color="#ff0000")
    draw(v)
    bands.plot.assert_called_once_with()
    v.add_layer("licks", source="trials")
    assert raw.shade is mesh


def test_seek_uses_current_placements_and_keeps_the_completed_origin(comparison):
    v, reads = comparison
    raw, filtered, licks, _ = v.panels
    draw(v)
    v.add_layer("raw", source="filtered")
    v.hide("filtered")
    v.hide("licks")
    reads.clear()
    v.seek(7, 2)
    with pending_read(v, filtered.track):
        v.remove_layer("raw", "filtered")
        v.show("licks")
        v.add_layer("licks", source="trials")
        v.hide("raw")
        v.show("raw")
        v.seek(8)
    v.figure.canvas.draw()
    assert v.offset == 1 and v.loader.loaded.center == 7
    assert raw.graphic.data.value[0, 0] == -1
    assert set(raw.layers) == {"raw"}
    assert not licks.graphic.visible and licks.shade.visible
    draw(v)
    assert not v.offset and licks.graphic.visible
    assert Counter(reads) == Counter(raw=2, filtered=1, trials=2, licks=1)


def test_overlapping_sets_and_interval_navigation(widgets):
    a = nap.IntervalSet([0, 6], [4, 9], metadata={"stage": ["REM", "wake"]})
    b = nap.IntervalSet([1, 7], [3, 10], metadata={"choice": ["left", "right"]})
    v = viz.show(
        {"signal": nap.Tsd(t=[0, 10], d=[0, 1]), "sleep": a, "trials": b}, center=2, span=10
    )
    try:
        panel = v.panels[0]
        for name in ("sleep", "trials"):
            v.add_layer("signal", source=name, kind="bands")
            v.hide(name)
        draw(v)
        info = panel.describe(2, 0)
        assert "stage   REM" in info and "choice   left" in info
        sliders(v, widgets, "Layers", "Jump and loop", "trials")
        point(v)
        send(v, "key_down", key="l")
        assert v.loop == (1, 3)
        send(v, "key_down", key="n")
        assert v.center == 7
        v.set_layer_visible("signal", "trials", False)
        assert "choice" not in panel.describe(2, 0)
        send(v, "key_down", key="p")
        assert v.center == 6
        v.set_layer_visible("signal", "trials", True)
        v.group_intervals("sleep", "stage")
        for stage in ("REM", "wake"):
            v.set_category_visible("sleep", stage, False)
        widgets.clear()
        sliders(v, widgets, "Layers")
        assert "Jump and loop" not in widgets and "sleep categories" in widgets
    finally:
        v.close()


def test_invalid_placements_and_conflicting_units():
    trace = nap.Tsd(t=[0, 1], d=[0, 1])
    stack = nap.TsdFrame(t=[0, 1], d=[[0, 0], [1, 1]])
    v = viz.show(
        {"a": trace, "b": trace, "c": trace, "stack": stack, "licks": nap.Ts(t=[0, 1])},
        center=0.5,
        span=1,
        units={"b": "mV", "c": "px"},
    )
    try:
        for dest, source in [("a", "stack"), ("stack", "a"), ("licks", "a"), ("a", "licks")]:
            with pytest.raises(ValueError):
                v.add_layer(dest, source=source)
        with pytest.raises(ValueError, match="bands"):
            v.add_layer("a", source="b", kind="bands")
        with pytest.raises(ValueError, match="units"):
            v.add_layer("b", source="c")
        v.add_layer("a", source="b")
        with pytest.raises(ValueError, match="units"):
            v.add_layer("a", source="c")
        with pytest.raises(ValueError, match="color"):
            v.set_layer_color("a", "b", "unrecognized")
        draw(v)
        assert v.panels[0].layers["a"].data is v.panels[1].layers["b"].data
    finally:
        v.close()


def test_export_contains_both_lines_and_aligned_bands_in_each_theme():
    objects = {
        "raw": nap.Tsd(t=[0, 4], d=[0, 0]),
        "other": nap.Tsd(t=[0.5, 3.5], d=[1, 1]),
        "licks": nap.Ts(t=[1, 2, 3]),
        "trials": nap.IntervalSet(1, 3),
    }
    v = viz.show(objects, center=2, span=4)
    try:
        v.hide("other")
        v.add_layer("raw", source="other")
        for name in ("raw", "licks"):
            v.add_layer(name, source="trials")
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            image = v.figure.export_numpy()[:, :, :3]
            raw, _, licks, _ = v.panels
            width = image.shape[1]
            band = list(bytes.fromhex(v.palette.interval[1:]))
            for panel in (raw, licks):
                _, top, _, height = panel.subplot.viewport.rect
                pixels = image[round(top + height / 4)]
                coverage = np.flatnonzero(np.all(pixels == band, axis=1))
                np.testing.assert_allclose(
                    coverage[[0, -1]], [width / 4, width * 3 / 4], atol=1
                )
            column = image[: int(raw.subplot.viewport.rect[3]), width // 2]
            for name in ("raw", "other"):
                ink = list(bytes.fromhex(raw.layers[name].color[1:]))
                assert np.any(np.all(column == ink, axis=1))
    finally:
        v.close()


def test_sample_dots_keep_the_color_of_their_row_at_the_plot_edges():
    frame = nap.TsdFrame(t=np.arange(20), d=np.ones((20, 4)), metadata={"shank": np.arange(4)})
    v = viz.show({"signal": frame}, center=10.25, span=4.5)
    try:
        v.color_by("signal", "shank", palette="Set2")
        panel = v.panels[0]
        for center, count in ((10.25, 5), (10.5, 4)):
            v.seek(center)
            draw(v)
            # Both lines have six points per row, but the second has one dot less.
            line, dots = panel.graphic, panel.primary.samples
            assert line.data.buffer.draw_range[1] == 4 * 7
            assert dots.data.buffer.draw_range[1] == 4 * count
            rows = dots.colors.buffer.data[: 4 * count].reshape(4, count, 4)
            np.testing.assert_array_equal(rows, panel.row_colors[:, None].repeat(count, 1))
    finally:
        v.close()


def test_dots_mark_samples_and_not_the_vertices_of_reduced_epochs():
    starts = np.arange(10) * 10.0
    epochs = nap.IntervalSet(starts, starts + 0.1)
    dense = nap.Tsd(t=(starts[:, None] + np.arange(300) / 3000).ravel(), d=np.ones(3000))
    few = nap.Tsd(t=(starts[:, None] + [0, 0.05]).ravel(), d=np.ones(20))
    data = {"dense": dense.restrict(epochs), "few": few.restrict(epochs)}
    v = viz.show(data, center=45, span=100)
    try:
        draw(v)
        layers = [panel.primary for panel in v.panels]
        assert all(layer.data.xy.shape[1] < 50 for layer in layers)
        assert [layer.samples.visible for layer in layers] == [False, True]
    finally:
        v.close()


def test_comparison_color_is_independent_of_primary_row_colors():
    raw = nap.TsdFrame(t=[0, 2], d=[[0], [0]], metadata={"region": ["CA1"]})
    reference = nap.Tsd(t=[0, 2], d=[1, 1])
    v = viz.show({"raw": raw, "reference": reference}, center=1, span=2)
    try:
        v.hide("reference")
        v.color_by("raw", "region", palette="Set2")
        v.add_layer("raw", source="reference", color="#ff0000")
        layer = v.views["raw"].layers["reference"]
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            image = v.figure.export_numpy()
            column = image[:, image.shape[1] // 2, :3]
            assert np.any(np.all(column == [255, 0, 0], axis=1))

            # Shift inspection should use the same ink as the line and legend.
            overlay = Mock()
            layer.highlight(overlay, 0, layer.screen_row(0, v.window))
            assert overlay.add_polyline.call_args.args[1] == u32(layer.color)
    finally:
        v.close()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_legend_shows_the_colors_of_the_bands_as_painted(monkeypatch, theme):
    found = nap.IntervalSet([0, 5], [3, 8], metadata={"label": ["A", "B"]})
    signal = nap.Tsd(t=[0, 8], d=[0, 0])
    v = viz.show({"signal": signal, "found": found}, center=4, span=8, theme=theme)
    try:
        swatch = Mock(wraps=v.controls._band_swatch)
        monkeypatch.setattr(v.controls, "_band_swatch", swatch)

        def frame():
            draw(v)
            image = np.asarray(v.figure.canvas.draw())[:, :, :3].astype(int)
            x, y = map(round, swatch.call_args.args[2:])
            a, b = image[200, [160, 1120]]  # one band on each side of the gap
            return image[y, [x + 2, x + 7]], a, b

        legend, a, b = frame()  # between the bands the block is split between both
        np.testing.assert_allclose(legend, [a, b], atol=3)
        assert abs(a - b).max() > 20
        v.set_category_visible("found", "A", False)
        np.testing.assert_allclose(frame()[0], [b, b], atol=3)
        v.show_categories("found")
        v.seek(2)
        legend = frame()[0]
        np.testing.assert_allclose(legend, [a, a], atol=3)
    finally:
        v.close()


def test_a_colored_set_can_be_empty():
    trials = nap.IntervalSet([0], [1], metadata={"outcome": ["hit"]})
    misses = trials[trials["outcome"] == "miss"]
    v = viz.show({"signal": nap.Tsd(t=[0, 8], d=[0, 0]), "misses": misses}, center=4, span=8)
    try:
        v.color_intervals("misses", "outcome")
        draw(v)
    finally:
        v.close()


def test_highlight_of_a_noisy_trace_never_turns_a_sharp_corner():
    noise = nap.Tsd(t=np.arange(100) / 10, d=np.random.default_rng(0).normal(size=100))
    events = {"pulse": nap.Ts(t=[5]), "train": nap.Ts(t=np.linspace(0, 10, 40_000))}
    v = viz.show({"noise": noise, **events}, center=5, span=10)
    try:
        draw(v)
        layer = v.panels[0].primary
        points = layer.screen_row(0, v.window)
        overlay = Mock()
        layer.highlight(overlay, 0, points)
        lines = [np.array(call.args[0]) for call in overlay.add_polyline.call_args_list]
        steps = [np.diff(line, axis=0) for line in lines]
        assert all(np.all((s[1:] * s[:-1]).sum(axis=1) >= 0) for s in steps)
        # The pieces still join up to the whole trace.
        joined = np.concatenate([points[:1], *(line[1:] for line in lines)])
        np.testing.assert_array_equal(joined, points)
        # A lone row of events gets taller ticks than a raster, unless there are many.
        assert [panel.primary.tick for panel in v.panels[1:]] == [64, 24]
    finally:
        v.close()


def test_events_four_pixels_apart_keep_a_gap():
    v = viz.show({"events": nap.Ts(t=5 + np.arange(-160, 161, 4) / 128)}, center=5, span=10)
    try:
        draw(v)
        assert v.pixels == 1280
        image = v.figure.export_numpy()[:, :, :3]
        gaps = np.all(image[400, 600:680] == image[5, 5], axis=1)
        assert gaps.sum() == 40
    finally:
        v.close()


def test_an_event_at_exactly_the_cursor_is_drawn_over_it():
    # The second unit fires a tenth of a pixel later, so the cursor covers its events.
    units = nap.TsGroup({0: nap.Ts(t=[2.3, 5.1]), 1: nap.Ts(t=[2.301, 5.101])})
    v = viz.show({"units": units}, center=4, span=10)
    try:
        draw(v)
        _, top, _, height = v.panels[0].subplot.viewport.rect
        rows = [round(top + part * height) for part in (0.25, 0.75)]
        colors = v.panels[0].colors
        wanted = [list(bytes.fromhex(color[1:])) for color in (colors.events[0], colors.accent)]

        def line():
            return np.asarray(v.figure.canvas.draw())[rows, v.pixels // 2, :3]

        v.seek(2.3)
        np.testing.assert_allclose(line(), wanted, atol=2)
        assert v.loader.loaded.center == 4  # so far with the old window
        draw(v)
        np.testing.assert_allclose(line(), wanted, atol=2)
    finally:
        v.close()


def test_independent_fits_sort_and_color_stay_in_source_coordinates(widgets):
    frame = nap.TsdFrame(
        t=[0, 1, 2, 3, 4],
        d=[[100, 20, 0], [104, 30, 1], [102, 40, 2], [500, 30, 4], [502, 50, 5]],
        columns=["y", "x", "z"],
        metadata={"group": [2, 1, 2], "channel": [11, 7, 23]},
    )
    v = viz.show({"pose": frame}, center=1, span=2, scales=True)
    try:
        draw(v)
        panel = v.panels[0]
        graphic = panel.graphic
        loaded = v.loader.loaded
        sliders(v, widgets, "Scale    Shared", "Per row")
        sliders(v, widgets, "Sort by", "group")
        sliders(v, widgets, "Color by", "Field", "group", "Colormap", "viz")
        assert panel.scale.independent and panel.mapping.field == "group"
        assert v.loader.loaded is loaded and panel.graphic is graphic
        assert list(panel.labels) == ["x", "y", "z"]
        assert "channel   7" in panel.describe(1, 0) and "30" in panel.describe(1, 0)
        xy = graphic.data.value[:12, :2].reshape(3, 4, 2)
        np.testing.assert_allclose(xy[:, 0, 1], -np.arange(3) - 1 / 2.2)
        colors = graphic.colors.value
        assert not np.array_equal(colors[0], colors[4])
        np.testing.assert_array_equal(colors[4], colors[8])
        assert panel.scale.row(0).center == 102  # source y
        assert panel.scale.row(1).spacing == pytest.approx(22)
        v.set_scale("pose", "independent", locked=True)
        v.seek(3)
        draw(v)
        assert panel.scale.row(0).center == 102
        v.refit("pose")
        assert panel.scale.row(0).center == 302
        v.set_scale("pose", limits=(0, 600))
        assert panel.scale.center == 300 and panel.scale.spacing == 600
        v.sort_by("pose", None)
        v.color_by("pose", None)
        v.seek(2, span=4)
        draw(v)
        assert panel.scale.spacing == 600
        assert list(panel.labels) == ["y", "x", "z"]
        assert panel.graphic is graphic
        with pytest.raises(ValueError):
            v.set_scale("pose", limits=(3, 2))
        with pytest.raises(ValueError):
            v.sort_by("pose", "unknown")
    finally:
        v.close()


def test_metadata_sort_missing_last_and_original_event_identity(widgets):
    from imgui_bundle import icons_fontawesome_6 as icons

    group = nap.TsGroup(
        {
            4: nap.Ts(t=[0, 2, 2, 4]),
            7: nap.Ts(t=[1, 3]),
            9: nap.Ts(t=[0, 4]),
            31: nap.Ts(t=[0, 4]),
        }
    )
    group.set_info(order=[np.nan, 1, 0, 1], peak=[0, 2 * np.pi, np.pi, np.nan])
    v = viz.show({"units": group}, center=2, span=2)
    try:
        draw(v)
        panel = v.panels[0]
        graphic = panel.graphic
        loaded = v.loader.loaded
        v.color_by("units", "peak", mode="cyclic", limits=(0, 2 * np.pi))
        v.sort_by("units", "order")
        draw(v)
        assert list(panel.labels) == [9, 7, 31, 4]  # two silent rows, one tie
        assert "units 7" in panel.describe(2, 1)
        assert "peak" in panel.describe(2, 1)
        np.testing.assert_array_equal(graphic.data.value[:4, 1], [-1, -3, -3, -1])
        colors = graphic.edge_colors.value[:4].copy()
        np.testing.assert_allclose(colors, np.repeat(colors[:1], 4, axis=0))
        v.sort_by("units", "order", descending=True)
        assert list(panel.labels) == [7, 31, 9, 4]
        np.testing.assert_array_equal(graphic.edge_colors.value[:4], colors)
        assert v.loader.loaded is loaded and graphic is panel.graphic
        point(v)
        menu(v, widgets, icons.ICON_FA_SLIDERS, "Color by", "Colormap", "phase")
        assert panel.mapping.limits == (0, 2 * np.pi)
        drag(v, 100, 300)
        point(v)
        send(v, "key_down", key="n")
        assert v.center == 3
        point(v, y=700)
        send(v, "key_down", key="p")
        assert v.center == 2
        v.theme = "light"
        draw(v)
        assert list(panel.labels) == [7, 31, 9, 4]
    finally:
        v.close()


def test_interval_tooltip_keeps_multiline_name_and_looks_up_epoch_once():
    name = "trial\noutcome"
    epochs = nap.IntervalSet(1, 6, metadata={"side": ["left"]})
    v = viz.show({"signal": nap.Tsd(t=[0, 8], d=[0, 1]), name: epochs}, center=3, span=2)
    try:
        draw(v)
        signal, _ = v.panels
        (layer,) = signal.interval_layers
        layer.near = Mock(wraps=layer.near)
        text = signal.describe(3, 0)
        layer.near.assert_called_once_with(3)
        assert f"{name} #0   1.00000 – 6.00000 s" in text
        assert text.count("outcome") == 1 and "side   left" in text
    finally:
        v.close()


def test_shift_reads_marks_that_are_drawn_wider_than_they_last():
    lone = {"event": nap.Ts(t=[3.1234]), "sample": nap.Tsd(t=[3.1234], d=[7])}
    pulses = nap.IntervalSet([1, 5], [1.002, 5.002])
    signal = nap.Tsd(t=[0, 10], d=[0, 1])
    v = viz.show({"signal": signal, **lone, "pulses": pulses}, center=5, span=10)
    try:
        draw(v)
        panel, event, sample, _ = v.panels
        pixel = v.window.pixel
        y = panel.subplot.viewport.rect[1] + 5
        for t in (1 - pixel, 1.001, 1.002 + pixel):
            _, i = panel.interval_hit(t, y)
            assert i == 0 and "#0   1.00000 – 1.00200 s" in panel.describe(t, 0)
        assert panel.interval_hit(1 - 3 * pixel, y) is None
        beside, far = 3.1234 + 5 * pixel, 3.1234 + 9 * pixel
        assert (
            event.track.event_at(event.primary.data, beside, 0, v.window.bounds, 6 * pixel)
            == 3.1234
        )
        assert (
            event.track.event_at(event.primary.data, far, 0, v.window.bounds, 6 * pixel) is None
        )
        assert "3.12340 s" in sample.describe(beside, 0)
        assert "3.12340 s" not in sample.describe(far, 0)
    finally:
        v.close()


def test_shift_reads_a_short_epoch_between_neighbors_that_touch_it():
    label = {"label": ["NREM", "wake", "NREM"]}
    states = nap.IntervalSet([0, 4, 4.002], [4, 4.002, 10], metadata=label)
    signal = nap.Tsd(t=[0, 10], d=[0, 1])
    v = viz.show({"signal": signal, "states": states}, center=5, span=10)
    try:
        v.show("states")
        panel = v.views["states"]

        def hit(row, t):
            _, top, _, height = panel.subplot.viewport.rect
            y = top + height * np.mean(panel.primary.edges_at(row))
            found = panel.interval_hit(t, y)
            return found and found[1]

        for separate, expected in ((False, [0, 1, 2]), (True, [None, 1, None])):
            v.group_intervals("states", "label", separate=separate)
            draw(v)
            assert [hit(1, t) for t in (3.9, 4.001, 4.1)] == expected
        assert hit(0, 4.001) in (0, 2)  # the short one lies on another row
        v.group_intervals("states", "label")
        v.set_category_visible("states", "wake", False)
        draw(v)
        assert hit(0, 4.001) in (0, 2)
    finally:
        v.close()


def test_interval_categories_share_one_read_and_preserve_original_ids():
    a = nap.IntervalSet([0, 4, 8], [3, 7, 11], metadata={"state": ["A", "B", "A"]})
    b = nap.IntervalSet([1, 9], [2, 10], metadata={"choice": [1, -1]})
    v = viz.show(
        {"signal": nap.Tsd(t=[0, 12], d=[1, 0]), "sleep": a, "trials": b}, center=5, span=12
    )
    try:
        v.add_layer("signal", source="sleep")
        v.add_layer("sleep", source="trials")
        v.hide("trials")
        v.group_intervals("sleep", "state")
        draw(v)
        signal, sleep, _ = v.panels
        data = sleep.bands
        assert data is signal.layers["sleep"].data
        assert sleep.lanes == 2
        assert "state   A" in sleep.describe(1.5, 0) and "choice   1" in sleep.describe(1.5, 0)
        assert sleep.track.groups.names == ("A", "B")
        np.testing.assert_array_equal(data.codes, [0, 1, 0])
        mesh = sleep.graphic
        colors = mesh.colors.value[:12].copy()
        np.testing.assert_array_equal(colors[0], colors[8])
        assert not np.array_equal(colors[0], colors[4])
        assert mesh.positions.value[0, 1] == mesh.positions.value[4, 1]
        v.group_intervals("sleep", "state", separate=True)
        draw(v)
        assert sleep.lanes == 3 and sleep.bands is data
        assert sleep.graphic is mesh and mesh.positions.value[0, 1] > mesh.positions.value[4, 1]
        v.set_category_visible("sleep", "B", False)
        draw(v)
        assert sleep.lanes == 2 and sleep.graphic.indices.buffer.draw_range == (0, 2)
        assert sleep.bands is data and sleep.graphic is mesh
        assert "state   B" not in signal.describe(5, 0)
        assert sleep.track.neighbor(1, True) == 8 and sleep.track.interval_at(5) is None
        assert "#2" in signal.describe(9, 0)
        np.testing.assert_array_equal(mesh.colors.value[4], colors[8])
        v.set_category_visible("sleep", "A", False)
        v.seek(7)
        draw(v)
        assert sleep.bands is None and sleep.track.read_key not in v.loader.results
        v.show_categories("sleep")
        draw(v)
        assert sleep.track.interval_at(5) == (4, 7)
        v.group_intervals("sleep", None)
        draw(v)
        assert sleep.track.groups is None and sleep.bands.codes is None
    finally:
        v.close()


@pytest.mark.parametrize("field", ["label", "category"])
def test_shift_hover_tints_one_epoch_across_all_time_plots(field, monkeypatch):
    # The floating readout can cover the background pixels we want to compare.
    monkeypatch.setattr(imgui, "set_tooltip", lambda text: None)
    bouts = nap.IntervalSet([0, 3, 6], [2, 4, 8], metadata={field: ["A", "B", "A"]})
    flat = nap.Tsd(t=np.arange(11), d=np.zeros(11))
    v = viz.show({"first": flat, "bouts": bouts, "last": flat}, center=5, span=8)
    try:
        v.show("bouts")
        draw(v)
        first, panel, last = v.time_panels
        assert panel.track.groups.names == ("A", "B") and panel.lanes == 1
        reads = log_reads(v)
        _, top, w, h = panel.subplot.viewport.rect
        # Sample above the bands, clear of the legend and outline.
        ys = [50, round(top + 25), round(last.subplot.viewport.rect[1] + 50)]
        xs = [round(w * (t - 1) / 8) for t in (1.5, 2.5, 3.5, 7)]

        def pixels(x=None, y=None):
            # Sample beside the shared vertical Shift guide.
            if x is not None:
                point(v, x + 10, y)
            return np.asarray(v.figure.canvas.draw())[ys, :, :3][:, xs]

        middle = top + h / 2
        plain = pixels(xs[1], middle)  # gap
        np.testing.assert_array_equal(pixels(xs[0], middle), plain)
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        a = pixels()  # starts offscreen
        assert (a[:, 0, 1] > plain[:, 0, 1]).all()
        assert (a[:, 0, 1] > a[:, 0, 0]).all()  # green Set2 swatch
        np.testing.assert_array_equal(a[:, 1:], plain[:, 1:])
        send(v, "key_up", key="Shift")
        np.testing.assert_array_equal(pixels(), plain)
        v.group_intervals("bouts", field, separate=True)
        draw(v)
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        y0, y1 = [top + h * np.mean(panel.primary.edges(code)) for code in (0, 1)]
        np.testing.assert_array_equal(pixels(xs[1], y0), plain)
        np.testing.assert_array_equal(pixels(xs[2], y0), plain)
        b = pixels(xs[2], y1)
        assert (b[:, 2, 0] > b[:, 2, 1]).all()  # orange Set2 swatch
        np.testing.assert_array_equal(b[:, [0, 1, 3]], plain[:, [0, 1, 3]])
        v.set_category_visible("bouts", "B", False)
        np.testing.assert_array_equal(pixels(xs[2], middle), plain)

        # The automatic overlay is a thin strip while the interval panel is open.
        _, y, _, height = first.subplot.viewport.rect
        np.testing.assert_array_equal(pixels(xs[0], y + height - 12), plain)
        strip = pixels(xs[0], y + height - 3)
        np.testing.assert_array_equal(strip, a)
        send(v, "key_up", key="Shift")
        np.testing.assert_array_equal(pixels(xs[0], y + height - 3), plain)
        assert not reads
    finally:
        v.close()


def test_interval_field_change_during_read_cannot_relabel_old_codes():
    trials = nap.IntervalSet(
        [0, 3, 6],
        [2, 5, 8],
        metadata={"first": ["A", "B", "C"], "second": ["X", "X", "Y"]},
    )
    v = viz.show({"trials": trials}, center=3, span=6)
    try:
        v.group_intervals("trials", "first")
        draw(v)
        panel = v.panels[0]
        v.seek(5)
        with pending_read(v, panel.track):
            v.group_intervals("trials", "second", separate=True)
            assert panel.bands is None
        v.figure.canvas.draw()
        assert panel.bands is None
        draw(v)
        np.testing.assert_array_equal(panel.bands.codes, [0, 0, 1])
        assert panel.lanes == 2 and len(v.loader.results) == 1
    finally:
        v.close()


def test_interval_color_is_independent_of_window_filter_and_placement():
    t = np.arange(4) * 2
    epochs = nap.IntervalSet(
        t,
        t + [1, 1.5, 0.25, 1],
        metadata={
            "stage": ["A", "A", "B", "A"],
            "place": ["X", "Y", "Y", "X"],
        },
    )
    v = viz.show({"epochs": epochs, "other": nap.IntervalSet(1, 4)}, center=4.5, span=6)
    try:
        v.group_intervals("epochs", "stage", separate=True)
        v.add_layer("other", source="epochs")
        draw(v)
        panel, other = v.panels
        bands = panel.bands
        reads = log_reads(v)
        v.color_intervals("epochs", "place", palette="tab10")
        draw(v)
        np.testing.assert_array_equal(bands.ids, [1, 2, 3])
        colors = panel.graphic.colors.value[:12:4].copy()
        np.testing.assert_array_equal(colors[0], colors[1])
        assert not np.array_equal(colors[0], colors[2])
        v.set_category_visible("epochs", "B", False)
        draw(v)
        np.testing.assert_array_equal(panel.graphic.colors.value[:8:4], colors[[0, 2]])
        v.color_intervals("epochs", duration=True, palette="plasma")
        draw(v)
        assert panel.interval_colors.limits == (0.25, 1.5)
        assert other.layers["epochs"].color_at(3) == panel.primary.color_at(0)
        assert panel.primary.color_at(1) != panel.primary.color_at(3)
        assert panel.bands is bands is other.layers["epochs"].data
        assert not reads
        v.color_intervals("epochs")
        assert panel.primary.color_at(1) == panel.primary.color_at(3)
        with pytest.raises(ValueError, match="duration"):
            v.color_intervals("epochs", "stage", duration=True)
    finally:
        v.close()


def test_overlapping_bands_blend_in_scene_and_combined_panel_uses_selection():
    objects = {
        "trace": nap.Tsd(t=[0, 5], d=[0, 1]),
        "a": nap.IntervalSet(1, 3),
        "b": nap.IntervalSet(2, 4),
    }
    v = viz.show(objects, center=2.5, span=5)
    try:
        for name in ("a", "b"):
            v.add_layer("trace", source=name)
        v.add_layer("a", source="b")
        v.hide("b")
        draw(v)
        image = v.figure.export_numpy()
        width = image.shape[1]
        pixels = image[40, [width * i // 10 for i in (1, 3, 5, 7)], :3]
        assert len(np.unique(pixels, axis=0)) == 4
        v.controls._row = v.views["a"].track, 0
        v.select_interval("a", "b")
        v.controls._loop()
        assert v.loop == (2, 4)
    finally:
        v.close()
