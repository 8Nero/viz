"""Time-by-channel cells on real offscreen fastplotlib figures."""

from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import drag, draw, menu, pending_read, right_click, send, sliders
from viz.adapters import FrameReader
from viz.theme import HeatmapColors

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def frame():
    return nap.TsdFrame(
        t=[0, 1, 2, 5, 6, 7],
        d=[[0, 2, 4], [1, np.nan, -2], [2, 3, 1], [3, 5, 0], [9, 3, 7], [6, 10, 2]],
        columns=["a", "b", "c"],
        metadata={"priority": [2, 0, 1]},
        time_support=nap.IntervalSet([0, 5], [2, 7]),
    )


def test_heatmap_export_native_cells_transparency_bands_and_reuse(frame):
    v = viz.show({"signal": frame, "epochs": nap.IntervalSet(1, 6)}, center=3, span=8)
    try:
        panel = v.panels[0]
        v.set_heatmap("signal", limits=(0, 4), palette="viridis")
        draw(v)
        image = panel.graphic
        assert image.interpolation == "nearest"
        assert not panel.subplot.controller.enabled and not panel.subplot.camera.maintain_aspect
        texture = image.data
        assert panel.shade.visible
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            pixels = v.figure.export_numpy()[:, :, :3]
            _, _, width, height = panel.subplot.viewport.rect
            rows = pixels[[int(height * i / 6) for i in (1, 3, 5)]]
            background = list(bytes.fromhex(v.palette.surface[1:]))
            # The first and last cells are clipped to their support boundaries.
            mask = np.any(rows[0] != background, axis=1)
            edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
            np.testing.assert_allclose(edges, np.array([1, 3, 6, 8]) * width / 8, atol=1)
            # First channel on top, a real zero, a missing sample and the extrema.
            x = int(width / 4)
            np.testing.assert_allclose(rows[0, x // 2 + 3], [68, 1, 84], atol=1)
            np.testing.assert_allclose(rows[2, x // 2 + 3], [253, 231, 37], atol=1)
            np.testing.assert_array_equal(rows[1, x], background)
            blank = np.flatnonzero(np.all(rows[1, : int(width * 3 / 8)] == background, axis=1))
            assert blank[-1] == pytest.approx(2.5 * width / 8, abs=1)
            band = list(bytes.fromhex(v.palette.interval[1:]))
            coverage = np.flatnonzero(np.all(pixels[: int(height)] == band, axis=2).any(axis=0))
            np.testing.assert_allclose(coverage[[0, -1]], [width / 4, 7 * width / 8], atol=1)
        v.seek(6, 2)
        draw(v)
        assert panel.graphic is image and image.data is texture
        v.seek(3, 1)
        draw(v)
        assert not image.visible
        v.seek(1, 2)
        draw(v)
        assert image.visible and panel.graphic is image
    finally:
        v.close()


def test_column_selection_sort_inspection_and_switches(frame):
    v = viz.show(
        {"signal": frame, "epochs": nap.IntervalSet(1, 6)},
        center=1,
        span=2,
        units={"signal": "V"},
    )
    try:
        panel = v.panels[0]
        v.set_columns("signal", ["c", "a"])
        v.set_scale("signal", "independent")
        v.color_by("signal", "priority")
        draw(v)
        traces, bands = panel.graphic, panel.shade
        assert list(panel.labels) == ["c", "a"]
        assert "signal c" in panel.describe(1, 0) and "-2 V" in panel.describe(1, 0)
        v.set_heatmap("signal")
        draw(v)
        heat = panel.heatmap
        assert heat.mapping.limits == (-4, 4)
        assert not traces.visible and panel.shade is bands
        assert "signal c" in panel.describe(0.8, 0) and "-2 V" in panel.describe(0.8, 0)
        assert "1.000000 s" in panel.describe(0.8, 0)
        assert "#0" in panel.describe(1, 1)
        assert "mean" in panel.describe(1, 1).lower()
        data = heat.data
        v.sort_by("signal", "priority", descending=True)
        assert list(panel.labels) == ["a", "c"] and heat.data is data
        assert "1 V" in panel.describe(1, 0)
        v.seek(6)
        draw(v)
        assert heat.mapping.limits == (-4, 4)
        v.refit("signal")
        assert heat.mapping.limits == (0, 9)
        v.set_state_space("signal", "a", "b")
        draw(v)
        assert panel.state.data.current == (6, 9, 3)
        v.set_heatmap("signal", statistic="rms")
        draw(v)
        assert panel.shade.visible and panel.heatmap.mapping.limits == (0, 9)
        v.set_traces("signal")
        draw(v)
        assert (v.center, v.span) == (6, 2)
        assert panel.graphic is traces and panel.shade.visible
        assert panel.scale.independent and panel.mapping.field == "priority"
        assert list(panel.labels) == ["a", "c"]
        assert "signal c" in panel.describe(6, 1) and "7 V" in panel.describe(6, 1)
        v.set_columns("signal")
        draw(v)
        assert list(panel.labels) == ["a", "c", "b"]
    finally:
        v.close()


def test_corner_legend_columns_and_time_gestures(frame, widgets):
    v = viz.show({"value": frame}, center=3, span=4)
    try:
        panel = v.panels[0]

        sliders(v, widgets, "View", "Image")
        assert panel.heatmap.statistic == "mean"
        image = panel.graphic
        sliders(v, widgets, "Values", "RMS")
        assert panel.heatmap.statistic == "rms" and image is panel.graphic
        drag(v, 120, 100)  # dismiss the combo parent
        widgets.clear()
        drag(v, 14, 23)  # panel name
        draw(v)
        assert "Columns" in widgets and "Values" in widgets
        drag(v, 240, 400)
        widgets.clear()
        drag(v, 14, 120)  # gradient
        draw(v)
        assert "Columns" not in widgets and "Values" in widgets
        menu(v, widgets, "Colormap", "inferno")
        assert panel.heatmap.mapping.palette == "inferno"
        assert panel.heatmap.mapping.manual_limits is None
        assert (v.center, v.span) == (3, 4)
        drag(v, 240, 400)
        sliders(v, widgets, "Columns", "b")
        assert list(panel.labels) == ["a", "c"]
        drag(v, 130, 320)
        drag(v, 130, 320, 400)
        assert v.center < 3
        send(v, "wheel", x=400, y=130, dx=0, dy=-200)
        assert v.span < 4
        sliders(v, widgets, "View", "Traces")
        assert panel.heatmap is None and list(panel.labels) == ["a", "c"]
    finally:
        v.close()


def test_fit_interval_only_on_the_image_strip(frame, widgets):
    v = viz.show({"signal": frame, "epochs": nap.IntervalSet(1, 6)}, center=3, span=2)
    try:
        v.set_heatmap("signal")
        draw(v)
        panel = v.panels[0]
        _, _, width, height = panel.subplot.viewport.rect
        right_click(v, width / 2, height / 2)
        assert "Fit interval" not in widgets
        y = np.mean(panel.layers["epochs"].edges_at(0)) * height
        right_click(v, width / 2, y)
        menu(v, widgets, "Fit interval")
        assert v.center == 3.5 and v.span == pytest.approx(5 * 1.16)
    finally:
        v.close()


def test_menu_remembers_image_options_per_panel_but_refits_automatic_limits(frame, widgets):
    v = viz.show(
        {"signal": frame, "other": frame, "bands": nap.IntervalSet(0, 2)},
        center=1,
        span=2,
    )
    try:
        signal, other, _ = v.panels
        v.set_heatmap("signal", statistic="rms", palette="inferno", limits=(0, 5))
        v.sort_by("signal", "priority")
        draw(v)
        bands = signal.shade
        sliders(v, widgets, "View", "Traces")
        v.set_columns("signal", ["a", "c"])
        sliders(v, widgets, "View", "Image")
        heat = signal.heatmap
        assert (heat.statistic, heat.mapping.palette, heat.mapping.limits) == (
            "rms",
            "inferno",
            (0, 5),
        )
        assert list(signal.labels) == ["c", "a"] and signal.shade is bands
        assert other.heatmap is None and (v.center, v.span) == (1, 2)

        v.refit("signal")
        assert heat.mapping.limits == (0, 4)
        sliders(v, widgets, "View", "Traces")
        v.seek(6)
        draw(v)
        sliders(v, widgets, "View", "Image")
        assert signal.heatmap.mapping.limits == (0, 9)
        assert signal.heatmap.mapping.palette == "inferno"
        v.set_traces("signal")
        v.set_heatmap("signal")
        draw(v)
        assert signal.heatmap.statistic == "mean"
        assert signal.heatmap.mapping.palette == "auto"
    finally:
        v.close()


def test_image_edits_leave_unrelated_plots_alone(frame):
    signal = nap.Tsd(t=[0, 7], d=[0, 1])
    objects = {"image": frame, "signal": signal, "epochs": nap.IntervalSet(1, 6)}
    v = viz.show(objects, center=3, span=8)
    try:
        image, other, _ = v.panels
        v.add_layer("signal", source="epochs")
        v.set_heatmap("image", columns=["c", "a"])
        draw(v)
        data = image.primary.data
        bands = other.layers["epochs"]
        bands.plot = Mock(wraps=bands.plot)
        v.layout.arrange = Mock(wraps=v.layout.arrange)

        v.set_heatmap("image", limits=(-5, 5))
        v.set_columns("image", ["c", "a"])
        v.set_columns("image", ["a", "c"])
        draw(v)
        assert image.primary.data is data and image.heatmap.mapping.limits == (-5, 5)
        assert list(image.labels) == ["a", "c"]
        v.set_heatmap("image", columns=["c", "a"], palette="inferno")
        draw(v)
        assert image.primary.data is data and image.heatmap.mapping.palette == "inferno"
        assert list(image.labels) == ["c", "a"]
        v.layout.arrange.assert_not_called()
        bands.plot.assert_not_called()
    finally:
        v.close()


def test_many_channels_share_reads_across_styles_and_ignore_late_results(monkeypatch):
    t = np.arange(8000) / 1000
    values = np.arange(len(t) * 320, dtype=np.int16).reshape(len(t), 320)
    frame = nap.TsdFrame(t=t, d=values)
    reads = []
    read = FrameReader.read

    def logged(reader, window):
        reads.append((reader.statistic, reader.indices))
        return read(reader, window)

    monkeypatch.setattr(FrameReader, "read", logged)
    v = viz.show({"first": frame, "second": frame}, center=2, span=4)
    try:
        a, b = v.panels
        v.set_heatmap("first")
        v.set_heatmap("second", palette="inferno")
        draw(v)
        assert a.primary.data is b.primary.data and a.graphic is not b.graphic
        assert a.graphic.data.shape[0] == 320
        v.set_heatmap("first", limits=(-10, 10))
        v.theme = "light"
        v.hide("second")
        draw(v)
        assert reads == [("mean", None)]
        v.seek(4)
        with pending_read(v, FrameReader):
            v.set_heatmap("first", columns=[319, 0], statistic="rms")
            v.seek(5)
        v.figure.canvas.draw()
        assert a.primary.data is None and not a.graphic.visible
        draw(v)
        assert reads == [("mean", None), ("mean", None), ("rms", (0, 319))]
        assert list(a.labels) == [319, 0]
        info = a.describe(5, 0)
        assert "RMS" in info and " – " in info and "first 319" in info
        assert np.nanmax(a.primary.data.values) > 30000  # square in floating point
        v.set_layer_visible("first", "first", False)
        v.seek(6)
        draw(v)
        assert len(reads) == 3 and not a.graphic.visible
    finally:
        v.close()


def test_single_column_first_finite_fit_and_invalid_configuration():
    frame = nap.TsdFrame(t=[0, 1, 2, 3], d=[[np.nan], [np.inf], [0], [9]], columns=[32])
    v = viz.show({"value": frame, "line": nap.Tsd(t=[0, 3], d=[1, 2])}, center=0.5, span=1)
    try:
        panel, line = v.panels
        v.add_layer("value", source="line")
        v.set_heatmap("value")
        draw(v)
        assert panel.heatmap.mapping.limits is None
        assert not panel.layers["line"].graphic.visible and line.graphic.visible
        v.seek(2, 0.2)
        draw(v)
        assert panel.graphic.visible and panel.heatmap.mapping.limits == (0, 1)
        v.seek(3)
        draw(v)
        assert panel.heatmap.mapping.limits == (0, 1)
        with pytest.raises(TypeError, match="TsdFrame"):
            v.set_heatmap("line")
        for settings in (
            {"statistic": "sum"},
            {"palette": "missing"},
            {"limits": (3, 1)},
            {"columns": [0]},
            {"columns": []},
            {"columns": [32, 32]},
        ):
            with pytest.raises(ValueError):
                v.set_heatmap("value", **settings)
        assert panel.heatmap.mapping.limits == (0, 1)
        v.set_traces("value")
        draw(v)
        assert panel.layers["line"].graphic.visible
    finally:
        v.close()


@pytest.mark.parametrize(
    "values, limits, palette",
    [
        ((-120, -70), (-120, -70), "viridis"),  # decibels
        ((-9, 0), (-9, 0), "viridis"),
        ((-3, -3), (-3, 0), "viridis"),
        ((-1, 4), (-4, 4), "coolwarm"),
        ((2, 5), (2, 5), "viridis"),
    ],
)
def test_automatic_colors_center_on_zero_only_when_values_cross_it(values, limits, palette):
    colors = HeatmapColors()
    colors.fit(values)
    assert colors.limits == limits and colors.automatic == palette


def test_sparse_bins_only_color_observed_pixels_after_resize():
    frame = nap.TsdFrame(
        t=[0.0027, 0.1001, 0.1001, 0.5051, 0.7911, 1.0002],
        d=[[0], [-1], [1], [np.nan], [-2], [8]],
    )
    v = viz.show({"a": frame}, center=0.5015, span=1)
    try:
        v.set_heatmap("a", limits=(-2, 8))
        draw(v)
        panel = v.panels[0]
        graphic = panel.graphic
        assert panel.heatmap.mapping.fraction(0) == 0.5
        v.figure.canvas.set_logical_size(400, 300)
        draw(v)
        assert panel.graphic is graphic
        image = v.figure.export_numpy()[100, :, :3]
        background = list(bytes.fromhex(v.palette.surface[1:]))
        observed = np.flatnonzero(np.any(image != background, axis=1))
        # The window begins 0.6 pixels into a bin. The last partial bin
        # covers the final pixel center, and the invalid bin stays blank.
        np.testing.assert_array_equal(observed, [0, 39, 315, 399])
        np.testing.assert_array_equal(image[0], image[39])
        assert "0.100000 – 0.102500 s" in panel.describe(0.1003, 0)
        assert "Mean" not in panel.describe(0.5051, 0)
    finally:
        v.close()
