"""Time-by-channel cells on real offscreen fastplotlib figures."""

from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest

from tests._offscreen import (
    band,
    click,
    double_click,
    drag,
    draw,
    enter,
    hover,
    inspect,
    menu,
    middle,
    on_ruler,
    open_viewer,
    overlaid,
    pending_read,
    point,
    refresh,
    rgb,
    right_click,
    send,
    shade,
    strike,
    told,
    write,
)
from viz.data.adapters import FrameReader
from viz.data.reductions import usual_limits
from viz.style.coloring import ValueColors
from viz.style.theme import palette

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


@pytest.fixture
def reads(monkeypatch):
    """The statistic and the columns of every read of cells."""
    reads, read = [], FrameReader.read

    def logged(reader, *args):
        reads.append((reader.statistic, reader.indices))
        return read(reader, *args)

    monkeypatch.setattr(FrameReader, "read", logged)
    return reads


def decoder(bins, turn=360, **options):
    """A probability over bins of an angle. Its peak goes from zero around once in 20 s."""
    t = np.arange(0, 20, 0.05)
    density = np.exp(6 * np.cos(2 * np.pi * (bins / turn - t[:, None] / 20)))
    density /= density.sum(axis=1, keepdims=True)
    return nap.TsdFrame(t=t, d=density, columns=bins, **options)


def along(widgets, *shares):
    """The height of the histogram, then the places of shares of its axis."""
    (left, top), (right, bottom) = widgets["spread"]
    return (top + bottom) / 2, *(left + 8 + q * (right - left - 16) for q in shares)


def test_heatmap_export_native_cells_transparency_bands_and_reuse(frame):
    with open_viewer({"signal": frame, "epochs": nap.IntervalSet(1, 6)}, center=3, span=8) as v:
        panel = v.panels[0]
        v.add_layer("signal", source="epochs")
        v.set_heatmap("signal")
        v.set_color("signal", cmap="viridis", limits=(0, 4))
        draw(v)
        image = panel.graphic
        assert image.interpolation == "nearest"
        assert not panel.subplot.controller.enabled and not panel.subplot.camera.maintain_aspect
        texture = image.data
        assert panel.layers["epochs"].graphic.visible
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            pixels = v.figure.export_numpy()[:, :, :3]
            _, _, width, height = panel.subplot.viewport.rect
            rows = pixels[[int(height * i / 6) for i in (1, 3, 5)]]
            background = rgb(v.palette.surface)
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
            near = abs(pixels[: int(height)] - band(panel.layers["epochs"])) <= 1
            coverage = np.flatnonzero(near.all(axis=2).any(axis=0))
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


def test_column_selection_sort_inspection_and_switches(frame):
    with open_viewer(
        {"signal": frame, "epochs": nap.IntervalSet(1, 6)},
        center=1,
        span=2,
        units={"signal": "V"},
    ) as v:
        panel = v.panels[0]
        v.add_layer("signal", source="epochs")
        v.set_columns("signal", ["c", "a"])
        v.set_scale("signal", "independent")
        v.set_color("signal", by="priority")
        draw(v)
        traces, bands = panel.graphic, panel.layers["epochs"].graphic
        assert list(panel.labels) == ["c", "a"]
        assert told(v, "signal", 1) == "signal  c  -2.00 V  epochs"
        v.set_heatmap("signal")
        draw(v)
        heat = panel.heatmap
        assert heat.paint.limits == (-4, 4)
        assert not traces.visible and panel.layers["epochs"].graphic is bands
        assert "c  -2" in told(v, "signal", 0.8)
        data = heat.data
        v.sort_by("signal", "priority", descending=True)
        assert list(panel.labels) == ["a", "c"] and heat.data is data
        assert "a  1" in told(v, "signal", 1)
        v.center = 6
        draw(v)
        assert heat.paint.limits == (-9, 9)  # it takes in the 9 and keeps the -2
        v.refit("signal")
        assert heat.paint.limits == (0, 9)
        v.set_state_space("signal", "a", "b")
        draw(v)
        assert panel.state.current == (6, 9, 3)
        v.set_heatmap("signal", statistic="rms")
        draw(v)
        assert bands.visible and panel.heatmap.paint.limits == (0, 9)
        v.set_traces("signal")
        draw(v)
        assert (v.center, v.span) == (6, 2)
        assert panel.graphic is traces and bands.visible
        assert panel.scale.independent and panel.primary.paint.by == "priority"
        assert list(panel.labels) == ["a", "c"]
        assert "c  7.00 V" in told(v, "signal", 6, 1)
        v.set_columns("signal")
        draw(v)
        assert list(panel.labels) == ["a", "c", "b"]


def test_the_corner_opens_the_inspector_or_the_maps_and_the_plot_still_pans(frame, widgets):
    with open_viewer({"value": frame}, center=3, span=4) as v:
        panel = v.panels[0]
        inspect(v, widgets, "value")
        menu(v, widgets, "Image")
        assert panel.heatmap.statistic == "mean"
        image = panel.graphic
        menu(v, widgets, "RMS")
        assert panel.heatmap.statistic == "rms" and image is panel.graphic
        drag(v, 14, 23)  # the name closes the inspector
        refresh(v, widgets)
        assert "spread" not in widgets and not v.controls.pickers.open
        drag(v, 14, 70)  # the gradient
        write(v, "inferno")
        refresh(v, widgets)
        assert "spread" not in widgets
        menu(v, widgets, "inferno")
        assert panel.paint.map.name == "inferno" and not panel.rules["image"].limits
        assert (v.center, v.span) == (3, 4)
        inspect(v, widgets, "value")
        hover(v, widgets["row1"])
        menu(v, widgets, "eye1")
        assert list(panel.labels) == ["a", "c"] and (v.center, v.span) == (3, 4)
        drag(v, 130, 320, 400)
        assert v.center < 3
        send(v, "wheel", x=400, y=130, dx=0, dy=-200)
        assert v.span < 4
        menu(v, widgets, "Traces")
        assert panel.heatmap is None and list(panel.labels) == ["a", "c"]


def test_fit_interval_only_on_the_image_strip(frame, widgets):
    with open_viewer({"signal": frame, "epochs": nap.IntervalSet(1, 6)}, center=3, span=2) as v:
        v.set_heatmap("signal")
        v.add_layer("signal", source="epochs")
        draw(v)
        panel = v.panels[0]
        _, _, width, height = panel.subplot.viewport.rect
        right_click(v, width / 2, height / 2)
        assert "Fit interval" not in widgets
        y = np.mean(panel.layers["epochs"].edges_at(0)) * height
        right_click(v, width / 2, y)
        menu(v, widgets, "Fit interval")
        assert v.center == 3.5 and v.span == pytest.approx(5 * 1.3)


def test_the_inspector_remembers_the_image_of_each_panel_but_fits_automatic_limits_again(
    frame, widgets
):
    with open_viewer(
        {"signal": frame, "other": frame, "bands": nap.IntervalSet(0, 2)},
        center=1,
        span=2,
    ) as v:
        signal, other, _ = v.panels
        v.set_heatmap("signal", statistic="rms")
        v.set_color("signal", cmap="inferno", limits=(0, 5))
        v.sort_by("signal", "priority")
        draw(v)
        bands = shade(signal)
        inspect(v, widgets, "signal")
        menu(v, widgets, "Traces")
        v.set_columns("signal", ["a", "c"])
        menu(v, widgets, "Image")
        assert signal.heatmap.statistic == "rms"
        assert (signal.paint.map.name, signal.paint.limits) == ("inferno", (0, 5))
        assert list(signal.labels) == ["c", "a"] and shade(signal) is bands
        assert other.heatmap is None and (v.center, v.span) == (1, 2)

        v.refit("signal")
        assert signal.paint.limits == (0, 4)
        menu(v, widgets, "Traces")
        v.seek(6)
        menu(v, widgets, "Image")
        assert signal.paint.limits == (0, 9) and signal.paint.map.name == "inferno"
        v.set_color("signal", cmap="inferno", limits=(0, 5))
        menu(v, widgets, "Mean")  # those limits were for the RMS
        assert signal.heatmap.statistic == "mean"
        assert signal.paint.limits == (0, 9) and signal.paint.map.name == "inferno"
        menu(v, widgets, "RMS")
        assert signal.paint.limits == (0, 5)


def test_a_selected_row_stays_in_sight_where_rows_are_low():
    data = np.random.default_rng(0).random((100, 300))
    frame = nap.TsdFrame(t=np.arange(100) / 10, d=data)
    with open_viewer({"cells": frame}, center=5, span=9) as v:
        v.set_heatmap("cells")
        draw(v)
        panel = v.panels[0]
        _, top, _, height = panel.subplot.viewport.rect
        y = top + panel.row_center(140) * height

        def seen():
            """The plot below its name while the pointer is on the bar."""
            point(v, 640, 796)
            draw(v)
            return np.array(v.figure.canvas.draw())[28 : int(top + height)]

        click(v, ((600, y), (600, y)))
        assert panel.picked == 140
        chosen = seen()
        strike(v, "Escape")
        rows, columns = np.nonzero((seen() != chosen).any(axis=2))
        assert len(rows) and abs(rows + 28 - y).max() < 12 and columns.max() < 60
        assert (chosen[round(y) - 28, 3, :3] == rgb(v.palette.surface)).all()  # its edge


def test_a_trace_without_a_known_unit_goes_over_an_image_on_a_scale():
    decoded, t = decoder(np.arange(5, 360, 10.0)), np.arange(0, 20, 0.05)
    objects = {"decoded": decoded, "heading": nap.Tsd(t=t, d=18 * t - 108)}
    for units in {}, {"decoded": "deg"}, {"heading": "deg"}:
        with open_viewer(objects, center=6, span=4, units=units) as v:
            v.set_columns("decoded", decoded.columns[:9])
            v.add_layer("decoded", source="heading")
            v.set_columns("decoded", decoded.columns)
            draw(v)
            panel = v.panels[0]
            line = panel.layers["heading"]
            assert line.drawn and panel.unit == units.get("decoded", "")
            y = line.graphic.data.value[: line.graphic.data.buffer.draw_range[1], 1]
            heights = 360 * (1 - (0.5 - y) / 36)
            assert np.nanmax(abs(np.diff(heights))) < 2  # no line from the bottom to the top
            # It goes from -36 to 36. If either is an angle, the first half is at the top.
            ends = np.nanmin(heights), np.nanmax(heights)
            assert ends == pytest.approx((0, 360) if units else (-36, 36), abs=0.01)
    units = {"decoded": "deg", "heading": "rad"}
    with (
        open_viewer(objects, units=units) as v,
        pytest.raises(ValueError, match="scale in deg"),
    ):
        v.add_layer("decoded", source="heading")


def test_the_line_over_an_image_is_read_together_with_the_cell():
    t = np.arange(0, 20, 0.05)
    objects = {"decoded": decoder(np.arange(5, 360, 10.0)), "heading": nap.Tsd(t=t, d=18 * t)}
    with open_viewer(objects, center=6, span=4, units=dict.fromkeys(objects, "deg")) as v:
        v.add_layer("decoded", source="heading")
        line = told(v, "decoded", 7, 12)
        assert "235 deg" in line and line.endswith("heading  126.0 deg")
        assert told(v, "decoded", 6, 12).endswith("heading  108.0 deg")


def test_a_line_over_an_image_has_the_unit_of_the_rows_and_not_of_their_values():
    t = np.arange(0, 20, 0.05)
    objects = {
        "decoded": decoder(np.arange(5, 360, 10.0)),
        "power": nap.TsdFrame(t=t, d=np.ones((400, 20)), columns=np.arange(10.0, 210, 10)),
        "line": nap.Tsd(t=t, d=18 * t),
    }
    units = {"decoded": "deg", "power": "µV²"}
    with open_viewer(objects, center=6, span=4, units=units) as v:
        v.set_heatmap("power", scale=True)
        for name in units:
            v.add_layer(name, source="line")
        draw(v)
        assert told(v, "decoded", 6).endswith("line  108.0 deg")
        assert told(v, "power").endswith("line  108.0")


def test_image_edits_leave_unrelated_plots_alone(frame):
    signal = nap.Tsd(t=[0, 7], d=[0, 1])
    objects = {"image": frame, "signal": signal, "epochs": nap.IntervalSet(1, 6)}
    with open_viewer(objects, center=3, span=8) as v:
        image, other, _ = v.panels
        v.add_layer("signal", source="epochs")
        v.set_heatmap("image", columns=["c", "a"])
        draw(v)
        data = image.primary.data
        bands = other.layers["epochs"]
        bands.plot = Mock(wraps=bands.plot)
        v.layout.arrange = Mock(wraps=v.layout.arrange)

        v.set_color("image", limits=(-5, 5))
        v.set_columns("image", ["c", "a"])
        v.set_columns("image", ["a", "c"])
        draw(v)
        assert image.primary.data is data and image.heatmap.paint.limits == (-5, 5)
        assert list(image.labels) == ["a", "c"]
        v.set_heatmap("image", columns=["c", "a"])
        v.set_color("image", cmap="inferno")
        draw(v)
        assert image.primary.data is data and image.heatmap.paint.map.name == "inferno"
        assert list(image.labels) == ["c", "a"]
        v.layout.arrange.assert_not_called()
        bands.plot.assert_not_called()


def test_many_channels_share_reads_across_styles_and_ignore_late_results(reads):
    t = np.arange(8000) / 1000
    values = np.arange(len(t) * 320, dtype=np.int16).reshape(len(t), 320)
    frame = nap.TsdFrame(t=t, d=values)
    with open_viewer({"first": frame, "second": frame}, center=2, span=4) as v:
        a, b = v.panels
        v.set_heatmap("first")
        v.set_heatmap("second")
        v.set_color("second", cmap="inferno")
        draw(v)
        assert a.primary.data is b.primary.data and a.graphic is not b.graphic
        assert a.graphic.data.shape[0] == 320
        v.set_color("first", limits=(-10, 10))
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
        assert "319" in told(v, "first", 5)
        assert np.nanmax(a.primary.data.values) > 30000  # square in floating point
        v.set_layer_visible("first", "first", False)
        v.seek(6)
        draw(v)
        assert len(reads) == 3 and not a.graphic.visible


def test_single_column_first_finite_fit_and_invalid_configuration():
    frame = nap.TsdFrame(t=[0, 1, 2, 3], d=[[np.nan], [np.inf], [0], [9]], columns=[32])
    with open_viewer(
        {"value": frame, "line": nap.Tsd(t=[0, 3], d=[1, 2])}, center=0.5, span=1
    ) as v:
        panel, line = v.panels
        v.add_layer("value", source="line")
        v.set_heatmap("value")
        draw(v)
        assert panel.heatmap.paint.limits is None
        assert not panel.layers["line"].graphic.visible and line.graphic.visible
        v.seek(2, 0.2)
        draw(v)
        assert panel.graphic.visible and panel.heatmap.paint.limits == (0, 1)
        v.seek(3)
        draw(v)
        assert panel.heatmap.paint.limits == (0, 9)
        with pytest.raises(TypeError, match="TsdFrame"):
            v.set_heatmap("line")
        for settings in (
            {"statistic": "sum"},
            {"columns": [0]},
            {"columns": []},
            {"columns": [32, 32]},
        ):
            with pytest.raises(ValueError):
                v.set_heatmap("value", **settings)
        for settings in (
            {"cmap": "missing"},
            {"limits": (3, 1)},
            {"limits": (0, np.inf)},
            {"by": "each"},
            {"color": "tomato"},
            {"color": {32: "tomato"}},
        ):
            with pytest.raises(ValueError):
                v.set_color("value", **settings)
        assert panel.heatmap.paint.limits == (0, 9)
        v.set_traces("value")
        draw(v)
        assert panel.layers["line"].graphic.visible


@pytest.mark.parametrize(
    "values, limits, name",
    [
        ((-120, -70), (-120, -70), "viridis"),  # decibels
        ((-9, 0), (-9, 0), "viridis"),
        ((-3, -3), (-3, 0), "viridis"),
        ((-1, 4), (-4, 4), "coolwarm"),
        ((2, 5), (2, 5), "viridis"),
    ],
)
def test_automatic_colors_center_on_zero_only_when_values_cross_it(values, limits, name):
    colors = ValueColors()
    colors.choose(palette("dark"))
    colors.fit(values)
    assert colors.limits == limits and colors.map.name == name


def test_the_colors_of_an_image_take_in_louder_values_later_on():
    t = np.arange(0, 40, 0.01)
    loud = np.where(t < 20, 0.02, 1.0)[:, None] * np.sin(9 * t[:, None] + np.arange(4))
    with open_viewer({"lfp": nap.TsdFrame(t=t, d=loud)}, center=10, span=10) as v:
        v.set_heatmap("lfp")
        draw(v)
        paint = v.panels[0].paint
        assert paint.limits == pytest.approx((-0.02, 0.02), rel=0.02)
        v.seek(30)
        draw(v)
        assert paint.limits == pytest.approx((-1, 1), rel=0.02)
        v.seek(10)
        draw(v)
        assert paint.limits == pytest.approx((-1, 1), rel=0.02)
        v.set_color("lfp", limits=(-3, 3))
        v.seek(30)
        draw(v)
        assert paint.limits == (-3, 3)


def test_an_image_keeps_its_map_while_its_range_grows():
    t = np.arange(0, 40, 0.01)
    values = 1.5 + 0.5 * np.sin(t)[:, None] * np.ones(4)
    values[t >= 20] -= 1.5  # now on both sides of zero
    with open_viewer({"power": nap.TsdFrame(t=t, d=values)}, center=10, span=10) as v:
        v.set_heatmap("power")
        draw(v)
        paint = v.panels[0].paint
        usual = paint.map
        assert paint.suits == "number"
        v.seek(30)
        draw(v)
        assert paint.limits[0] < 0 and paint.map is usual
        v.set_color("power")  # viz decides again, but not on other values
        assert paint.map is usual
        v.refit("power")
        draw(v)
        assert paint.suits == "signed" and paint.map is not usual


@pytest.mark.parametrize("place, sign", [(500, 1), (500, -1)])
def test_one_artifact_does_not_wash_out_an_image(place, sign):
    values = np.random.default_rng(0).normal(size=(1000, 8))
    calm = nap.TsdFrame(t=np.arange(1000) / 100, d=values.copy())
    values[place] = 500 * sign  # in all channels at once
    noisy = nap.TsdFrame(t=calm.t, d=values)
    with open_viewer({"calm": calm, "noisy": noisy}, center=5, span=10) as v:
        for name in "calm", "noisy":
            v.set_heatmap(name)
        draw(v)
        calm, noisy = v.panels
        assert calm.paint.limits[1] == abs(calm.primary.data.values).max()  # nothing is cut
        assert 2 < noisy.paint.limits[1] < 5


def test_loud_channels_are_no_artifacts_however_many_there_are():
    values = np.random.default_rng(0).normal(size=(1100, 384))
    values[:, 1::4] *= 30  # one column of contacts on a probe
    valid = np.ones_like(values, dtype=bool)
    ends = values.min(), values.max()
    assert usual_limits(values, valid, *ends) == ends


def test_rare_values_that_are_the_signal_keep_their_colors():
    t = np.arange(1000) / 100
    rare = np.zeros((1000, 8))
    rare[500, 3] = 7
    peak = np.full((1000, 400), 0.1 / 399)
    peak[:, 200] = 0.9  # one bin in 400 of a decoder
    data = {"rare": nap.TsdFrame(t=t, d=rare), "decoded": nap.TsdFrame(t=t, d=peak)}
    with open_viewer(data, center=5, span=10) as v:
        for name in data:
            v.set_heatmap(name)
        draw(v)
        assert v.views["rare"].paint.limits == (0, 7)
        assert v.views["decoded"].paint.limits == pytest.approx((0, 0.9))


def test_a_cyclic_map_follows_the_values_until_they_fill_half_a_turn():
    colors = ValueColors()
    colors.choose(palette("dark"), "phase")
    for span, limits in (
        ((0.1, 0.9), (0, 1)),  # like shares of a turn
        ((0.9, 3), (0.1, 3)),
        ((3, 5.1), (0, 2 * np.pi)),
        ((1, 2), (0, 2 * np.pi)),
    ):
        colors.fit(span)
        assert colors.limits == limits
    colors.choose(palette("dark"))  # any other map spans the first window alone
    assert colors.limits == (0.1, 0.9)


def test_the_mean_of_angles_lies_between_the_ends_of_its_own_column():
    t = np.arange(4000) / 1000
    angles = np.column_stack((np.full(len(t), -1.0), np.full(len(t), 4.0)))
    angles += np.random.default_rng(0).normal(0, 0.1, angles.shape)
    with open_viewer({"q": nap.TsdFrame(t=t, d=angles)}, span=4, units={"q": "rad"}) as v:
        v.set_heatmap("q")
        draw(v)
        data = v.views["q"].primary.data
        assert data.times is None  # one cell per pixel
        np.testing.assert_allclose(np.nanmean(data.values, axis=0), [-1, 4], atol=0.01)


def test_three_samples_at_one_time_leave_the_cells_around_them_whole():
    t = np.r_[np.arange(10.0), 5, 5]
    t.sort()
    with open_viewer({"q": nap.TsdFrame(t=t, d=np.ones((12, 2)))}, center=5, span=6) as v:
        v.set_heatmap("q")
        draw(v)
        data = v.views["q"].primary.data
        assert data.times is not None and (data.pixels >= 0).mean() > 0.99


@pytest.mark.parametrize("statistic", ["mean", "rms"])
def test_pairs_of_samples_and_a_dropped_one_keep_the_image(statistic):
    frame = nap.TsdFrame(t=[0, 0, 1, 1, 3, 3, 4, 4], d=-np.arange(8.0)[:, None])
    with open_viewer({"q": frame}, center=2, span=4) as v:
        v.set_heatmap("q", statistic=statistic)
        draw(v)
        layer = v.views["q"].primary
        data, alpha = layer.data, np.asarray(layer.graphic.data[:])[0, :, 3]
        at = v._window.bounds[0] + (np.arange(len(data.pixels)) + 0.5) * v._window.pixel
        shown = data.pixels >= 0
        np.testing.assert_array_equal(shown, (at < 1.5) | ((at > 2.5) & (at < 4)))
        np.testing.assert_array_equal(alpha > 0, shown)
        # Each of two samples at one time has the half of the cell on its side.
        sign = 1 if statistic == "rms" else -1
        for time, value in (0.75, 2), (1.25, 3), (2.75, 4), (3.25, 5):
            cell = data.pixels[abs(at - time).argmin()]
            assert data.values[cell, 0] == sign * value


def test_sparse_bins_only_color_observed_pixels_after_resize():
    frame = nap.TsdFrame(
        t=[0.0027, 0.1001, 0.1001, 0.5051, 0.7911, 1.0002],
        d=[[0], [-1], [1], [np.nan], [-2], [8]],
    )
    with open_viewer({"a": frame}, center=0.5015, span=1) as v:
        v.set_heatmap("a")
        v.set_color("a", cmap="viridis", limits=(-2, 8))
        draw(v)
        panel = v.panels[0]
        graphic = panel.graphic
        assert panel.heatmap.paint.fraction(np.array(3)) == 0.5
        v.figure.canvas.set_logical_size(400, 300)
        draw(v)
        assert panel.graphic is graphic
        image = v.figure.export_numpy()[100, :, :3]
        background = rgb(v.palette.surface)
        observed = np.flatnonzero(np.any(image != background, axis=1))
        # The window begins 0.6 pixels into a bin. The last partial bin
        # covers the final pixel center, and the invalid bin stays blank.
        np.testing.assert_array_equal(observed, [0, 39, 315, 399])
        np.testing.assert_array_equal(image[0], image[39])


def test_a_handle_moves_along_an_axis_that_stays_in_place(frame, widgets, reads):
    with open_viewer({"value": frame}, center=6, span=4) as v:
        panel = v.panels[0]
        v.set_scale("value", limits=(-1, 12))
        v.set_heatmap("value")
        v.set_color("value", limits=(0, 20))  # the values end at 10
        inspect(v, widgets, "value")
        window = v._window
        reads.clear()
        drag(v, *along(widgets, 1, 0.6, 0.5))
        assert panel.paint.limits == pytest.approx((0, 10), abs=0.1)
        drag(v, *along(widgets, 0, 0.3, 0.2))
        assert panel.paint.limits == pytest.approx((2, 10), abs=0.1)
        drag(v, *along(widgets, 1, 0.5, -3))  # up to the other handle, not beyond it
        low, high = panel.paint.limits
        assert low == pytest.approx(2, abs=0.1) and low < high < low + 0.3

        double_click(v, widgets["spread"])
        assert panel.paint.limits == (0, 10) and not panel.rules["image"].limits
        assert not reads and v._window == window
        v.set_traces("value")
        assert (panel.scale.center, panel.scale.spacing) == (5.5, 13) and panel.scale.locked


def test_from_and_to_below_the_maps_drag_the_limits(frame, widgets, reads):
    with open_viewer({"value": frame}, center=6, span=4) as v:
        panel = v.panels[0]
        v.set_heatmap("value")
        inspect(v, widgets, "value")
        reads.clear()
        menu(v, widgets, "color")
        x, y = middle(widgets["limit0"])
        drag(v, y, x, x + 32)  # the width of the map is 160 pixels
        refresh(v, widgets)
        assert panel.paint.limits == pytest.approx((2, 10))
        x, y = middle(widgets["limit1"])
        drag(v, y, x, x - 80, x - 2000)  # From is in the way
        refresh(v, widgets)
        assert panel.paint.limits == pytest.approx((2, 6))
        double_click(v, widgets["limit0"])
        refresh(v, widgets)
        assert panel.paint.limits == (0, 10) and v.controls.pickers.open and not reads


def test_limits_are_typed_into_from_and_to(frame, widgets):
    with open_viewer({"value": frame}, center=6, span=4) as v:
        panel = v.panels[0]
        v.set_heatmap("value")
        inspect(v, widgets, "value")
        menu(v, widgets, "color")
        enter(v, widgets, "limit0", "2")
        assert panel.paint.limits == (2, 10)
        enter(v, widgets, "limit1", "8.5")
        assert panel.paint.limits == (2, 8.5)
        assert v.controls.pickers.open and not panel.rules["image"].maps


def test_a_handle_goes_back_with_the_pointer(frame, widgets):
    with open_viewer({"value": frame}, center=6, span=4) as v:
        v.set_heatmap("value")
        inspect(v, widgets, "value")
        drag(v, *along(widgets, 1, 0.5, 1))
        assert v.panels[0].paint.limits == (0, 10)


def test_a_handle_never_leaves_the_axis(widgets):
    t = np.arange(100) / 10
    values = np.random.default_rng(0).random((100, 3))
    values[50, 1] = 1000  # an artifact
    with open_viewer({"value": nap.TsdFrame(t=t, d=values)}, center=5, span=8) as v:
        v.set_heatmap("value")
        v.set_color("value", limits=(0, 1))
        inspect(v, widgets, "value")
        y, x = along(widgets, 0)
        drag(v, y, x - 2, x - 6)
        assert v.panels[0].paint.limits[0] >= 0


@pytest.mark.parametrize("cmap, limits", [("viridis", (2, 8)), ("coolwarm", (-2, 8))])
def test_the_strip_below_the_histogram_has_the_color_of_each_value(widgets, cmap, limits):
    t = np.arange(100) / 10
    values = np.linspace(-4, 10, 400).reshape(100, 4)
    with open_viewer({"value": nap.TsdFrame(t=t, d=values)}, center=5, span=12) as v:
        v.set_heatmap("value")
        v.set_color("value", cmap=cmap, limits=limits)
        inspect(v, widgets, "value")
        paint = v.panels[0].paint
        pixels = np.asarray(v.figure.canvas.draw())[:, :, :3].astype(int)
        low, high = paint.fitted
        for value in (0.5 + limits[0], 3, 5, 7):
            y, x = along(widgets, (value - low) / (high - low))
            expected = 255 * paint.at(np.array([value]))[0, :3]
            np.testing.assert_allclose(pixels[int(y + 9), int(x)], expected, atol=12)


def test_the_histogram_fades_the_values_that_the_limits_leave_out(widgets):
    t = np.arange(100) / 10
    values = np.tile([1.0, 9.0], (100, 1))
    values[50] = 0, 10
    with open_viewer({"value": nap.TsdFrame(t=t, d=values)}, center=5, span=12) as v:
        v.set_heatmap("value")
        v.set_color("value", limits=(5, 10))
        inspect(v, widgets, "value")
        y, *xs = along(widgets, 0.1, 0.3, 0.7, 0.9)
        pixels = np.asarray(v.figure.canvas.draw())[int(y), :, :3].astype(int).sum(axis=1)
        left, empty, vacant, right = (pixels[int(x)] for x in xs)
        assert right > left + 100 and left > empty + 30 and empty == vacant


def test_angles_fill_the_histogram_over_the_whole_turn(widgets):
    """Every angle is as frequent as the others, so all bars have about the same height."""
    t = np.arange(2000) / 100
    angles = (7 * t[:, None] + np.arange(4)) % (2 * np.pi) - np.pi
    frame = nap.TsdFrame(t=t, d=angles)
    with open_viewer({"phase": frame}, center=10, span=20, units={"phase": "rad"}) as v:
        v.set_heatmap("phase")
        inspect(v, widgets, "phase")
        assert v.panels[0].paint.limits == (0, 2 * np.pi)
        y, left, right = along(widgets, 0.03, 0.97)
        row = np.asarray(v.figure.canvas.draw())[int(y), int(left) : int(right), :3]
        assert (row.astype(int).sum(axis=1) > 200).mean() > 0.9


def test_the_colors_of_an_angle_keep_one_turn_under_the_handles(widgets):
    t = np.arange(400) / 20
    angles = (t[:, None] + np.arange(4)) % (2 * np.pi)
    frame = nap.TsdFrame(t=t, d=angles)
    with open_viewer({"phase": frame}, center=10, span=20, units={"phase": "rad"}) as v:
        v.set_heatmap("phase")
        inspect(v, widgets, "phase")
        drag(v, *along(widgets, 1, 0.6, 0.5))
        assert v.panels[0].paint.limits == (0, 2 * np.pi)


def test_the_inspector_keeps_its_lines_in_place_while_an_image_loads(frame, widgets):
    with open_viewer({"value": frame}, center=6, span=4) as v:
        v.set_heatmap("value")
        inspect(v, widgets, "value")
        place = middle(widgets["color"])
        v.set_heatmap("value", statistic="rms")
        with pending_read(v, FrameReader):
            widgets.clear()
            v.figure.canvas.draw()
            assert middle(widgets["color"]) == place


def corner(viewer):
    """The words over the plots, in the order in which they are drawn."""
    draw(viewer)
    return " ".join(args[-1] for name, args in overlaid(viewer) if name == "add_text")


@pytest.mark.parametrize(
    "bins, turn, unit, quarter",
    [
        (np.arange(5, 360, 10.0), 360, "deg", "90"),
        (np.arange(5, 360, 10.0)[::-1], 360, "deg", "90"),
        (np.arange(-175, 180, 10.0), 360, "deg", "90"),
        (np.radians(np.arange(-175, 180, 10.0)), 2 * np.pi, "rad", "π/2"),
    ],
)
def test_bins_of_an_angle_open_on_a_scale_whatever_their_order(
    bins, turn, unit, quarter, labels
):
    """After a quarter of the turn the brightest cells are at the label of that angle."""
    options = {"units": {"decoded": unit}, "guides": True}
    with open_viewer({"decoded": decoder(bins, turn)}, center=6, span=4, **options) as v:
        panel = v.panels[0]
        labels.clear()
        draw(v)
        assert panel.view_type == "Image" and list(panel.labels) == sorted(bins)[::-1]
        _, top, width, height = panel.subplot.viewport.rect
        column = np.asarray(v.figure.canvas.draw())[: int(top + height), int(width / 4), :3]
        brightness = column.astype(int).sum(axis=1)
        brightest = np.flatnonzero(brightness > 0.97 * brightness.max())
        assert np.ptp(brightest) < 0.08 * height  # two of 36 bins
        heights = {text: y for text, _, y in labels}
        assert heights[quarter] == pytest.approx(brightest.mean(), abs=2)


def test_the_corner_reads_the_bin_under_the_pointer_or_else_the_most_likely_one():
    support = nap.IntervalSet([0, 12], [10, 20])
    frame = decoder(np.arange(5, 360, 10.0), time_support=support)
    with open_viewer({"decoded": frame}, center=5.3, span=4, units={"decoded": "deg"}) as v:
        draw(v)
        assert corner(v) == "decoded"
        point(v, *on_ruler(v, "decoded", 5.3))
        likely, pointed = (f"{frame.d[i, k]:.2f}" for i, k in ((106, 9), (86, 6)))
        assert corner(v) == f"decoded most likely 95 deg {likely}"
        v.seek(11)  # nothing was decoded here
        draw(v)
        point(v, *on_ruler(v, "decoded", 11))
        assert corner(v) == "decoded"
        v.seek(5.3)
        panel = v.panels[0]
        _, top, width, height = panel.subplot.viewport.rect
        row = list(panel.labels).index(65)
        point(v, width / 4, top + panel.row_center(row) * height)
        assert corner(v).endswith(f"decoded 65 deg {pointed}")


def test_a_narrow_corner_names_the_most_likely_bin_or_says_nothing_about_it():
    frame = decoder(np.arange(5, 360, 10.0))
    with open_viewer({"decoded": frame}, center=5.3, span=4, units={"decoded": "deg"}) as v:
        texts = []
        for width in range(160, 361, 20):
            v.figure.canvas.set_logical_size(width, 300)
            draw(v)
            point(v, *on_ruler(v, "decoded", 5.3))
            texts.append(corner(v))
        assert texts[0] == "decoded" and "most likely 95 deg" in texts[-1]
        assert all("95 deg" in text for text in texts if "most likely" in text)


def test_the_scale_and_the_source_order_swap_without_a_read(widgets, reads, labels):
    frame = decoder(np.arange(5, 360, 10.0))
    options = {"units": {"decoded": "deg"}, "guides": True}
    with open_viewer({"decoded": frame}, center=6, span=4, **options) as v:
        panel = v.panels[0]
        inspect(v, widgets, "decoded")
        assert not {"Mean", "RMS"} & widgets.keys()
        window = v._window
        reads.clear()
        menu(v, widgets, "In order")
        labels.clear()
        draw(v)
        assert list(panel.labels) == list(frame.columns)
        assert "90" not in {text for text, _, _ in labels}
        v.sort_by("decoded", None)
        menu(v, widgets, "On a scale")
        v.sort_by("decoded", None)  # as it is without the scale
        with pytest.raises(ValueError, match="scale=False"):
            v.sort_by("decoded", None, descending=True)  # one order at a time
        assert list(panel.labels) == list(frame.columns[::-1])
        assert "90" in {text for text, _, _ in labels}
        assert not reads and v._window == window
        menu(v, widgets, "In order", "Traces", "Image")
        assert list(panel.labels) == list(frame.columns)  # it stays in order


def test_a_hidden_bin_leaves_the_others_from_the_highest_to_the_lowest():
    frame = decoder(np.arange(30, 360, 60.0))
    with open_viewer({"decoded": frame}, center=6, span=4) as v:
        panel = v.panels[0]
        v.set_columns("decoded", [30, 90, 210, 270, 330])
        draw(v)
        assert list(panel.labels) == [330, 270, 210, 90, 30]
        assert panel.axis is None  # they are no longer even steps


def test_other_columns_lie_on_a_scale_only_when_asked(widgets):
    t = np.arange(100) / 10
    power = np.random.default_rng(0).random((100, 40)) * 9
    steps, octaves = np.arange(1, 41) / 2, np.geomspace(1, 64, 40)
    objects = {
        "steps": nap.TsdFrame(t=t, d=power, columns=steps),
        "octaves": nap.TsdFrame(t=t, d=power, columns=octaves),
        "peak": nap.Tsd(t=t, d=power[:, 0]),
    }
    with open_viewer(objects, center=5, span=8) as v:
        even, uneven, _ = v.panels
        for name in ("steps", "octaves"):
            v.set_heatmap(name)
        inspect(v, widgets, "octaves")
        assert "On a scale" not in widgets
        with pytest.raises(ValueError, match="scale"):
            v.set_heatmap("octaves", scale=True)
        assert list(uneven.labels) == list(octaves)

        inspect(v, widgets, "steps")
        assert list(even.labels) == list(steps)
        with pytest.raises(ValueError, match="have to lie on a scale"):
            v.add_layer("steps", source="peak")
        menu(v, widgets, "On a scale")
        assert list(even.labels) == list(steps[::-1])
        menu(v, widgets, "RMS", "Traces", "Image")
        assert list(even.labels) == list(steps[::-1]) and even.statistic == "rms"


def test_a_spectrum_in_steps_of_one_hertz_lies_on_a_scale_when_asked():
    t = np.arange(100) / 10
    hertz = np.arange(1, 41)
    power = nap.TsdFrame(t=t, d=np.random.default_rng(0).random((100, 40)) * 9, columns=hertz)
    with open_viewer({"power": power}, center=5, span=8) as v:
        v.set_heatmap("power", scale=True)
        assert list(v.panels[0].labels) == list(hertz[::-1])


def test_a_heading_wraps_with_the_bins_of_its_decoder():
    bins = np.arange(-175, 180, 10.0)
    decoded = decoder(bins)
    heading = nap.Tsd(t=decoded.t, d=18 * decoded.t)  # from 0 to 360
    objects = {"decoded": decoded, "heading": heading}
    with open_viewer(objects, center=10, span=16, units=dict.fromkeys(objects, "deg")) as v:
        v.add_layer("decoded", source="heading")
        draw(v)
        panel = v.views["decoded"]
        line = panel.layers["heading"].graphic
        x, y, _ = np.asarray(line.data.value)[: line.data.buffer.draw_range[1]].T
        drawn = np.isfinite(y)
        rows = np.rint(-y[drawn]).astype(int).clip(0, 35)
        off = panel.labels[rows] - 18 * (x[drawn] + v.center)
        assert drawn.sum() > 300 and abs((off + 180) % 360 - 180).max() <= 5.01
        assert np.ptp(rows) == 35  # both ends of the scale

        v.set_columns("decoded", bins[:9])  # from -180 to -90, which are 180 to 270 here
        v.seek(12, 4)
        draw(v)
        x, y, _ = np.asarray(line.data.value)[: line.data.buffer.draw_range[1]].T
        drawn = np.isfinite(y)
        heights = -90 - 10 * (0.5 - y[drawn])
        np.testing.assert_allclose(heights, 18 * (x[drawn] + v.center) - 360, atol=0.01)


def test_a_reload_shows_an_array_that_changed_in_place():
    t = np.arange(20_000) / 1000
    d = np.random.default_rng(0).normal(size=(len(t), 2))
    with open_viewer({"signals": nap.TsdFrame(t=t, d=d)}, span=8) as v:
        v.set_heatmap("signals")
        v.center = 8
        draw(v)
        image = v.views["signals"].primary
        d += 100
        v.center = 8.1
        draw(v)
        assert np.nanmin(image.data.values) < 50  # taken over from the image before
        v.reload()
        v.refit("signals")
        draw(v)
        draw(v)
        assert np.nanmin(image.data.values) > 50
        assert image.paint.limits[0] > 50
