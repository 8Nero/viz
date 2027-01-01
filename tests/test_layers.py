"""Layer placement, shared reads and scene geometry on a real offscreen figure."""

import tracemalloc
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest

from tests._offscreen import (
    band,
    click,
    corner_menu,
    drag,
    draw,
    hover,
    inspect,
    log_reads,
    menu,
    open_viewer,
    overlaid,
    pending_read,
    place,
    point,
    refresh,
    rgb,
    right_click,
    shade,
    strike,
    told,
    write,
)
from viz.data.adapters import Track
from viz.data.reductions import Window
from viz.style.theme import rgba, u32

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
    with open_viewer(objects, center=4, span=8, units={"raw": "mV"}) as viewer:
        yield viewer, log_reads(viewer)


def test_same_scale_native_times_and_one_band_read(comparison):
    v, reads = comparison
    raw, filtered, licks, trials = v.panels
    v.add_layer("raw", source="filtered")
    v.hide("filtered")
    v.add_layer("raw", source="trials")
    v.add_layer("licks", source="trials")
    draw(v)
    # A trace has one more read, of its range in the whole session.
    once = Counter(["raw", "filtered", "licks", "trials"])
    assert Counter(reads) == once + Counter(["raw", "filtered"])
    assert trials.visible and not filtered.visible
    assert set(raw.layers) == {"raw", "filtered", "trials"}
    bands = raw.layers["trials"], licks.layers["trials"]
    assert bands[0].graphic is not bands[1].graphic and not raw.tints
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
    assert told(v, "raw", 1.6).startswith("raw  2.00 mV  filtered  8.00 mV")
    assert told(v, "raw", 4).startswith("raw  filtered")  # no nearest sample across a gap
    point(v)

    reads.clear()
    raw.set_gain(2)
    assert raw.scale.gain == 2
    assert raw.graphic.data.value[1, 1] == pytest.approx(-6 / 8.8)
    assert other.graphic.data.value[0, 1] == raw.graphic.data.value[1, 1]
    graphics = raw.graphic, other.graphic, bands[0].graphic
    v.add_layer("raw", source="filtered")
    v.add_layer("raw", source="trials")
    v.set_color("filtered", "lime")
    v.theme = "light"
    v.show("filtered")
    draw(v)
    assert other.data is filtered.layers["filtered"].data
    assert graphics == (raw.graphic, other.graphic, bands[0].graphic)
    assert other.color == filtered.primary.color == "#00ff00"
    v.set_layer_visible("raw", "filtered", False)
    draw(v)
    assert filtered.graphic.visible and not other.graphic.visible
    assert raw.scale.gain == 2 and raw.scale.center == 3.5
    v.set_layer_visible("raw", "filtered", True)
    v.hide("filtered")
    v.hide("raw")
    v.hide("trials")
    draw(v)
    assert bands[1].graphic.visible
    v.show("raw")
    draw(v)
    assert bands[0].graphic.visible and other.graphic.visible and not reads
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
    v.show("trials")
    v.show("licks")
    draw(v)
    assert reads == ["raw", "trials", "licks"]
    assert trials.primary.data is licks.layers["trials"].data


def test_overlay_name_opens_its_inspector_and_an_eye_hides_it_in_one_plot(comparison, widgets):
    v, reads = comparison
    raw, _, licks, trials = v.panels
    v.add_layer("raw", source="trials")
    v.add_layer("licks", source="trials")
    v.seek(4, 2)
    draw(v)
    drag(v, 14, 84)  # trials in the raw panel's legend
    refresh(v, widgets)
    assert v.controls.inspector.view is trials
    original = v._window
    reads.clear()
    menu(v, widgets, "show0")
    assert trials.track.interval_at(4) is None
    assert trials.track.neighbor(0, True) == 7
    over = [panel.layers["trials"] for panel in (raw, licks)]

    def seen():
        return [layer.graphic.visible for layer in over]

    assert seen() == [False, False]
    menu(v, widgets, "show0")
    assert seen() == [True, True]
    inspect(v, widgets, "raw")
    menu(v, widgets, "eye trials")
    assert seen() == [False, True]
    menu(v, widgets, "eye trials")
    assert seen() == [True, True] and v._window == original and not reads
    menu(v, widgets, "open trials")
    assert v.controls.inspector.view is trials

    # Fitting an overlay uses the original interval, even with both ends clipped.
    _, _, width, height = raw.subplot.viewport.rect
    right_click(v, width / 2, height / 2)
    menu(v, widgets, "Fit interval")
    assert v.center == 3 and v.span == pytest.approx(6 * 1.3)


def test_bands_replace_the_tint_and_removal_detaches(comparison):
    v, reads = comparison
    draw(v)
    raw, filtered, licks, _ = v.panels
    tint = shade(licks)
    reads.clear()
    v.add_layer("licks", source="trials")
    assert not licks.tints and tint not in licks.subplot.graphics and shade(raw).visible
    v.add_layer("raw", source="filtered")
    line = raw.layers["filtered"].graphic
    v.remove_layer("raw", "filtered")
    draw(v)
    assert line not in raw.subplot.graphics and filtered.graphic.visible and not reads
    with pytest.raises(ValueError, match="own layer"):
        v.remove_layer("raw", "raw")


def test_the_inspector_adds_a_layer_colors_it_and_takes_it_off(comparison, widgets):
    v, reads = comparison
    raw, filtered, _, _ = v.panels
    inspect(v, widgets, "raw")
    window = v._window
    reads.clear()
    click(v, widgets["add"])
    refresh(v, widgets)
    assert {"filtered", "trials"} <= widgets.keys() and "licks" not in widgets
    menu(v, widgets, "filtered")
    line = raw.layers["filtered"].graphic
    assert line.visible
    menu(v, widgets, "layer filtered", "swatch2")
    assert raw.layers["filtered"].color == filtered.primary.color == v.palette.labels[0]
    menu(v, widgets, "off filtered")
    assert set(raw.layers) == {"raw"} and line not in raw.subplot.graphics
    assert filtered.primary.color == v.palette.labels[0]  # it is a color of the input
    assert v._window == window and not reads


def test_the_only_column_keeps_a_color_of_its_own_in_another_plot(widgets):
    t = np.arange(12) / 6
    signals = {
        "raw": nap.Tsd(t=t, d=np.sin(t)),
        "filtered": nap.TsdFrame(t=t, d=np.cos(t)[:, None], columns=["theta"]),
    }
    with open_viewer(signals, center=1, span=2) as v:
        v.add_layer("raw", source="filtered")
        layer = v.views["raw"].layers["filtered"]
        usual, color = layer.color, v.palette.labels[1]
        inspect(v, widgets, "filtered")
        assert "swatch0" not in widgets  # until the pointer is on its row
        hover(v, widgets["row0"])
        menu(v, widgets, "swatch0")
        hover(v, widgets[color])
        assert layer.color == color
        strike(v, "Escape")
        draw(v)
        assert layer.color == usual and not v.views["filtered"].rules
        refresh(v, widgets)
        hover(v, widgets["row0"])
        menu(v, widgets, "swatch0", color)
        assert layer.color == color and "filtered" in told(v, "raw")


def test_the_mark_of_a_line_has_no_color_that_the_line_has_not(monkeypatch):
    t = np.arange(12) / 6
    theta = nap.TsdFrame(t=t, d=np.cos(t)[:, None], metadata={"depth": [300]})
    with open_viewer({"raw": nap.Tsd(t=t, d=t), "theta": theta}, center=1, span=2) as v:
        v.add_layer("raw", source="theta")
        legends = v.controls.legends
        mark = Mock(wraps=legends._band_swatch)
        monkeypatch.setattr(legends, "_band_swatch", mark)
        for by in ("each", "depth"):
            v.set_color("theta", by=by)
            draw(v)
            line = v.views["raw"].layers["theta"].graphic
            np.testing.assert_array_equal(mark.call_args.args[1], line.colors.value[:1])


def test_layers_answer_a_click_whatever_their_names_hold(widgets):
    names = "rest###1", "run###1"
    sets = {name: nap.IntervalSet(i, i + 1) for i, name in enumerate(names)}
    with open_viewer({"signal": nap.Tsd(t=[0, 4], d=[0, 1]), **sets}) as v:
        for name in names:
            v.add_layer("signal", source=name)
        for name in names:
            inspect(v, widgets, "signal")
            low, high = widgets[f"Color of {name}"]
            beside = high.x + 10, (low.y + high.y) / 2  # the name follows its color
            click(v, (beside, beside))
            assert v.controls.inspector.view is v.views[name]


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
    assert v._offset == 1 and v.loader.loaded.center == 7
    assert raw.graphic.data.value[0, 0] == -1
    assert set(raw.layers) == {"raw"}
    assert not licks.graphic.visible and licks.layers["trials"].graphic.visible
    draw(v)
    assert not v._offset and licks.graphic.visible
    assert Counter(reads) == Counter(raw=2, filtered=1, trials=2, licks=1)


def test_overlapping_sets_and_interval_navigation(widgets):
    a = nap.IntervalSet([0, 6], [4, 9], metadata={"stage": ["REM", "wake"]})
    b = nap.IntervalSet([1, 7], [3, 10], metadata={"choice": ["left", "right"]})
    with open_viewer(
        {"signal": nap.Tsd(t=[0, 10], d=[0, 1]), "sleep": a, "trials": b}, center=2, span=10
    ) as v:
        for name in ("sleep", "trials"):
            v.add_layer("signal", source=name)
            v.hide(name)
        draw(v)
        inspect(v, widgets, "signal")
        menu(v, widgets, "jump", "item1")
        strike(v, "l")
        assert v.loop == (1, 3)
        strike(v, "l")
        v.set_layer_visible("signal", "trials", False)
        strike(v, "l")
        assert v.loop == (0, 4)
        v.set_layer_visible("signal", "trials", True)
        refresh(v, widgets)
        assert "jump" in widgets
        for stage in ("REM", "wake"):
            v.set_category_visible("sleep", stage, False)
        refresh(v, widgets)
        assert "jump" not in widgets and "eye sleep" in widgets


def test_a_selected_interval_has_edges_only_while_it_is_in_sight(widgets):
    objects = {
        "raw": nap.Tsd(t=np.arange(9), d=np.arange(9) % 4),
        "laps": nap.IntervalSet([1, 5], [3, 7]),
        "rest": nap.IntervalSet([0], [1]),
    }
    with open_viewer(objects, center=4, span=8) as v:
        inspect(v, widgets, "laps")
        menu(v, widgets, "row1")
        for shown in False, True:
            (v.show if shown else v.hide)("laps")
            # The bar would show it, too, unless it has another set.
            v.controls.focus(v.views["laps" if shown else "rest"])
            assert (v._picked_interval is not None) == shown
            edge = u32(v.views["laps"].primary.ink(1)[0], 0.8)
            assert any(edge in args for _, args in overlaid(v)) == shown
        assert tuple(v._picked_interval) == (5, 7)


def test_invalid_placements_and_conflicting_units():
    trace = nap.Tsd(t=[0, 1], d=[0, 1])
    stack = nap.TsdFrame(t=[0, 1], d=[[0, 0], [1, 1]])
    with open_viewer(
        {"a": trace, "b": trace, "c": trace, "stack": stack, "licks": nap.Ts(t=[0, 1])},
        center=0.5,
        span=1,
        units={"b": "mV", "c": "px"},
    ) as v:
        for dest, source in [("a", "stack"), ("stack", "a"), ("a", "licks")]:
            with pytest.raises(ValueError):
                v.add_layer(dest, source=source)
        with pytest.raises(ValueError, match="units"):
            v.add_layer("b", source="c")
        v.add_layer("a", source="b")
        with pytest.raises(ValueError, match="units"):
            v.add_layer("a", source="c")
        with pytest.raises(ValueError, match="color"):
            v.set_color("b", "unrecognized")
        draw(v)
        assert v.panels[0].layers["a"].data is v.panels[1].layers["b"].data


def test_export_contains_both_lines_and_aligned_bands_in_each_theme():
    objects = {
        "raw": nap.Tsd(t=np.linspace(0, 4, 100), d=np.zeros(100)),
        "other": nap.Tsd(t=np.linspace(0.5, 3.5, 100), d=np.ones(100)),
        "licks": nap.Ts(t=[1, 2, 3]),
        "trials": nap.IntervalSet(1, 3),
    }
    with open_viewer(objects, center=2, span=4) as v:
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
            for panel in (raw, licks):
                top = panel.subplot.viewport.rect[1]
                pixels = image[round(top) + 1]
                # A lick covers a pixel of each edge.
                near = abs(pixels - band(panel.layers["trials"])) <= 1
                coverage = np.flatnonzero(near.all(axis=1))
                np.testing.assert_allclose(
                    coverage[[0, -1]], [width / 4, width * 3 / 4], atol=2
                )
            column = image[: int(raw.subplot.viewport.rect[3]), width // 2]
            for name in ("raw", "other"):
                ink = rgb(raw.layers[name].color)
                assert np.any(np.all(column == ink, axis=1))


def test_sample_dots_keep_the_color_of_their_row_at_the_plot_edges():
    frame = nap.TsdFrame(t=np.arange(20), d=np.ones((20, 4)), metadata={"shank": np.arange(4)})
    with open_viewer({"signal": frame}, center=10.25, span=4.5) as v:
        v.set_color("signal", by="shank", cmap="Set2")
        panel = v.panels[0]
        for center, count in ((10.25, 5), (10.5, 4)):
            v.center = center
            draw(v)
            # Both lines have six points per row, but the second has one dot less.
            line, dots = panel.graphic, panel.primary.samples
            assert line.data.buffer.draw_range[1] == 4 * 7
            assert dots.data.buffer.draw_range[1] == 4 * count
            rows = dots.colors.buffer.data[: 4 * count].reshape(4, count, 4)
            np.testing.assert_array_equal(
                rows, panel.primary.paint.table[:, None].repeat(count, 1)
            )


def test_columns_that_change_places_in_a_gap_take_their_colors_along():
    support = nap.IntervalSet([0, 20], [9, 29])
    frame = nap.TsdFrame(
        t=np.r_[0:10, 20:30],
        d=np.ones((20, 3)),
        time_support=support,
        metadata={"depth": [3, 2, 1]},
    )
    with open_viewer({"signal": frame}, center=4.5, span=5) as v:
        v.set_color("signal", by="each")
        draw(v)
        v.center = 14.5
        draw(v)
        v.sort_by("signal", "depth")
        v.center = 24.5  # with as many samples as before the gap
        draw(v)
        layer = v.panels[0].primary
        for graphic in layer.graphics:
            drawn = graphic.colors.value[: graphic.data.buffer.draw_range[1]]
            rows = drawn.reshape(3, -1, 4)[:, 0]
            np.testing.assert_array_equal(rows, layer.paint.table[::-1])


def test_dots_mark_samples_and_not_the_vertices_of_reduced_epochs():
    starts = np.arange(10) * 10.0
    epochs = nap.IntervalSet(starts, starts + 0.1)
    dense = nap.Tsd(t=(starts[:, None] + np.arange(300) / 3000).ravel(), d=np.ones(3000))
    few = nap.Tsd(t=(starts[:, None] + [0, 0.05]).ravel(), d=np.ones(20))
    data = {"dense": dense.restrict(epochs), "few": few.restrict(epochs)}
    with open_viewer(data, center=45, span=100) as v:
        draw(v)
        layers = [panel.primary for panel in v.panels]
        assert all(layer.data.xy.shape[1] < 50 for layer in layers)
        assert [layer.samples.visible for layer in layers] == [False, True]


def test_comparison_color_is_independent_of_primary_row_colors():
    raw = nap.TsdFrame(t=[0, 2], d=[[0], [0]], metadata={"region": ["CA1"]})
    reference = nap.Tsd(t=np.linspace(0, 2, 100), d=np.ones(100))
    with open_viewer({"raw": raw, "reference": reference}, center=1, span=2) as v:
        v.hide("reference")
        v.set_color("raw", by="region", cmap="Set2")
        v.add_layer("raw", source="reference")
        v.set_color("reference", "red")
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            image = v.figure.export_numpy()
            column = image[:, image.shape[1] // 2, :3]
            assert np.any(np.all(column == [255, 0, 0], axis=1))


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_legend_shows_the_colors_of_the_bands_as_painted(monkeypatch, theme):
    found = nap.IntervalSet([0, 5], [3, 8], metadata={"label": ["A", "B"]})
    signal = nap.Tsd(t=[0, 8], d=[0, 0])
    with open_viewer({"signal": signal, "found": found}, center=4, span=8, theme=theme) as v:
        v.add_layer("signal", source="found")
        legends = v.controls.legends
        swatch = Mock(wraps=legends._band_swatch)
        monkeypatch.setattr(legends, "_band_swatch", swatch)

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
        np.testing.assert_allclose(frame()[0], [a, b], atol=3)  # the cursor tells nothing
        point(v, *place(v, "signal", 2))
        np.testing.assert_allclose(frame()[0], [a, a], atol=3)


def test_legend_leaves_out_the_color_of_bands_that_are_hidden_by_length():
    found = nap.IntervalSet([0, 5], [1, 8], metadata={"label": ["A", "B"]})
    signal = nap.Tsd(t=[0, 8], d=[0, 0])
    with open_viewer({"signal": signal, "found": found}, center=4, span=8) as v:
        layer = v.views["found"].primary
        v.set_category_visible("found", "A", False)
        only = layer.key(None)
        v.show_categories("found")
        v.show_lengths("found", shortest=2)
        np.testing.assert_array_equal(layer.key(None), only)


def test_a_colored_set_can_be_empty():
    trials = nap.IntervalSet([0], [1], metadata={"outcome": ["hit"]})
    misses = trials[trials["outcome"] == "miss"]
    with open_viewer(
        {"signal": nap.Tsd(t=[0, 8], d=[0, 0]), "misses": misses}, center=4, span=8
    ) as v:
        for by in ("outcome", "length"):
            v.set_color("misses", by=by)
            draw(v)


def test_a_lone_row_of_events_has_taller_ticks():
    events = {"pulse": nap.Ts(t=[5]), "train": nap.Ts(t=np.linspace(0, 10, 40_000))}
    with open_viewer(events, center=5, span=10) as v:
        draw(v)
        # Taller than in a raster of many rows, unless there are many events.
        assert [panel.primary.tick for panel in v.panels] == [30, 24]


def test_only_a_raster_without_a_line_or_a_spike_in_view_calls_itself_empty():
    objects = {
        "units": nap.TsGroup({0: nap.Ts([1.0, 59]), 1: nap.Ts([2.0])}),
        "speed": nap.Tsd(t=np.arange(60), d=np.arange(60)),
        "sleep": nap.IntervalSet(0, 60),
    }
    with open_viewer(objects, center=30, span=4) as v:

        def empty():
            draw(v)
            return any("No data in view" in args for _, args in overlaid(v))

        assert empty()
        v.add_layer("units", source="sleep")
        assert empty()  # intervals only lie behind the spikes
        v.add_layer("units", source="speed")
        assert not empty()
        v.set_layer_visible("units", "speed", False)
        assert empty()
        v.seek(2)
        assert not empty()


def test_a_line_over_a_raster_stands_out_and_can_be_fitted_again(widgets):
    t = np.arange(0, 60, 0.1)
    objects = {
        "speed": nap.Tsd(t, np.where(t > 30, 100, 1) * np.sin(t)),
        "units": nap.TsGroup({i: nap.Ts(t[i::9]) for i in range(3)}),
    }
    with open_viewer(objects, center=5, span=10, layout="units + speed") as v:
        draw(v)
        line, units = v.views["units"].layers["speed"], v.views["units"]
        assert v.views["speed"].primary.color == v.palette.trace == units.primary.color
        assert line.color == v.palette.comparisons[0]
        v.set_color("units", "#ff0000")
        draw(v)
        assert line.color == v.palette.trace
        v.set_color("units")
        draw(v)
        assert line.color == v.palette.comparisons[0]
        usual = line.own.spacing
        fits = (
            lambda: v.refit("units"),
            lambda: corner_menu(v, widgets, units, "Fit to the data"),
        )
        for fit in fits:
            fit()
            for center in 50, 5:
                v.seek(center)
                draw(v)
                assert line.own.spacing < usual / 50
            v.reset()
            draw(v)
            assert line.own.spacing == usual
        v.remove_layer("units", "speed")
        with pytest.raises(ValueError, match="no range"):
            v.refit("units")


def test_lines_over_a_raster_differ_from_it_and_from_each_other():
    t = np.arange(0, 60, 0.1)
    objects = {
        "speed": nap.Tsd(t, np.sin(t)),
        "theta": nap.Tsd(t, np.cos(t)),
        "units": nap.TsGroup({i: nap.Ts(t[i::9]) for i in range(3)}),
    }
    with open_viewer(objects, layout="units + speed + theta") as v:
        draw(v)
        lines = [v.views["units"].layers[name] for name in ("speed", "theta")]
        first, second = v.palette.comparisons[:2]
        assert [line.color for line in lines] == [first, second]
        v.set_color("units", {0: "#ff0000"})  # the others are still gray
        draw(v)
        assert [line.color for line in lines] == [first, second]
        v.set_color("units", "#ff0000")
        draw(v)
        assert [line.color for line in lines] == [v.palette.trace, first]


def test_the_selected_event_stands_apart_from_the_cursor():
    with open_viewer({"licks": nap.Ts(t=[3, 5, 7])}, center=5, span=10) as v:
        for theme in ("dark", "light"):
            v.theme = theme
            v._select(v.views["licks"], 1)
            v.time = 5
            draw(v)
            left, top, width, height = v.panels[0].subplot.viewport.rect
            image = np.asarray(v.figure.canvas.draw())[..., :3].astype(int)
            middle = round(left + width / 2)
            lit = (abs(image[:, middle] - rgb(v.palette.bright)) < 9).all(axis=1)
            column = lit[round(top) : round(top + height)]
            parts = np.diff(np.flatnonzero(np.diff(np.r_[0, column, 0])))[::2]
            assert len(parts) == 3  # the line, the event and the line again


def test_events_four_pixels_apart_keep_a_gap():
    with open_viewer(
        {"events": nap.Ts(t=5 + np.arange(-160, 161, 4) / 128)}, center=5, span=10
    ) as v:
        draw(v)
        assert v._pixels == 1280
        image = v.figure.export_numpy()[:, :, :3]
        gaps = np.all(image[380, 600:680] == image[5, 5], axis=1)
        assert gaps.sum() == 40


def test_an_event_at_exactly_the_cursor_is_drawn_over_it():
    # The second unit fires a tenth of a pixel later, so the cursor covers its events.
    units = nap.TsGroup({0: nap.Ts(t=[2.3, 5.1]), 1: nap.Ts(t=[2.301, 5.101])})
    with open_viewer({"units": units}, center=4, span=10) as v:
        draw(v)
        _, top, _, height = v.panels[0].subplot.viewport.rect
        rows = [round(top + part * height) for part in (0.25, 0.75)]
        colors = v.panels[0].colors
        wanted = [rgb(color) for color in (colors.event, colors.bright)]

        def line():
            return np.asarray(v.figure.canvas.draw())[rows, v._pixels // 2, :3]

        v.center = 2.3
        np.testing.assert_allclose(line(), wanted, atol=2)
        assert v.loader.loaded.center == 4  # so far with the old window
        draw(v)
        np.testing.assert_allclose(line(), wanted, atol=2)


def crowded_units():
    """Units with 100,000, 30,000, 0, 2,000 and 60,000 events in 10 s, some at the same time."""
    rng = np.random.default_rng(0)
    counts = 100_000, 30_000, 0, 2_000, 60_000
    trains = [np.sort(rng.uniform(0, 10, n)).round(4) for n in counts]
    return nap.TsGroup(
        {3 * i: nap.Ts(t=t) for i, t in enumerate(trains)},
        time_support=nap.IntervalSet(0, 10),
        metadata={"depth": [4, 1, 5, 3, 2]},
    )


@pytest.mark.parametrize("rows", [(0, 1, 2, 3, 4), (1, 2, 4), None])
def test_each_unit_of_a_crowded_window_draws_its_first_event_in_a_pixel(rows):
    units, window = crowded_units(), Window(5.0003, 8, 800)
    if rows is None:
        rows, events = (0,), Track("train", units[0]).read(window)
    else:
        events = Track("units", units).row_reader(rows).read(window)
    lo, hi = window.bounds
    trains = [t[(t >= lo) & (t <= hi)] for t in (units[3 * i].t for i in rows)]
    # All events stay for readings, counts and jumps.
    np.testing.assert_array_equal(events.times, np.sort(np.concatenate(trains)))
    drawn = np.zeros(len(events.times), dtype=bool)
    drawn[events.drawn] = True
    assert drawn.sum() == len(events.drawn) and events.crowd.sum() == len(drawn)
    for row, train in zip(rows, trains):
        own = events.xy[:, 1] == -row
        np.testing.assert_array_equal(events.times[own], train)
        columns = np.floor(train / window.pixel + 1e-6)
        first = np.unique(columns, return_index=True)[1]
        np.testing.assert_array_equal(events.times[own & drawn], train[first])
    # The tick stands in the middle of this pixel.
    away = events.times[events.drawn] - window.center - events.pixels
    assert abs(away).max() <= 0.501 * window.pixel
    # Another place of the window, a fraction of a pixel away, chooses the same events.
    moved = replace(window, center=window.center + 0.3 * window.pixel)
    read = Track("train", units[0]).read
    a, b = (q.times[np.sort(q.drawn)] for q in map(read, (window, moved)))
    a, b = (t[(t > 1.1) & (t < 8.9)] for t in (a, b))
    np.testing.assert_array_equal(a, b)
    # What fits is drawn whole.
    near = read(replace(window, span=0.02))
    assert len(near.xy[near.drawn]) == len(near.times) > 150


def test_a_few_of_many_crowded_units_take_little_memory():
    train = nap.Ts(t=np.linspace(0, 1, 6000))
    units = nap.TsGroup({i: train if i == 2999 else nap.Ts(t=[0.5]) for i in range(3000)})
    read = Track("units", units).row_reader((2999,)).read
    tracemalloc.start()
    events = read(Window(0.5, 1, 1280))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(events.drawn) < len(events.times) == 6000
    assert peak < 1e8


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_a_crowded_row_is_as_strong_as_its_rate_at_any_zoom(theme):
    slow, fast = np.arange(0, 2000, 0.1), np.arange(0, 2000, 0.025)
    both = np.concatenate((slow[slow < 1000], fast[fast >= 1000]))
    units = nap.TsGroup(
        {i: nap.Ts(t) for i, t in enumerate((slow, fast, both))},
        time_support=nap.IntervalSet(0, 2000),
    )
    with open_viewer({"units": units}, center=1000, span=200, theme=theme) as v:
        v.set_color("units", "#ff8800")
        panel = v.panels[0]

        def strength(row, side):
            """How far a half of a row is from the background to the color of its ticks."""
            left, top, width, height = panel.subplot.viewport.rect
            y = round(top + height * panel.row_center(row))
            start = round(left + width * (0.1 + 0.5 * side))
            pixels = v.figure.export_numpy()[y, start : start + round(0.3 * width), :3] / 255.0
            ground, ink = (rgba([c])[0, :3] for c in (v.palette.surface, "#ff8800"))
            return (
                (pixels - ground) @ (ink - ground) / ((ink - ground) @ (ink - ground))
            ).mean()

        seen = []
        for span in 200, 800:
            v.seek(1000, span)
            draw(v)
            seen.append([strength(0, 0), strength(1, 0), strength(2, 0), strength(2, 1)])
            assert panel.primary.graphic.data.buffer.draw_range[1] <= 3 * (v._pixels + 1)
        for low, high, before, after in seen:
            assert high > 1.3 * low  # four times as many events
            assert (before, after) == pytest.approx((low, high), rel=0.1)
        np.testing.assert_allclose(*seen, rtol=0.15)
        v.seek(1000, 4)  # single ticks again, each at full strength
        draw(v)
        assert panel.primary.data.crowd is None


def test_the_cursor_shows_an_event_that_has_no_tick_of_its_own():
    units = crowded_units()
    with open_viewer({"units": units}, center=5, span=10) as v:
        v.set_color("units", by="depth")
        v.sort_by("units", "depth")
        draw(v)
        panel = v.panels[0]
        data = panel.primary.data
        rows = -data.xy[:, 1].astype(int)
        hidden = np.setdiff1d(np.flatnonzero(rows == 3), data.drawn)
        _, top, _, height = panel.subplot.viewport.rect
        y = round(top + height * panel.row_center(list(panel.order).index(3)))
        color = 255 * panel.primary.paint.table[3, :3]
        for i in hidden[::50]:
            v.seek(data.times[i])
            image = np.asarray(v.figure.canvas.draw())
            x = int(panel.x(data.times[i], v._window))
            np.testing.assert_allclose(image[y, x, :3], color, atol=2)


def test_independent_fits_sort_and_color_stay_in_source_coordinates(widgets):
    frame = nap.TsdFrame(
        t=[0, 1, 2, 3, 4],
        d=[[100, 20, 0], [104, 30, 1], [102, 40, 2], [500, 30, 4], [502, 50, 5]],
        columns=["y", "x", "z"],
        metadata={"group": [2, 1, 2], "channel": [11, 7, 23]},
    )
    with open_viewer({"pose": frame}, center=1, span=2, guides=True) as v:
        inspect(v, widgets, "pose")
        panel = v.panels[0]
        graphic = panel.graphic
        loaded = v.loader.loaded
        menu(v, widgets, "scale1")
        v.refit("pose")
        menu(v, widgets, "group")
        menu(v, widgets, "source", "group")
        assert panel.sort_field == "group"
        assert panel.scale.independent and panel.primary.paint.by == "group"
        assert v.loader.loaded is loaded and panel.graphic is graphic
        assert list(panel.labels) == ["x", "y", "z"]
        assert told(v, "pose", 1).endswith("x  30.00")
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
        v.set_color("pose")
        v.seek(2, span=4)
        draw(v)
        assert panel.scale.spacing == 600
        assert list(panel.labels) == ["y", "x", "z"]
        assert panel.graphic is graphic
        with pytest.raises(ValueError):
            v.set_scale("pose", limits=(3, 2))
        with pytest.raises(ValueError):
            v.sort_by("pose", "unknown")


def test_metadata_sort_missing_last_and_original_event_identity(widgets):
    group = nap.TsGroup(
        {
            4: nap.Ts(t=[0, 2, 2, 4]),
            7: nap.Ts(t=[1, 3]),
            9: nap.Ts(t=[0, 4]),
            31: nap.Ts(t=[0, 4]),
        }
    )
    group.set_info(order=[np.nan, 1, 0, 1], peak=[0, 2 * np.pi, np.pi, np.nan])
    with open_viewer({"units": group}, center=2, span=2) as v:
        inspect(v, widgets, "units")
        panel = v.panels[0]
        graphic = panel.graphic
        loaded = v.loader.loaded
        v.set_color("units", by="peak", cmap="phase", limits=(0, 2 * np.pi))
        v.sort_by("units", "order")
        draw(v)
        assert list(panel.labels) == [9, 7, 31, 4]  # two silent rows, one tie
        assert told(v, "units", 2, 1) == "units  7  order 1  peak 6.28  rate 0.50 Hz"
        np.testing.assert_array_equal(graphic.data.value[:4, 1], [-1, -3, -3, -1])
        colors = graphic.edge_colors.value[:4].copy()
        np.testing.assert_allclose(colors, np.repeat(colors[:1], 4, axis=0))
        v.sort_by("units", "order", descending=True)
        assert list(panel.labels) == [7, 31, 9, 4]
        np.testing.assert_array_equal(graphic.edge_colors.value[:4], colors)
        assert v.loader.loaded is loaded and graphic is panel.graphic
        refresh(v, widgets)
        menu(v, widgets, "color")
        write(v, "phase")
        menu(v, widgets, "item0")
        paint = panel.primary.paint
        assert paint.map.name == "phase" and paint.limits == (0, 2 * np.pi)
        v.theme = "light"
        draw(v)
        assert list(panel.labels) == [7, 31, 9, 4]


def test_the_pointer_finds_marks_that_are_drawn_wider_than_they_last():
    lone = {"event": nap.Ts(t=[3.1234]), "sample": nap.Tsd(t=[3.1234], d=[7])}
    pulses = nap.IntervalSet([1, 5], [1.002, 5.002])
    signal = nap.Tsd(t=[0, 10], d=[0, 1])
    with open_viewer({"signal": signal, **lone, "pulses": pulses}, center=5, span=10) as v:
        v.add_layer("signal", source="pulses")
        draw(v)
        panel, event, *_ = v.panels
        pixel = v._window.pixel
        y = panel.subplot.viewport.rect[1] + 5
        for t in (1 - pixel, 1.001, 1.002 + pixel):
            _, i = panel.interval_hit(t, y)
            assert i == 0
        assert panel.interval_hit(1 - 3 * pixel, y) is None
        beside, far = 3.1234 + 5 * pixel, 3.1234 + 9 * pixel
        assert event.hover_at(beside, 0.5)[3:] == (0, 3.1234)
        assert event.hover_at(far, 0.5)[3:] == (None, None)
        assert told(v, "sample", beside) == "sample  7"
        assert told(v, "sample", far) == "sample"


def test_the_pointer_finds_a_short_epoch_between_neighbors_that_touch_it():
    label = {"label": ["NREM", "wake", "NREM"]}
    states = nap.IntervalSet([0, 4, 4.002], [4, 4.002, 10], metadata=label)
    signal = nap.Tsd(t=[0, 10], d=[0, 1])
    with open_viewer({"signal": signal, "states": states}, center=5, span=10) as v:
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


def test_interval_categories_share_one_read_and_preserve_original_ids():
    a = nap.IntervalSet([0, 4, 8], [3, 7, 11], metadata={"state": ["A", "B", "A"]})
    b = nap.IntervalSet([1, 9], [2, 10], metadata={"choice": [1, -1]})
    with open_viewer(
        {"signal": nap.Tsd(t=[0, 12], d=[1, 0]), "sleep": a, "trials": b}, center=5, span=12
    ) as v:
        v.add_layer("signal", source="sleep")
        v.add_layer("sleep", source="trials")
        v.hide("trials")
        v.group_intervals("sleep", "state")
        draw(v)
        signal, sleep, _ = v.panels
        data = sleep.primary.data
        assert data is signal.layers["sleep"].data
        assert sleep.lanes == 2
        assert sleep.track.groups.names == ("A", "B")
        np.testing.assert_array_equal(data.codes, [0, 1, 0])
        mesh = sleep.graphic
        colors = mesh.colors.value[:12].copy()
        np.testing.assert_array_equal(colors[0], colors[8])
        assert not np.array_equal(colors[0], colors[4])
        assert mesh.positions.value[0, 1] == mesh.positions.value[4, 1]
        v.group_intervals("sleep", "state", separate=True)
        draw(v)
        assert sleep.lanes == 3 and sleep.primary.data is data
        assert sleep.graphic is mesh and mesh.positions.value[0, 1] > mesh.positions.value[4, 1]
        v.set_category_visible("sleep", "B", False)
        draw(v)
        assert sleep.lanes == 2 and sleep.graphic.indices.buffer.draw_range == (0, 2)
        assert sleep.primary.data is data and sleep.graphic is mesh
        y = signal.subplot.viewport.rect[1] + 5
        assert signal.interval_hit(5, y) is None and signal.interval_hit(9, y)[1] == 2
        assert sleep.track.neighbor(1, True) == 8 and sleep.track.interval_at(5) is None
        np.testing.assert_array_equal(mesh.colors.value[4], colors[8])
        v.set_category_visible("sleep", "A", False)
        v.center = 7
        draw(v)
        assert sleep.primary.data is None and sleep.track.read_key not in v.loader.results
        v.show_categories("sleep")
        draw(v)
        assert sleep.track.interval_at(5) == (4, 7)
        v.group_intervals("sleep", None)
        draw(v)
        assert sleep.track.groups is None and sleep.primary.data.codes is None


def test_interval_field_change_during_read_cannot_relabel_old_codes():
    trials = nap.IntervalSet(
        [0, 3, 6],
        [2, 5, 8],
        metadata={"first": ["A", "B", "C"], "second": ["X", "X", "Y"]},
    )
    with open_viewer({"trials": trials}, center=3, span=6) as v:
        v.group_intervals("trials", "first")
        draw(v)
        panel = v.panels[0]
        v.center = 5
        with pending_read(v, panel.track):
            v.group_intervals("trials", "second", separate=True)
            assert panel.primary.data is None
        v.figure.canvas.draw()
        assert panel.primary.data is None
        draw(v)
        np.testing.assert_array_equal(panel.primary.data.codes, [0, 0, 1])
        assert panel.lanes == 2 and len(v.loader.results) == 1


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
    with open_viewer(
        {"epochs": epochs, "other": nap.IntervalSet(1, 4)}, center=4.5, span=6
    ) as v:
        v.group_intervals("epochs", "stage", separate=True)
        v.add_layer("other", source="epochs")
        draw(v)
        panel, other = v.panels
        bands = panel.primary.data
        reads = log_reads(v)
        v.set_color("epochs", by="place", cmap="tab10")
        draw(v)
        assert (bands.first, len(bands.bounds)) == (1, 3)
        colors = panel.graphic.colors.value[:12:4].copy()
        np.testing.assert_array_equal(colors[0], colors[1])
        assert not np.array_equal(colors[0], colors[2])
        v.set_category_visible("epochs", "B", False)
        draw(v)
        np.testing.assert_array_equal(panel.graphic.colors.value[:8:4], colors[[0, 2]])
        v.set_color("epochs", by="length", cmap="plasma", limits=(0.25, 1.5))
        draw(v)
        table = panel.primary.paint.table
        np.testing.assert_array_equal(other.layers["epochs"].paint.table[3], table[0])
        assert not np.array_equal(table[1], table[3])
        assert panel.primary.data is bands is other.layers["epochs"].data
        assert not reads
        v.set_color("epochs")
        table = panel.primary.paint.table
        np.testing.assert_array_equal(table[1], table[3])
        assert not np.array_equal(table[1], table[2])
        # A label keeps its own color until it is taken back, whatever its neighbors get.
        v.set_color("epochs", {"B": "tomato"})
        np.testing.assert_array_equal(panel.primary.paint.table[[0, 1, 3]], table[[0, 1, 3]])
        assert panel.primary.paint.table[2][0] == 1
        v.set_color("epochs", {"B": None})
        np.testing.assert_array_equal(panel.primary.paint.table, table)


def test_overlapping_bands_blend_in_scene_and_combined_panel_uses_selection():
    objects = {
        "trace": nap.Tsd(t=[0, 5], d=[0, 1]),
        "a": nap.IntervalSet(1, 3),
        "b": nap.IntervalSet(2, 4),
    }
    with open_viewer(objects, center=2.5, span=5) as v:
        for name in ("a", "b"):
            v.add_layer("trace", source=name)
        v.add_layer("a", source="b")
        v.hide("b")
        draw(v)
        image = v.figure.export_numpy()
        width = image.shape[1]
        pixels = image[40, [width * i // 10 for i in (1, 3, 5, 7)], :3]
        assert len(np.unique(pixels, axis=0)) == 4
        v._focused = v.views["a"]
        v.select_interval("a", "b")
        v.controls.run("loop")
        assert v.loop == (2, 4)
