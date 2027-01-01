"""Sizes and shapes of the marks, units on a scale and what a click selects, as drawn."""

from dataclasses import replace

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import (
    double_click,
    drag,
    draw,
    log_reads,
    open_viewer,
    overlaid,
    place,
    point,
    rgb,
    strike,
    value_range,
)
from viz.style.theme import rgba

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def camera(movie):
    """A movie whose flat picture at 1.27 s has the value 127, with two parts that stay put."""
    t = np.arange(201) / 100
    parts = ["paw_x", "paw_y", "ear_x", "ear_y"]
    pose = nap.TsdFrame(t=t, d=np.tile([4.0, 3.0, 12.0, 9.0], (201, 1)), columns=parts)
    return viz.Video(movie(201)[0], t, pose=pose)


def raster(**metadata):
    """Five units that fire one after the other, 0.1 s apart."""
    ids = 3, 5, 8, 12, 20
    trains = {unit: nap.Ts(np.arange(1, 4) + i / 10) for i, unit in enumerate(ids)}
    return nap.TsGroup(trains, metadata=metadata, time_support=nap.IntervalSet(0, 4))


def press(viewer, x, y):
    """One click, however soon after the last one, and the draw that shows its effect."""
    viewer.figure.imgui_renderer.backend.io.mouse_double_click_time = 0
    drag(viewer, y, x)
    draw(viewer)


def let_go(viewer):
    """Press Esc with the pointer on the bar, where it points at no row."""
    strike(viewer, "Escape")
    point(viewer, 640, viewer.figure.canvas.get_logical_size()[1] - 4)
    draw(viewer)  # the colors follow the pointer by one more frame


def vertices(layer, graphic):
    """Time and value of each point of a single trace as drawn, NaN where the pen lifts."""
    x, y = graphic.data.value[: graphic.data.buffer.draw_range[1], :2].T.astype(float)
    scale = layer.scale
    return np.column_stack((x + layer.data.window.center, scale.center + y * scale.spacing))


def tick_heights(panel):
    """Where the ticks of each unit are drawn, as a fraction of the lane of all rows."""
    layer, rows = panel.primary, len(panel.labels)
    units = -layer.data.xy[:, 1].astype(int)
    y = layer.graphic.data.value[: len(units), 1]
    return np.array([(0.5 - y[units == i][0]) / rows for i in np.unique(units)])


def in_view(panel, share):
    """The same place as a fraction of the height of the view."""
    (_, top, _, height), (start, lane) = panel.subplot.viewport.rect, panel.lane
    return (start - top + share * lane) / height


def test_each_look_has_sizes_of_its_own_and_refuses_the_others(camera):
    t = np.arange(20) / 10
    waves = nap.TsdFrame(t=t, d=np.column_stack((np.sin(t), np.cos(t))), columns=["x", "y"])
    objects = {
        "speed": nap.Tsd(t=t, d=t),
        "signals": waves,
        "path": waves,
        "image": waves,
        "states": nap.TsdFrame(t=t, d=waves.d**2),
        "units": raster(),
        "licks": nap.Ts(t),
        "laps": nap.IntervalSet(0, 1),
        "camera": camera,
    }
    known = {
        "speed": ("shape", "width", "opacity"),
        "signals": ("shape", "width", "opacity"),
        "path": ("width", "opacity"),
        "image": (),
        "states": ("opacity",),
        "units": ("height", "width", "opacity"),
        "licks": ("height", "width", "opacity"),
        "laps": ("opacity",),
        "camera": ("brightness", "contrast"),
    }
    marks = {"height": 2, "width": 2, "opacity": 0.5, "shape": "dots"}
    marks |= {"brightness": 2, "contrast": 2}
    with open_viewer(objects, center=1, span=2) as v:
        v.set_state_space("path", "x", "y")
        v.set_heatmap("image")
        draw(v)
        reads = log_reads(v)
        for name, own in known.items():
            view = v.views[name]
            automatic = view.marks
            for mark, value in marks.items():
                before = view.marks
                if mark in own:
                    v.set_marks(name, **{mark: value})  # what it leaves out is automatic again
                    assert view.marks == replace(automatic, **{mark: value})
                else:
                    with pytest.raises(ValueError, match=f"{name} has no {mark}"):
                        v.set_marks(name, **{mark: value})
                    assert view.marks is before
            v.set_marks(name, **dict.fromkeys(set(own) - {"shape"}, 1))
            assert view.marks == automatic
        draw(v)
        assert not reads


def test_a_size_without_a_meaning_changes_nothing():
    with open_viewer({"speed": nap.Tsd(t=[0, 1], d=[0, 1])}, center=0.5) as v:
        v.set_marks("speed", width=3, shape="steps")
        view = v.views["speed"]
        kept = view.marks
        for wrong in (
            {"width": 0},
            {"width": -1},
            {"width": np.nan},
            {"width": np.inf},
            {"opacity": 0},
            {"opacity": 1.5},
            {"shape": "step"},
            {"width": 2, "opacity": 2},
            {"width": np.array([2.0])},
        ):
            with pytest.raises((TypeError, ValueError)):
                v.set_marks("speed", **wrong)
            assert view.marks is kept
        draw(v)
        assert view.primary.graphic.thickness == pytest.approx(3 * 1.6)


def test_ticks_go_on_following_the_height_of_the_plot_and_the_pixel_ratio():
    session = nap.IntervalSet(0, 4)
    units = nap.TsGroup({i: nap.Ts([1 + i / 10], time_support=session) for i in range(12)})
    with open_viewer({"units": units}, center=2, span=4) as v:
        canvas, panel = v.figure.canvas, v.panels[0]

        def tick(unit):
            """Lit pixels from top to bottom at the only event of a unit."""
            draw(v)
            image = np.asarray(canvas.draw())[:, :, :3].astype(int)
            x, _ = place(v, "units", 1 + unit / 10)
            column = image[: round(ratio * panel.subplot.viewport.rect[3]), round(ratio * x)]
            return np.count_nonzero(abs(column - rgb(v.palette.surface)).max(axis=1) > 60)

        for height, ratio in (800, 1), (400, 1), (400, 2):
            canvas.set_pixel_ratio(ratio)
            canvas.set_logical_size(1280, height)
            draw(v)
            usual = ratio * min(40, 0.74 * panel.row_height)
            for factor in 1, 0.5:
                v.set_marks("units", height=factor)
                assert tick(6) == pytest.approx(usual * factor, abs=1 + ratio)


def test_thousands_of_ticks_get_shorter_and_keep_the_sizes_of_the_user():
    burst = np.linspace(50, 60, 40_000)
    with open_viewer({"licks": nap.Ts(np.r_[1:9, burst])}, center=5, span=10) as v:
        v.set_marks("licks", height=0.5, width=2, opacity=0.5)
        layer, heights = v.panels[0].primary, []
        for center in 5, 55, 5:
            v.seek(center)
            draw(v)
            draw(v)
            ticks = layer.graphic
            heights.append(ticks.sizes)
            assert (ticks.edge_width, ticks.alpha) == (3, 0.5)
        assert heights == [12, 9, 12]
        v.set_marks("licks")
        draw(v)
        draw(v)
        assert (ticks.sizes, ticks.edge_width, ticks.alpha) == (27, 1.5, 1)


def test_ticks_of_very_low_rows_are_as_high_after_a_resize_as_before():
    session = nap.IntervalSet(0, 3)
    units = nap.TsGroup({i: nap.Ts([i / 100], time_support=session) for i in range(300)})
    with open_viewer({"units": units}, center=1.5, span=3) as v:
        sizes = []
        for height in 800, 1600, 800:
            v.figure.canvas.set_logical_size(1280, height)
            draw(v)
            sizes.append(v.panels[0].primary.graphic.sizes)
        assert sizes[0] == sizes[-1]


def test_sizes_hold_wherever_an_input_is_drawn():
    t = np.arange(500) / 100
    objects = {"raw": nap.Tsd(t=t, d=np.sin(t)), "speed": nap.Tsd(t=t, d=np.cos(t))}
    objects |= {"laps": nap.IntervalSet([0, 2], [1, 3]), "trials": nap.IntervalSet(1, 4)}
    with open_viewer(objects, center=2.5, span=5) as v:
        v.set_marks("speed", width=3, opacity=0.5)
        for source in "speed", "laps", "trials":
            v.add_layer("raw", source=source)  # after its sizes were chosen
        v.show("laps")
        draw(v)
        raw, speed, laps = (v.views[name] for name in ("raw", "speed", "laps"))
        for theme in "light", "dark":
            v.theme = theme
            draw(v)
            for line in raw.layers["speed"].graphic, speed.primary.graphic:
                assert (line.thickness, line.alpha) == (pytest.approx(3 * 1.6), 0.5)
        assert (raw.primary.graphic.thickness, raw.primary.graphic.alpha) == (1.6, 1)

        def solid(panel, name):
            return panel.layers[name].graphic.world_object.material.opacity

        before = [solid(raw, "laps"), solid(laps, "laps"), solid(raw, "trials")]
        v.set_marks("laps", opacity=0.5)
        after = [solid(raw, "laps"), solid(laps, "laps"), solid(raw, "trials")]
        np.testing.assert_allclose(after, np.multiply(before, [0.5, 0.5, 1]))


def test_another_shape_shows_at_once():
    with open_viewer({"speed": nap.Tsd(t=np.arange(9), d=np.arange(9) % 4)}, center=4) as v:
        draw(v)
        reads, layer = log_reads(v), v.panels[0].primary
        line = vertices(layer, layer.graphic)
        v.set_marks("speed", shape="dots")
        draw(v)
        assert layer.samples.visible and not layer.graphic.visible
        v.set_marks("speed", shape="steps")
        draw(v)
        assert layer.graphic.visible and len(vertices(layer, layer.graphic)) > len(line)
        v.set_marks("speed")
        draw(v)
        np.testing.assert_array_equal(vertices(layer, layer.graphic), line)
        assert not reads


def test_steps_hold_each_value_and_dots_leave_out_the_line():
    recorded = nap.IntervalSet([0, 6], [2, 8])
    signal = nap.Tsd(t=[0, 1, 2, 6, 7, 8], d=[3, 5, 4, 1, 2, 0], time_support=recorded)
    with open_viewer({"signal": signal}, center=4, span=10) as v:
        layer = v.panels[0].primary
        v.set_marks("signal", shape="steps")
        draw(v)
        steps = vertices(layer, layer.graphic)
        known = np.isfinite(steps).all(axis=1)
        first = [(0, 3), (1, 3), (1, 5), (2, 5), (2, 4)]
        second = [(6, 1), (7, 1), (7, 2), (8, 2), (8, 0)]
        np.testing.assert_allclose(steps[known], first + second, atol=1e-6)
        assert not known[5]  # nothing is held across the pause
        v.set_marks("signal", shape="dots")
        v.seek(4.5)
        draw(v)
        dots = vertices(layer, layer.samples)
        dots = dots[np.isfinite(dots).all(axis=1)]
        np.testing.assert_allclose(dots, np.column_stack((signal.t, signal.d)), atol=1e-6)
        assert layer.samples.visible and not layer.graphic.visible


def test_zooming_in_brings_out_the_samples_and_dots_stay_while_all_of_them_fit():
    t = np.arange(3000) / 10
    with open_viewer({"signal": nap.Tsd(t=t, d=np.sin(t))}, center=150, span=2) as v:
        line, dots = v.panels[0].primary.graphic, v.panels[0].primary.samples
        for span, apart in (2, True), (20, False), (4, True):  # 64, 6 and 32 pixels
            v.seek(150, span)
            draw(v)
            assert line.visible and dots.visible is apart
            assert (line.alpha < dots.alpha) is apart  # it only joins the dots
        v.set_marks("signal", shape="dots")
        for span in 2, 20, 290:  # 2900 samples are drawn by the extremes of 1280 pixels
            v.seek(150, span)
            draw(v)
            assert dots.visible is (span < 290) and line.visible is (span == 290)


@pytest.fixture
def heading():
    """An angle that turns by 20 degrees a second, from 350 to 10 between 5 and 6 s."""
    t = np.arange(12)
    return nap.Tsd(t=t, d=(250 + 20 * t) % 360)


def test_an_angle_starts_over_without_a_vertical_line(heading):
    around = nap.Tsd(t=heading.t, d=heading.d - 180)
    objects = {"heading": heading, "around": around, "count": heading}
    units = {"heading": "deg", "around": "deg"}
    with open_viewer(objects, center=5, span=8, units=units) as v:
        for shape, time in ("line", 5.5), ("steps", 6):
            for name in objects:
                v.set_marks(name, shape=shape)
            v.seek(5.5)
            v.seek(5)
            draw(v)
            jumps = {}
            for name in objects:
                layer = v.views[name].primary
                drawn = vertices(layer, layer.graphic)
                jumps[name] = np.nanmax(abs(np.diff(drawn[:, 1])))
                samples = np.column_stack((heading.t, objects[name].d))[1:10]
                gaps = abs(drawn[:, None] - samples).sum(axis=2)
                assert np.nanmin(gaps, axis=0).max() < 1e-3  # every sample is still there
            assert jumps == pytest.approx({"heading": 20, "around": 20, "count": 340})
            for name, top in ("heading", 360), ("around", 180):
                layer = v.views[name].primary
                x, y = vertices(layer, layer.graphic).T
                last, first = np.nanargmax(y), np.nanargmin(y)
                assert (y[last], y[first]) == pytest.approx((top, top - 360), abs=0.01)
                assert x[last] == x[first] == pytest.approx(time)


def test_an_angle_that_counts_its_turns_goes_on_until_it_is_set_back():
    t = np.arange(12)
    turns = nap.Tsd(t=t, d=100.0 * (t % 8))  # up to 700, then from 0 again
    with open_viewer({"turns": turns}, center=5.5, span=11, units={"turns": "deg"}) as v:
        draw(v)
        layer = v.panels[0].primary
        y = vertices(layer, layer.graphic)[:, 1]
        assert np.nanmax(y) == pytest.approx(700, abs=0.01)
        assert np.nanmax(abs(np.diff(y))) == pytest.approx(100, abs=0.01)
        assert np.isnan(y[:-1]).sum() == 1
        for center in 5.5, 9.5:  # nothing joins 700 at 7 s to 0 at 8 s, wherever an edge lies
            v.seek(center, 4)
            draw(v)
            x, y = vertices(layer, layer.graphic).T
            assert not np.isfinite(y[(x > 7.01) & (x < 7.99)]).any()


@pytest.mark.parametrize("lowest", [0, -180, 90])
def test_an_angle_runs_to_both_ends_of_its_numbers_inside_its_plot(lowest):
    t = np.arange(200_000) / 1000
    way = {
        "swing": (t, 60 * np.sin(50 * t)),  # around the end, more than once in every pixel
        "steady": (t, 20 * t),
        "coarse": (t[::1000], 60 + 120 * t[::1000]),
    }
    objects = {name: nap.Tsd(t=x, d=y % 360 + lowest) for name, (x, y) in way.items()}
    units = dict.fromkeys(objects, "deg")
    with open_viewer(objects, center=100, span=198, units=units) as v:
        draw(v)
        for name, panel in v.views.items():
            layer = panel.primary
            assert layer.data.reduced == (name != "coarse")
            y = vertices(layer, layer.graphic)[:, 1]
            # Three numbers from 150 to 390 do not tell where others would start over.
            bottom = 150 if (name, lowest) == ("coarse", 90) else lowest
            low, high = value_range(panel)
            assert low < bottom and bottom + 360 < high
            gaps = np.flatnonzero(np.isnan(y[1:-1])) + 1
            ends = np.sort([y[gaps - 1], y[gaps + 1]], axis=0)
            assert len(gaps) > 10, name
            np.testing.assert_allclose(ends[0], bottom, atol=0.01, err_msg=name)
            np.testing.assert_allclose(ends[1], bottom + 360, atol=0.01, err_msg=name)


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_rows_with_other_numbers_for_an_angle_start_over_inside_their_rows(mode):
    t = np.arange(12)
    way = 60.0 + 120 * t
    heads = nap.TsdFrame(t=t, d=np.column_stack((way % 360, (way + 180) % 360 - 180)))
    with open_viewer({"heads": heads}, center=5.5, span=10, units={"heads": "deg"}) as v:
        v.set_scale("heads", mode)
        draw(v)
        panel = v.panels[0]
        line = panel.primary.graphic.data
        rows = line.value[: line.buffer.draw_range[1], 1].reshape(2, -1).astype(float)
        for i, lowest in enumerate((0, -180)):
            scale = panel.scale.row(i)
            heights = rows[i] + i
            assert np.nanmax(abs(heights)) < 0.5
            values = scale.center + heights * scale.spacing
            ends = np.nanmin(values), np.nanmax(values)
            assert ends == pytest.approx((lowest, lowest + 360), abs=0.01)
            value = heads.d[4, i]  # of the sample that the pointer picks
            away = (value - scale.center) / scale.spacing * panel.row_height
            x, y = place(v, "heads", 4, panel.row_center(i))
            spot = x, y - away
            point(v, *spot)
            marks = [args[0] for name, args in overlaid(v) if name == "add_circle_filled"]
            assert min(np.hypot(*np.subtract(mark, spot)) for mark in marks) < 1


def test_a_wrong_number_leaves_the_rest_of_an_angle_in_place(heading):
    wrong = nap.Tsd(t=heading.t, d=np.where(heading.t == 1, -999, heading.d))
    with open_viewer({"heading": wrong}, center=5, span=10, units={"heading": "deg"}) as v:
        draw(v)
        layer = v.panels[0].primary
        x, y = vertices(layer, layer.graphic).T
        y = y[x > 1.5]
        assert -11 < np.nanmin(y) and np.nanmax(y) < 371
        assert np.nanmax(abs(np.diff(y))) == pytest.approx(20, abs=1e-3)


def test_dense_numbers_that_count_turns_reach_both_ends_in_every_lap():
    t = np.arange(60_000) / 100
    laps = 540 * (t % 2)  # up to 1080 in 2 s, less than four pixels
    laps[::97] = np.nan
    turns = nap.Tsd(t=t, d=laps)
    with open_viewer({"turns": turns}, center=300, span=600, units={"turns": "deg"}) as v:
        draw(v)
        layer = v.panels[0].primary
        assert layer.data.reduced
        x, y = vertices(layer, layer.graphic).T
        lap = np.floor((x + 1e-3) / 2)
        known = np.isfinite(y)
        ends = [np.ptp(y[known & (lap == i)]) for i in range(300)]
        assert min(ends) > 1055
        joined = known[1:] & known[:-1]
        assert (lap[1:] == lap[:-1])[joined].all()  # and no line goes from lap to lap


def test_steps_stay_in_view_between_two_samples():
    signal = nap.Tsd(t=[0, 10, 20], d=[10, 100, np.nan])
    with open_viewer({"signal": signal}, center=5, span=2) as v:
        draw(v)
        panel = v.panels[0]
        v.set_marks("signal", shape="steps")
        for center, held in (5, 10), (15, 100):  # the last one goes on until the missing one
            v.set_scale("signal")
            v.seek(center)
            draw(v)
            for _ in range(2):
                y = vertices(panel.primary, panel.primary.graphic)[:-1, 1]
                np.testing.assert_allclose(y, held, atol=1e-4)
                low, high = value_range(panel)
                assert panel.primary.graphic.visible and low < held < high
                v.refit("signal")


def test_steps_too_dense_to_see_are_fitted_like_the_line_that_is_drawn():
    t = np.arange(20_000) / 1000
    signal = nap.Tsd(t=t, d=np.where(t < 5, 100, np.sin(t)))
    with open_viewer({"signal": signal}, center=10, span=10.0002) as v:
        v.set_marks("signal", shape="steps")
        draw(v)
        layer = v.panels[0].primary
        assert layer.data.reduced and layer.data.held[0][1] == 100  # just before the window
        v.refit("signal")
        assert value_range(v.panels[0])[1] < 20


def test_dots_and_the_mark_under_the_pointer_follow_the_scale_of_an_image():
    t = np.arange(21.0)
    phase = nap.Tsd(t=t, d=(200 + 10 * t) % 360)  # numbers from 0 on a scale from -180
    bins = nap.TsdFrame(t=t, d=np.full((21, 36), 1 / 36), columns=np.arange(-175.0, 180, 10))
    objects = {"decoded": bins, "phase": phase}
    with open_viewer(objects, center=5, span=8, units=dict.fromkeys(objects, "deg")) as v:
        v.add_layer("decoded", source="phase")
        v.set_marks("phase", shape="dots")
        draw(v)
        panel = v.views["decoded"]
        layer = panel.layers["phase"]
        x, y = vertices(layer, layer.samples).T
        np.testing.assert_allclose(y[np.isfinite(y)], -160 + 10 * x[np.isfinite(y)], atol=1e-3)
        spot = place(v, "decoded", 5, (180 - (-110)) / 360)
        point(v, *spot)
        marks = [args[0] for name, args in overlaid(v) if name == "add_circle_filled"]
        assert min(np.hypot(*np.subtract(mark, spot)) for mark in marks) < 1


def test_an_angle_in_a_stack_starts_over_without_a_vertical_line_too(heading):
    angles = np.column_stack((heading.d, (heading.d + 100) % 360))
    heads = nap.TsdFrame(t=heading.t, d=angles, columns=["head", "body"])
    with open_viewer({"heads": heads}, center=5, span=8, units={"heads": "deg"}) as v:
        draw(v)
        panel = v.panels[0]
        line = panel.primary.graphic.data
        rows = line.value[: line.buffer.draw_range[1], 1].reshape(2, -1)
        steps = abs(np.diff(rows, axis=1)) * panel.scale.spacing
        assert np.nanmax(steps, axis=1) == pytest.approx([20, 20], abs=1e-3)
        starts = np.diff(np.isfinite(rows).astype(int), axis=1, prepend=0) == 1
        assert starts.sum(axis=1).tolist() == [2, 1]  # only the head starts over in view
        v.set_columns("heads", ["body", "head"])
        v.seek(9.6)  # so that the head starts over at the edge, at 5.6 s
        draw(v)
        rows = line.value[: line.buffer.draw_range[1], 1].reshape(2, -1)
        steps = abs(np.diff(rows, axis=1)) * panel.scale.spacing
        assert np.nanmax(steps, axis=1) == pytest.approx([20, 20], abs=1e-3)


def test_an_angle_that_starts_over_at_the_edge_of_the_window_draws_no_line_there(heading):
    with open_viewer({"heading": heading}, center=5, span=6, units={"heading": "deg"}) as v:
        layer = v.panels[0].primary
        for center in 2.7, 8.6, 2.3, 8.3:  # an edge lies at 5.7, 5.6, 5.3 and again at 5.3 s
            v.seek(center)
            draw(v)
            y = vertices(layer, layer.graphic)[:, 1]
            assert np.nanmax(abs(np.diff(y))) == pytest.approx(20), center
            assert np.nanmin(y) > -0.01 and np.nanmax(y) < 360.01


def test_a_dense_angle_starts_over_without_a_vertical_line_as_well():
    t = np.arange(20_000) / 1000
    phase = nap.Tsd(t=t, d=250 * t % 360)  # around in 1.44 s
    with open_viewer({"phase": phase}, center=10, span=16, units={"phase": "deg"}) as v:
        draw(v)
        layer = v.panels[0].primary
        assert layer.data.reduced
        y = vertices(layer, layer.graphic)[:, 1]
        assert np.nanmax(abs(np.diff(y))) < 10
        starts = np.count_nonzero(np.diff(250 * t[(t > 2) & (t < 18)] // 360))
        assert np.isnan(y[:-1]).sum() == starts == 11
        assert np.nanmin(y) < 1 and np.nanmax(y) > 359


def ink(t, angles, window):
    """Which tens of degrees a line covers in each pixel on its way from sample to sample."""
    share = np.linspace(0, 1, 40)[:, None]
    x = (t[:-1] + share * np.diff(t) - window.bounds[0]) / window.pixel
    y = (angles[:-1] + share * np.diff(angles)) / 10
    seen = (0 <= x) & (x < window.pixels) & np.isfinite(y)
    covered = np.zeros((window.pixels, 36), dtype=bool)
    covered[x[seen].astype(int), np.floor(y[seen]).astype(int) % 36] = True
    return covered


def near(covered):
    """The same with all neighbors, as the edge of a pixel can fall to either side."""
    for axis in 0, 1:
        covered = covered | np.roll(covered, 1, axis) | np.roll(covered, -1, axis)
    return covered


def test_a_dense_angle_covers_its_way_through_every_pixel_and_nothing_else():
    t = np.arange(16_000) / 1000
    rng = np.random.default_rng(0)
    jitter = rng.normal(0, 5, len(t))  # which goes back and forth over the end of the turn
    looks = 90 * (t % 1 < 0.02)
    bins = np.arange(-175.0, 180, 10)
    objects = {
        "still": nap.Tsd(t=t, d=(jitter + looks) % 360),
        "slow": nap.Tsd(t=t, d=(250 * t + jitter) % 360),
        "fast": nap.Tsd(
            t=t, d=60 * 360 * t % 360, time_support=nap.IntervalSet([0, 9], [7, 16])
        ),
        "random": nap.Tsd(t=t, d=rng.uniform(0, 360, len(t))),
        "decoded": nap.TsdFrame(t=t[::50], d=np.full((320, 36), 1 / 36), columns=bins),
    }
    single = [objects[name].d for name in ("still", "random", "slow")]
    objects["stack"] = nap.TsdFrame(t=t, d=np.column_stack(single), columns=list("abc"))
    units = dict.fromkeys(objects, "deg")
    with open_viewer(objects, center=8, span=15.9, units=units) as v:
        v.add_layer("decoded", source="slow")  # which starts over at 180 there
        v.set_columns("stack", ["c", "b"])
        draw(v)
        lines = {}
        for name in "still", "slow", "fast", "random":
            layer = v.views[name].primary
            assert layer.data.reduced
            lines[name] = name, vertices(layer, layer.graphic)
        layer = v.views["decoded"].layers["slow"]
        lines["over"] = "slow", vertices(layer, layer.graphic)
        assert np.nanmin(lines["over"][1][:, 1]) == -180
        layer = v.views["stack"].primary
        rows = layer.graphic.data.value[: layer.graphic.data.buffer.draw_range[1], :2]
        for i, (name, row) in enumerate(zip(("slow", "random"), rows.reshape(2, -1, 2))):
            scale = layer.scale
            heights = scale.center + (row[:, 1] + i) * scale.spacing
            lines[f"{name} in a stack"] = name, np.column_stack((row[:, 0] + v.center, heights))
        for where, (name, drawn) in lines.items():
            angle = objects[name]
            path = np.unwrap(angle.d, period=360)
            path[np.diff(angle.t, append=16) > 1] = np.nan  # between two epochs
            way = ink(angle.t, path, v._window)
            covered = ink(*drawn.T, v._window)
            assert not (covered & ~near(way)).any() and not (way & ~near(covered)).any(), where


@pytest.mark.parametrize("field", ["depth", "heading"])
@pytest.mark.parametrize("descending", [None, True, False])
def test_a_raster_on_a_scale_puts_units_at_their_values_and_goes_back_in_order(
    field, descending
):
    depth = np.array([0.5, 100, 350, 250, np.nan])
    with open_viewer({"units": raster(**{field: depth})}, center=2, span=4) as v:
        draw(v)
        panel, reads = v.panels[0], log_reads(v)
        v.sort_by("units", field, descending=descending, scale=True)
        draw(v)
        heights = tick_heights(panel)
        slope, top = np.polyfit(depth[:4], heights[:4], 1)
        assert (slope > 0) == (descending is False)  # else the highest value is on top
        np.testing.assert_allclose(heights[:4], top + slope * depth[:4], atol=1e-6)
        assert max(heights[:4]) < heights[4] < 1  # without a value below, but in sight
        for i, unit in enumerate((3, 5, 8, 12, 20)):
            t = 1 + i / 10
            y = in_view(panel, heights[i])
            assert panel.labels[panel.row_at(t, y)] == unit
            press(v, *place(v, "units", t, y))
            assert (v.selected, panel.picked) == (panel, i)
        v.sort_by("units", field)
        draw(v)
        np.testing.assert_allclose(tick_heights(panel), [0.1, 0.3, 0.7, 0.5, 0.9])
        v.sort_by("units", None)
        draw(v)
        np.testing.assert_allclose(tick_heights(panel), [0.1, 0.3, 0.5, 0.7, 0.9])
        assert panel.picked == 4 and not reads


def test_a_click_beside_the_middle_of_a_tick_finds_its_unit_in_low_rows():
    count = 150
    trains = {i: nap.Ts([i / 50]) for i in range(count)}
    units = nap.TsGroup(trains, time_support=nap.IntervalSet(0, 3))
    with open_viewer({"units": units}, center=1.5, span=3) as v:
        v.figure.canvas.set_logical_size(1280, 220)
        draw(v)
        panel, picked = v.panels[0], []
        height = panel.subplot.viewport.rect[3]
        assert height / count < 1.5 and panel.primary.tick == 3
        for i in range(10, 140, 13):
            for away in (-1.3, 0, 1.3):
                x, y = place(v, "units", i / 50, panel.row_center(i))
                picked.append(
                    panel.row_at(v.center + (x / 1280 - 0.5) * 3, (y + away) / height)
                )
        assert picked == [i for i in range(10, 140, 13) for _ in range(3)]


def test_the_ends_of_a_tick_belong_to_its_unit_and_not_to_the_tick_beside_it():
    spikes = [0.2, 1, 1.012, 3.8]  # the two in the middle lie 4 pixels apart
    units = nap.TsGroup(
        {i: nap.Ts([t]) for i, t in enumerate(spikes)},
        time_support=nap.IntervalSet(0, 4),
        metadata={"depth": [0, 100, 101, 200]},
    )
    with open_viewer({"units": units}, center=2, span=4) as v:
        v.sort_by("units", "depth", scale=True)
        draw(v)
        panel, picked = v.panels[0], []
        size = panel.primary.tick / panel.subplot.viewport.rect[3]
        for i in (1, 2):
            middle = panel.row_center(panel.rows.find(i))
            for part in (-0.45, 0, 0.45):
                press(v, *place(v, "units", spikes[i], middle + part * size))
                picked.append((panel.picked, v.time))
        assert picked == [(1, spikes[1])] * 3 + [(2, spikes[2])] * 3


def test_units_with_one_value_are_told_apart_by_their_spikes():
    units = raster(depth=[0.5, 100, 100, np.nan, np.nan])
    with open_viewer({"units": units}, center=2, span=4) as v:
        v.sort_by("units", "depth", scale=True)
        draw(v)
        panel = v.panels[0]
        picked = []
        for i, y in enumerate(tick_heights(panel)):
            press(v, *place(v, "units", 1 + i / 10, in_view(panel, y)))
            picked.append(panel.picked)
        assert picked == [0, 1, 2, 3, 4]


def test_a_unit_with_an_infinite_value_stays_in_sight_like_a_missing_one():
    units = raster(snr=[0.5, 4, np.inf, 2.5, 3])
    with open_viewer({"units": units}, center=2, span=4) as v:
        v.sort_by("units", "snr", scale=True)
        draw(v)
        heights = tick_heights(v.panels[0])
        assert np.delete(heights, 2).max() < heights[2] < 1


def test_whole_numbers_that_repeat_can_lie_on_a_scale():
    depth = np.array([0, 100, 100, 400, 200])
    with open_viewer({"units": raster(depth=depth)}, center=2, span=4) as v:
        v.sort_by("units", "depth", scale=True)
        draw(v)
        steps = np.diff(tick_heights(v.panels[0]))
        np.testing.assert_allclose(steps / steps[0], [1, 0, 3, -2], atol=1e-5)


def test_only_units_with_a_measured_field_lie_on_a_scale():
    units = raster(area=["CA1", "CA3", "CA1", "DG", "DG"], depth=[0.5, 1.5, 4, 3, 2])
    signals = nap.TsdFrame(t=[0, 4], d=np.ones((2, 3)), metadata={"depth": [0.5, 2.5, 1]})
    objects = {"units": units, "signals": signals, "licks": nap.Ts(t=[1, 2])}
    with open_viewer(objects, center=2, span=4) as v:
        v.sort_by("units", "depth")
        v.sort_by("signals", "depth")
        for name, field in (
            ("units", "area"),
            ("units", None),
            ("units", "dept"),
            ("signals", "depth"),
            ("licks", "time"),
        ):
            with pytest.raises(ValueError):
                v.sort_by(name, field, scale=True)
        assert v.views["units"].order.tolist() == [0, 1, 4, 3, 2]
        assert v.views["signals"].order.tolist() == [0, 2, 1]
        assert all(panel.axis is None for panel in v.panels)


def test_a_video_gets_brighter_and_more_contrast_leaves_middle_grey(camera):
    with open_viewer({"camera": camera}, center=1, span=1) as v:

        def grey():
            draw(v)
            left, top, width, height = v.cameras["camera"].subplot.viewport.rect
            row, column = int(top + height / 2), int(left + width / 2)
            # As a plain number, since the difference of two bytes wraps around below zero.
            return int(v.figure.export_numpy()[row, column, 0])

        v.set_marks("camera", brightness=1.5)  # while the first picture is on its way
        assert grey() == pytest.approx(150, abs=1)
        for marks, expected in (
            ({}, 100),
            ({"brightness": 2}, 200),
            ({"contrast": 2}, 72),
            ({"contrast": 2, "brightness": 1.5}, 172),
            ({"contrast": 0.5}, 114),
        ):
            v.set_marks("camera", **marks)
            assert grey() == pytest.approx(expected, abs=1), marks
        for contrast in 4, 0.25:
            v.set_marks("camera", contrast=contrast)
            v.seek(1.27)  # the choice holds for the next picture
            assert grey() == pytest.approx(127, abs=2)


@pytest.fixture
def everything(camera):
    """A plot of each kind. Rows, areas and units are not in the order of the source."""
    t = np.arange(201) / 100
    wave = 0.05 * np.sin(9 * t)
    signals = nap.TsdFrame(t=t, d=np.zeros((201, 3)), columns=["a", "b", "c"])
    shares = np.column_stack((0.3 + wave, 0.2 - wave, np.full(201, 0.5)))
    trains = {i: nap.Ts(np.arange(1, 10) / 5) for i in (3, 5, 8)}
    objects = {
        "signals": signals,
        "states": nap.TsdFrame(t=t, d=shares, columns=["rest", "run", "groom"]),
        "units": nap.TsGroup(trains, metadata={"depth": [0.5, 2.5, 1.5]}),
        "licks": nap.Ts([0.5, 0.6, 1.6]),
        "laps": nap.IntervalSet([0, 1.2], [0.8, 2]),
        "camera": camera,
    }
    with open_viewer(objects, center=1, span=2) as v:
        v.figure.canvas.set_logical_size(1280, 1000)
        v.show("laps")
        v.set_columns("signals", ["c", "a", "b"])
        v.set_columns("states", ["groom", "rest", "run"])
        v.sort_by("units", "depth", descending=True)
        draw(v)
        draw(v)
        yield v


def on_picture(viewer, x, y):
    """The pixel of a place in the picture of the camera."""
    return viewer.cameras["camera"].subplot.map_world_to_screen((x, y, 0))[:2]


def test_a_click_selects_the_source_of_what_is_under_it_and_one_beside_lets_go(everything):
    v = everything
    for name, picked, target, beside in (
        ("signals", 2, place(v, "signals", 0.4, 0.2), None),
        ("states", 2, place(v, "states", 0.4, 0.2), None),
        ("units", 1, place(v, "units", 0.4, 0.2), None),
        ("licks", 1, place(v, "licks", 0.6), place(v, "licks", 0.8)),
        ("laps", 1, place(v, "laps", 1.6), place(v, "laps", 1.1)),
        ("camera", 1, on_picture(v, 12, 9), on_picture(v, 8, 6)),
    ):
        view = v.views[name]
        press(v, *target)
        assert (v.selected, view.picked) == (view, picked), name
        assert [w for w in v.views.values() if w.picked is not None] == [view]
        press(v, *target)
        assert (v.selected, view.picked) == (view, picked), name  # no switch
        if beside:
            press(v, *beside)
            assert v.selected is view.picked is None, name
            press(v, *target)  # the next kind takes the selection over
    assert v.center == 1


def test_the_other_rows_step_back_while_one_is_selected(everything):
    v = everything
    rows = {"states": (0.25, 0.65, 0.9)}
    for name in "signals", "units":
        v.set_marks(name, width=4)
        rows[name] = [v.views[name].row_center(i) for i in range(3)]

    def strength(name):
        """How far the color of each row, from the top, is from the background."""
        image = v.figure.export_numpy()[:, :, :3].astype(int)
        places = (place(v, name, 0.4, y) for y in rows[name])
        pixels = [image[round(y), round(x)] for x, y in places]
        return abs(np.subtract(pixels, rgb(v.palette.surface))).sum(axis=1)

    for theme in "light", "dark":
        v.theme = theme
        for name in rows:
            let_go(v)
            before = strength(name)
            press(v, *place(v, name, 0.4, rows[name][1]))
            after = strength(name)
            assert after[1] > before[1], (theme, name)
            assert (after[[0, 2]] < 0.7 * before[[0, 2]]).all(), (theme, name)
            let_go(v)
            np.testing.assert_array_equal(strength(name), before)


def test_a_selected_unit_keeps_a_color_that_tells_something():
    units = raster(area=["CA1", "CA3", "CA1", "DG", "CA3"])
    with open_viewer({"units": units}, center=2, span=4) as v:
        v.set_color("units", by="area")
        draw(v)
        ticks = v.panels[0].primary
        press(v, *place(v, "units", 2.1, 0.3))
        drawn = ticks.graphic.edge_colors.value[: len(ticks.data.xy)]
        rows = -ticks.data.xy[:, 1].astype(int)
        table = ticks.paint.table
        for i, unit in enumerate(units):
            same = np.array_equal(drawn[rows == i], table[[i] * 3])
            assert same is (unit == 5)


def test_a_selected_event_interval_or_part_is_drawn_in_bright(everything):
    v = everything

    def lit(x, y):
        """Whether anything bright is drawn around a place, with the cursor away from it."""
        v.time = 1
        image = np.asarray(v.figure.canvas.draw())[:, :, :3]
        x, y = round(x), round(y)
        near = image[y - 12 : y + 13, x - 12 : x + 13]
        return np.count_nonzero((near == rgb(v.palette.bright)).all(axis=2)) > 5

    for target, mark, other in (
        (place(v, "licks", 0.6), place(v, "licks", 0.6), place(v, "licks", 0.5)),
        (place(v, "laps", 1.6), place(v, "laps", 1.2), place(v, "laps", 0.8)),
        (on_picture(v, 12, 9), on_picture(v, 12, 9), on_picture(v, 4, 3)),
    ):
        assert not lit(*mark)
        press(v, *target)
        assert lit(*mark) and not lit(*other)
        let_go(v)
        assert not lit(*mark)


def test_a_selection_stays_with_its_row_while_rows_move_and_time_goes_on(wall):
    t = np.arange(1000) / 100
    signals = nap.TsdFrame(
        t=t, d=np.zeros((1000, 3)), columns=["a", "b", "c"], metadata={"depth": [2.5, 0.5, 1.5]}
    )
    with open_viewer({"signals": signals}, center=2, span=2) as v:
        draw(v)
        panel = v.panels[0]
        press(v, *place(v, "signals", 1.5, 0.5))

        def rows_in(color):
            """The labels of the rows that are drawn in a color of the theme."""
            line = panel.primary.graphic
            colors = line.colors.value[: line.data.buffer.draw_range[1]]
            rows = colors.reshape(len(panel.labels), -1, 4)[:, 0]
            return [q for q, row in zip(panel.labels, rows) if np.allclose(row, rgba([color]))]

        def bright_row():
            return rows_in(v.palette.bright)

        assert bright_row() == ["b"]
        v.sort_by("signals", "depth")
        draw(v)
        assert bright_row() == ["b"] and panel.labels[0] == "b"
        v.set_columns("signals", ["c", "b"])
        draw(v)
        assert bright_row() == ["b"]
        v.play()
        wall[0] += 3
        draw(v)
        assert v.center == 5 and bright_row() == ["b"]
        v.pause()
        v.seek(8)
        draw(v)
        assert bright_row() == ["b"]
        v.set_columns("signals", ["c", "a"])  # nobody steps back for a row out of sight
        draw(v)
        assert rows_in(v.palette.stack) == ["c", "a"]
        v.set_columns("signals")
        draw(v)
        assert bright_row() == ["b"] and v.selected is panel


def test_a_drag_selects_nothing_and_a_double_click_lets_nothing_go(everything):
    v = everything
    view = v.views["units"]
    x, y = place(v, "units", 0.4, 0.5)
    for path in (x + 60,), (x + 60, x), (-30,), (x, x + 1, x + 30):
        v.seek(1)
        draw(v)
        press(v, x, y)
        v.seek(1)
        drag(v, y, x, *path)
        assert view.picked == 2, path  # neither let go nor replaced
        strike(v, "Escape")
        v.seek(1)
        drag(v, y, x, *path)
        assert v.selected is None, path
    v.seek(1)
    draw(v)
    double_click(v, (place(v, "units", 1.4, 0.5),) * 2)
    assert (v.selected, view.picked) == (view, 2)
