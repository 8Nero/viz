"""What the colors of each input follow and how probabilities look, on offscreen figures."""

import numpy as np
import pynapple as nap
import pytest
from cmap import Colormap
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    draw,
    log_reads,
    open_viewer,
    overlaid,
    pending_read,
    place,
    point,
    rgb,
    told,
)
from viz.data.adapters import StateReader
from viz.style.theme import pack, palette, rgba

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def camera(movie):
    """A movie of three pictures with a paw that is missing in the last one, and an ear."""
    pose = nap.TsdFrame(
        t=[0, 1, 2],
        d=[[4, 3, 12, 9], [4, 3, 12, 9], [np.nan, np.nan, 12, 9]],
        columns=["paw_x", "paw_y", "ear_x", "ear_y"],
    )
    return viz.Video(movie(3)[0], pose.t, pose=pose)


PLACES = {"area": ["CA1", "CA3", "CA1"], "depth": [0.5, 2.5, 1.5]}


@pytest.fixture
def signals():
    """Three channels of noise around zero."""
    return nap.TsdFrame(
        t=np.arange(100) / 10,
        d=np.random.default_rng(0).normal(size=(100, 3)),
        columns=["x", "y", "z"],
        metadata=PLACES,
    )


@pytest.fixture
def states():
    """The shares of three states at 2 Hz, missing at 2 s and different from 5 s on."""
    shares = np.repeat([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]], 10, axis=0)
    shares[4] = np.nan
    return nap.TsdFrame(t=np.arange(20) / 2, d=shares, columns=["rest", "run", "groom"])


def table(viewer, name):
    """The color of each row or interval by source position."""
    return viewer.views[name].primary.paint.table


def test_angles_wrap_and_a_failed_call_changes_nothing():
    data = nap.TsdFrame(
        t=[0, 1],
        d=np.arange(10).reshape(2, 5),
        metadata={"angle": [-np.pi, 0, np.pi, 2 * np.pi, np.nan]},
    )
    with open_viewer({"angles": data}, center=0.5, span=1) as v:
        draw(v)
        panel = v.panels[0]
        loaded = panel.primary.data
        v.set_color("angles", by="angle")
        paint = panel.primary.paint
        assert paint.map.kind == "cyclic" and paint.limits == (0, 2 * np.pi)
        np.testing.assert_array_equal(paint.table[:2], paint.table[2:4])
        np.testing.assert_allclose(paint.table[-1], rgba([v.palette.muted])[0])
        v.set_color("angles", by="angle", cmap="viridis", limits=(0, np.pi))
        colors = table(v, "angles")
        np.testing.assert_array_equal(colors[[0, 2]], colors[[1, 3]])
        assert not np.array_equal(colors[0], colors[2])
        for invalid in (
            {"by": "angle", "cmap": "missing"},
            {"by": "angle", "cmap": "tab10", "limits": (0, 1)},
            {"by": "angle", "color": "tomato"},
            {"by": "shank"},
            {"color": {9: "tomato"}},
            {"color": "tomat"},
        ):
            with pytest.raises(ValueError):
                v.set_color("angles", **invalid)
        assert table(v, "angles") is colors and panel.primary.data is loaded


def test_a_cyclic_map_spans_the_turn_that_the_numbers_fill():
    t = np.arange(100) / 10
    units = nap.TsGroup(
        {i: nap.Ts(t) for i in range(3)},
        metadata={"lag": [0.5, 3.5, 6.2], "share": [0.1, 0.2, 0.9], "depth": [5.5, 800, 90]},
    )
    # Once around in 10 s, without a name or a unit that says so.
    objects = {"turned": nap.Tsd(t=t, d=36 * t), "units": units}
    with open_viewer(objects, center=1, span=2) as v:
        v.set_color("turned", cmap="phase")
        draw(v)
        assert v.views["turned"].paint.limits == (0, 72)  # a fifth could be anything
        for center in 8, 1:
            v.seek(center)
            draw(v)
            assert v.views["turned"].paint.limits == (0, 360)
        turns = {"lag": (0, 2 * np.pi), "share": (0, 1), "depth": (5.5, 800)}
        for name, ends in turns.items():
            v.set_color("units", by=name, cmap="phase")
            assert v.views["units"].paint.limits == ends
        v.set_color("units", by="lag", cmap="viridis")
        assert v.views["units"].paint.limits == (0.5, 6.2)


def test_an_angle_has_its_place_on_every_map():
    angle = nap.Tsd(t=np.arange(9), d=[-180, -90, 0, 90, 180, 270, 360, 450, np.nan])
    with open_viewer({"angle": angle}, center=4, span=8, units={"angle": "deg"}) as v:
        for name, limits in ("viridis", (0, 360)), ("coolwarm", (-180, 180)):
            v.set_color("angle", by="value", cmap=name)
            draw(v)
            paint = v.views["angle"].paint
            assert paint.limits == limits
            colors = paint.at(np.array([-90.0, 270, 90, 450, 0]))
            np.testing.assert_array_equal(colors[[0, 2]], colors[[1, 3]])
            assert len(np.unique(colors, axis=0)) == 3
        np.testing.assert_array_equal(colors[-1], paint.map.at(0.5))  # zero in the middle


def test_a_dict_of_colors_goes_along_with_a_map_and_limits():
    trains = {i: nap.Ts([0, 1, 2]) for i in (3, 5, 8)}
    units = nap.TsGroup(trains, metadata={"depth": [0.5, 50, 100]})
    with open_viewer({"units": units}, center=1, span=2) as v:
        v.set_color("units", by="depth")
        for color in "red", None:
            choice = {"cmap": "magma", "limits": (0, 200)} if color else {}
            v.set_color("units", {5: color}, **choice)
            paint = v.views["units"].paint
            assert (paint.by, paint.map.name, paint.limits) == ("depth", "magma", (0, 200))
            expected = [1, 0, 0, 1] if color else paint.map.at(0.25)
            np.testing.assert_array_equal(table(v, "units")[1], expected)


def test_a_list_of_colors_holds_even_if_it_changes_later(signals):
    colors = ["red", "lime", "blue"]
    with open_viewer({"signals": signals}, center=5, span=8) as v:
        v.set_color("signals", by="each", cmap=colors)
        before = table(v, "signals").copy()
        colors[0] = "white"
        v.theme = "light"
        draw(v)
        np.testing.assert_array_equal(table(v, "signals"), before)


def test_one_color_holds_wherever_an_input_is_drawn_until_viz_decides_again():
    speed = nap.Tsd(t=[0, 1, 2], d=[1, 3, 2])
    with open_viewer({"raw": speed, "speed": speed, "licks": nap.Ts(t=[1])}, center=1) as v:
        v.add_layer("raw", source="speed")
        draw(v)
        reads = log_reads(v)
        overlay, own = v.views["raw"].layers["speed"], v.views["speed"].primary
        automatic = overlay.color, own.color
        assert automatic == (v.palette.comparisons[0], v.palette.trace)
        v.set_color("speed", "tomato")
        for theme in ("light", "dark"):
            v.theme = theme
            draw(v)
            assert overlay.color == own.color == "#ff6347" == own.graphic.colors.hex
        assert v.views["raw"].primary.color == v.palette.trace
        v.set_color("speed")
        assert (overlay.color, own.color) == automatic and not reads
        v.set_color("licks", (255, 99, 71))
        assert v.views["licks"].primary.color == "#ff6347"
        with pytest.raises(ValueError, match="one color"):
            v.set_color("licks", cmap="viridis")


def test_interval_sets_without_labels_look_like_no_label_of_another_set():
    epochs = nap.IntervalSet([1, 5], [3, 7])
    laps = nap.IntervalSet([1, 5], [3, 7], metadata={"side": ["left", "right"]})
    with open_viewer({"laps": laps, "laser": epochs, "rest": epochs}) as v:
        *labels, laser, rest = (
            tuple(color)
            for name in ("laps", "laser", "rest")
            for color in np.unique(v.views[name].primary.paint.table, axis=0)
        )
        assert len({*labels, laser, rest}) == 4
        assert laser == tuple(rgba([v.palette.labels[-1]])[0])  # blue


def test_a_map_alone_goes_along_when_the_intervals_get_other_labels():
    fields = {"side": ["left", "right"], "arm": ["a", "b"]}
    with open_viewer({"laps": nap.IntervalSet([1, 5], [2, 6], metadata=fields)}) as v:
        view = v.views["laps"]
        v.group_intervals("laps", "side")
        v.set_color("laps", cmap="okabeito")
        assert view.paint.by == "side" and view.paint.map.name == "okabeito"
        v.group_intervals("laps", "arm")
        assert view.paint.by == "arm"
        v.set_color("laps", by="side")
        v.group_intervals("laps", None)
        assert view.paint.by == "side"  # as chosen


def test_rows_and_labels_can_keep_a_color_of_their_own():
    units = nap.TsGroup(
        {i: nap.Ts(t=[0, 1, 2]) for i in (3, 5, 8)}, metadata={"area": ["CA1", "CA3", "CA1"]}
    )
    with open_viewer({"units": units}, center=1, span=2) as v:
        draw(v)
        base = rgba([v.palette.event])[0]
        np.testing.assert_array_equal(table(v, "units"), [base] * 3)
        v.set_color("units", {5: "red", 8: "lime"})
        np.testing.assert_array_equal(table(v, "units"), [base, [1, 0, 0, 1], [0, 1, 0, 1]])
        v.sort_by("units", "area", descending=True)
        draw(v)
        layer = v.panels[0].primary
        drawn = layer.graphic.edge_colors.value[: len(layer.data.xy)]
        rows = -layer.data.xy[:, 1].astype(int)
        np.testing.assert_array_equal(drawn, table(v, "units")[rows])
        v.set_color("units", {5: None})
        np.testing.assert_array_equal(table(v, "units")[:2], [base] * 2)
        # The keys are labels once a field is named, and rows stay on top of them.
        v.set_color("units", {"CA1": "blue"}, by="area")
        np.testing.assert_array_equal(table(v, "units")[[0, 2]], [[0, 0, 1, 1], [0, 1, 0, 1]])
        with pytest.raises(ValueError, match="no label 'DG'"):
            v.set_color("units", {"DG": "blue"}, by="area")


def test_a_trace_can_show_its_value_along_the_line():
    t = np.arange(9)
    support = nap.IntervalSet([0, 6], [4, 8])
    angle = nap.Tsd(t=t, d=t % 4 * np.pi / 2, time_support=support)
    with open_viewer({"angle": angle}, center=4, span=8, units={"angle": "rad"}) as v:
        draw(v)
        reads = log_reads(v)
        layer = v.panels[0].primary
        v.set_color("angle", by="value")
        assert layer.paint.map.kind == "cyclic" and layer.paint.limits == (0, 2 * np.pi)
        line = drawn(layer.graphic)
        # Both epochs, each with the two ends and the gap where the angle starts over, the
        # gap between them and the end of the row.
        assert len(line) == (5 + 3) + 1 + (3 + 3) + 1
        np.testing.assert_array_equal(line[[0, 2, 3]], line[[7, 9, 10]])
        np.testing.assert_allclose(line[[4, 6]], line[[0, 0]], atol=0.03)
        assert len(np.unique(line[:4], axis=0)) == 4
        np.testing.assert_allclose(drawn(layer.samples)[:4], line[:4], atol=0.01)
        v.set_color("angle", cmap="viridis", limits=(0, 1))
        np.testing.assert_array_equal(*drawn(layer.graphic)[[1, 2]])  # above the limit
        v.set_color("angle")
        draw(v)
        assert layer.graphic.colors.hex == layer.color == v.palette.trace and not reads


def test_a_line_goes_through_its_map_between_two_samples():
    t = np.arange(20) / 2
    signal = nap.Tsd(t=t, d=np.where(np.arange(20) % 2, 5.0, -5.0))
    with open_viewer({"signal": signal}, center=4, span=4) as v:
        v.set_marks("signal", width=3)
        view = v.views["signal"]
        for cmap, limits, places in (
            (None, None, {-2.5: 0.25, 0: 0.5, 2.5: 0.75}),
            ("viridis", (0, 2), {-2.5: 0, 0.5: 0.25, 1: 0.5, 4: 1}),
            ("coolwarm", (-1, 4), {-2.5: 0, 0: 0.5, 2: 0.75}),  # zero stays in the middle
        ):
            v.set_color("signal", by="value", cmap=cmap, limits=limits)
            draw(v)
            (left, _, width, _), (top, height) = view.subplot.viewport.rect, view.lane
            picture = v.figure.export_numpy()[:, :, :3] / 255
            for value, share in places.items():  # on the way from -5 at 4 s to 5 at 4.5 s
                x = left + width * (0.5 + (value + 5) / 20 / 4)
                y = top + view.scale.row(0).screen_y(value, height / 2, height)
                color = view.paint.map.at(share)[:3]
                np.testing.assert_allclose(picture[round(y), round(x)], color, atol=0.06)


THREE = Colormap((["tomato", "gold", "teal"] * 8)[:23], interpolation="nearest")


@pytest.mark.parametrize("cmap, count", [("tab10", 10), ("set2", 8), (THREE, 23)])
def test_whole_numbers_keep_their_own_color_in_an_image_and_along_a_line(cmap, count):
    codes = np.repeat(np.arange(count), 10)  # a second each
    t = np.arange(len(codes)) / 10
    objects = {
        "cells": nap.TsdFrame(t=t, d=np.column_stack((codes, codes))),
        "line": nap.Tsd(t=t, d=codes),
    }
    with open_viewer(objects, center=count / 2, span=count) as v:
        v.set_heatmap("cells")
        v.set_marks("line", width=3)
        for name in objects:  # every number lies on the border between two colors
            v.set_color(name, by="value", cmap=cmap, limits=(0, count))
        draw(v)
        picture = v.figure.export_numpy()[:, :, :3] / 255
        view = v.views["line"]
        top, height = view.lane
        for code, color in enumerate(view.paint.map.colors[:, :3]):
            x, y = place(v, "cells", code + 0.45, 0.75)
            np.testing.assert_allclose(picture[int(y), int(x)], color, atol=0.01)
            y = top + view.scale.row(0).screen_y(code, height / 2, height)
            np.testing.assert_allclose(picture[round(y), int(x)], color, atol=0.01)


def test_a_line_takes_the_short_way_over_the_seam_of_a_full_turn():
    t = np.arange(20) / 2
    angle = nap.Tsd(t=t, d=np.where(np.arange(20) % 2, 1.0, -1.0))
    with open_viewer({"angle": angle}, center=4, span=4, units={"angle": "rad"}) as v:
        v.set_marks("angle", width=3)
        view = v.views["angle"]
        (left, _, width, _), (top, height) = view.subplot.viewport.rect, view.lane
        for name in "phase", "viridis":  # from 0 to 2 pi, so the seam is at zero
            v.set_color("angle", by="value", cmap=name)
            draw(v)
            assert view.paint.limits == (0, 2 * np.pi)
            picture = v.figure.export_numpy()[:, :, :3] / 255
            for value in -0.7, -0.2, 0.2, 0.7:  # on the way from -1 at 4 s to 1 at 4.5 s
                x = left + width * (0.5 + (value + 1) / 4 / 4)
                y = top + view.scale.row(0).screen_y(value, height / 2, height)
                color = view.paint.map.at(value / (2 * np.pi) % 1)[:3]
                np.testing.assert_allclose(picture[round(y), round(x)], color, atol=0.08)


def test_a_line_over_an_image_keeps_its_colors_where_its_own_numbers_start_over():
    t = np.arange(20) + 0.5
    bins = np.arange(5, 360, 10.0)
    objects = {
        "decoded": nap.TsdFrame(t=t, d=np.full((20, 36), 1 / 36), columns=bins),
        "heading": nap.Tsd(t=t, d=(18 * t + 180) % 360 - 180),  # from 171 to -171 at 10 s
    }
    with open_viewer(objects, center=10, span=4, units=dict.fromkeys(objects, "deg")) as v:
        v.add_layer("decoded", source="heading")
        v.set_marks("heading", width=3)
        for cmap, limits, places in (
            ("phase", None, (0.49, 0.51)),
            ("viridis", (-90, 90), (1, 0)),  # beyond the last value and beyond the first
        ):
            v.set_color("heading", by="value", cmap=cmap, limits=limits)
            draw(v)
            picture = v.figure.export_numpy()[:, :, :3] / 255
            for time, share in zip((9.8, 10.2), places):
                x, y = place(v, "decoded", time, 1 - 18 * time / 360)
                color = v.views["heading"].paint.map.at(share)[:3]
                np.testing.assert_allclose(picture[round(y), round(x)], color, atol=0.06)


def test_a_path_with_a_trail_takes_its_colors_from_the_whole_window():
    t = np.arange(400) / 10
    objects = {
        "pose": nap.TsdFrame(
            t=t, d=np.column_stack((np.cos(t), np.sin(t))), columns=["x", "y"]
        ),
        "speed": nap.Tsd(t=t, d=t),
        "rare": nap.Tsd(t=[0, 40], d=[3.0, 8.0]),
    }
    with open_viewer(objects, center=20, span=10) as v:
        v.set_state_space("pose", "x", "y", trail=1)
        v.set_color("pose", by="speed")
        draw(v)
        path = v.panels[0].state
        assert path.paint.limits == pytest.approx((15, 25), abs=0.2)
        colors = path.graphic.colors.value[: len(path.data.xy)]
        assert len(np.unique(colors, axis=0)) > 5
        v.set_color("pose", by="rare")  # which has no sample in this window
        draw(v)
        np.testing.assert_array_equal(path.data.shade, 3)
        assert path.paint.span == (3, 3)


@pytest.mark.parametrize("dtype, top", [("int8", 100), ("int16", 20_000)])
def test_whole_numbers_color_a_trail_like_the_same_numbers_with_a_fraction(dtype, top):
    t = np.arange(400) / 20
    objects = {
        "pose": nap.TsdFrame(
            t=t, d=np.column_stack((np.cos(t), np.sin(t))), columns=["x", "y"]
        ),
    }
    wave = np.rint(top * np.sin(np.pi * t / 5))
    objects |= {"whole": nap.Tsd(t=t, d=wave.astype(dtype)), "float": nap.Tsd(t=t, d=wave)}
    with open_viewer(objects, center=10, span=20) as v:
        v.set_state_space("pose", "x", "y", trail=1)  # both ends of the wave are outside
        path, colors = v.panels[0].state, []
        for name in ("whole", "float"):
            v.set_color("pose", by=name)
            draw(v)
            colors.append(path.graphic.colors.value[: len(path.data.xy)].copy())
    assert len(np.unique(colors[1], axis=0)) > 5
    np.testing.assert_allclose(*colors, atol=1e-6)


def test_a_path_follows_time_or_another_trace_without_blinking():
    t = np.arange(11)
    pose = nap.TsdFrame(t=t, d=np.column_stack((t, t**2)), columns=["x", "y"])
    speed = nap.Tsd(t=t[:9] + 0.2, d=np.arange(9.0), time_support=nap.IntervalSet(0, 9))
    with open_viewer({"pose": pose, "speed": speed}, center=5, span=10) as v:
        v.set_state_space("pose", "x", "y")
        draw(v)
        path = v.views["pose"].state
        assert path.graphic.colors.hex == v.palette.trace
        v.set_color("pose", by="time")
        draw(v)
        colors = path.graphic.colors.value[:11]
        assert len(np.unique(colors, axis=0)) == 11
        np.testing.assert_array_equal(path.samples.colors.value[:11], colors)
        v.set_color("pose", by="speed", cmap="magma")
        with pending_read(v, StateReader):
            assert path.graphic.visible  # the same points, still in their old colors
        draw(v)
        np.testing.assert_array_equal(path.data.shade[:9], np.arange(9))
        assert path.paint.limits == (0, 8) and path.paint.map.name == "magma"
        np.testing.assert_allclose(path.graphic.colors.value[10], rgba([v.palette.muted])[0])
        v.set_traces("pose")
        draw(v)
        assert v.views["pose"].primary.color == v.palette.stack  # a choice of its own
        with pytest.raises(ValueError, match="'each'"):
            v.set_color("pose", by="time")


def test_a_path_with_a_gap_keeps_each_color_at_its_point():
    t, support = np.r_[0:5.0, 7:12.0], nap.IntervalSet([0, 7], [4, 11])
    pose = nap.TsdFrame(
        t=t, d=np.column_stack((t, -t)), columns=["x", "y"], time_support=support
    )
    speed = nap.Tsd(t=np.arange(12.0), d=np.arange(12.0))
    with open_viewer({"pose": pose, "speed": speed}, center=6, span=12) as v:
        v.set_state_space("pose", "x", "y")
        v.set_color("pose", by="speed")
        draw(v)
        data = v.views["pose"].state.data
        assert np.isnan(data.xy[5]).all()
        np.testing.assert_array_equal(data.shade, data.xy[:, 0])


def test_states_of_a_decoder_get_a_color_each_and_other_columns_share_one():
    states = nap.TsdFrame(t=[0, 1], d=[[0.2, 0.8], [0.5, 0.5]], columns=["rest", "run"])
    with open_viewer({"states": states, "raw": states * 2}, center=0.5, span=1) as v:
        draw(v)
        assert v.views["raw"].primary.color == v.palette.stack
        for theme in ("light", "dark"):
            v.theme = theme
            np.testing.assert_array_equal(table(v, "states"), rgba(palette(theme).labels[:2]))


def test_a_state_has_the_same_color_in_its_stack_and_as_a_label():
    states = nap.TsdFrame(t=[0, 1], d=np.full((2, 3), 1 / 3), columns=["still", "run", "groom"])
    bouts, naps = (
        nap.IntervalSet([0, 1, 2], [0.5, 1.5, 2.5], metadata={"state": q})
        for q in (["groom", "run", None], ["run", "sleep", "run"])
    )
    trains = {i: nap.Ts([0.1, 0.9]) for i in range(2)}
    units = nap.TsGroup(trains, metadata={"prefers": ["groom", "still"]})
    objects = {"bouts": bouts, "naps": naps, "units": units, "states": states}
    with open_viewer(objects, center=0.5, span=1) as v:
        v.set_color("units", by="prefers")
        still, run, groom = table(v, "states")
        np.testing.assert_array_equal(table(v, "bouts")[:2], [groom, run])
        assert v.views["bouts"].track.groups.names[:3] == ("still", "run", "groom")
        np.testing.assert_array_equal(table(v, "units"), [groom, still])
        # Labels that name something else keep their own order.
        assert v.views["naps"].track.groups.names == ("run", "sleep")


def test_the_key_in_the_corner_lists_the_labels(monkeypatch):
    trains = {i: nap.Ts([0.1, 0.9]) for i in range(16)}
    metadata = {
        "region": ["CA3", "CA1", "DG", None] * 4,
        "tag": [f"cell {i}" for i in range(16)],
    }
    said = []
    for name in "text", "text_disabled":
        monkeypatch.setattr(imgui, name, said.append)
    with open_viewer({"units": nap.TsGroup(trains, metadata=metadata)}, center=0.5) as v:
        for field, names in (
            ("region", ["CA1", "CA3", "DG", "Missing"]),
            ("tag", [*(f"cell {i}" for i in range(12)), "and 4 more"]),
        ):
            v.set_color("units", by=field)
            point(v, 60, 14)  # on the name of the field
            said.clear()
            v.figure.canvas.draw()
            assert said == [field, *names, "Click to change the colors"]
            point(v, 600, 300)


@pytest.mark.parametrize("cmap, count", [("set2", 8), ("tab20", 20), ("glasbey", 256)])
def test_the_key_of_an_image_has_all_single_colors_and_marks_that_of_the_cell(cmap, count):
    codes = nap.TsdFrame(t=np.arange(count), d=np.repeat(np.arange(count)[:, None], 2, axis=1))
    with open_viewer({"codes": codes}, center=count / 2, span=count) as v:
        v.set_heatmap("codes")
        v.set_color("codes", cmap=cmap, limits=(0, count))
        draw(v)
        colors = pack(v.views["codes"].primary.paint.map.table)
        for code in (1, count // 2, count - 1):
            point(v, *place(v, "codes", code, 0.75))
            calls = overlaid(v)
            fills = [args[:3] for name, args in calls if name == "add_rect_filled"]
            assert set(colors) <= {color for *_, color in fills}
            lines = [args[:2] for name, args in calls if name == "add_line"]
            ((x, top),) = [a for a, b in lines if b[1] - a[1] == pytest.approx(12)]
            under = [c for a, b, c in fills if a[0] < x < b[0] and a[1] < top + 6 < b[1]]
            assert under[-1] == colors[code]


def test_states_of_one_color_have_no_other_colors_to_offer(states, monkeypatch):
    tips = []
    monkeypatch.setattr(imgui, "set_tooltip", tips.append)
    with open_viewer({"states": states}, center=1, span=2) as v:
        left, top, *_ = v.views["states"].subplot.viewport.rect
        for color, offers in ((None, True), ("red", False)):
            v.set_color("states", color)
            tips.clear()
            for x in range(60, 200, 20):  # over the names of the states and their values
                point(v, left + x, top + 17)
            assert any("change the colors" in tip for tip in tips) is offers


def test_the_key_in_the_corner_has_a_plate_behind_every_word(states):
    trains = nap.TsGroup({i: nap.Ts([0.5, 1]) for i in range(4)}, metadata={"area": [*"aabb"]})
    kinds = {"kind": ["still", "moving", "moving"]}
    shares = nap.TsdFrame(t=states.t, d=states.d, columns=states.columns, metadata=kinds)
    with open_viewer({"units": trains, "states": shares}, center=1, span=2) as v:
        v.set_color("units", by="area")
        v.set_color("states", by="kind")
        for width in (1280, 330):
            v.figure.canvas.set_logical_size(width, 500)
            draw(v)
            calls = overlaid(v)
            words = [(args[0], args[2]) for name, args in calls if name == "add_text"]
            plates = [args[:2] for name, args in calls if name == "add_rect_filled"]
            assert {"area", "kind", "rest"} <= {text for _, text in words}
            for (x, y), text in words:
                end = x + imgui.calc_text_size(text).x
                assert any(
                    x0 < x < end < x1 and y0 < y < y1 for (x0, y0), (x1, y1) in plates
                ), text


def drawn(graphic):
    """The color of each vertex on screen."""
    count = graphic.data.buffer.draw_range[1]
    if graphic.cmap is not None:
        return graphic.cmap(graphic.cmap_transform[:count])
    return graphic.colors.value[:count]


def test_colors_follow_what_the_guide_lists_for_each_kind_of_input(camera, signals, states):
    objects = {
        "speed": nap.Tsd(t=signals.t, d=np.cos(signals.t)),
        "signals": signals,
        "image": signals,
        "path": signals,
        "states": states,
        "units": nap.TsGroup(
            {i: nap.Ts(np.arange(1, 5) + i / 10) for i in (3, 5, 8)}, metadata=PLACES
        ),
        "licks": nap.Ts([1, 3]),
        "laps": nap.IntervalSet([0, 2.5], [2, 3.5], metadata={"side": ["L", "R"]}),
        "camera": camera,
    }
    follows = {  # the automatic one first
        "speed": ("one color", "value"),
        "signals": ("one color", "each", "area", "depth"),
        "image": ("value",),
        "path": ("one color", "time", "speed"),
        "states": ("each",),
        "units": ("one color", "each", "area", "depth", "rate"),
        "licks": ("one color",),
        "laps": ("side", "length", "start"),
        "camera": ("each",),
    }
    everything = set(sum(follows.values(), ())) | {"signals", "licks"}
    with open_viewer(objects, center=2, span=4) as v:
        v.set_heatmap("image")
        v.set_state_space("path", "x", "y")
        v.show("laps")
        draw(v)
        for name, (usual, *others) in follows.items():
            view = v.views[name]
            assert view.paint.by == usual, name
            looks = [v.figure.export_numpy()]
            for by in others:
                v.set_color(name, by=by)
                draw(v)
                assert view.paint.by == by
                looks.append(v.figure.export_numpy())
                assert not np.array_equal(*looks[-2:]), (name, by)
            chosen = dict(view.rules)
            for by in everything - {usual, *others}:
                with pytest.raises(ValueError, match=f"{name} can follow"):
                    v.set_color(name, by=by)
            assert view.rules == chosen
            v.set_color(name)
            draw(v)
            assert view.paint.by == usual
            np.testing.assert_array_equal(v.figure.export_numpy(), looks[0])


def test_a_refused_color_tells_why_and_changes_nothing(camera, signals, mp4_path):
    objects = {
        "speed": nap.Tsd(t=signals.t, d=np.cos(signals.t)),
        "signals": signals,
        "image": signals,
        "path": signals,
        "licks": nap.Ts([1, 3]),
        "laps": nap.IntervalSet([0, 2.5], [2, 3.5], metadata={"side": ["L", "R"]}),
        "rests": nap.IntervalSet([0, 2.5], [2, 3.5], metadata={"side": ["L", "R"]}),
        "camera": camera,
        "bare": viz.Video(mp4_path, [0, 1, 2]),
    }
    refused = (
        ("speed", {"color": "tomato", "cmap": "viridis"}, "not both"),
        ("speed", {"color": "tomat"}, "Unknown color 'tomat'"),
        ("speed", {"color": "#ff000080"}, "transparent"),
        ("speed", {"cmap": "virids"}, "Unknown color map"),
        ("speed", {"cmap": ["red", "bluu"]}, "bluu"),
        ("speed", {"limits": (1, 1)}, "lower one first"),
        ("speed", {"limits": 3}, "two finite numbers"),
        ("speed", {"limits": (0, np.inf)}, "finite"),
        ("speed", {"color": {0: "tomato"}}, "no rows or labels"),
        ("signals", {"color": {"w": "tomato"}}, "'w'"),
        ("signals", {"color": {"x": "tomato", "y": "tomat"}}, "'tomat'"),
        ("signals", {"color": {"DG": "tomato"}, "by": "area"}, "no label 'DG'"),
        ("signals", {"color": {2.5: "tomato"}, "by": "depth"}, "number on a scale"),
        ("signals", {"by": "area", "limits": (0, 1)}, "limits need numbers"),
        ("signals", {"by": "depth", "cmap": "tab10", "limits": (0, 1)}, "limits need"),
        ("image", {"color": "tomato"}, "Pass cmap"),
        ("image", {"color": {"x": "tomato"}}, "no rows or labels"),
        ("path", {"by": "time", "limits": (0, 1)}, "whole trail"),
        ("licks", {"cmap": "viridis"}, "one color"),
        ("licks", {"limits": (0, 1)}, "one color"),
        ("laps", {"color": {"M": "tomato"}}, "no label 'M'"),
        ("rests", {"color": {"L": "tomato"}}, "Pass by='side'"),
        ("camera", {"color": {"tail": "tomato"}}, "no body part 'tail'"),
        ("camera", {"by": "each", "limits": (0, 1)}, "no numbers for limits"),
        ("bare", {"color": "tomato"}, "no body parts"),
    )
    with open_viewer(objects, center=1, span=2) as v:
        v.set_heatmap("image")
        v.set_state_space("path", "x", "y")
        v.show("laps")
        for name, choice in (
            ("speed", {"cmap": "magma"}),
            ("signals", {"by": "area"}),
            ("image", {"limits": (-2, 2)}),
            ("path", {"by": "speed"}),
            ("licks", {"color": "teal"}),
            ("laps", {"color": {"L": "teal"}}),
            ("rests", {"color": "teal"}),
            ("camera", {"color": {"ear": "teal"}}),
        ):
            v.set_color(name, **choice)
        draw(v)
        picture, reads = v.figure.export_numpy(), log_reads(v)
        for name, choice, reason in refused:
            rules = dict(v.views[name].rules)
            with pytest.raises(ValueError, match=reason):
                v.set_color(name, **choice)
            assert v.views[name].rules == rules, (name, choice)
        draw(v)
        np.testing.assert_array_equal(v.figure.export_numpy(), picture)
        assert not reads


def test_a_field_of_arrays_cannot_color_the_units():
    waves = [np.sin(np.arange(9)) * i for i in range(2)]
    units = nap.TsGroup({i: nap.Ts([0, 1, 2]) for i in range(2)}, metadata={"wave": waves})
    with open_viewer({"units": units}) as v, pytest.raises(ValueError, match="wave"):
        v.set_color("units", by="wave")


def test_an_image_the_traces_and_the_path_of_a_frame_keep_separate_colors(signals):
    with open_viewer({"signals": signals}, center=5, span=8) as v:
        view = v.views["signals"]
        switch = {
            "traces": lambda: v.set_traces("signals"),
            "image": lambda: v.set_heatmap("signals"),
            "path": lambda: v.set_state_space("signals", "x", "y"),
        }
        choices = {
            "traces": {"by": "area", "cmap": ["blue", "lime"]},
            "image": {"cmap": "magma", "limits": (-1, 1)},
            "path": {"color": "tomato"},
        }
        for look, choice in choices.items():
            switch[look]()
            draw(v)
            v.set_color("signals", **choice)
        for look in ("traces", "path", "image", "traces", "image", "path"):
            switch[look]()
            draw(v)
            if look == "traces":
                blue, lime = [0, 0, 1, 1], [0, 1, 0, 1]
                np.testing.assert_array_equal(table(v, "signals"), [blue, lime, blue])
                np.testing.assert_array_equal(
                    np.unique(drawn(view.graphic), axis=0), [blue, lime]
                )
            elif look == "image":
                assert (view.paint.map.name, view.paint.limits) == ("magma", (-1, 1))
            else:
                assert view.graphic.colors.hex == "#ff6347"
        switch["image"]()
        v.set_color("signals")  # takes back only the choice of this look
        draw(v)
        assert view.paint.map.name != "magma" and view.paint.limits != (-1, 1)
        switch["traces"]()
        draw(v)
        np.testing.assert_array_equal(table(v, "signals"), [blue, lime, blue])


def test_traces_return_in_the_theme_colors_and_sizes_of_the_meantime(signals, states):
    with open_viewer({"signals": signals, "states": states}, center=5, span=8) as v:
        v.set_heatmap("signals")
        draw(v)
        v.theme = "light"
        v.set_color("states", {"run": "red"})
        v.set_marks("states", opacity=0.5)
        v.set_traces("signals")
        v.set_traces("states")
        draw(v)
        assert v.views["signals"].primary.color == v.palette.stack
        lines = v.views["states"].graphic
        colors = rgba([v.palette.labels[0], "#ff0000", v.palette.labels[2]])
        np.testing.assert_array_equal(drawn(lines).reshape(3, -1, 4)[:, 0], colors)
        assert lines.alpha == 0.5


def test_every_line_of_an_input_shares_the_map_and_limits_of_its_values():
    t = np.arange(50) / 10
    objects = {"raw": nap.Tsd(t=t, d=np.zeros(50)), "speed": nap.Tsd(t=t, d=t)}
    with open_viewer(objects, center=2.5, span=5) as v:
        v.add_layer("raw", source="speed")
        draw(v)
        reads, own = log_reads(v), v.views["speed"].primary.graphic
        v.set_color("speed", by="value")
        for choice, count in (
            ({}, 40),
            ({"cmap": "viridis", "limits": np.array([1, 2])}, 11),
            ({"cmap": "tab10"}, 8),
            ({"cmap": ["red", "blue"]}, 40),
        ):
            if choice:
                v.set_color("speed", **choice)
            draw(v)
            over = v.views["raw"].layers["speed"].graphic
            np.testing.assert_array_equal(drawn(over), drawn(own))
            assert len(np.unique(drawn(own)[:40], axis=0)) == count
        v.remove_layer("raw", "speed")
        v.add_layer("raw", source="speed")
        draw(v)
        over = v.views["raw"].layers["speed"].graphic
        np.testing.assert_array_equal(drawn(over), drawn(own))
        assert v.views["raw"].primary.graphic.colors.hex == v.palette.trace and not reads


def test_a_body_part_keeps_its_color_when_another_one_is_missing(camera):
    red, lime, teal = [1, 0, 0, 1], [0, 1, 0, 1], rgba(["#008080"])[0]
    with open_viewer({"camera": camera}, center=1, span=2) as v:
        draw(v)
        points = v.views["camera"].points
        paw, ear = drawn(points).copy()
        assert not np.array_equal(paw, ear)
        v.set_color("camera", {"ear": "red"})
        np.testing.assert_array_equal(drawn(points), [paw, red])
        v.seek(2)
        draw(v)
        np.testing.assert_array_equal(drawn(points), [red])
        v.set_color("camera", cmap=["blue", "lime"])
        np.testing.assert_array_equal(drawn(points), [lime])
        v.set_color("camera", "teal")
        v.seek(1)
        draw(v)
        np.testing.assert_array_equal(drawn(points), [teal, teal])
        v.set_color("camera")
        np.testing.assert_array_equal(drawn(points), [paw, ear])


SHARES = [f"0.{i}" for i in range(1, 10)]


def written(viewer):
    """What one draw writes on the plots, but for the values at the right edge."""
    texts = [args for name, args in overlaid(viewer) if name == "add_text"]
    return [args[-1] for args in texts if args[-1] not in SHARES]


def test_the_corner_reads_the_shares_under_the_pointer(states):
    with open_viewer({"states": states}, center=1, span=14) as v:
        draw(v)
        assert v.views["states"].view_type == "Areas"
        assert written(v) == ["states", "rest", "run", "groom"]

        def names():
            words = [args for name, args in overlaid(v) if name == "add_text"]
            return {a[2]: a[0] for a in words if a[2] in ("rest", "run", "groom")}

        usual = names()
        point(v, *place(v, "states", 1, 0.5))
        assert names() == usual  # they are there to be clicked
        assert written(v) == ["states", "rest", "0.50", "run", "0.30", "groom", "0.20"]
        point(v, *place(v, "states", 7, 0.5))
        assert written(v) == ["states", "rest", "0.10", "run", "0.20", "groom", "0.70"]
        point(v, *place(v, "states", 2, 0.5))
        assert written(v) == ["states", "rest", "run", "groom"]  # nothing is known here
        v.set_columns("states", ["groom", "rest"])
        point(v, *place(v, "states", 1, 0.5))
        assert written(v) == ["states", "groom", "0.20", "rest", "0.50"]
        v.set_columns("states")
        v.figure.canvas.set_logical_size(190, 280)
        draw(v)
        point(v, *place(v, "states", 1, 0.5))
        words = written(v)  # a reading never stands without the name of its state
        assert words[:2] == ["states", "rest"] and "groom" not in words and len(words) < 5


def test_areas_fill_their_shares_and_leave_the_rest_empty(states):
    objects = {"states": states, "rounded": states * 0.985}
    with open_viewer(objects, center=5, span=10) as v:
        draw(v)
        view = v.views["states"]

        def seen(name, t, y):
            """The state whose hue is on screen at a time and height, None for no area."""
            x, y = place(v, name, t, y)
            surface = np.array(rgb(v.palette.surface))
            ink = v.figure.export_numpy()[round(y), round(x), :3] - surface
            if not ink.any():
                return None
            hues = 255 * table(v, name)[:, :3] - surface
            return states.columns[(hues @ ink / np.linalg.norm(hues, axis=1)).argmax()]

        for theme in "light", "dark":
            v.theme = theme
            draw(v)
            for t, y, state in (
                (1, 0.25, "rest"),
                (1, 0.65, "run"),
                (1, 0.9, "groom"),
                (7, 0.05, "rest"),
                (7, 0.2, "run"),
                (7, 0.5, "groom"),
                (2, 0.5, None),
            ):
                assert seen("states", t, y) == state, (t, y)
                row = view.row_at(t, y)
                assert (None if row is None else view.labels[row]) == state, (t, y)
        # Hidden columns and shares that add up to less than one leave the top empty.
        v.set_columns("states", ["groom", "run"])
        draw(v)
        assert [seen("states", 1, y) for y in (0.3, 0.6, 0.9)] == [None, "groom", "run"]
        assert view.row_at(1, 0.3) is None
        assert view.labels[view.hover_at(1, 0.6).row] == "groom"
        rounded = v.views["rounded"]
        assert rounded.view_type == "Areas"
        assert rounded.row_at(1, 0.005) is None and rounded.row_at(1, 0.03) == 0


def test_a_fast_angle_has_the_color_of_every_height_that_it_passes():
    t = np.arange(65_000) / 500
    bins = np.arange(-175.0, 180, 10)
    shares = nap.TsdFrame(t=t[::250], d=np.full((260, 36), 1 / 36), columns=bins)
    phase = nap.Tsd(t=t, d=8 * 360 * t % 360)  # other numbers than those of the image
    objects = {"decoded": shares, "phase": phase}
    with open_viewer(objects, center=65, span=120, units=dict.fromkeys(objects, "deg")) as v:
        v.figure.canvas.set_logical_size(600, 800)  # 1.6 turns or more in every pixel
        v.set_color("phase", by="value")
        v.add_layer("decoded", source="phase")
        draw(v)
        draw(v)
        picture = np.asarray(v.figure.canvas.draw())[:, :, :3] / 255
        for angle in range(-135, 180, 45):
            x, y = place(v, "decoded", 65, (180 - angle) / 360)
            seen = picture[round(y), round(x) - 200 : round(x) + 200]
            color = v.views["phase"].paint.at(np.array([angle]))[0, :3]
            wrong = abs(seen - color).max(axis=1) > 0.15
            assert wrong.mean() < 0.05, angle


@pytest.fixture
def decoded():
    """A heading from -180 to 180 that turns by 20 degrees a second, and its decoder."""
    t = np.arange(40) / 2
    truth = 20 * t + 5
    bins = np.arange(15.0, 360, 30)
    near = np.exp(4 * np.cos(np.radians(truth[:, None] - bins)))
    shares = near / near.sum(axis=1, keepdims=True)
    heading = nap.Tsd(t=t, d=(truth + 180) % 360 - 180)
    return heading, nap.TsdFrame(t=t, d=shares, columns=bins)


def test_a_decoded_angle_lies_on_its_scale_with_the_highest_value_on_top(decoded):
    heading, shares = decoded
    backwards = nap.TsdFrame(t=shares.t, d=shares.d[:, ::-1], columns=shares.columns[::-1])
    objects = {"decoded": shares, "backwards": backwards, "heading": heading}
    objects["speed"] = heading
    units = {"decoded": "deg", "backwards": "deg", "heading": "deg", "speed": "cm/s"}
    with open_viewer(objects, center=5, span=8, units=units) as v:
        draw(v)
        view, other = v.views["decoded"], v.views["backwards"]
        assert view.view_type == "Image" and view.paint.limits[0] == 0
        assert (view.axis.low, view.axis.high, view.axis.turn) == (0, 360, 360)
        np.testing.assert_array_equal(view.labels, np.sort(shares.columns)[::-1])
        np.testing.assert_array_equal(other.graphic.data.value, view.graphic.data.value)
        row = view.row_at(5, 1 - 105 / 360)  # the heading at 5 s, in the middle of a bin
        assert told(v, "decoded", 5, row).startswith("decoded  105 deg")
        point(v, *place(v, "speed", 5))
        values = view.primary.values_at(5)
        assert values.argmax() == row
        best = ["most likely", "105", "deg", f"{values.max():.2f}"]
        words = written(v)
        assert words[(first := words.index(best[0])) : first + 4] == best
        point(v, *place(v, "decoded", 5, 1 - 75 / 360))
        words = written(v)
        assert words[words.index("75") + 2] == f"{values[row + 1]:.2f}"

        # The true heading runs through the most likely bins, whatever its own range is.
        v.add_layer("decoded", source="heading")
        with pytest.raises(ValueError, match="deg"):
            v.add_layer("decoded", source="speed")
        v.seek(13, 12)  # from 145 over 180, where its own values start over, to 25 degrees
        draw(v)
        line = view.layers["heading"].graphic
        x, y = line.data.value[: line.data.buffer.draw_range[1], :2].T.astype(float)
        height = 360 * (1 - (0.5 - y) / 12)
        away = (height - (20 * (x + 13) + 5) + 180) % 360 - 180
        assert np.nanmax(abs(away)) < 0.01
        assert np.nanmax(abs(np.diff(height))) < 11
        # Where its own values start over it goes on at its place, and from the top at the bottom.
        gaps = np.flatnonzero(np.isnan(height[:-1]))
        ends = height[[gaps - 1, gaps + 1]]
        np.testing.assert_allclose(ends, [[180, 360], [180, 0]], atol=0.01)

        # Without a scale it has no place, so it waits.
        for choose, first in (
            (lambda: v.set_heatmap("decoded", scale=False), 15),
            (lambda: v.set_heatmap("decoded"), 345),
            (lambda: v.set_traces("decoded"), 15),
            (lambda: v.set_heatmap("decoded"), 345),
        ):
            choose()
            draw(v)
            assert view.labels[0] == first and (view.axis is None) == (first == 15)
            assert view.layers["heading"].graphic.visible == (first == 345)


def test_a_frame_of_probabilities_opens_in_the_form_that_suits_its_columns():
    rng, t = np.random.default_rng(0), np.arange(50) / 10

    def shares(columns):
        return nap.TsdFrame(t=t, d=rng.dirichlet(np.ones(len(columns)), 50), columns=columns)

    names = [f"state {i}" for i in range(13)]
    objects = {"few": shares(names[:12]), "many": shares(names), "counted": shares(range(5))}
    objects["bins"] = shares(np.arange(2.5, 100, 5))
    with open_viewer(objects, center=2.5, span=4, units={"bins": "cm"}) as v:
        draw(v)
        forms = {
            name: (view.view_type, view.axis is not None) for name, view in v.views.items()
        }
        assert forms == {
            "few": ("Areas", False),
            "many": ("Image", False),
            "counted": ("Areas", False),
            "bins": ("Image", True),
        }
        # Every form can be chosen. The columns, their colors and the time stay.
        v.set_columns("many", names[9:3:-1])
        v.set_areas("many")
        v.set_color("many", {"state 5": "red"})
        many, window = v.views["many"], v._window
        for choose, form in (
            (v.set_heatmap, "Image"),
            (v.set_traces, "Traces"),
            (v.set_areas, "Areas"),
        ):
            choose("many")
            draw(v)
            assert many.view_type == form and list(many.labels) == names[9:3:-1]
        assert v._window == window
        np.testing.assert_array_equal(table(v, "many")[5], [1, 0, 0, 1])


def test_other_values_that_add_up_to_one_open_as_traces():
    t = np.arange(40) / 10
    wave = np.sin(t)
    one_at_a_time = np.eye(3)[np.arange(40) // 5 % 3]
    objects = {
        "negative": nap.TsdFrame(t=t, d=np.column_stack((0.5 + wave, 0.5 - wave))),
        "counts": nap.TsdFrame(t=t, d=one_at_a_time.astype(int)),
        "single": nap.TsdFrame(t=t, d=np.ones((40, 1))),
        "missing": nap.TsdFrame(t=t, d=np.full((40, 3), np.nan)),
    }
    with open_viewer(objects | {"states": nap.TsdFrame(t=t, d=one_at_a_time)}, center=2) as v:
        draw(v)
        forms = {name: view.view_type for name, view in v.views.items()}
        assert forms.pop("states") == "Areas"
        assert set(forms.values()) == {"Traces"}
        for name in forms:
            reason = (
                "holds int64 and needs floats" if name == "counts" else "do not add up to one"
            )
            with pytest.raises(ValueError, match=f"{name} {reason}"):
                v.set_areas(name)


def test_areas_refuse_anything_but_distinct_columns_of_shares(states):
    objects = {"states": states, "speed": nap.Tsd(t=states.t, d=np.ones(20))}
    with open_viewer(objects, center=5, span=8) as v:
        v.set_columns("states", ["groom", "rest"])
        v.set_heatmap("states")
        draw(v)
        view, reads = v.views["states"], log_reads(v)
        with pytest.raises(TypeError, match="speed needs to be a TsdFrame"):
            v.set_areas("speed")
        for columns in [], ["nap"], ["rest", "rest"]:
            with pytest.raises(ValueError):
                v.set_areas("states", columns=columns)
        draw(v)
        assert view.view_type == "Image" and list(view.labels) == ["groom", "rest"]
        assert v.views["speed"].view_type == "Traces" and not reads
        v.set_areas("states", columns=["run", "groom"])
        draw(v)
        assert view.view_type == "Areas" and list(view.labels) == ["run", "groom"]
