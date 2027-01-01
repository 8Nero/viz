"""In-plot axes, amplitude bars and transient inspection on a real canvas."""

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import (
    click,
    drag,
    draw,
    inspect,
    log_reads,
    menu,
    on_ruler,
    open_viewer,
    overlaid,
    place,
    point,
    rgb,
    strike,
    told,
)
from viz.style import overlays
from viz.style.overlays import OUT
from viz.style.theme import u32

pytestmark = pytest.mark.usefixtures("offscreen")


def test_cursor_stands_out_on_an_image_and_hides_no_spike_event_or_short_band():
    t = np.arange(10_000) / 1000
    data = {
        "image": nap.TsdFrame(t=t, d=np.ones((len(t), 2))),
        "trace": nap.Tsd(t=t, d=np.where(t == 5, -1.0, 0.0)),
        "events": nap.Ts(t=[5]),
        "pulse": nap.IntervalSet(5, 5.004),  # 2.6 pixels
    }
    with open_viewer(data, center=5, span=2) as v:
        v.set_heatmap("image")
        v.set_color("image", cmap="viridis", limits=(0, 1))
        v.add_layer("image", source="pulse")
        v.show("pulse")
        draw(v)
        x = v._pixels // 2
        columns = [x - 3, x - 1, x, x + 2, x + 4]
        frame = np.asarray(v.figure.canvas.draw())[:, columns, :3].max(axis=2)

        def across(name, part):
            _, top, _, height = v.views[name].subplot.viewport.rect
            return frame[round(top + part * height)]

        # A dark edge on both sides of the line, but only in the image.
        assert (across("image", 0.5) > 200).tolist() == [True, False, True, False, True]
        assert across("trace", 0.7)[1] > 100 > across("trace", 0.7)[[0, 4]].max()
        assert across("events", 0.5)[1] > 100
        # The band begins at the line and ends before the last column.
        *_, beside, after = across("pulse", 0.6)
        assert beside > 80 > after
        # The edge also spares the strip of bands at the bottom of an image.
        _, top, _, height = v.views["image"].subplot.viewport.rect
        assert frame[round(top + height) - 4].min() > 100


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_plates_cover_pale_data(theme):
    t = np.arange(100) / 10
    data = {"image": nap.TsdFrame(t=t, d=np.ones((100, 2)))}
    with open_viewer(data, center=5, span=2, theme=theme) as v:
        v.set_heatmap("image")
        v.set_color("image", cmap="viridis", limits=(0, 1))
        draw(v)
        image = np.asarray(v.figure.canvas.draw())
        x, y = map(round, overlays.corner(v.panels[0]))
        plate = image[y + 7, x - 3, :3].astype(int)
        assert abs(plate - image[-1, -1, :3]).max() < 60  # the bar has the same surface


def test_a_line_at_a_value_passes_behind_a_trace():
    t = np.arange(0, 10, 0.01)
    with open_viewer({"trace": nap.Tsd(t=t, d=30 * np.sin(t))}, center=5, span=9) as v:
        trace = v.panels[0]
        ink = np.rint(
            np.array([rgb(v.palette.surface), rgb(v.palette.bright)]).T @ [0.92, 0.08]
        )

        def lines():
            """The rows of pixels in the plot of the trace that hold a line, and the picture."""
            v.figure.canvas.draw()  # they come one draw after the values
            picture = np.asarray(v.figure.canvas.draw())[..., :3].astype(int)
            left, top, width, height = map(round, trace.subplot.viewport.rect)
            plot = picture[top : top + height, left : left + width]
            on = (abs(plot - ink) <= 1).all(axis=2)
            return np.flatnonzero(on.mean(axis=1) > 0.6), plot

        draw(v)
        assert not len(lines()[0])
        plain = lines()[1]
        v.guides = True
        found, plot = lines()
        assert len(found) >= 2
        data_ink = (abs(plain - rgb(v.palette.trace)) < 3).all(axis=2)
        apart = plot.shape[1] - 120  # from the plates of the values
        crossed = data_ink[found, :apart]
        assert crossed.any(axis=1).all()  # and each of these pixels keeps the trace on top
        np.testing.assert_array_equal(
            plot[found, :apart][crossed], plain[found, :apart][crossed]
        )
        # They stay where they are during a pan, and go with the guides.
        v.center = 5.2
        draw(v)
        assert lines()[0].tolist() == found.tolist()
        v.guides = False
        assert not len(lines()[0])


def test_the_cursor_leaves_a_trace_without_a_dot():
    t = np.arange(0, 10, 0.01)
    with open_viewer({"trace": nap.Tsd(t=t, d=np.sin(t))}, center=5, span=9) as v:
        draw(v)
        picture = np.asarray(v.figure.canvas.draw())[..., :3]
        left, top, width, height = map(round, v.panels[0].subplot.viewport.rect)
        plot = picture[top : top + height, left : left + width]
        assert not (plot == rgb(v.palette.accent)).all(axis=2).any()


def test_scale_bars_hide_little_of_what_is_behind_them():
    data = {"trace": nap.Tsd(t=[0, 10], d=[0, 1]), "epoch": nap.IntervalSet(0, 10)}
    with open_viewer(data, center=5, span=4, guides=True) as v:
        draw(v)
        bottom = round(v.panels[0].subplot.viewport.rect[3])
        # Both bars are in this corner of the band, away from the trace.
        corner = np.asarray(v.figure.canvas.draw())[bottom - 130 : bottom, -220:]
        assert np.all(corner == corner[0, 0], axis=2).mean() > 0.8


def session():
    """An input of every kind that has something to name, and two that have nothing."""
    t = np.arange(0, 10, 0.1)
    wave = np.sin(t[:, None] + np.arange(3))
    share = np.exp(wave) / np.exp(wave).sum(axis=1, keepdims=True)
    units = {i: nap.Ts(t[i::7]) for i in range(4)}
    return {
        "trace": nap.Tsd(t, 10 * wave[:, 0]),
        "stack": nap.TsdFrame(t, wave, columns=["a", "b", "c"]),
        "image": viz.Image(nap.TsdFrame(t, wave, columns=["d", "e", "f"])),
        "areas": nap.TsdFrame(t, share, columns=["rest", "run", "groom"]),
        "path": viz.Path(nap.TsdFrame(t, 10 * wave[:, :2], columns=["x", "y"]), "x", "y"),
        "units": nap.TsGroup(units, metadata={"depth": [100, 300, 600, 900]}),
        "events": nap.Ts(t[::9]),
        "laps": nap.IntervalSet([1, 5], [3, 8]),
    }


def test_guides_are_the_marks_that_pointing_shows_and_move_nothing(labels):
    with pytest.raises(TypeError, match="guides must be True or False, not 'bars'"):
        viz.show(session(), guides="bars")
    with open_viewer(session(), center=5, span=8, units={"trace": "V"}) as v:
        v.figure.canvas.set_logical_size(1200, 1100)
        v.sort_by("units", "depth", scale=True)
        draw(v)
        rects = {name: view.subplot.viewport.rect for name, view in v.views.items()}
        window, reads = v._window, log_reads(v)
        named = [name for name, view in v.views.items() if view.has_guides]
        assert named == ["trace", "stack", "image", "areas", "path", "units"]

        def written(name, x, y):
            """The labels in one plot with the pointer at this place."""
            left, top, width, height = rects[name]
            point(v, x, y)
            labels.clear()
            v.figure.canvas.draw()
            return {
                (text, x, y)
                for text, x, y in labels
                if left <= x <= left + width and top <= y <= top + height
            }

        away = 600, 1099  # on the bar
        for name in named:
            left, top, width, height = rects[name]
            assert not written(name, *away)
            # Beside the row of a unit, whose own name comes with the pointer.
            inside = left + 0.55 * width, top + (12 if name == "units" else 0.6 * height)
            pointed = written(name, *inside)
            v.show_guides(name)
            assert pointed and written(name, *away) == pointed == written(name, *inside)
            assert [other for other in named if v.views[other].guides] == [name]
            v.show_guides(name, False)
            assert not written(name, *away)
        for name in ("events", "laps"):
            with pytest.raises(ValueError, match=f"{name} has no rows or values"):
                v.show_guides(name)
        v.guides = True
        assert {text for text, *_ in written("trace", *away)} >= {"-10", "0", "10 V"}
        assert {text for text, *_ in written("areas", *away)} >= {"0.5"}
        assert rects == {name: view.subplot.viewport.rect for name, view in v.views.items()}
        assert v._window == window and not reads


def test_a_key_and_the_ruler_keep_the_guides_of_one_view_or_of_all(widgets):
    with open_viewer(session(), center=5, span=8) as v:
        v.figure.canvas.set_logical_size(1200, 1100)
        draw(v)

        def kept():
            return {name for name, view in v.views.items() if view.guides}

        every = {name for name, view in v.views.items() if view.has_guides}
        click(v, middle_of(v.views["stack"]))
        strike(v, "g", "g")
        assert kept() == {"stack"} and not v.guides
        assert not v.controls._told[0]
        strike(v, "g", "G")  # with Caps Lock, which is not Shift
        assert not kept()
        click(v, middle_of(v.views["laps"]))
        draw(v)  # ImGui takes a click after typed characters a frame late
        strike(v, "g", "g")
        assert not kept()  # it has none
        click(v, middle_of(v.views["stack"]))
        draw(v)
        strike(v, "g", "g")
        strike(v, "G", "G", modifiers=("Shift",))
        assert kept() == every and v.guides
        strike(v, "G", "G", modifiers=("Shift",))
        assert not kept() and not v.guides
        for name, view in v.views.items():
            inspect(v, widgets, name)
            assert ("guides" in widgets) == view.has_guides
            if view.has_guides:
                menu(v, widgets, "guides")
                assert kept() == {name}
                menu(v, widgets, "guides")
                assert not kept()


def middle_of(view):
    """The middle of a plot, as a widget."""
    left, top, width, height = view.subplot.viewport.rect
    return (left + 0.6 * width, top + height / 2), (left + 0.6 * width, top + height / 2)


def test_units_are_display_labels_only():
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 2], [3, 4], [5, 6]], metadata={"unit": ["V", "V"]})
    trace = nap.Tsd(t=[0, 1, 2], d=[1, 2, 3])
    with open_viewer(
        {"a": trace, "b": trace, "c": frame}, center=1, span=2, units={"b": "px"}
    ) as v:
        draw(v)
        point(v, *place(v, "c", 1))
        assert told(v, "a") == "a  2.00" and told(v, "b") == "b  2.00 px"
        v.add_layer("a", source="b")
        assert told(v, "a") == "a  2.00 px  b  2.00 px"
        v.remove_layer("a", "b")
        assert told(v, "a") == "a  2.00"
        assert "3.00 V" in told(v, "c", 1)
        v.set_heatmap("c")
        draw(v)
        assert "3.00 V" in told(v, "c", 1)


def test_the_pointed_row_has_its_name_value_scale_and_dot(labels):
    data = nap.TsdFrame(
        t=[0, 1, 2],
        d=[[1, 15, 100], [2, 12, 105], [3, 30, 110]],
        columns=["a", "b", "c"],
        metadata={"rank": [2, 1, 0]},
    )
    with open_viewer({"raw": data}, center=1, span=2) as v:
        v.set_columns("raw", ["a", "c"])
        v.sort_by("raw", "rank")
        v.set_scale("raw", "independent")
        point(v, 640, 796)  # on the bar
        rect = v.panels[0].subplot.viewport.rect
        before, reads = np.asarray(v.figure.canvas.draw()).copy(), log_reads(v)
        labels.clear()
        v.figure.canvas.draw()
        assert told(v, "raw") == "raw" and not labels
        for row, column, line in (
            (0, "c", "raw  c  105.00"),
            (1, "a", "raw  a  2.00"),
        ):
            labels.clear()
            assert told(v, "raw", 1, row) == line
            names = [(text, y) for text, x, y in labels if x < 20]
            y = 28 + (rect[3] - 32) * (row + 0.5) / 2  # the rows begin below the name
            assert (column, y) in names
            texts = [args[2] for name, args in overlaid(v) if name == "add_text"]
            assert not any("a.u." in text for text in texts)  # an unknown unit is left out
            x, y = place(v, "raw", 1, y / rect[3])  # each lies in the middle of its row
            dot = np.asarray(v.figure.canvas.draw())[round(y), round(x) + 2, :3]
            assert dot.tolist() == rgb(v.palette.bright)
        point(v, 640, 796)
        np.testing.assert_array_equal(before, v.figure.canvas.draw())
        assert v.panels[0].subplot.viewport.rect == rect and not reads


def test_a_column_of_small_values_beside_large_ones_keeps_its_decimals():
    t = np.arange(0, 10, 0.1)
    columns = {"x": 100 * t, "y": 90 * t, "likelihood": t / 10}
    pose = nap.TsdFrame(t=t, d=np.column_stack([*columns.values()]), columns=[*columns])
    with open_viewer({"pose": pose}, center=5, span=10) as v:
        for look in ("shared", "independent", "image"):
            if look == "image":
                v.set_heatmap("pose")
            else:
                v.set_scale("pose", look)
            draw(v)
            for row, text in enumerate(("x  500", "y  450", "likelihood  0.500")):
                assert told(v, "pose", 5, row).endswith(text)


def test_row_names_leave_room_for_each_other_and_for_the_name_of_the_view(labels):
    units = {i: nap.Ts([i / 4]) for i in range(12)}
    support = nap.IntervalSet(0, 3)
    group = nap.TsGroup(units, support, metadata={"depth": np.arange(12.0)})
    with open_viewer({"units": group}, center=1, span=3, guides=True) as v:
        canvas, view = v.figure.canvas, v.views["units"]

        def names(height):
            canvas.set_logical_size(640, height)
            draw(v)
            labels.clear()
            canvas.draw()
            return {text: y for text, x, y in labels if x < 20}

        v._select(view, 5)
        shown = names(170)  # rows of 12 px
        assert "5" in shown and np.diff(sorted(shown.values())).min() >= 13
        assert min(shown.values()) >= 32
        assert not names(66)  # only the name of the view has room
        v._select()
        v.sort_by("units", "depth", scale=True)
        assert not names(400)  # the axis has the values
        point(v, *place(v, "units", 1, view.row_center(4)))
        assert names(400).keys() == {"7"}  # the deepest is on top


def test_isolating_one_channel_switches_to_numeric_y_ticks(labels):
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[0, 90], [1, 100], [2, 110]], columns=["x", "y"])
    with open_viewer({"coords": frame}, center=1, span=2, guides=True) as v:
        v.set_scale("coords", "independent")
        draw(v)
        rect = v.panels[0].subplot.viewport.rect
        assert {s for s, x, _ in labels if x < 20} == {"x", "y"}
        labels.clear()
        v.set_columns("coords", ["y"])
        draw(v)
        assert any(s == "100" and y == pytest.approx(rect[3] / 2 + 12) for s, _, y in labels)
        labels.clear()
        v.set_columns("coords")
        draw(v)
        assert {s for s, x, _ in labels if x < 20} == {"x", "y"}
        assert v.panels[0].subplot.viewport.rect == rect


def test_values_stand_at_the_right_edge_and_names_at_the_left_in_every_mode(labels):
    t = np.arange(0, 10, 0.1)
    depth = [100, 300, 500, 700, 900]
    units = nap.TsGroup({i: nap.Ts(t) for i in range(5)}, metadata={"depth": depth})
    power = nap.TsdFrame(t, np.ones((len(t), 9)), columns=np.arange(10.0, 100, 10))
    objects = {"speed": nap.Tsd(t, t), "units": units, "power": power}
    with open_viewer(objects, center=5, span=8) as v:
        v.sort_by("units", "depth", scale=True)
        v.set_heatmap("power", scale=True)
        width = v.views["units"].subplot.viewport.rect[2]

        def ticks():
            """The labels in the plots of the two scales, by the edge that they stand at."""
            draw(v)
            labels.clear()
            v.figure.canvas.draw()
            top = v.views["units"].subplot.viewport.rect[1]
            below = [(text, x) for text, x, y in labels if y > top]
            assert all(x < 20 or x > width - 20 for _, x in below)
            return [{text for text, x in below if (x > width / 2) == right} for right in (0, 1)]

        v.guides = True
        names, values = ticks()
        assert not names and {"200", "800", "20", "80"} <= values
        v.guides = True
        assert ticks() == [names, values]
        point(v, *place(v, "units", 1, v.views["units"].row_center(1)))
        assert ticks() == [{"3"}, values]  # the unit under the pointer
        first = [x for _, x, y in labels if y < v.views["units"].subplot.viewport.rect[1]]
        assert len(first) > 1 and min(first) > width - 20


def test_the_name_of_a_view_fits_a_thin_row_and_appears_once(labels):
    data = {f"row {i}": nap.Ts(t=[0, 1, 2]) for i in range(10)}
    with open_viewer(data, center=1, span=2, guides=True) as v:
        draw(v)
        assert not {text for text, _, _ in labels} & data.keys()
        v.figure.canvas.set_logical_size(600, 200)
        draw(v)
        panel = v.panels[4]
        _, top, _, height = panel.subplot.viewport.rect
        assert height < 20
        drag(v, top + height / 2, 25)  # a click on the name
        assert v.controls.inspector.view is panel


def test_no_value_is_told_in_a_gap_or_where_one_is_missing():
    support = nap.IntervalSet([0, 3], [1, 4])
    t = [0, 1, 3, 4]
    objects = {
        "slope": nap.Tsd(t=t, d=[0, 10, 1, 2], time_support=support),
        "flat": nap.Tsd(t=t, d=[6, 6, 6, np.nan], time_support=support),
    }
    with open_viewer(objects, center=2, span=4) as v:
        v.add_layer("slope", source="flat")
        v.hide("flat")
        draw(v)
        assert told(v, "slope", 0.1) == "slope  0.0  flat  6"
        assert told(v, "slope", 2) == "slope  flat"
        assert told(v, "slope", 3.95) == "slope  2.0  flat"


def test_the_pointer_finds_the_cell_of_an_image_and_the_spike_of_a_sparse_unit(labels):
    values = np.arange(9.0).reshape(3, 3)
    values[1, 0] = np.nan
    frame = nap.TsdFrame(t=[0, 1, 2], d=values, columns=list("abc"))
    events = nap.TsGroup(
        {4: nap.Ts(t=[0, 2]), 8: nap.Ts(t=[0.75, 0.75], time_support=nap.IntervalSet(0, 2))}
    )
    with open_viewer({"image": frame, "spikes": events}, center=1, span=2, guides=True) as v:
        v.set_heatmap("image", columns=["c", "a", "b"])
        draw(v)
        assert [s for s, _, _ in labels if s in frame.columns][-3:] == ["c", "a", "b"]
        assert "c  5" in told(v, "image", 1.04)
        assert told(v, "image", 1.04, 1).endswith("a")  # missing
        assert told(v, "spikes", 0.76, 1) == "spikes  8  rate 1 Hz"
        assert v.panels[1].hover_at(0.753, 0.75).snap == 0.75
        assert len(v.panels[1].primary.data.times) == 4


def test_one_tick_of_each_axis_has_its_unit(labels):
    t = np.arange(0, 10, 0.1)
    pose = nap.TsdFrame(t=t, d=np.column_stack((t, np.sin(t))), columns=["x", "y"])
    objects = {"raw": nap.Tsd(t=t, d=np.sin(t)), "pose": pose}
    units = {"raw": "mV", "pose": "cm"}
    with open_viewer(objects, center=5, span=8, units=units, guides=True) as v:
        v.set_state_space("pose", "x", "y")
        draw(v)
        labels.clear()
        v.figure.canvas.draw()
        told = [text.partition(" ")[2] for text, _, _ in labels]
        assert sorted(filter(None, told)) == ["cm", "cm", "mV"] and "" in told
        left, top, width, height = v.views["pose"].subplot.viewport.rect
        pose = [(text, x, y) for text, x, y in labels if x < left + width]
        # The one at the right and the one on top.
        below = [(x, text) for text, x, y in pose if y > top + height - 20]
        beside = [(y, text) for text, x, y in pose if y < top + height - 20]
        assert max(below)[1].endswith(" cm") and min(beside)[1].endswith(" cm")


def test_the_cursor_passes_behind_a_long_name():
    t = np.arange(100) / 10
    name = "a name that reaches beyond the middle of its plot " * 4
    with open_viewer({name: nap.Tsd(t=t, d=np.sin(t))}, center=5, span=8) as v:
        draw(v)
        _, y = map(round, overlays.corner(v.panels[0]))
        line = np.asarray(v.figure.canvas.draw())[:, v._pixels // 2, :3].astype(int)
        cursor = (abs(line - rgb(v.palette.bright)) < 20).all(axis=1)
        assert cursor[y + 40 : y + 100].all()
        assert cursor[y : y + 14].mean() < 0.3  # nothing but a letter of the name


def test_dense_stack_bar_follows_gain_without_a_gutter(labels, monkeypatch):
    stack = nap.TsdFrame(t=[0, 1, 2], d=np.tile([-10, 0, 10], (60, 1)).T)
    with open_viewer({"channels": stack}, center=1, span=2, guides=True) as v:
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
        assert dy == pytest.approx((rect[3] - 32) / 60)
        assert distance / pixels == pytest.approx(22 / dy)
        panel.set_gain(2)
        draw(v)
        assert calls[-1][1] / calls[-1][2] == pytest.approx(11 / dy)
        assert rect == v.panels[0].subplot.viewport.rect


@pytest.mark.parametrize("start", [1, 5_248_321])
def test_path_axes_follow_the_spatial_camera(labels, start):
    data = nap.TsdFrame(t=[0, 1, 2], d=start + np.array([[0, 0], [1, 1], [2, 3]]))
    with open_viewer({"xy": data}, center=1, span=2, guides=True) as v:
        v.set_state_space("xy", 0, 1)
        draw(v)
        area = v.panels[0].subplot
        area.camera.local.x += 2
        point(v, 100, 100)
        labels.clear()
        v.figure.canvas.draw()
        h = area.viewport.rect[3]
        bottom = [(s, x) for s, x, y in labels if y > h - 20]
        assert bottom
        ends = v.panels[0].state.graphic.data.value[[0, 2], 0]
        first, last = (area.map_world_to_screen((x, 0, 0))[0] for x in ends)
        for text, x in bottom:
            assert x == pytest.approx(first + (last - first) * (float(text) - start) / 2)


def test_one_plate_holds_the_whole_name_line_in_its_colors(labels):
    t = np.arange(501) / 100
    objects = {
        "units": nap.TsGroup(
            {i: nap.Ts(np.arange(1.0, 5)) for i in (4, 7)}, metadata={"d": [1, 9]}
        ),
        "speed": nap.Tsd(t=t, d=np.linspace(-9, 100, len(t))),
        "laps": nap.IntervalSet([1], [4]),
    }
    with open_viewer(objects, center=2.5, span=5, units={"speed": "cm/s"}) as v:
        v.set_color("units", by="d")
        v.add_layer("units", source="speed")
        view = v.views["units"]

        def line():
            """The plate of the name line, the words on it and whether the key of the colors is."""
            draw(v)
            left, top, width, _ = view.subplot.viewport.rect
            calls = [q for q in overlaid(v) if q[1] and q[0] in ("add_text", "add_rect_filled")]
            near = [
                (name, args)
                for name, args in calls
                if top <= args[0][1] < top + 27 and left <= args[0][0] < left + width
            ]
            plates = [a[:2] for name, a in near if name == "add_rect_filled" and a[-1] == 3]
            texts = {a[2]: a for name, a in near if name == "add_text"}
            assert len(plates) == 1
            keys = sum(name == "add_rect_filled" and a[1][0] - a[0][0] == 5 for name, a in near)
            return plates[0], texts, keys

        ((x0, y0), (x1, y1)), words, keys = line()
        assert (x0 - view.subplot.viewport.rect[0], y1 - y0) == (4, 20) and keys == 10
        assert list(words) == ["units", "speed"]  # no value without a pointer
        assert words["speed"][1] == u32(view.layers["speed"].color)
        assert words["speed"][0][0] < x1
        # The colors of the rows say nothing more about the one row that is told.
        point(v, *place(v, "units", 3, view.row_center(1)))
        _, words, keys = line()
        assert {"7", "rate", "d", "speed"} <= set(words) and not keys
        # A longer number moves neither the plate nor what follows it.
        widths = set()
        for t in 0.5, 2.6, 4.9:
            point(v, *on_ruler(v, "units", t))
            (low, high), words, _ = line()
            assert "cm/s" in words
            widths.add(round(high[0] - low[0], 3))
        assert len(widths) == 1


def test_an_interval_without_a_label_has_its_number_in_the_ink_of_the_line():
    laps = nap.IntervalSet([0, 4, 7], [3, 6, 7.1])
    with open_viewer({"laps": laps}, center=5, span=10) as v:
        drag(v, *place(v, "laps", 5)[::-1])
        point(v, 640, 796)
        draw(v)
        texts = {args[2]: args[1] for name, args in overlaid(v) if name == "add_text"}
        assert (texts["0"], "2" in texts) == (u32(v.palette.text), False)
        assert v.views["laps"].picked == 1 and "named" not in v.code()
        v.group_intervals("laps", named=False)
        draw(v)
        assert "0" not in {args[2] for name, args in overlaid(v) if name == "add_text"}
        assert 'group_intervals("laps", named=False)' in v.code()


def test_a_negative_number_has_a_true_minus_only_where_it_is_drawn():
    signal = nap.TsdFrame(t=[0, 1, 2], d=np.full((3, 2), -3.5), columns=["A-1", "-7"])
    with open_viewer({"signal": signal}, center=1, span=2) as v:
        for row, name in enumerate(("A-1", "\u22127")):
            v._select(v.views["signal"], row)
            point(v, *place(v, "signal", 1, v.views["signal"].row_center(row)))
            texts = [args[-1] for call, args in overlaid(v) if call == "add_text"]
            assert name in texts and "\u22123.5" in texts
        assert "'-7'" in v.code(selection=True).replace('"', "'")


def test_a_scale_is_in_sight_without_guides_or_a_pointer():
    t = np.arange(0, 20, 0.01)
    wave = np.sin(9 * t)
    objects = {
        "trace": nap.Tsd(t, 3 * wave),
        "stack": nap.TsdFrame(t=t, d=np.outer(wave, [1, 2, 3])),
        "image": viz.Image(nap.TsdFrame(t=t, d=np.outer(wave, [1, 2, 3]))),
    }
    with open_viewer(objects, center=5, span=4, units=dict.fromkeys(objects, "mV")) as v:
        draw(v)
        point(v, 600, 799)  # on the bar
        bars = [args[2] for name, args in overlaid(v) if name == "add_text" and "mV" in args[2]]
        assert len(bars) >= 2 and set(bars) >= {"2 mV"}
        assert told(v, "image") == "image  -3.00 3.00 mV"


def test_marks_along_the_edges_tell_where_a_line_leaves_the_plot():
    t = np.arange(0, 20, 0.001)
    d = np.sin(9 * t)
    d[(t > 12) & (t < 12.5)] = 50
    d[(t > 14) & (t < 14.5)] = -50
    with open_viewer({"lfp": nap.Tsd(t, d)}, center=5, span=4) as v:
        draw(v)
        v.refit("lfp")
        left, top, width, height = v.views["lfp"].subplot.viewport.rect

        def marks():
            """The edge and the session times of each mark."""
            found = []
            for name, args in overlaid(v):
                if name == "add_rect_filled" and args[1][1] - args[0][1] == OUT:
                    (x0, y), (x1, _) = args[:2]
                    edge = {top: "top", top + height - OUT: "bottom"}.get(y)
                    times = (np.array([x0, x1]) - left) / width * v.span + v.center - v.span / 2
                    found.append((edge, *times.round(1).tolist()))
            return [mark for mark in found if mark[0]]

        assert not marks()
        for center in 13, 13.5:
            v.seek(center, 4)
            draw(v)
            assert marks() == [("top", 12.0, 12.5), ("bottom", 14.0, 14.5)]
        v.set_scale("lfp", limits=(-60, 60))
        assert not marks()


def test_the_values_of_a_trace_are_bright_while_its_range_is_not_that_of_the_session():
    t = np.arange(0, 20, 0.01)
    with open_viewer({"trace": nap.Tsd(t, t * np.sin(9 * t))}, center=5, span=4) as v:

        def inks():
            """The colors of the scale bar, or of the values at the right edge."""
            draw(v)
            left, _, width, _ = v.views["trace"].subplot.viewport.rect
            words = [args for name, args in overlaid(v) if name == "add_text"]
            return {args[1] for args in words if args[0][0] > left + width - 80}

        quiet, bright = {u32(v.palette.text)}, {u32(v.palette.bright)}
        changes = (
            lambda: v.refit("trace"),
            lambda: v.set_scale("trace", gain=2),
            lambda: v.set_scale("trace", limits=(-5, 5)),
        )
        for guides in False, True:
            v.guides = guides
            for change in changes:
                assert inks() == quiet
                change()
                assert inks() == bright
                v.reset()
