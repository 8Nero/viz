"""The selection and the look of a figure as Python, which has to run."""

import sys
from types import SimpleNamespace

import numpy as np
import pynapple as nap
import pytest
from cmap import Colormap
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    corner_menu,
    draw,
    inspect,
    menu,
    open_viewer,
    raster,
    strike,
    write,
)

pytestmark = pytest.mark.usefixtures("offscreen")
ODD = 'LFP "A" + b:2\\'
T = np.arange(0, 60, 0.01)


def session():
    wave = np.sin(T[:, None] * np.arange(1, 9)) + 0.1 * np.arange(8)
    noise = np.random.default_rng(0)
    laps = nap.IntervalSet(
        [1, 5, 12, 20, 30], [3, 9, 15, 24, 45], metadata={"side": ["L", "R", "L", "R", 'o"dd']}
    )
    spikes = {3 * i: nap.Ts(np.sort(noise.uniform(0, 60, 80 + 30 * i))) for i in range(6)}
    fields = {"region": ["CA1", "CA3"] * 3, "peak_contact": np.arange(0, 60, 10)}
    shares = noise.dirichlet([1, 1, 1], size=600)
    return {
        ODD: nap.TsdFrame(T, wave.astype("f4"), columns=np.arange(8) * 10),
        "units": nap.TsGroup(spikes, metadata=fields),
        "position": nap.TsdFrame(T, np.c_[np.cos(T), np.sin(T)], columns=["x", "y"]),
        "speed": nap.Tsd(T, 20 * abs(np.sin(T))),
        3: nap.Tsd(T, np.cos(T)),
        "laps": laps,
        "sleep": nap.IntervalSet([2, 30], [4, 50]),
        "state": nap.TsdFrame(T[::10], shares, columns=["left", "right", "rest"]),
        "twins": nap.TsdFrame(T, wave[:, :3], columns=["a", "a", "b"]),
        "licks": nap.Ts(np.arange(0.5, 50, 3)),
        ("eye", 2): nap.Tsd(T, np.sin(T)),
        ("ear",): nap.Tsd(T, np.sin(T)),
    }


def probes():
    probe = viz.Probe("probe", tuple(range(0, 80, 10)), [(0, 20 * i) for i in range(8)])
    return {ODD: probe, "units": probe}


def styled(v, given):
    """Change something of every kind."""
    v.theme = "light"
    v.show_guides("units")
    v.group_intervals("laps", "side", separate=True, named=False)
    v.set_category_visible("laps", 'o"dd', False)
    v.show_lengths("laps", 2.5)
    v.shade("sleep")
    v.select_contacts("probe", [0, 10, 20, 30], step=2, targets="units")
    v.set_heatmap(ODD, statistic="rms")
    v.set_columns(ODD, [70, 0, 10])
    v.set_color(ODD, cmap=["navy", "white", "gold"], limits=(0, 0.8))
    v.set_state_space("position", "y", "x", trail=2, reference=given["laps"])
    v.set_color("position", by="speed", cmap="magma", limits=(1, 15))
    v.sort_by("units", "rate", scale=True)
    v.set_color("units", {"CA1": "tomato"}, by="region")
    v.set_color("units", {6: "#123456"})
    v.set_marks("units", height=1.5, opacity=0.5)
    v.show_fields("units", "rate", "region")
    v.set_scale("speed", limits=(-5, 30))
    v.set_scale("twins", "independent", gain=1.7)
    v.set_color("speed", "red")
    v.set_traces("state")
    v.set_color("state", {"left": "pink"})
    v.set_color("laps", {"L": "gold"})
    rows = ["laps:60 + sleep", 2, "speed + 3"], 1.5, ["units + laps", "twins", "state"]
    v.set_layout([("position", ODD), rows])
    v.set_layer_visible("units", "laps", False)


def arranged(v, given):
    """The default arrangement stays, with other looks, a view less and one on top."""
    v.set_state_space("position", "x", "y", equal_aspect=False, follow=True)
    v.set_heatmap(ODD, scale=True)
    v.filter_rows(ODD, "y_um", low=40)
    v.sort_by("units", "region", descending=True)
    v.add_layer("speed", source=3)
    v.add_layer("units", source="sleep")
    v.hide("licks")
    v.group_intervals("laps")
    v.shade("laps", False)
    v.set_color("laps", by="length", cmap="viridis_r")
    v.set_columns("units", [0, 3, 6, 12])
    v.filter_rows("units", "region", labels=["CA1"])
    v.filter_rows("units", "rate", low=2, high=3.5)
    v.set_color("units", cmap="tab10")
    v.set_scale("speed", locked=True)
    v.set_marks("speed", shape="steps", width=2)
    v.maximize("units")


def resting(v, given):
    """Some of what was chosen has no effect at the moment, or needs another order."""
    v.set_heatmap(ODD, scale=True)
    v.add_layer(ODD, source="speed")
    v.set_heatmap(ODD, scale=False)  # the line waits for the scale
    v.add_layer("speed", source="laps")
    v.add_layer("speed", source="sleep")
    v.select_interval("speed", "sleep")
    v.set_layer_visible("speed", "sleep", False)
    v.set_areas("state")
    v.show_fields("state", "in view")
    v.set_heatmap("state")  # which has no mean in view to tell
    v.set_columns("units", [6, 0, 3, 9, 12, 15])  # still follows the probe
    v.sort_by("units", None)


def bare(v, given):
    """Nothing has changed."""


def run(text, viewer, given):
    exec(text, {"viewer": viewer, "session": given, "nap": nap})  # noqa: S102


@pytest.mark.parametrize("change", [styled, arranged, resting, bare])
def test_the_code_of_a_look_brings_the_same_picture_back(change):
    given, links = session(), probes()
    with (
        open_viewer(given, probes=links, center=8) as one,
        open_viewer(given, probes=links, center=8) as other,
    ):
        draw(one)
        draw(other)
        change(one, given)
        draw(one)
        text = one.code()
        assert bool(text) == (change is not bare) and "#" not in text.replace('"#', "")
        run(text, other, given)
        draw(other)
        assert other.code() == text
        assert other.placed.views == one.placed.views
        for name, view in one.views.items():
            twin = other.views[name]
            assert view.marks == twin.marks
            if view in one.panels:
                assert (
                    view.filters.chosen == twin.filters.chosen
                    and view.unfiltered == twin.unfiltered
                )
                assert view.columns == twin.columns and np.array_equal(view.order, twin.order)
        draw(one)
        pictures = (np.asarray(v.figure.canvas.draw()).astype(int) for v in (one, other))
        assert abs(np.subtract(*pictures)).max() <= 2


def _text_after_a_scale(v):
    """The inspector keeps the wish for a scale while the rows follow a text."""
    panel = v.views["units"]
    v.sort_by("units", "peak_contact", scale=True)
    panel.sort_by("region", panel.descending, panel.scaled)
    assert panel.scaled and panel.axis is None


def _uneven_after_a_scale(v):
    v.set_heatmap("uneven", columns=[1, 2, 3], scale=True)
    v.set_columns("uneven")
    assert v.views["uneven"].axis is None


def _line_without_room(v):
    """A line that was hidden over an image waits until the image has a scale again."""
    v.set_heatmap("power", scale=True)
    v.add_layer("power", source="speed")
    v.set_layer_visible("power", "speed", False)
    v.set_heatmap("power", scale=False)
    assert "speed" in v.views["power"].layers


def _hidden_line(v):
    v.set_heatmap("power", scale=True)
    v.add_layer("power", source="speed")
    v.set_layer_visible("power", "speed", False)


@pytest.mark.parametrize(
    "change", [_text_after_a_scale, _uneven_after_a_scale, _line_without_room, _hidden_line]
)
def test_the_code_leaves_out_what_a_look_only_remembers(change):
    wave = np.sin(T[:, None] * np.arange(1, 5))
    given = {
        "units": session()["units"],
        "uneven": nap.TsdFrame(T, wave, columns=[1, 2, 3, 50]),
        "power": nap.TsdFrame(T, wave, columns=[10, 20, 30, 40]),
        "speed": nap.Tsd(T, np.cos(T)),
    }
    with open_viewer(given, center=8) as one, open_viewer(given, center=8) as other:
        draw(one)
        draw(other)
        change(one)
        draw(one)
        run(one.code(), other, given)
        draw(other)
        assert other.code() == one.code()
        for name, view in one.views.items():
            assert np.array_equal(view.order, other.views[name].order)
            layers = [
                {q.name: q.visible for q in v.views[name].time_layers} for v in (one, other)
            ]
            assert layers[0] == layers[1]
        draw(one)
        pictures = (np.asarray(v.figure.canvas.draw()).astype(int) for v in (one, other))
        assert abs(np.subtract(*pictures)).max() <= 2


@pytest.mark.parametrize(
    "by, choice, cmap",
    [
        ("depth", {"limits": (100, 500)}, "tab10"),
        ("layer", {"color": {2: "tomato"}}, "viridis"),
    ],
)
def test_the_code_leaves_out_what_waits_for_another_map(widgets, by, choice, cmap):
    given = {"units": raster(layer=[1, 2, 3] * 2)}
    with open_viewer(given) as one, open_viewer(given) as other:
        one.set_color("units", by=by, **choice)
        inspect(one, widgets, "units")
        menu(one, widgets, "color")
        write(one, cmap)
        strike(one, "Enter")
        run(one.code(), other, given)
        paint, twin = (v.views["units"].paint for v in (one, other))
        assert paint.map.name == cmap
        np.testing.assert_array_equal(twin.table, paint.table)


def test_a_comment_tells_what_no_call_can_say():
    with open_viewer(session()) as v:
        draw(v)
        v._select_columns(v.views["twins"], (0, 2))
        v.set_color("speed", by="value", cmap={0: "navy", 0.2: "white", 1: "gold"})
        v.set_scale(ODD, "independent")
        v.refit(ODD)
        text = v.code()
        assert '# Several columns of twins are called "a"' in text
        assert '# The color map of "speed" is your own' in text
        assert text.count("#") == 3
        rows = v.views[ODD].scale
        before = [(q.center, q.span) for q in map(rows.row, range(len(v.views[ODD].labels)))]
        v.reset()
        run(text, v, {})
        draw(v)
        rows = v.views[ODD].scale
        after = [(q.center, q.span) for q in map(rows.row, range(len(v.views[ODD].labels)))]
        assert after == before and rows.locked


def test_single_colors_become_a_list_only_where_it_means_the_same():
    steps = Colormap(["navy", "orange", "teal"], interpolation="nearest")
    with open_viewer({"units": raster(layer=[1, 2, 3] * 2)}) as v:
        v.set_color("units", by="layer", cmap=steps)
        colors = '["#000080", "#ffa500", "#008080"]'
        assert v.code() == f'viewer.set_color("units", by="layer", cmap={colors})'
        v.set_color("units", by="depth", cmap=steps)  # a list would be a gradient here
        call, comment = v.code().splitlines()
        assert call == 'viewer.set_color("units", by="depth")'
        assert comment.startswith('# The color map of "units" is your own')


def test_the_code_of_a_path_also_runs_on_its_own_viewer():
    given = {"pose": nap.TsdFrame(T, np.column_stack((T, T, T)), columns=["x", "y", "z"])}
    with open_viewer(given) as v:
        v.set_columns("pose", ["x", "y"])  # which a path does not show
        v.set_state_space("pose", "x", "y")
        text = v.code()
        run(text, v, given)
        assert v.code() == text == 'viewer.set_state_space("pose", "x", "y")'


def test_lines_on_top_keep_their_colors_in_the_code():
    given = dict.fromkeys("abcd", nap.Tsd(T, T)) | {"laps": nap.IntervalSet(1, 3)}
    with open_viewer(given) as one, open_viewer(given) as other:
        for name in "bcd":
            one.add_layer("a", source=name)
        one.remove_layer("a", "b")
        one.add_layer("a", source="laps")
        one.add_layer("a", source="b")  # takes the color back that is free again
        run(one.code(), other, given)
        colors, twins = (
            {name: line.color for name, line in v.views["a"].layers.items() if name != "laps"}
            for v in (one, other)
        )
        assert colors == twins and len(set(colors.values())) == 4


def test_a_view_named_like_two_others_does_not_mix_up_the_code():
    given = {name: nap.Tsd(T, T) for name in ("a", "b", "a + b")}
    with open_viewer(given) as one, open_viewer(given) as other:
        one.set_layout(["a", "a + b"])
        one.add_layer("a", source="b")
        run(one.code(), other, given)
        assert other.layout.shown == one.layout.shown == ["a", "a + b"]
        assert list(other.views["a"].layers) == list(one.views["a"].layers) == ["a", "b"]


def test_the_code_also_hides_every_row():
    given, links = session(), probes()
    with open_viewer(given, probes=links) as v:
        v.select_contacts("probe", [70])  # without a unit on it
        v.select_contacts("probe", [70], targets=[ODD])
        code = v.code()
        assert 'viewer.set_columns("units", [])' in code
        v.set_columns("units")
        run(code, v, given)
        assert v.views["units"].columns == ()


def test_the_input_that_a_probe_shows_is_in_the_code():
    given, links = session(), probes()
    with open_viewer(given, probes=links) as v:
        v.set_probe("probe", shows="units")
        v.set_color("probe", {70: "red"})
        code, table = v.code(), v.views["probe"].paint.table
        assert 'viewer.set_probe("probe", shows="units")' in code
        v.set_color("probe")
        v.set_probe("probe")
        run(code, v, given)
        np.testing.assert_array_equal(v.views["probe"].paint.table, table)


def test_a_layout_finds_names_with_spaces_around_them():
    given = {" x": nap.Tsd(T, T), "y ": nap.Tsd(T, T)}
    with open_viewer(given) as v:
        v.set_layout([("y ", " x")])
        text, places = v.code(), v.placed.views
        v.set_layout()
        run(text, v, given)
        assert v.placed.views == places


def test_the_code_of_a_selection_is_the_data_that_was_selected():
    given, links = session(), probes()
    with open_viewer(given, probes=links, center=8, span=4) as v:
        draw(v)

        def selected():
            return eval(v.code(selection=True), {"viewer": v, "session": given, "nap": nap})

        def is_same(found, wanted):
            return type(found) is type(wanted) and np.array_equal(found.t, wanted.t)

        selected()
        assert v.time == 8 and v.span == 4
        v._select(v.views["units"], 2)
        assert is_same(selected(), given["units"][6])
        v._select(v.views[ODD], 7)
        assert np.array_equal(selected().d, given[ODD].d[:, 7])
        v._select(v.views["twins"], 1)  # its label stands for two columns
        assert np.array_equal(selected().d, given["twins"].d[:, 1])
        v._select(v.views["laps"], 3)
        assert selected().values.tolist() == [[20, 24]]
        for name, wanted in ("('eye', 2)", ("eye", 2)), ("('ear',)", ("ear",)):
            source = viz.code.source(v, v.views[name])
            assert eval(source, {"session": given}) is given[wanted]
        v._select(v.views["licks"], 3)
        assert selected().t.tolist() == [9.5]
        v._select(v.views["probe"], 6)  # a contact stands for the first row on it
        assert np.array_equal(selected().d, given[ODD].d[:, 6])
        v.range = 3.25, 4.5
        assert selected().values.tolist() == [[3.25, 4.5]]


def test_a_copied_seek_keeps_the_frame(rgb_camera):
    session = {"cam": viz.Video(rgb_camera[0], np.arange(3) / 30)}
    with open_viewer(session) as v:
        for index, time in enumerate(session["cam"].t):
            v.seek(time, 0.1)
            text = v.code(selection=True)
            v.seek(0, 1)
            eval(text, {"viewer": v})
            draw(v)
            assert v.time == time and v.frame_indices["cam"] == index


def test_a_copied_range_is_exact():
    with open_viewer({"x": nap.Tsd(T, T)}) as v:
        v.range = 1 / 3, 2 / 3
        copied = eval(v.code(selection=True), {"nap": nap})
        assert copied.values.tolist() == [[1 / 3, 2 / 3]]


def test_copying_reaches_the_clipboard_and_tells_what_it_took(widgets, monkeypatch):
    held = []
    with open_viewer(session()) as v:
        draw(v)
        controls = v.controls
        strike(v, "c", modifiers=("Meta",))
        assert "No clipboard here" in controls._told[0]

        # What a desktop window has, without a word to the clipboard of whoever runs this.
        fake = SimpleNamespace(
            set_clipboard_string=lambda window, text: held.append(text),
            get_clipboard_string=lambda window: held[-1].encode() if held else None,
        )
        monkeypatch.setitem(sys.modules, "glfw", fake)
        window = type("Canvas", (), {"__module__": "rendercanvas.glfw"})()
        from viz.interface.controls import glfw_clipboard

        imgui.set_current_context(controls._imgui)
        controls._clipboard = glfw_clipboard(window)
        v._select(v.views["units"], 2)
        strike(v, "c", modifiers=("Control",))
        assert held == ['session["units"][6]'] == [imgui.get_clipboard_text()]
        assert controls._told[0] == 'Copied session["units"][6]'
        corner_menu(v, widgets, v.views["speed"], "Copy as Python")
        assert held[-1] == 'session["speed"]'
        controls.copy_look()
        assert controls._told[0].startswith("Nothing to copy") and len(held) == 2
        v.set_marks("units", height=2)
        v.theme = "light"
        controls.copy_look()
        assert held[-1] == v.code() and controls._told[0] == "Copied 2 lines of Python"


def test_the_body_parts_of_a_video_have_code_too(rgb_camera):
    path, _ = rgb_camera
    pose = nap.TsdFrame([0, 1, 2], np.ones((3, 4)), columns=["nose_x", "nose_y", "a_x", "a_y"])
    given = {("cam", 1): viz.Video(path, t=[0, 1, 2], pose=pose)}
    with open_viewer(given, center=1, span=2) as v:
        draw(v)
        camera = v.views["('cam', 1)"]
        v._select(camera, 0)
        scope = {"viewer": v, "session": given}
        assert eval(v.code(selection=True), scope).columns.tolist() == ["nose_x", "nose_y"]
        v.show_pose(camera.name, links=False)
        v.set_color(camera.name, {"a": "gold"})
        v.set_marks(camera.name, brightness=1.4)
        text, rules = v.code(), dict(camera.rules)
        v.reset_style()
        v.show_pose(camera.name)
        assert not v.code() and camera.marks.brightness == 1
        run(text, v, given)
        assert camera.rules == rules and camera.marks.brightness == 1.4
        assert (camera.show_points, camera.show_connections) == (True, False)
