"""The lists and color fields over the plots: what they offer, preview and keep."""

import re

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    click,
    double_click,
    drag,
    draw,
    hover,
    inspect,
    leave,
    log_reads,
    menu,
    middle,
    open_viewer,
    point,
    raster,
    refresh,
    release,
    send,
    start_typing,
    strike,
    sweep,
    write,
)
from viz.data.adapters import StateReader
from viz.style.coloring import AUTOMATIC, EACH, ONE, TIME, VALUE
from viz.style.overlays import corner
from viz.style.theme import palette, rgba

pytestmark = pytest.mark.usefixtures("offscreen")

T = np.arange(12) / 6
LINE = re.compile(r"item\d+")
TOMATO = rgba(["#ff6347"])[0]


def trials(count=10):
    """As many labels as intervals, too many for a line each in the inspector."""
    start = np.arange(count) / 4
    names = [f"trial type {i}" for i in range(count)]
    fields = {"label": names, "arm": ["left", "right"] * (count // 2)}
    return nap.IntervalSet(start, start + 0.2, metadata=fields)


def shares(states, **metadata):
    """What a decoder gives: columns that add up to one."""
    values = np.random.default_rng(0).random((len(T), len(states)))
    values /= values.sum(axis=1, keepdims=True)
    return nap.TsdFrame(t=T, d=values, columns=states, metadata=metadata)


@pytest.fixture
def camera(movie):
    """A movie with the two body parts nose and tail."""
    names = ["nose_x", "nose_y", "tail_x", "tail_y"]
    pose = nap.TsdFrame(t=T, d=np.tile([3.0, 4, 10, 8], (len(T), 1)), columns=names)
    return viz.Video(movie(len(T))[0], T, pose=pose)


def ticks(panel):
    """The color of the ticks of each unit on screen, by its source position."""
    layer = panel.primary
    _, first = np.unique(-layer.data.xy[:, 1].astype(int), return_index=True)
    return layer.graphic.edge_colors.value[first]


def lines(widgets):
    """The lines of the open list that can be chosen, by name from top to bottom."""
    roles = {id(place): role for role, place in widgets.items() if LINE.fullmatch(role)}
    named = [(name, place) for name, place in widgets.items() if not LINE.fullmatch(name)]
    found = [(name, place) for name, place in named if id(place) in roles]
    return dict(sorted(found, key=lambda line: middle(line[1])[1]))


def color_key(panel):
    """Where the colors next to the name in the corner begin."""
    x, y = corner(panel)
    x += 1.1 * imgui.calc_text_size(panel.name).x + 14  # the name is bold and a little larger
    return (x, y + 3), (x + 16, y + 11)


def strip(viewer, line):
    """Both ends of the small preview at the right of a line, as rendered."""
    (_, top), (right, bottom) = line
    pixels = np.asarray(viewer.figure.canvas.draw())[round((top + bottom) / 2)]
    return pixels[[round(right) - 44, round(right) - 9], :3].astype(int)


def drag_limit(viewer, widgets, role, first, *rest):
    """Drag From or To, with places in pixels from its left edge."""
    (left, _), _ = widgets[role]
    _, y = middle(widgets[role])
    drag(viewer, y, *(left + x for x in (first, *rest)))
    draw(viewer)  # the search takes the keyboard back before the next press


# What a list offers.


def test_each_input_offers_what_can_color_it(widgets):
    rng = np.random.default_rng(0)
    objects = {
        "units": raster(session=["a"] * 6, waveform=list(rng.random((6, 4)))),
        "lfp": nap.TsdFrame(t=T, d=rng.random((12, 3)), metadata={"shank": [0.5, 1, 2]}),
        "states": shares(["n1", "n2", "run"], kind=["sleep", "sleep", "wake"]),
        "laps": nap.IntervalSet(
            [0, 1, 2],
            [0.5, 1.7, 2.9],
            metadata={"side": ["left", "right", "left"], "score": [0.2, 0.9, 0.5]},
        ),
        "pose": nap.TsdFrame(t=T, d=rng.random((12, 2)), columns=["x", "y"]),
        "speed": nap.Tsd(t=T, d=T),
        "licks": nap.Ts(t=T),
    }
    offered = {
        "units": [ONE, EACH, "region", "depth"],
        "lfp": [ONE, EACH, "shank"],
        "states": [EACH, "kind"],
        "laps": [ONE, "length", "side", "score"],
        "pose": [ONE, TIME, "speed"],
        "speed": [ONE, VALUE],
    }
    with open_viewer(objects, center=1, span=2) as v:
        v.set_state_space("pose", "x", "y")
        for name, sources in offered.items():
            inspect(v, widgets, name)
            menu(v, widgets, "source")
            found = []
            for line in lines(widgets).values():
                hover(v, line)
                found.append(v.views[name].paint.by)
            assert found == sources
            strike(v, "Escape")
        inspect(v, widgets, "licks")
        assert "color" in widgets and "source" not in widgets


def test_ids_say_nothing_as_colors(widgets):
    ids = [31, 7, 12, 90, 4, 55]
    with open_viewer({"units": raster(cluster_id=ids)}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        menu(v, widgets, "source")
        found = lines(widgets)
        assert "depth" in found and "cluster_id" not in found


def test_trials_of_one_length_do_not_offer_it(widgets):
    laps = nap.IntervalSet([0, 1, 2], [0.5, 1.5, 2.5], metadata={"score": [0.2, 0.9, 0.5]})
    with open_viewer({"laps": laps}, center=1, span=2) as v:
        inspect(v, widgets, "laps")
        menu(v, widgets, "source")
        found = lines(widgets)
        assert "score" in found and "length" not in found


@pytest.mark.filterwarnings("ignore:Metadata name .* contains a special character")
def test_a_search_needs_every_word_and_puts_an_exact_name_first(widgets):
    rng = np.random.default_rng(0)
    names = [f"mean_speed_during_block_{i}_of_the_session" for i in range(37)]
    fields = {name: rng.random(6) for name in (*names, "speed##1", "50% ###item0", "speed")}
    with open_viewer({"units": raster(**fields)}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")

        def found(text):
            menu(v, widgets, "source")
            write(v, text)
            refresh(v, widgets)
            shown = []
            for line in list(lines(widgets).values())[:3]:
                hover(v, line)
                shown.append(panel.paint.by)
            strike(v, "Escape")
            refresh(v, widgets)
            return shown

        assert found("session 36") == names[36:]
        assert found("speed") == ["speed", "speed##1", names[0]]
        assert found("% ##") == ["50% ###item0"]
        menu(v, widgets, "source")
        write(v, "speed##")
        strike(v, "Enter")
        assert panel.rules["rows"].by == "speed##1" and not v.controls.pickers.open


def test_nothing_happens_without_a_match(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="depth")
        rules = dict(panel.rules)
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        (left, top), (_, bottom) = widgets["item1"]
        write(v, "viridus")
        refresh(v, widgets)
        assert not lines(widgets) and panel.preview is None
        body = np.asarray(v.figure.canvas.draw())[int(top) - 20 : int(bottom), int(left) : 1200]
        assert len(np.unique(body.reshape(-1, body.shape[-1]), axis=0)) > 1  # it says so
        for key in ("ArrowDown", "ArrowUp", "Enter"):
            strike(v, key)
        assert v.controls.pickers.open and panel.preview is None and panel.rules == rules


# What the plots show meanwhile.


def test_a_color_list_previews_in_the_plot_until_a_click_keeps_it(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        reads, window, before = log_reads(v), v._window, ticks(panel)
        menu(v, widgets, "source")
        hover(v, widgets["region"])
        assert panel.paint.by == "region" and not panel.rules
        shown = ticks(panel)
        np.testing.assert_array_equal(shown, rgba(v.palette.labels[:2] * 3))
        strike(v, "Escape")
        assert v.controls.inspector.view is panel  # only the list has closed
        np.testing.assert_array_equal(ticks(panel), before)
        refresh(v, widgets)
        menu(v, widgets, "source", "region")
        assert panel.rules["rows"].by == "region" and not v.controls.pickers.open
        leave(v)  # the row that was below the list
        np.testing.assert_array_equal(ticks(panel), shown)
        menu(v, widgets, "color")
        write(v, "bright")
        assert panel.paint.map.name == "bright" and not panel.rules["rows"].maps
        strike(v, "Enter")
        assert panel.rules["rows"].maps == {"region": "bright"} and panel.preview is None
        assert not reads and v._window == window


def test_a_preview_ends_with_its_list(widgets):
    lfp = nap.TsdFrame(t=T, d=np.random.default_rng(0).random((12, 3)))
    with open_viewer({"lfp": lfp, "speed": nap.Tsd(t=T, d=T)}, center=1, span=2) as v:
        panel = v.views["lfp"]

        def look():
            inspect(v, widgets, "lfp")
            reads = log_reads(v)
            menu(v, widgets, "source")
            hover(v, widgets["item1"])
            assert panel.paint.by == EACH and v.controls.pickers.open and not reads

        def over():
            draw(v)
            by = VALUE if panel.look == "image" else ONE
            return (
                not v.controls.pickers.open and panel.preview is None and panel.paint.by == by
            )

        window = v._window
        for key in ("Escape", "Tab"):
            look()
            strike(v, key)
            assert over()
        look()
        drag(v, 300, 600)  # a click beside the list
        assert over() and v._window.center == window.center and v.selected is None
        look()
        v.inspect("speed")
        assert over()
        look()
        v.set_heatmap("lfp")
        assert over()
        v.set_traces("lfp")
        look()
        v.hide("lfp")
        assert over() and not panel.rules


def test_a_path_reads_nothing_to_show_the_colors_of_time(widgets, monkeypatch):
    pose = nap.TsdFrame(t=T, d=np.column_stack((T, T**2)), columns=["x", "y"])
    with open_viewer({"pose": pose}, center=1, span=2) as v:
        v.set_state_space("pose", "x", "y")
        inspect(v, widgets, "pose")
        reads, read = [], StateReader.read
        monkeypatch.setattr(
            StateReader, "read", lambda self, at: (reads.append(at), read(self, at))[1]
        )
        menu(v, widgets, "source")
        hover(v, widgets["item1"])
        assert v.views["pose"].paint.by == TIME and not reads


def test_a_path_keeps_its_limits_while_a_list_points_at_another_trace(widgets):
    t = np.arange(100) / 10
    pose = nap.TsdFrame(t=t, d=np.column_stack((t, t**2)), columns=["x", "y"])
    objects = {"pose": pose, "speed": nap.Tsd(t=t, d=t), "height": nap.Tsd(t=t, d=-t)}
    with open_viewer(objects, center=2, span=2) as v:
        view = v.views["pose"]
        v.set_state_space("pose", "x", "y")
        v.set_color("pose", by="speed")
        draw(v)
        limits = view.paint.limits
        v.seek(8)
        inspect(v, widgets, "pose")
        menu(v, widgets, "source")
        hover(v, widgets["height"])
        draw(v)
        assert view.paint.by == "height" and view.paint.limits != limits
        strike(v, "Escape")
        draw(v)
        assert view.paint.by == "speed" and view.paint.limits == limits


def test_the_arrows_pass_over_headings_and_go_on_from_the_pointer(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel, window = v.panels[0], v._window
        v.set_color("units", by="depth")
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        found = lines(widgets)
        names, tops = list(found), [top for (_, top), _ in found.values()]
        i = int(np.argmax(np.diff(tops)))  # a heading takes the room of a line
        before, after = names[i : i + 2]
        (left, top), (right, bottom) = found[before]
        click(v, ((left, bottom), (right, 2 * bottom - top)))
        assert v.controls.pickers.open and not panel.rules["rows"].maps
        hover(v, found[before])
        assert panel.paint.map.name == before
        strike(v, "ArrowDown")
        assert panel.paint.map.name == after
        strike(v, "ArrowUp")
        assert panel.paint.map.name == before
        strike(v, "Enter")
        assert panel.rules["rows"].maps == {"depth": before}
        assert v.span == window.span  # the arrows zoom only without a list


def test_an_arrow_lights_one_line_at_once(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="depth", cmap=["navy", "gold"])  # so that no line is ticked
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        strike(v, "ArrowUp")
        shown = panel.preview
        draw(v)
        assert panel.preview == shown is not None


def test_enter_takes_a_line_only_while_it_is_lit(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]

        def lit(line):
            """Whether a line has another ground than the edge of the list beside it."""
            (left, top), (right, bottom) = line
            row = np.asarray(v.figure.canvas.draw())[round((top + bottom) / 2), :, :3]
            return not np.array_equal(row[round(left) + 2], row[round(right) + 2])

        inspect(v, widgets, "units")
        menu(v, widgets, "source")
        hover(v, widgets["region"])
        assert lit(widgets["region"])
        point(v, 300, 300)  # away from the list
        seen = lit(widgets["region"])
        strike(v, "Enter")
        assert (panel.paint.by == "region") == seen
        strike(v, "Escape")
        v.set_color("units", by="depth")
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        write(v, "magma")
        point(v, 303, 300)  # a hand that rests on the mouse
        refresh(v, widgets)
        seen = lit(widgets["magma"])
        strike(v, "Enter")
        assert (panel.paint.map.name == "magma") == seen


# Maps and their limits.


def test_enter_on_the_keypad_takes_a_line_too(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        menu(v, widgets, "source")
        hover(v, widgets["region"])
        strike(v, chr(335))  # as a window names it
        refresh(v, widgets)
        assert v.panels[0].rules["rows"].by == "region" and not v.controls.pickers.open


def test_the_first_maps_suit_what_the_colors_stand_for(widgets):
    turns, change = np.arange(6) * 1.1, np.linspace(-1, 1, 6)
    objects = {
        "units": raster(phase=turns, change=change),
        "heading": nap.Tsd(t=T, d=T * 3),
        "signal": nap.Tsd(t=T, d=T - 1),
    }
    with open_viewer(objects, center=1, span=2, units={"heading": "rad"}) as v:
        for name, by, kind in (
            ("units", "depth", "sequential"),
            ("units", "phase", "cyclic"),
            ("units", "change", "diverging"),
            ("units", "region", "labels"),
            ("heading", VALUE, "cyclic"),
            ("signal", VALUE, "diverging"),
        ):
            view = v.views[name]
            v.set_color(name, by=by)
            automatic = view.paint.map.name
            inspect(v, widgets, name)
            menu(v, widgets, "color")
            hover(v, next(iter(lines(widgets).values())))
            assert view.preview is not None and view.paint.map.kind == kind
            assert view.paint.map.name == automatic
            strike(v, "Escape")


def test_a_turned_map_stays_turned_until_it_is_turned_back(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        for cmap in (None, ["navy", "gold"]):
            v.set_color("units", by="depth", cmap=cmap)
            before = panel.paint.table
            inspect(v, widgets, "units")
            menu(v, widgets, "color", "reverse")
            assert v.controls.pickers.open
            np.testing.assert_allclose(panel.paint.table, before[::-1], atol=0.01)
            turned = panel.paint.table
            if cmap is None:
                menu(v, widgets, next(iter(lines(widgets))))  # the ticked line
            strike(v, "Escape")
            inspect(v, widgets, "units")
            menu(v, widgets, "source", "region", "source", "depth")
            np.testing.assert_array_equal(panel.paint.table, turned)
            menu(v, widgets, "color", "reverse")
            np.testing.assert_allclose(panel.paint.table, before, atol=0.01)
            menu(v, widgets, "auto")
            assert not panel.rules["rows"].maps
            strike(v, "Escape")


def test_a_turned_map_is_found_by_the_name_on_its_line(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        v.set_color("units", by="depth", cmap="magma_r")
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        assert "magma_r" in widgets
        write(v, "magma_r")
        refresh(v, widgets)
        assert "magma_r" in widgets
        strike(v, "Escape")
        v.set_color("units", by="depth", cmap="viridis")
        menu(v, widgets, "color")
        write(v, "viridis_r")  # the other direction of the map in use
        refresh(v, widgets)
        (left, top), (_, bottom) = lines(widgets)["viridis_r"]
        assert list(lines(widgets)) == ["viridis_r"]
        image = np.asarray(v.figure.canvas.draw())[round(top) + 2 : round(bottom) - 2]
        assert np.ptp(image[:, round(left) + 10 : round(left) + 22], axis=(0, 1)).max() == 0
        strike(v, "Enter")
        assert v.panels[0].paint.map.name == "viridis_r"


def test_reverse_and_the_limits_change_the_map_that_the_arrows_have_reached(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="depth")
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        write(v, "magma")
        assert panel.paint.map.name == "magma"
        menu(v, widgets, "reverse")
        assert panel.paint.map.name == "magma_r"
        drag_limit(v, widgets, "limit0", 10, 90)
        assert panel.paint.map.name == "magma_r" and panel.paint.limits == (250, 500)
        strike(v, "Enter")
        assert panel.paint.map.name == "magma_r" and panel.paint.limits == (250, 500)


def test_a_typed_limit_does_not_take_the_map_under_the_pointer(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        view = v.panels[0]
        v.set_color("units", by="depth", cmap="viridis")
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        other = widgets["magma"]
        start_typing(v, widgets, "limit0", "100")
        hover(v, other)
        assert view.paint.map.name == "viridis"
        strike(v, "Enter")
        draw(v)
        assert view.rules["rows"].maps == {"depth": "viridis"}
        assert view.paint.limits == (100, 500)


def test_the_maps_stay_in_place_while_one_of_them_shows_in_the_plot(widgets):
    signal = nap.TsdFrame(t=T, d=np.linspace(-1, 1, 36).reshape(12, 3))
    with open_viewer({"signal": signal}, center=1, span=2) as v:
        view = v.views["signal"]
        v.set_heatmap("signal")
        v.set_color("signal", cmap="twilight", limits=(0, 2))
        inspect(v, widgets, "signal")
        menu(v, widgets, "color")
        names = list(lines(widgets))
        other = names[names.index("twilight") + 1]
        place = widgets[other]
        hover(v, place)
        refresh(v, widgets)
        # It leaves out the limits, and values around zero suit other maps.
        assert view.paint.map.name == other and view.paint.limits != (0, 2)
        assert widgets[other] == place
        click(v, place)
        assert view.paint.map.name == other and not v.controls.pickers.open


def test_limits_follow_a_drag_until_a_double_click_frees_them(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="depth")
        inspect(v, widgets, "units")
        reads, window = log_reads(v), v._window
        menu(v, widgets, "color")
        assert panel.paint.limits == (0, 500)
        drag_limit(v, widgets, "limit0", 10, 90)  # 160 pixels are the whole range
        assert panel.paint.limits == (250, 500)
        table = panel.paint.table
        np.testing.assert_array_equal(table[3:], table[[-1] * 3])
        assert len(np.unique(table, axis=0)) == 4
        drag_limit(v, widgets, "limit0", 30, 600)  # past the other end
        assert panel.paint.limits == (250, 500)
        drag_limit(v, widgets, "limit1", 60, 40, -2000)  # out of the window as well
        assert panel.paint.limits == (250, 468.75) and v.controls.pickers.open
        double_click(v, widgets["limit1"])
        assert panel.paint.limits == (0, 500) and not panel.rules["rows"].limits
        assert not reads and v._window == window
        write(v, "twilight")
        strike(v, "Enter")
        refresh(v, widgets)
        menu(v, widgets, "color")
        assert "auto" in widgets and "limit0" in widgets  # a depth goes around at any number


def test_a_map_for_labels_drops_the_limits(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="depth", limits=(100, 400))
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        write(v, "tab10")
        assert panel.paint.map.name == "tab10" and panel.paint.limits is None
        strike(v, "Enter")
        v.theme = "light"
        draw(v)
        assert panel.paint.map.name == "tab10" and panel.preview is None


def test_the_color_of_a_label_waits_while_a_map_goes_by_numbers(widgets):
    with open_viewer({"units": raster(layer=[1, 2, 3] * 2)}, center=1, span=2) as v:
        panel = v.panels[0]

        def own_colors(name):
            """The units with the color of the label or their own, once this map is chosen."""
            menu(v, widgets, "color")
            write(v, name)
            strike(v, "Enter")
            return np.flatnonzero((panel.paint.table == TOMATO).all(axis=1)).tolist()

        v.set_color("units", {2: "tomato"}, by="layer")
        inspect(v, widgets, "units")
        assert own_colors("viridis") == []
        v.set_color("units", {30: "tomato"})  # a unit can have a color of its own on any map
        with pytest.raises(ValueError, match="number on a scale"):
            v.set_color("units", {2: "tomato"}, by="layer")
        assert own_colors("tab10") == [1, 3, 4]


def test_auto_makes_whole_numbers_labels_again_whatever_their_limits(widgets):
    with open_viewer({"units": raster(shank=[0, 1, 2] * 2)}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="shank", cmap="viridis", limits=(0, 1))
        inspect(v, widgets, "units")
        menu(v, widgets, "color", "auto")
        np.testing.assert_array_equal(panel.paint.table, rgba(v.palette.labels[:3] * 2))


def test_auto_leaves_the_limits_alone_even_while_a_cyclic_map_is_tried(widgets):
    with open_viewer({"units": raster(depth=np.arange(6) * 80)}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="depth", cmap="magma", limits=(100, 300))
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        write(v, "twilight")
        assert panel.paint.map.kind == "cyclic" and panel.paint.limits != (100, 300)
        click(v, widgets["auto"])
        draw(v)
        assert panel.paint.map.name == "viridis" and panel.paint.limits == (100, 300)


def test_an_angle_spans_one_turn_again_whatever_its_limits_were(widgets):
    with open_viewer({"units": raster(phase=np.arange(6) * 1.1)}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="phase")
        automatic = panel.paint.table
        v.set_color("units", by="phase", cmap="viridis", limits=(0, 3))
        inspect(v, widgets, "units")
        menu(v, widgets, "color", "auto")
        assert panel.paint.map.kind == "cyclic" and panel.paint.limits == (0, 2 * np.pi)
        np.testing.assert_array_equal(panel.paint.table, automatic)


# Colors of one's own.


def test_one_color_comes_from_a_swatch_the_field_a_name_or_a_code(widgets):
    with open_viewer({"licks": nap.Ts(t=T)}, center=1, span=2) as v:
        panel = v.panels[0]
        automatic = panel.paint.color
        inspect(v, widgets, "licks")
        reads, window = log_reads(v), v._window

        def kept():
            """The color of the rule and of every tick, once the field has closed."""
            refresh(v, widgets)
            color = panel.rules["rows"].color
            assert not v.controls.pickers.open and panel.preview is None
            drawn = panel.primary.graphic.edge_colors.value[: len(T)]
            np.testing.assert_array_equal(drawn, rgba([color or automatic] * len(T)))
            return color

        for role, expected in (
            ("swatch3", rgba([v.palette.labels[1]])[0]),
            ("shades", [0, 1, 1, 1]),  # pure colors lie halfway down, and cyan in the middle
        ):
            menu(v, widgets, "color")
            hover(v, widgets[role])
            shown = panel.paint.color
            np.testing.assert_allclose(rgba([shown])[0], expected, atol=0.02)
            assert panel.rules.get("rows") is None or panel.rules["rows"].color != shown
            click(v, widgets[role])
            assert kept() == shown
        for text, color in (
            ("tomato", "#ff6347"),
            ("12ab9f", "#12ab9f"),
            ("#c04da1", "#c04da1"),
        ):
            menu(v, widgets, "color")
            before = panel.paint.color
            write(v, text[:-1])
            strike(v, "Enter")  # not yet a color
            refresh(v, widgets)
            assert v.controls.pickers.open and panel.paint.color == before
            write(v, text[-1])
            assert panel.paint.color == color
            strike(v, "Enter")
            assert kept() == color
        menu(v, widgets, "color")
        hover(v, widgets["auto"])
        assert panel.paint.color == automatic
        click(v, widgets["auto"])
        assert kept() is None and not reads and v._window == window


def test_a_drag_over_the_colors_keeps_the_last_one_even_beside_them(widgets):
    with open_viewer({"licks": nap.Ts(t=T)}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "licks")
        menu(v, widgets, "color")
        (left, _), _ = widgets["shades"]
        x, y = middle(widgets["shades"])
        drag(v, y, x, x - 20, left - 30)
        np.testing.assert_allclose(rgba([panel.paint.color])[0], [1, 0, 0, 1], atol=0.02)


def test_escape_lets_go_of_the_colors_and_keeps_the_old_one(widgets):
    with open_viewer({"licks": nap.Ts(t=T)}, center=1, span=2) as v:
        view = v.panels[0]
        v.set_color("licks", "tomato")
        color, rules = view.paint.color, dict(view.rules)
        inspect(v, widgets, "licks")
        menu(v, widgets, "color")
        x, y = middle(widgets["shades"])
        sweep(v, (x, y), (x + 20, y))
        assert view.paint.color != color
        strike(v, "Escape")
        release(v, x + 20, y)
        assert view.rules == rules and v.controls.pickers.open
        strike(v, "Escape")
        draw(v)
        assert not v.controls.pickers.open and view.preview is None
        assert view.paint.color == color


def test_a_unit_keeps_its_own_color_whatever_else_changes(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        base = rgba([v.palette.event])[0]
        inspect(v, widgets, "units")
        hover(v, widgets["row2"])  # equal colors show only here
        menu(v, widgets, "swatch2")
        write(v, "tomato")
        strike(v, "Enter")
        by_hand = panel.rules["rows"]
        own = [base, base, TOMATO, base, base, base]
        leave(v)
        np.testing.assert_array_equal(ticks(panel), own)
        refresh(v, widgets)
        for left in ([base] * 5, own):  # hidden, then shown again
            hover(v, widgets["row2"])
            menu(v, widgets, "eye2")
            leave(v)
            np.testing.assert_array_equal(ticks(panel), left)
        v.sort_by("units", "depth")
        menu(v, widgets, "source", "region")
        first, second = rgba(v.palette.labels[:2])
        rows = [first, second, TOMATO, second, first, second]
        leave(v)
        np.testing.assert_array_equal(ticks(panel), rows)
        menu(v, widgets, "source", "item0")
        leave(v)
        np.testing.assert_array_equal(ticks(panel), own)
        menu(v, widgets, "swatch2", "auto")
        leave(v)
        np.testing.assert_array_equal(ticks(panel), [base] * 6)
        v.set_color("units")
        v.set_color("units", {20: "tomato"})
        assert panel.rules["rows"] == by_hand


def test_auto_below_the_sources_leaves_every_color_to_viz_again(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", {20: "tomato"})
        v.set_color("units", {"CA1": "gold"}, by="region", cmap="Set2")
        inspect(v, widgets, "units")
        menu(v, widgets, "source", "auto")
        assert panel.chosen == AUTOMATIC and "item0" not in widgets  # the list has closed
        leave(v)
        np.testing.assert_array_equal(ticks(panel), [rgba([v.palette.event])[0]] * 6)


def test_a_label_gets_its_own_color_back_with_its_field(widgets):
    metadata = {"side": ["left", "right", "left"], "arm": ["a", "b", "b"]}
    laps = nap.IntervalSet([0, 1, 2], [0.5, 1.7, 2.9], metadata=metadata)
    with open_viewer({"laps": laps, "licks": nap.Ts(t=T)}, center=1, span=2) as v:
        panel = v.views["laps"]
        inspect(v, widgets, "laps")
        menu(v, widgets, "label1")
        write(v, "tomato")
        strike(v, "Enter")
        by_hand = panel.rules["rows"]
        first, second = rgba(v.palette.labels[:2])
        np.testing.assert_array_equal(panel.paint.table, [first, TOMATO, first])
        v.group_intervals("laps", "arm")
        np.testing.assert_array_equal(panel.paint.table, [first, second, second])
        v.group_intervals("laps", "side")
        for visible in (False, True):
            v.set_category_visible("laps", "right", visible)
        np.testing.assert_array_equal(panel.paint.table, [first, TOMATO, first])
        refresh(v, widgets)
        menu(v, widgets, "source", "length")
        assert not (panel.paint.table == TOMATO).all(axis=1).any()
        menu(v, widgets, "source", "side")
        np.testing.assert_array_equal(panel.paint.table, [first, TOMATO, first])
        v.set_color("laps")
        v.set_color("laps", {"right": "tomato"})
        assert panel.rules["rows"] == by_hand


def test_a_body_part_keeps_its_own_color(camera, widgets):
    with open_viewer({"camera": camera}, center=1, span=2) as v:
        view = v.views["camera"]
        draw(v)
        nose = rgba([palette("dark").comparisons[0]])[0]
        inspect(v, widgets, "camera")
        menu(v, widgets, "swatch1")
        write(v, "tomato")
        strike(v, "Enter")
        by_hand = view.rules["points"]
        for line in ("item0", "item1"):  # one color, then a color each
            refresh(v, widgets)
            menu(v, widgets, "source", line)
            np.testing.assert_array_equal(view.points.colors.value[:2], [nose, TOMATO])
        v.set_color("camera")
        v.set_color("camera", {"tail": "tomato"})
        assert view.rules["points"] == by_hand


def test_a_hidden_overlay_can_be_colored(widgets):
    objects = {"raw": nap.Tsd(t=T, d=T), "smooth": nap.Tsd(t=T, d=T**2)}
    with open_viewer(objects, center=1, span=2) as v:
        v.add_layer("raw", source="smooth")
        v.set_layer_visible("raw", "smooth", False)
        v.hide("smooth")
        inspect(v, widgets, "raw")
        menu(v, widgets, "layer smooth")
        assert v.controls.pickers.open
        write(v, "tomato")
        strike(v, "Enter")
        assert v.views["raw"].layers["smooth"].color == "#ff6347"


def test_reverse_turns_the_map_of_the_body_parts_on_the_picture(camera, widgets):
    with open_viewer({"camera": camera}, center=1, span=2) as v:
        view = v.views["camera"]
        draw(v)
        before = view.paint.map.table
        inspect(v, widgets, "camera")
        menu(v, widgets, "color", "reverse")
        np.testing.assert_array_equal(view.paint.map.table, before[::-1])


def test_the_lines_of_body_parts_show_the_colors_that_they_give(camera, widgets):
    with open_viewer({"camera": camera}, center=1, span=2) as v:
        view = v.views["camera"]
        draw(v)
        inspect(v, widgets, "camera")
        for line in ("item0", "item1", "item1"):
            menu(v, widgets, "source")
            seen = strip(v, widgets[line])
            menu(v, widgets, line)
            np.testing.assert_allclose(seen, 255 * view.paint.table[:, :3], atol=2)


def test_the_line_for_values_shows_the_map_that_it_gives(widgets):
    objects = {"heading": nap.Tsd(t=T, d=T * 3), "signal": nap.Tsd(t=T, d=T - 1)}
    with open_viewer(objects, center=1, span=2, units={"heading": "rad"}) as v:
        for name, kind in (("heading", "cyclic"), ("signal", "diverging")):
            inspect(v, widgets, name)
            menu(v, widgets, "source")
            seen = strip(v, widgets["item1"])
            hover(v, widgets["item1"])
            assert v.views[name].paint.map.kind == kind
            np.testing.assert_allclose(seen, strip(v, widgets["item1"]), atol=2)
            strike(v, "Escape")


def test_a_source_shows_the_colors_that_a_click_on_it_gives(widgets):
    t = np.arange(40) / 10
    signal = nap.Tsd(t=t, d=np.where(t < 2, 1 + t, np.sin(9 * t)))
    walk = nap.TsdFrame(t=t, d=np.column_stack((np.cos(t), np.sin(t))), columns=["x", "y"])
    with open_viewer({"signal": signal, "walk": walk}, center=1, span=1.8) as v:
        v.set_state_space("walk", "x", "y")
        v.set_color("signal", by="value")
        draw(v)
        v.set_color("signal")
        v.seek(3)  # where the signal lies around zero, unlike at first

        def check(name, line, kind):
            inspect(v, widgets, name)
            menu(v, widgets, "source")
            seen = strip(v, widgets[line])
            menu(v, widgets, line)
            shown = v.views[name].paint.map
            assert shown.kind == kind
            near_ends = 255 * shown.strip(24)[[1, 22], :3]
            np.testing.assert_allclose(seen, near_ends, atol=2)

        check("signal", "Value", "diverging")  # its limits are those of the whole session
        v.hide("signal")
        draw(v)
        inspect(v, widgets, "walk")
        menu(v, widgets, "source")
        assert np.ptp(strip(v, widgets["signal"]), axis=0).max() == 0  # nobody knows it yet
        strike(v, "Escape")
        v.set_color("walk", by="signal", cmap="magma")
        menu(v, widgets, "source", "Time")
        v.set_traces("walk")
        v.set_state_space("walk", "x", "y")  # a new path, but the map of the signal is known
        draw(v)
        check("walk", "signal", "sequential")
        assert v.views["walk"].paint.map.name == "magma"
        v.set_color("walk")
        v.show("signal")
        draw(v)
        check("walk", "signal", "diverging")
        v.set_color("signal", by="value", limits=(-2, 2))
        menu(v, widgets, "source", "One color")
        check("signal", "Value", "diverging")


# Where the lists open, and what else happens meanwhile.


def test_nothing_scrolls_behind_an_open_list(widgets):
    with open_viewer({"units": raster(40)}, center=1, span=2) as v:
        v.figure.canvas.set_logical_size(900, 330)
        inspect(v, widgets, "units")

        def turn():
            """Turn the wheel over the first lines and then over the table."""
            for y in 20, 290:
                point(v, 890, y)
                send(v, "wheel", x=890, y=y, dx=0, dy=300)
                draw(v)
            refresh(v, widgets)
            return widgets["source"]

        menu(v, widgets, "source")
        place = widgets["source"]
        assert turn() == place and "row0" in widgets
        strike(v, "Escape")
        assert turn() != place


def test_the_color_key_in_each_corner_opens_the_maps_of_its_own_plot(widgets):
    objects = {
        "depths": raster(),
        "regions": raster(),
        "speed": nap.Tsd(t=T, d=T),
        "states": shares(["rest", "run", "groom"]),
        "place": shares(np.arange(20) * 5.0),
        "path": nap.TsdFrame(t=T, d=np.column_stack((T, T**2)), columns=["x", "y"]),
    }
    with open_viewer(objects, center=1, span=2) as v:
        v.set_state_space("path", "x", "y")
        v.set_color("path", by="time")
        v.set_color("depths", by="depth")
        v.set_color("regions", by="region")
        v.set_color("speed", by="value")
        draw(v)
        reads, window = log_reads(v), v._window
        for view in v.panels:
            point(v, *middle(color_key(view)))
            click(v, color_key(view))
            refresh(v, widgets)
            hover(v, widgets["item3"])
            assert [panel for panel in v.panels if panel.preview is not None] == [view]
            by, name = view.paint.by, view.paint.map.name
            strike(v, "Enter")
            assert view.rules[view.look].maps[by] == name and view.preview is None
        assert not reads and v._window == window


def test_a_second_list_ends_the_preview_of_the_first(widgets):
    names = "units", "units of another probe with a name beside the first list"
    with open_viewer({name: raster() for name in names}, center=1, span=2) as v:
        first, second = v.panels
        for name in names:
            v.set_color(name, by="depth")
        draw(v)
        before = ticks(first)
        point(v, *middle(color_key(first)))
        click(v, color_key(first))
        refresh(v, widgets)
        hover(v, widgets["item3"])
        assert not np.array_equal(ticks(first), before)
        click(v, color_key(second))  # which only closes the list
        assert first.preview is second.preview is None and not v.controls.pickers.open
        np.testing.assert_array_equal(ticks(first), before)
        click(v, color_key(second))
        refresh(v, widgets)
        hover(v, widgets["item3"])
        assert first.preview is None and second.preview is not None
        strike(v, "Enter")
        assert second.rules["rows"].maps and not first.rules["rows"].maps


def test_a_double_click_on_a_line_does_not_reach_the_plot_below(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel, window = v.panels[0], v._window
        v.set_color("units", by="depth")
        draw(v)
        point(v, *middle(color_key(panel)))
        click(v, color_key(panel))
        refresh(v, widgets)
        line = widgets["item5"]
        click(v, line)
        assert panel.rules["rows"].maps and not v.controls.pickers.open
        click(v, line)
        assert v._window == window


def test_the_key_of_stacked_states_opens_a_list_as_wide_as_any(widgets):
    names = [f"a state with a long name {i}" for i in range(6)]
    with open_viewer({"states": shares(names)}, center=1, span=2) as v:
        draw(v)
        key = color_key(v.panels[0])
        inspect(v, widgets, "states")
        menu(v, widgets, "color")
        (left, _), (right, _) = widgets["item1"]
        strike(v, "Escape")
        v.inspect()
        point(v, *middle(key))
        click(v, key)
        refresh(v, widgets)
        (start, _), (end, _) = widgets["item1"]
        assert end - start == right - left


def test_a_low_field_opens_upward_and_a_small_window_holds_every_list(widgets):
    fields = {f"a_rather_long_name_of_a_field_{i}": np.arange(24) * 1.5 for i in range(40)}
    parts = re.compile(r"item\d+|limit\d|auto|reverse|shades|##name|##search")
    with open_viewer({"units": raster(24, **fields)}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        hover(v, widgets["row20"])
        x, y = map(int, middle(widgets["swatch20"]))
        before = np.asarray(v.figure.canvas.draw())[y, x].copy()
        menu(v, widgets, "swatch20")
        assert widgets["shades"][1].y < y
        # The list leaves its field in sight.
        np.testing.assert_array_equal(np.asarray(v.figure.canvas.draw())[y, x], before)
        strike(v, "Escape")
        v.figure.canvas.set_logical_size(380, 280)
        for by, path in (("depth", "source"), ("depth", "color"), (None, "color")):
            v.set_color("units", by=by)
            refresh(v, widgets)
            menu(v, widgets, path)
            found = [place for role, place in widgets.items() if parts.fullmatch(role)]
            assert len(found) >= 3
            for (x0, y0), (x1, y1) in found:
                assert 0 <= x0 < x1 <= 380 and 0 <= y0 < y1 <= 280
            strike(v, "Escape")


def test_an_open_list_and_its_preview_follow_the_theme(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        menu(v, widgets, "source")
        hover(v, widgets["region"])
        (left, top), _ = widgets["item0"]
        for theme in ("light", "dark"):
            v.theme = theme
            draw(v)
            ground = np.asarray(v.figure.canvas.draw())[int(top) + 3, int(left) + 3, :3]
            assert ground.min() > 200 if theme == "light" else ground.max() < 60
            np.testing.assert_array_equal(ticks(panel), rgba(palette(theme).labels[:2] * 3))
        strike(v, "Escape")
        assert not panel.rules and panel.paint.by == ONE


def test_a_missing_label_can_be_pointed_at(widgets):
    with open_viewer({"units": raster(1, region=[None])}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        menu(v, widgets, "source")
        hover(v, widgets["region"])
        np.testing.assert_allclose(ticks(v.panels[0]), rgba([v.palette.muted]))


def test_python_can_change_the_colors_while_their_maps_are_open(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_color("units", by="region")
        inspect(v, widgets, "units")
        menu(v, widgets, "color")
        v.set_color("units", "tomato")
        draw(v)
        np.testing.assert_array_equal(ticks(panel), [TOMATO] * 6)


def test_a_list_of_labels_stays_open_to_tick_several(widgets):
    with open_viewer({"trials": trials()}, center=1, span=2) as v:
        groups = v.panels[0].track.groups
        inspect(v, widgets, "trials")
        menu(v, widgets, "shown")
        click(v, widgets["item1"])
        for key in ("ArrowDown", "ArrowDown", "Enter"):
            strike(v, key)
            draw(v)  # the same key again counts only after its release
        assert np.flatnonzero(~groups.shown).tolist() == [1, 3] and v.controls.pickers.open
        click(v, widgets["all"])
        assert groups.shown.all() and v.controls.pickers.open


def test_space_ticks_a_line_of_a_short_list(widgets):
    with open_viewer({"trials": trials()}, center=1, span=2) as v:
        groups = v.panels[0].track.groups
        inspect(v, widgets, "trials")
        menu(v, widgets, "shown")
        for key in (["ArrowDown"], [" ", " "]):
            strike(v, *key)
            draw(v)
        assert np.flatnonzero(~groups.shown).tolist() == [1] and not v.playing


def test_a_row_of_the_table_stands_out_before_a_click_keeps_it(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        panel = v.views["units"]
        before = ticks(panel)
        point(v, *middle(widgets["row2"]))
        draw(v)
        lit = ticks(panel)
        assert v.selected is None
        assert not np.allclose(lit[2], lit[1])
        others = [0, 1, 3, 4, 5]
        assert (lit[others, :3] != before[others, :3]).any(axis=1).all()

        # Another selected row steps back while the pointer is on this one.
        menu(v, widgets, "row4")
        assert panel.picked == 4
        kept = ticks(panel)
        point(v, *middle(widgets["row2"]))
        draw(v)
        np.testing.assert_allclose(ticks(panel), lit)
        leave(v)
        np.testing.assert_allclose(ticks(panel), kept)


def test_a_label_in_a_long_list_stands_out_in_the_plot(widgets):
    with open_viewer({"trials": trials()}, center=1, span=2) as v:
        inspect(v, widgets, "trials")
        menu(v, widgets, "shown")
        point(v, *middle(widgets["item3"]))
        draw(v)
        draw(v)
        assert v.views["trials"].lit_label == 3
        strike(v, "Escape")
        leave(v)
        assert v.views["trials"].lit_label is None
