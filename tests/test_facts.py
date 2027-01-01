"""What the inspector tells about the rows of a view: its fields, their list and the table."""

from collections import Counter
from threading import current_thread
from time import perf_counter, sleep
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pynapple as nap
import pytest
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    FakeReader,
    click,
    drag,
    draw,
    enter,
    hover,
    inspect,
    leave,
    log_reads,
    menu,
    middle,
    open_viewer,
    pending_read,
    point,
    raster,
    refresh,
    rgb,
    send,
    strike,
    write,
)
from viz.data.fields import Field
from viz.style.widgets import Widgets
from viz.views.panel import Panel

pytestmark = pytest.mark.usefixtures("offscreen")
SCORES = {f"score_{i}": np.arange(48.0) + i for i in range(4)}  # too many for the table


def frame(columns, **options):
    """A second of samples. Each column holds its own position."""
    data = np.tile(np.arange(float(len(columns))), (11, 1))
    return nap.TsdFrame(t=np.arange(11) / 10, d=data, columns=list(columns), **options)


def laps():
    return nap.IntervalSet(
        [0, 2, 4, 6, 8],
        [1.5, 2.5, 5, 7.9, 8.2],
        metadata={"side": ["L", "R", None, "R", "L"], "score": [0.4, np.nan, 0.1, 0.9, 0.2]},
    )


def texts(viewer, window="###inspect"):
    """The middle, left end and words of each text of the inspector or of the open list."""
    found, drawing = [], imgui.get_window_draw_list

    class Listener:
        """The draw list of a window, which keeps the texts that are in sight."""

        def __init__(self):
            self.list = drawing()
            self.heard = imgui.internal.get_current_window().name.startswith(window)

        def __getattr__(self, name):
            return getattr(self.list, name)

        def add_text(self, *args):
            self.list.add_text(*args)
            text = {icons.ICON_FA_CHECK: "✓", "+": "\ue000"}.get(args[-1], args[-1]).replace(
                "\u2212", "-"
            )
            if not self.heard or "\ue000" <= text[:1] <= "\uf8ff":
                return  # another icon
            (x, y), _, _ = args
            low, high = self.list.get_clip_rect_min(), self.list.get_clip_rect_max()
            height = imgui.calc_text_size(text).y
            if low.y < y + height and y < high.y:
                found.append((y + height / 2, x, text))

    with patch.object(imgui, "get_window_draw_list", Listener):
        viewer.figure.canvas.draw()
    return sorted(found)


def lines(viewer, window="###inspect"):
    """The same as one string for each line, with a bar between two texts."""
    grouped = []
    for y, x, text in texts(viewer, window):
        if not grouped or y - grouped[-1][0] > 4:
            grouped.append((y, []))
        grouped[-1][1].append((x, text))
    return [" | ".join(text for _, text in sorted(line)) for _, line in grouped]


def cell(viewer, widgets, i, name):
    """The place of a value in the table, from its row and the head of its column."""
    head = next(line for line in lines(viewer) if line.startswith("unit | ")).split(" | ")
    k = next(k for k, text in enumerate(head) if k and name.startswith(text.rstrip("…")))
    (left, _), (right, _) = widgets[f"column{k}"]
    (_, top), (_, bottom) = widgets[f"row{i}"]
    return (left, top), (right, bottom)


def rows(widgets):
    """The source positions of the rows in sight, from top to bottom."""
    tops = {role[3:]: place[0].y for role, place in widgets.items() if role[:3] == "row"}
    return sorted((int(i) for i in tops if i.isdigit()), key=lambda i: tops[str(i)])


def eye(viewer, widgets, i, *held):
    """Click the eye of a row. A row that is shown has it only under the pointer."""
    hover(viewer, widgets[f"row{i}"])
    refresh(viewer, widgets)
    click(viewer, widgets[f"eye{i}"], *held)
    refresh(viewer, widgets)


def pick(viewer, widgets, name, row, t):
    """Click on a time in one row of a plot."""
    panel = viewer.views[name]
    left, top, width, height = panel.subplot.viewport.rect
    x = left + width * (0.5 + (t - viewer.center) / viewer.span)
    drag(viewer, top + panel.row_center(row) * height, x)
    refresh(viewer, widgets)


def wheel(viewer, widgets, widget, dy):
    x, y = middle(widget)
    point(viewer, x, y)
    send(viewer, "wheel", x=x, y=y, dx=0, dy=dy)
    refresh(viewer, widgets)


def pixels(viewer, left, top, right, bottom):
    """What the window shows between two corners."""
    image = np.asarray(viewer.figure.canvas.draw())
    return image[round(top) : round(bottom), round(left) : round(right), :3].astype(int)


def tooltip(viewer, widget):
    """What the tooltip of a widget says."""
    said = []

    def listen(tell):
        def told(*args):
            if imgui.is_item_hovered():
                said.append(args[-1])
            tell(*args)

        return told

    with (
        patch.object(imgui, "set_item_tooltip", listen(imgui.set_item_tooltip)),
        patch.object(Widgets, "tip", listen(Widgets.tip)),
    ):
        hover(viewer, widget)
    return said[-1] if said else None


def test_a_few_telling_fields_are_on_show_until_the_user_picks(widgets):
    scores = {f"score_{i}": np.arange(8.0) + i for i in range(5)}
    objects = {
        "units": raster(8, waveform=list(np.eye(8)), probe=["A"] * 8, **scores),
        "few": raster(),
        "signal": frame("abc", metadata={"depth": [3, 1, 2]}),
        "states": nap.TsdFrame(t=[0, 1], d=[[0.2, 0.8], [0.6, 0.4]], columns=["rest", "run"]),
        "laps": laps(),
        "licks": nap.Ts([0.5, 1]),
    }
    with open_viewer(objects, center=1, span=2) as v:
        assert {name: view.shown_fields for name, view in v.views.items()} == {
            "units": ["region", "depth", "score_0", "score_1", "score_2", "score_3"],
            "few": ["region", "depth", "rate"],
            "signal": ["depth", "now"],
            "states": ["now", "in view"],
            "laps": ["side", "score", "start", "end", "length"],
            "licks": ["time", "since last"],
        }
        units = v.views["units"]
        v.sort_by("units", "probe")
        for color, last in (("score_4", ["score_4", "probe"]), ("probe", ["probe"])):
            v.set_color("units", by=color)
            usual = ["region", "depth", "score_0", "score_1", "score_2"]
            told = usual[: 6 - len(last)] + last
            assert units.shown_fields == told
        v.set_color("units", by="score_3")
        v.sort_by("units", "score_4")
        both = ["region", "depth", "score_0", "score_1", "score_3", "score_4"]
        assert units.shown_fields == both
        v.set_color("units", by="probe")
        v.sort_by("units", "probe")
        inspect(v, widgets, "units")
        menu(v, widgets, "row0")  # all of its fields are below the table
        assert {f"field {name}" for name in told} <= widgets.keys()
        v.show_fields("units", "waveform", "depth", "waveform")
        v.sort_by("units", "region")
        assert units.shown_fields == ["waveform", "depth"]
        v.show_fields("units")
        assert units.shown_fields == told


def test_chosen_fields_lead_the_table_which_says_all_of_the_selected_row(widgets):
    objects = {"units": raster(), "speed": nap.Tsd(t=[0, 1, 2], d=[1, 3, 2])}
    with open_viewer(objects, center=1, span=2) as v:
        v.show_fields("units", "rate", "depth", "rate")
        inspect(v, widgets, "units")
        assert "field rate" not in widgets  # the heads tell what all rows span
        assert tooltip(v, widgets["column1"]) == "rate\n4 Hz"
        assert tooltip(v, widgets["column2"]) == "depth\n0 to 500"
        menu(v, widgets, "row1")
        told = lines(v)
        assert told.index("unit | rate | depth") < told.index("10 | 4 | 400")
        assert "Unit 10" not in told and "field rate" not in widgets
        assert tooltip(v, widgets["fields"]) == "Choose columns\n2 of 3 on show"
        assert "region" not in widgets
        for name, fields, problem in (
            ("units", ("depht",), "units has no field 'depht', only .*'depth'"),
            ("units", ("depth", "now"), "no field 'now'"),
            ("speed", ("rate",), "speed has no field 'rate'$"),
        ):
            with pytest.raises(ValueError, match=problem):
                v.show_fields(name, *fields)
        assert v.views["units"].shown_fields == ["rate", "depth"]


def test_the_field_list_finds_one_among_many_and_adds_it_at_the_end(widgets):
    scores = {f"score_{i}": np.arange(6.0) + i for i in range(38)}
    units = raster(waveform=list(np.eye(6)), **scores)
    with open_viewer({"units": units}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        panel, window, reads = v.panels[0], v._window, log_reads(v)
        few = panel.shown_fields
        menu(v, widgets, "fields", "score_9")
        assert panel.shown_fields == [*few, "score_9"]
        write(v, "wave")
        refresh(v, widgets)
        assert lines(v, "##Popup") == ["waveform | 6 values", "Auto | 7 of 42 shown"]
        strike(v, "Enter")
        assert panel.shown_fields == [*few, "score_9", "waveform"]
        refresh(v, widgets)
        menu(v, widgets, "waveform")
        assert panel.shown_fields == [*few, "score_9"]
        menu(v, widgets, "Auto")
        assert panel.shown_fields == few and v.controls.pickers.open
        strike(v, "Escape")
        refresh(v, widgets)
        menu(v, widgets, "row1", "fields")  # now with the values of this unit
        told = lines(v, "##Popup")
        assert "✓ | depth | 400" in told and "waveform" in told  # as a curve
        assert v._window == window and not reads
        v.hide("units")
        draw(v)
        assert not v.controls.pickers.open


def test_live_facts_can_be_chosen_from_the_list_like_metadata(widgets):
    fields = {"depth": [3, 1, 2], "region": ["CA1", "CA1", "CA3"]}
    with open_viewer({"signal": frame("abc", metadata=fields)}, center=0.5, span=1) as v:
        inspect(v, widgets, "signal")
        menu(v, widgets, "fields")
        assert lines(v, "##Popup") == [
            "✓ | depth | 1 to 3",
            "✓ | region | CA1, CA3",
            "✓ | now | 0 to 2",
            "Auto | 3 of 3 shown",
        ]
        menu(v, widgets, "now")
        assert v.panels[0].shown_fields == ["depth", "region"]
        menu(v, widgets, "now")
        assert v.panels[0].shown_fields == ["depth", "region", "now"]


def test_a_list_of_numbers_is_drawn_for_the_selected_row_and_never_a_column(widgets):
    up = np.arange(30.0)
    with open_viewer({"units": raster(2, waveform=[up, -up])}, center=1, span=2) as v:
        v.show_fields("units", "waveform", "depth")
        inspect(v, widgets, "units")
        assert "waveform" not in " ".join(lines(v)) and "unit | depth" in lines(v)
        for i, rises in enumerate((True, False)):
            menu(v, widgets, f"row{i}")
            assert "waveform" in lines(v)
            (left, top), (right, bottom) = widgets["field waveform"]
            curve = pixels(v, right - 78, top, right - 6, bottom).max(axis=2) > 128
            y, x = np.nonzero(curve)
            assert (y[x < 10].mean() > y[x > 62].mean()) == rises
            assert not pixels(v, left + 80, top, right - 80, bottom).max() > 128


def test_a_long_waveform_keeps_its_peak(widgets):
    spike = np.zeros(20000)
    spike[7001] = 1
    with open_viewer({"units": raster(1, waveform=[spike])}, center=1, span=2) as v:
        v.show_fields("units", "waveform")
        inspect(v, widgets, "units")
        menu(v, widgets, "row0")
        (_, top), (right, bottom) = widgets["field waveform"]
        curve = pixels(v, right - 78, top, right - 6, bottom).max(axis=2) > 90
        y, x = np.nonzero(curve)
        assert np.ptp(y) > 10 and x[y == y.min()].mean() == pytest.approx(0.35 * 72, abs=2)


def test_an_event_tells_how_long_ago_the_one_before_it_was():
    with open_viewer({"licks": nap.Ts(t=[1, 1.5, 4])}, center=2, span=4) as v:
        view = v.views["licks"]
        v.show_fields("licks", "time", "since last")
        draw(v)
        assert [view.fields["since last"].text(i) for i in range(3)] == ["", "0.500", "2.500"]


def test_a_list_of_one_number_does_not_look_like_a_missing_one(widgets):
    sites = np.array([[3.0], [4.0, 5.0]], dtype=object)
    with open_viewer({"units": raster(2, sites=sites)}, center=1, span=2) as v:
        v.show_fields("units", "sites")
        inspect(v, widgets, "units")
        for i in (1, 0):
            menu(v, widgets, f"row{i}")
            (left, top), (right, bottom) = widgets["field sites"]
            assert pixels(v, left + 80, top, right, bottom).max() > 128


def test_a_click_on_a_field_or_a_head_sorts_up_then_down_then_as_given(widgets):
    units = raster(
        region=["b", "a", "c", None, "a", "b"], depth=[300, 100, np.nan, 200, 50, 400]
    )
    with open_viewer({"units": units}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        panel, window, reads = v.panels[0], v._window, log_reads(v)
        given = list(range(6))
        for widget, orders in (
            ("region", ([1, 4, 0, 5, 2, 3], [2, 0, 5, 1, 4, 3], given)),
            ("depth", ([4, 1, 3, 0, 5, 2], [5, 0, 3, 1, 4, 2], given)),  # the head
            ("column0", (given[::-1], given)),
            ("depth", ([4, 1, 3, 0, 5, 2],)),
            ("column0", (given,)),
        ):
            for order in orders:
                menu(v, widgets, widget)
                assert rows(widgets) == panel.order.tolist() == order
                assert panel.labels[0] == 10 * order[0]
        assert v._window == window and not reads


def test_a_clicked_head_stays_under_the_pointer_for_the_next_click(widgets):
    with open_viewer({"units": raster(quality=["good", "mua"] * 3)}, center=1, span=2) as v:
        v.show_fields("units", "quality", "depth")
        inspect(v, widgets, "units")
        panel, place, told = v.panels[0], widgets["quality"], []
        for _ in range(3):
            click(v, place)
            refresh(v, widgets)
            told.append((panel.sort_field, panel.descending))
        assert told == [("quality", None), ("quality", True), (None, None)]
        v.sort_by("units", "depth", scale=True)  # which begins with the highest
        told = []
        for _ in range(2):
            menu(v, widgets, "depth")
            told.append((panel.sort_field, panel.descending))
        assert told == [("depth", False), (None, None)]


def test_sorting_by_a_number_does_not_move_the_table(widgets):
    with open_viewer({"units": raster()}, center=1, span=2) as v:
        v.show_fields("units", "depth", "rate")
        inspect(v, widgets, "units")
        top = widgets["depth"][0].y
        menu(v, widgets, "depth")
        assert v.panels[0].sort_field == "depth" and widgets["depth"][0].y == top


def test_a_scrolled_inspector_comes_back_when_fewer_fields_are_on_show(widgets):
    scores = {f"score_{i}": np.arange(6.0) + i for i in range(40)}
    with open_viewer({"units": raster(**scores)}, center=1, span=2) as v:
        v.show_fields("units", "region", "depth", *scores)
        inspect(v, widgets, "units")
        menu(v, widgets, "row0")
        assert rows(widgets) == [0, 1, 2, 3, 4, 5]
        wheel(v, widgets, widgets["field score_5"], 9000)
        assert "score_39 | 39" in lines(v) and "units" not in lines(v)
        v.show_fields("units", "region", "depth")
        refresh(v, widgets)
        assert {"units", "unit | region | depth"} <= set(lines(v))


def test_sorting_intervals_or_events_changes_only_their_table(widgets):
    objects = {"signal": frame("ab"), "laps": laps(), "licks": nap.Ts([0.5, 1, 1.1, 5, 9])}
    with open_viewer(objects, center=5, span=10) as v:
        v.show("laps")
        inspect(v, widgets, "laps")
        window, reads = v._window, log_reads(v)
        for name, field, up, down in (
            ("laps", "score", [2, 4, 0, 3, 1], [3, 0, 4, 2, 1]),
            ("licks", "since last", [2, 1, 3, 4, 0], [4, 3, 1, 2, 0]),
        ):
            panel = v.views[name]
            drawn = panel.primary.data
            inspect(v, widgets, name)
            for order in (up, down, [0, 1, 2, 3, 4]):
                menu(v, widgets, field)
                assert rows(widgets) == order
            assert panel.sort_field is None and panel.primary.data is drawn
        assert v._window == window and not reads


def test_intervals_that_are_filtered_out_go_below_the_others(widgets):
    with open_viewer({"laps": laps()}, center=5, span=10) as v:
        inspect(v, widgets, "laps")
        menu(v, widgets, "score")
        v.show_lengths("laps", shortest=1)
        refresh(v, widgets)
        assert rows(widgets) == [2, 0, 3, 4, 1] and "3 of 5 intervals" in lines(v)
        menu(v, widgets, "Show all")
        assert rows(widgets) == [2, 4, 0, 3, 1] and "5 intervals" in lines(v)


def test_values_without_an_order_cannot_sort(widgets):
    trials = nap.IntervalSet([0, 2], [1, 3], metadata={"notes": [{"a": 1}, {"b": 2}]})
    with open_viewer({"trials": trials}, center=2, span=4) as v:
        v.show_fields("trials", "notes")
        inspect(v, widgets, "trials")
        menu(v, widgets, "row0", "column1")
        assert rows(widgets) == [0, 1]


def test_a_wider_inspector_has_room_for_more_columns(widgets):
    units = raster(
        amplitude=np.linspace(50, 300, 6),
        quality=["good", "mua"] * 3,
        note=["a remark that is too long for its column"] * 6,
    )
    chosen = "region", "depth", "amplitude", "quality", "rate", "note"
    with open_viewer({"units": units}, center=1, span=2) as v:
        v.show_fields("units", *chosen)
        inspect(v, widgets, "units")

        def heads(x=None):
            if x is not None:
                drag(v, 400, middle(widgets["###border"])[0], x)
                refresh(v, widgets)
            return next(line for line in lines(v) if line.startswith("unit | ")).split(" | ")

        usual = heads()
        assert 2 < len(usual) < 7 and usual[:-1] == ["unit", *chosen][: len(usual) - 1]
        assert heads(700) == ["unit", *chosen]
        narrow = heads(1270)
        assert 1 < len(narrow) <= len(usual) and narrow[:-1] == usual[: len(narrow) - 1]
        menu(v, widgets, "row0")
        assert {f"field {name}" for name in chosen} <= widgets.keys()  # below are all of them


def test_columns_beyond_the_edge_scroll_into_view_beside_the_names_of_the_rows(widgets):
    fields = {f"score_{i}": np.arange(6.0) + i for i in range(12)}
    with open_viewer({"units": raster(**fields)}, center=1, span=2) as v:
        v.show_fields("units", *fields)
        inspect(v, widgets, "units")

        def heads():
            told = (line.split(" | ") for line in lines(v))
            # One that is half out of sight begins left of the noun.
            return [name for name in next(t for t in told if "unit" in t) if name != "unit"]

        def scroll(dx=0, dy=0, held=()):
            x, y = middle(widgets["row1"])
            point(v, x, y)
            send(v, "wheel", x=x, y=y, dx=dx, dy=dy, modifiers=held)
            refresh(v, widgets)

        first = heads()
        assert first[0] == "score_0" and len(first) < 5
        menu(v, widgets, "row0")
        below = [role for role in widgets if role.startswith("field ")]
        scroll(dx=150, dy=20)
        assert v.panels[0].picked == 0
        assert heads()[-1] > first[-1] and rows(widgets)[0] == 0
        assert below == [role for role in widgets if role.startswith("field ")]  # they stay
        name = heads()[1]
        k = list(fields).index(name)
        (left, top), (right, bottom) = widgets[name]
        click(v, ((left + 12, top + 9),) * 2)
        assert v.panels[0].sort_field == name  # what is clicked is what is seen there
        refresh(v, widgets)
        assert f"0 | {k}" in " ".join(lines(v)) and heads()[1] == name
        scroll(dx=9000)
        assert heads()[-1] == "score_11"
        v.sort_by("units", "score_0")  # comes in view wherever that was asked
        refresh(v, widgets)
        assert heads()[0] == "score_0"
        (left, top), (right, bottom) = widgets["across"]
        drag(v, (top + bottom) / 2, left + 5, right + 400)
        refresh(v, widgets)
        assert heads()[-1] == "score_11"


def test_a_crooked_swipe_moves_only_the_columns_or_only_the_rows(widgets):
    fields = {f"score_{i}": np.arange(60.0) for i in range(12)}
    with open_viewer({"units": raster(60, **fields)}, center=1, span=2) as v:
        v.show_fields("units", *fields)
        inspect(v, widgets, "units")
        x, y = middle(widgets["row3"])

        def swipe(*steps):
            point(v, x, y)
            for dx, dy in steps:
                v.figure.canvas.submit_event(
                    {"event_type": "wheel", "modifiers": (), "x": x, "y": y, "dx": dx, "dy": dy}
                )
                v.figure.canvas._process_events()
            refresh(v, widgets)
            return rows(widgets)[0], widgets["column0"][0].x, widgets["across"][0].x

        start = swipe()
        across = swipe((60, 5), (4, 30), (60, 5))
        assert across[0] == start[0] == 0 and across[2] > start[2]
        v.controls.inspector._facts._swiped = 0  # the finger has rested
        down = swipe((5, 90), (40, 20), (5, 90))
        assert down[0] > 0 and down[2] == across[2]


def test_nothing_moves_in_the_frame_of_a_click_on_each_row(widgets):
    t = np.arange(100) / 100
    waves = nap.TsdFrame(t=t, d=np.sin(9 * t[:, None] + np.arange(3)) * [1, 2, 3])
    with open_viewer({"signal": waves}, center=0.5, span=1) as v:
        inspect(v, widgets, "signal")
        canvas, tops = v.figure.canvas, [widgets["column0"][0].y]
        for choice in ("Each row", "Shared"):
            x, y = middle(widgets[choice])
            point(v, x, y)
            for kind, buttons in (("pointer_down", (1,)), ("pointer_up", ())):
                place = {"x": x, "y": y, "button": 1, "buttons": buttons, "modifiers": ()}
                canvas.submit_event({"event_type": kind, **place})
                canvas._process_events()
                for _ in range(3):
                    canvas.draw()
                    tops.append(widgets["column0"][0].y)
            assert v.panels[0].scale.independent == (choice == "Each row")
        assert len(set(tops)) == 1


def test_the_table_stays_while_a_list_tries_colors(widgets):
    fields = {f"score_{i}": np.arange(6.0) + i for i in range(12)}
    with open_viewer({"units": raster(**fields)}, center=1, span=2) as v:
        v.show_fields("units", *fields)
        inspect(v, widgets, "units")
        left = widgets["across"][0].x
        menu(v, widgets, "source")
        write(v, "score_11")
        refresh(v, widgets)
        assert v.panels[0].paint.by == "score_11" and widgets["across"][0].x == left
        strike(v, "Enter")
        refresh(v, widgets)
        assert widgets["across"][0].x > left  # what was chosen comes in view


def test_the_table_never_cuts_a_number(widgets):
    count = 60
    spikes = np.arange(count) % 9
    spikes[32] = 12_345_678  # a long table measures only some of its rows
    fields = {"layer": ["a", "b"] * 30, "shank": np.arange(count) % 4, "spikes": spikes}
    raw = nap.TsdFrame(
        t=np.arange(11) / 10,
        d=np.linspace(-30100, -30600, 11)[:, None] + np.arange(count),
        metadata=fields | {"region": ["CA1"] * count},
    )
    with open_viewer({"raw": raw}, center=0.5, span=1) as v:
        inspect(v, widgets, "raw")
        click(v, widgets["##rows"])
        write(v, "32")
        for names in (("layer", "spikes", "now"), ("layer", "shank", "region", "now")):
            v.show_fields("raw", *names)
            refresh(v, widgets)
            assert lines(v)[-1].startswith("32 | a | ") and "…" not in lines(v)[-1]


def test_a_row_of_small_values_makes_room_for_its_decimals(widgets):
    t = np.arange(0, 10, 0.1)
    columns = {"x": 100 * t, "sure": 0.99 + t / 1000, "y": -90 * t}
    d = np.column_stack([*columns.values()])
    fields = {"distance_to_the_camera": [1, 2, 3]}  # its name takes all the room that is left
    pose = nap.TsdFrame(t=t, d=d, columns=[*columns], metadata=fields)
    with open_viewer({"pose": pose}, center=5, span=10) as v:
        v.show_fields("pose", "now", *fields)
        inspect(v, widgets, "pose")
        assert lines(v)[-3:] == ["x | 500 | 1", "sure | 0.99500 | 2", "y | -450 | 3"]


def test_rows_can_be_searched_by_label(widgets):
    names = [f"Shank {i // 4} Site {i % 4}" for i in range(13)]
    objects = {
        "few": frame(names[:12]),
        "many": frame(names),
        "units": raster(40),
        "laps": laps(),
    }
    with open_viewer(objects, center=0.5, span=1) as v:
        v.show("laps")
        for name, text, found in (("few", "site 1", [1, 5, 9]), ("laps", "r", [1, 3])):
            inspect(v, widgets, name)
            click(v, widgets["##rows"])
            write(v, text)
            refresh(v, widgets)
            assert rows(widgets) == found
        inspect(v, widgets, "many")
        click(v, widgets["##rows"])
        write(v, "SITE 3 2")
        refresh(v, widgets)
        assert rows(widgets) == [names.index("Shank 2 Site 3")]
        (left, top), _ = widgets["Shank 2 Site 3"]
        click(v, ((left + 45, top + 11),) * 2)  # its name, as the eye comes after it
        refresh(v, widgets)
        assert v.views["many"].picked == 11
        click(v, widgets["##rows"])
        write(v, " x")
        refresh(v, widgets)
        assert rows(widgets) == []
        strike(v, "Escape")
        refresh(v, widgets)
        assert rows(widgets) == list(range(13))  # the inspector is still open
        inspect(v, widgets, "units")
        click(v, widgets["##rows"])
        write(v, "3")
        refresh(v, widgets)
        assert rows(widgets) == [i for i in range(40) if "3" in str(10 * i)]
        inspect(v, widgets, "many")
        assert rows(widgets) == list(range(13))


def test_a_search_for_a_label_can_leave_only_its_units_in_the_plot(widgets):
    quality = np.array(["good", "mua", "noise"])[np.arange(40) % 3]
    good = tuple(range(0, 40, 3))
    with open_viewer({"units": raster(40, quality=quality)}, center=1, span=2) as v:
        panel = v.panels[0]
        v.show_fields("units", "quality", "depth")
        inspect(v, widgets, "units")
        assert "found" not in widgets
        click(v, widgets["##rows"])
        write(v, "GOOD")
        refresh(v, widgets)
        assert rows(widgets) == list(good) and panel.columns is None
        menu(v, widgets, "found")
        assert panel.columns == good and list(panel.labels) == [10 * i for i in good]
        click(v, widgets["##rows"])
        write(v, " 9")  # digits only look at the numbers of the units
        refresh(v, widgets)
        assert rows(widgets) == [9, 39]
        for _ in " 9":
            strike(v, "Backspace")
        menu(v, widgets, "found")  # they are the ones on show, so all come back
        assert panel.columns == tuple(range(40))
        v.show_fields("units", "depth")
        refresh(v, widgets)
        assert rows(widgets) == [] and "found" not in widgets


def test_a_search_for_a_label_with_a_number_leaves_only_its_units(widgets):
    layer = [f"Layer {i}" for i in (1, 5, 4, 6) * 10]
    side = ["5 left", "right"] * 20
    fifth = tuple(range(1, 40, 4))
    with open_viewer({"units": raster(40, layer=layer, side=side)}, center=1, span=2) as v:
        v.show_fields("units", "layer", "side")
        inspect(v, widgets, "units")
        click(v, widgets["##rows"])
        write(v, "layer 5")
        refresh(v, widgets)
        assert rows(widgets) == list(fifth)
        menu(v, widgets, "found")
        assert v.panels[0].columns == fifth


def test_a_search_starts_at_its_first_match(widgets):
    with open_viewer({"units": raster(80)}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        wheel(v, widgets, widgets["row5"], 9000)
        assert rows(widgets)[-1] == 79
        click(v, widgets["##rows"])
        write(v, "0")  # every unit has one
        refresh(v, widgets)
        assert rows(widgets)[0] == 0


def test_hidden_rows_stay_listed_at_the_end_until_they_are_shown_again(widgets):
    with open_viewer({"units": raster(8)}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        menu(v, widgets, "depth")
        eye(v, widgets, 5)
        eye(v, widgets, 2)
        assert panel.order.tolist() == [7, 6, 4, 3, 1, 0]
        hover(v, widgets["source"])  # above the table
        refresh(v, widgets)
        assert rows(widgets) == [7, 6, 4, 3, 1, 0, 5, 2]  # in the order of the others
        assert {role for role in widgets if role[:3] == "eye"} == {"eye2", "eye5"}
        assert "6 of 8 units" in lines(v)
        eye(v, widgets, 2)
        assert rows(widgets) == [7, 6, 4, 3, 1, 0, 5, 2]  # until the pointer leaves
        _, y = middle(widgets["row2"])
        width, height = v.figure.canvas.get_logical_size()
        point(v, width - 60, height - 10)  # to the bar below
        refresh(v, widgets)
        assert rows(widgets) == [7, 6, 4, 3, 2, 1, 0, 5]
        eye(v, widgets, 2)
        assert rows(widgets) == [7, 6, 4, 3, 2, 1, 0, 5]
        send(v, "pointer_leave")
        refresh(v, widgets)
        assert rows(widgets) == [7, 6, 4, 3, 1, 0, 5, 2]
        eye(v, widgets, 2)
        point(v, 300, y)  # to the plots
        refresh(v, widgets)
        assert rows(widgets) == [7, 6, 4, 3, 2, 1, 0, 5]
        menu(v, widgets, "Show all")
        assert rows(widgets) == panel.order.tolist() == [7, 6, 5, 4, 3, 2, 1, 0]
        assert "8 units, 96 spikes" in lines(v) and "Show all" not in widgets
        eye(v, widgets, 5)
        menu(v, widgets, "depth")  # a click on the head sorts it at once
        assert rows(widgets) == [0, 1, 2, 3, 4, 6, 7, 5]


def test_a_second_click_on_an_eye_brings_a_row_back_to_its_place(widgets):
    with open_viewer({"units": raster(8)}, center=1, span=2) as v:
        panel = v.panels[0]
        for given in (5, 0, 3), (0, 3, 5):
            v.set_columns("units", [10 * i for i in given])
            inspect(v, widgets, "units")
            for i in given:
                eye(v, widgets, i)
                assert panel.columns == tuple(k for k in given if k != i)
                eye(v, widgets, i)
                assert panel.columns == given


def test_the_order_that_was_given_ends_when_all_rows_are_back(widgets):
    with open_viewer({"units": raster(20)}, center=1, span=2) as v:
        panel = v.panels[0]
        v.set_columns("units", [150, 0, 30])
        inspect(v, widgets, "units")
        for i in 1, 2:
            eye(v, widgets, i)
        assert panel.columns == (15, 0, 3, 1, 2)
        for i in 1, 1:  # a row that was added has its place, too
            eye(v, widgets, i)
        assert panel.columns == (15, 0, 3, 1, 2)
        for i in 15, 15:
            eye(v, widgets, i, "Alt")
        assert panel.columns == tuple(range(20))
        for i in 2, 2:
            eye(v, widgets, i)
        assert panel.columns == tuple(range(20))


def test_the_table_lets_go_of_a_pointer_that_leaves_the_window_but_not_of_a_drag(widgets):
    with open_viewer({"lfp": frame("abc")}, center=0.5, span=1) as v:
        inspect(v, widgets, "lfp")
        x, y = middle(widgets["row1"])
        point(v, x, y)
        refresh(v, widgets)
        assert "eye1" in widgets
        send(v, "pointer_leave")
        refresh(v, widgets)
        assert "eye1" not in widgets
        send(v, "pointer_enter")  # where it was, like after a switch to another window
        refresh(v, widgets)
        assert "eye1" in widgets
        x, y = middle(widgets["range"])
        grown, before = [], v.views["lfp"].scale.spacing
        kinds = "move", "down", "move", "leave", "move", "up"
        for kind, moved in zip(kinds, (0, 0, -45, -45, -90, -90)):
            held = (1,) if kind in ("down", "move") and moved else ()
            send(v, f"pointer_{kind}", x=x + moved, y=y, button=1, buttons=held, modifiers=())
            draw(v)
            grown.append(np.log(v.views["lfp"].scale.spacing / before))
        assert grown == pytest.approx([0, 0, 0.5, 0.5, 1, 1])


def test_hidden_bins_go_last_when_an_image_lies_on_a_scale(widgets):
    shares = np.random.default_rng(0).dirichlet(np.ones(6), 11)
    bins = nap.TsdFrame(t=np.arange(11) / 10, d=shares, columns=np.arange(6) + 0.5)
    with open_viewer({"decoded": bins}, center=0.5, span=1) as v:
        inspect(v, widgets, "decoded")
        eye(v, widgets, 0)
        point(v, 300, 100)
        refresh(v, widgets)
        assert v.panels[0].axis is not None and v.panels[0].columns == (1, 2, 3, 4, 5)
        assert rows(widgets) == [1, 2, 3, 4, 5, 0]


def test_alt_click_on_an_eye_leaves_one_row_that_can_be_hidden_as_well(widgets):
    shares = nap.TsdFrame(t=[0, 1], d=[[0.2, 0.5, 0.3]] * 2, columns=["rest", "run", "groom"])
    objects = {"units": raster(3), "signal": frame("abc"), "image": frame("abc")}
    with open_viewer(objects | {"states": shares}, center=0.5, span=1) as v:
        v.set_heatmap("image")
        for name, panel in v.views.items():
            inspect(v, widgets, name)
            eye(v, widgets, 1, "Alt")
            assert panel.columns == (1,)
            eye(v, widgets, 1)
            assert panel.columns == () and rows(widgets) == [0, 1, 2]
            eye(v, widgets, 1)
            eye(v, widgets, 2)
            assert panel.columns == (1, 2)
            for left in (2,), (0, 1, 2):
                eye(v, widgets, 2, "Alt")
                assert panel.columns == left


@pytest.mark.parametrize("look", ["traces", "image", "areas", "raster"])
def test_all_rows_can_be_hidden_and_come_back_one_by_one(widgets, look):
    shares = nap.TsdFrame(t=np.arange(11) / 10, d=[[0.2, 0.5, 0.3]] * 11, columns=list("abc"))
    data = {"traces": frame("abc"), "image": frame("abc"), "areas": shares, "raster": raster(3)}
    with open_viewer({"signal": data[look], "other": frame("ab")}, center=0.5, span=1) as v:
        panel = v.views["signal"]
        if look == "image":
            v.set_heatmap("signal")
        inspect(v, widgets, "signal")
        assert "none" in widgets and "every" not in widgets
        menu(v, widgets, "none")
        assert panel.columns == () and rows(widgets) == [0, 1, 2]
        assert "none" not in widgets and "every" in widgets and panel.visible
        count = f"0 of 3 {panel.noun}s"
        assert any(line.startswith(count) for line in lines(v))
        v.seek(0.2)
        draw(v)
        assert not panel.readers()  # nothing to draw is nothing to read
        eye(v, widgets, 2)
        assert panel.columns == (2,) and "every" in widgets and "none" not in widgets
        v.set_columns("signal", [])
        assert panel.columns == ()
        if look in ("traces", "areas"):  # another look finds none as well
            v.set_heatmap("signal")
            draw(v)
            v.set_traces("signal")
            draw(v)
            assert panel.columns == ()
        refresh(v, widgets)
        menu(v, widgets, "every")
        assert panel.columns == (0, 1, 2) and "every" not in widgets


def test_shift_click_on_an_eye_goes_on_from_the_last_one(widgets):
    with open_viewer({"units": raster(16)}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        menu(v, widgets, "depth", "none")
        assert rows(widgets)[:3] == [15, 14, 13]  # still sorted, though none is on show
        eye(v, widgets, 14, "Shift")  # there is no last one
        assert panel.columns == (14,)
        eye(v, widgets, 10, "Shift")
        assert panel.order.tolist() == [14, 13, 12, 11, 10]
        eye(v, widgets, 12)
        eye(v, widgets, 14, "Shift")  # up as well, and they become as this one does
        assert panel.order.tolist() == [11, 10]
        click(v, widgets["##rows"])
        write(v, "1")
        refresh(v, widgets)
        found = rows(widgets)
        eye(v, widgets, found[0])
        eye(v, widgets, found[-1], "Shift")  # only what the search has found
        assert set(panel.columns) == {10, 11, *found}


@pytest.mark.parametrize("held", [(), ("Alt",)])
def test_a_second_click_on_an_eye_takes_back_the_first(widgets, held):
    with open_viewer({"units": raster(8)}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        hover(v, widgets["row3"])
        refresh(v, widgets)
        place = widgets["eye3"]
        click(v, place, *held)
        assert panel.columns == ((3,) if held else (0, 1, 2, 4, 5, 6, 7))
        click(v, place, *held)
        assert panel.columns == tuple(range(8))


def test_an_eye_keeps_the_order_that_the_user_gave(widgets):
    with open_viewer({"signal": frame("abcde")}, center=0.5, span=1) as v:
        panel = v.panels[0]
        v.set_columns("signal", ["e", "a", "c"])
        inspect(v, widgets, "signal")
        assert rows(widgets) == [4, 0, 2, 1, 3]
        eye(v, widgets, 0)
        assert panel.order.tolist() == [4, 2]


def test_a_long_table_keeps_source_positions_and_reads_only_what_an_eye_changes(
    widgets, monkeypatch, mp4_path
):
    count = 360
    names = ["pair", *(f"Sensor {i}" for i in range(1, count - 1)), "pair"]
    first, last = "pair  ·  column 0", "pair  ·  column 359"
    objects = {
        "Readings": frame(names),
        "Units": raster(),
        "Later": viz.Video(mp4_path, t=[5, 6]),
    }
    with open_viewer(objects, center=0.5, span=1, theme="light") as v:
        panel = v.views["Readings"]
        inspect(v, widgets, "Readings")
        read = Mock(wraps=viz.data.loader._read)
        monkeypatch.setattr(viz.data.loader, "_read", read)
        assert rows(widgets) == list(range(len(rows(widgets)))) and len(rows(widgets)) < 25
        click(v, widgets["##rows"])
        write(v, "PAIR")
        refresh(v, widgets)
        assert rows(widgets) == [0, 359] and {first, last} <= set(widgets)
        assert f"{first} | 0" in lines(v) and f"{last} | 359" in lines(v)
        read.assert_not_called()

        def requested():
            """The readers of the only read since the last time."""
            read.assert_called_once()
            requests, _, cameras, *_ = read.call_args.args
            read.reset_mock()
            assert not cameras
            return list(requests)

        eye(v, widgets, 359, "Alt")
        assert panel.columns == (359,)
        assert requested() == [panel.primary.reader.read_key]
        eye(v, widgets, 359, "Alt")
        assert panel.columns == tuple(range(count))
        requested()
        v.set_heatmap("Readings")
        v.figure.canvas.set_logical_size(380, 280)
        draw(v)
        read.reset_mock()
        for _ in range(4):
            wheel(v, widgets, ((300, 100), (320, 120)), 300)
        eye(v, widgets, 0)  # what was searched for is still there
        assert panel.columns == tuple(range(1, count))
        reader = panel.primary.reader
        ends = panel.primary.range_reader.read_key  # of the colors of the columns that stay
        assert requested() == [reader.read_key, reader.now_key, ends]
        assert (v.center, v.span) == (0.5, 1)


def test_a_row_and_its_place_in_the_plot_are_selected_together(widgets):
    with open_viewer({"units": raster(waveform=list(np.eye(6)))}, center=1, span=2) as v:
        panel = v.panels[0]

        def lit():
            """The units whose spikes have the color of a selection in the plot."""
            leave(v)
            left, top, _, height = panel.subplot.viewport.rect
            plot = pixels(v, left + 520, top, left + 700, top + height)  # right of the cursor
            bright = (abs(plot - rgb(v.palette.bright)) < 4).all(axis=2)
            parts = np.array_split(bright, len(panel.order))
            return [i for i, part in zip(panel.order, parts) if part.any()]

        inspect(v, widgets, "units")
        menu(v, widgets, "depth")
        assert not lit()
        menu(v, widgets, "row4")
        assert v.selected is panel and lit() == [panel.picked] == [4]
        assert {"Unit 40", "waveform"} <= set(lines(v))
        menu(v, widgets, "row4")
        assert v.selected is None and not lit() and "Unit 40" not in lines(v)
        pick(v, widgets, "units", 0, 0.55)
        assert lit() == [panel.picked] == [5] and "Unit 50" in lines(v)
        eye(v, widgets, 5)
        assert panel.picked == 5 and not lit()


def test_the_table_scrolls_once_to_a_unit_picked_in_the_raster(widgets):
    with open_viewer({"units": raster(48, **SCORES)}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        assert rows(widgets)[0] == 0 and 40 not in rows(widgets)
        pick(v, widgets, "units", 40, 0.9)
        assert v.panels[0].picked == 40 and 40 in rows(widgets)
        wheel(v, widgets, widgets["row40"], -9000)
        assert rows(widgets)[0] == 0 and 40 not in rows(widgets)
        below = min(place[0].y for role, place in widgets.items() if role[:6] == "field ")
        end = below - 32  # where the selected unit begins
        wheel(v, widgets, widgets["row1"], 24)  # so that the last one is in sight by half
        cut = next(i for i in rows(widgets) if widgets[f"row{i}"][1].y > end + 4)
        assert widgets[f"row{cut}"][0].y < end - 4
        (x, y), _ = widgets[f"row{cut}"]
        drag(v, y + 2, x + 40)  # a click in the table never moves it
        refresh(v, widgets)
        assert v.panels[0].picked == cut and widgets[f"row{cut}"][0].y == y


def test_a_clicked_row_stays_in_sight_when_its_fields_appear_below(widgets):
    with open_viewer({"units": raster(48, **SCORES)}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        end = v.figure.canvas.get_logical_size()[1] - v.controls.size
        first = rows(widgets)[0]
        last = max(i for i in rows(widgets) if widgets[f"row{i}"][1].y <= end)
        place = widgets["row1"][0].y
        menu(v, widgets, "row1")
        assert rows(widgets)[0] == first and widgets["row1"][0].y == place
        menu(v, widgets, "row1", f"row{last}")  # which the fields would cover
        assert v.panels[0].picked == last
        below = min(place[0].y for role, place in widgets.items() if role[:6] == "field ")
        assert widgets[f"row{last}"][1].y <= below - 32
        menu(v, widgets, "field score_3")  # sorts, like a head
        assert v.panels[0].sort_field == "score_3"


def test_a_table_with_a_search_also_scrolls_to_a_unit_picked_in_the_raster(widgets):
    with open_viewer({"units": raster(80)}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        click(v, widgets["##rows"])
        write(v, "0")  # every unit has one
        refresh(v, widgets)
        pick(v, widgets, "units", 70, 1.2)
        assert v.panels[0].picked == 70 and 70 in rows(widgets)


def test_a_click_on_an_interval_or_event_goes_there_and_selects_it(widgets):
    objects = {"laps": laps(), "licks": nap.Ts([0.5, 1, 1.1, 5, 9])}
    with open_viewer(objects, center=5, span=10) as v:
        inspect(v, widgets, "laps")
        v.show_fields("laps", "length", "side")
        refresh(v, widgets)
        menu(v, widgets, "length")
        for _ in range(2):  # a second click stays there
            menu(v, widgets, "row3")
            assert v.time == 6 and tuple(v._picked_interval) == (6, 7.9)
        assert "3 | 1.90 | R" in lines(v) and v.views["laps"].picked == 3
        strike(v, "Backspace")
        assert v.time == 5
        inspect(v, widgets, "licks")
        menu(v, widgets, "row4")
        assert v.time == 9 and v.selected is v.views["licks"]
        assert v.selected.picked == 4 and v.views["laps"].picked is None


def test_only_rows_with_a_color_of_their_own_have_a_square(widgets):
    objects = {
        "units": raster(),
        "signal": frame("ab"),
        "laps": laps(),
        "licks": nap.Ts([0, 1]),
    }
    with open_viewer(objects, center=1, span=2) as v:
        v.set_color("units", by="region")
        v.set_color("signal", {"b": "tomato"})

        def indent(name):
            """Where the label of the first row begins."""
            inspect(v, widgets, name)
            (left, top), (_, bottom) = widgets["row0"]
            return min(x for y, x, _ in texts(v) if top < y < bottom) - left

        for name in ("units", "signal", "laps"):
            assert indent(name) > 20
            table = np.rint(255 * v.views[name].paint.table[:, :3])
            for i in rows(widgets):
                (left, top), (_, bottom) = widgets[f"row{i}"]
                square = pixels(v, left + 12, top + 9, left + 18, bottom - 9)
                np.testing.assert_allclose(
                    square, np.broadcast_to(table[i], square.shape), atol=1
                )
            assert "swatch0" in widgets
        v.set_heatmap("signal")
        v.set_color("laps", "tomato")
        for name in ("signal", "laps", "licks"):
            assert indent(name) < 12 and "swatch0" not in widgets


def test_a_square_in_the_table_colors_every_interval_of_its_label(widgets):
    with open_viewer({"laps": laps()}, center=5, span=10) as v:
        inspect(v, widgets, "laps")
        before = v.views["laps"].paint.table.copy()
        menu(v, widgets, "swatch0", "swatch3")  # then one of the colors on offer
        table = v.views["laps"].paint.table
        assert (table != before).any(axis=1).tolist() == [True, False, False, False, True]
        np.testing.assert_array_equal(table[0], table[4])


def test_the_spikes_of_a_group_on_disk_are_counted_without_a_read(
    widgets, tmp_path, monkeypatch
):
    times = np.memmap(tmp_path / "times", dtype="f8", mode="w+", shape=(10_000,))
    units = np.memmap(tmp_path / "units", dtype="i8", mode="w+", shape=(10_000,))
    times[:], units[:] = np.arange(10_000) / 1000, np.arange(10_000) % 3
    group = nap.TsGroup.from_sorted_arrays(times, units, lazy=True)
    with open_viewer({"units": group}, center=5, span=0.1) as v:
        draw(v)
        threads, read = [], group._source.read

        def record(*args, **options):
            threads.append(current_thread())
            return read(*args, **options)

        monkeypatch.setattr(group._source, "read", record)
        inspect(v, widgets, "units")
        assert any("3 units, 10\u2009000 spikes" in line for line in lines(v))
        assert current_thread() not in threads


def test_labels_that_are_all_missing_still_have_a_color(widgets):
    with open_viewer({"units": raster(side=[None] * 6)}, center=1, span=2) as v:
        v.set_color("units", by="side")
        inspect(v, widgets, "units")
        assert rows(widgets) == [0, 1, 2, 3, 4, 5]


def test_values_now_belong_to_the_cursor_and_are_blank_in_a_gap(widgets):
    t = np.r_[0:8.1:0.5, 12:20:0.5]
    support = nap.IntervalSet([0, 12], [8, 19.5])
    data = np.column_stack((t, np.where(t == 2, np.nan, -t)))
    signal = nap.TsdFrame(t=t, d=data, time_support=support, columns=["a", "b"])
    shares = np.column_stack((t / 20, 1 - t / 20))
    states = nap.TsdFrame(t=t, d=shares, time_support=support, columns=["rest", "run"])
    with open_viewer({"signal": signal, "states": states}, center=3, span=4) as v:

        def told(center):
            """The numbers in the two rows of the table, None where there is none."""
            v.center = center
            draw(v)
            table = dict(line.split(" | ", 1) for line in lines(v)[-2:])
            return {
                k: [float(n) if n else None for n in x.split(" | ")] for k, x in table.items()
            }

        inspect(v, widgets, "signal")
        for look in (v.set_traces, v.set_heatmap):
            look("signal")
            for down in (False, True):
                v.sort_by("signal", None, descending=down)
                assert told(3.2) == {"a": [3], "b": [-3]}
            assert told(2) == {"a": [2], "b": [None]}
            assert told(10) == {"a": [None], "b": [None]}
        inspect(v, widgets, "states")
        assert told(5) == {"rest": [0.25, 0.25], "run": [0.75, 0.75]}
        # The window around a gap still has a mean.
        assert told(10) == {"rest": [None, 0.5], "run": [None, 0.5]}


def test_values_now_wait_for_the_samples_of_another_window():
    t = np.arange(0, 60, 0.5)
    signal = nap.TsdFrame(t=t, d=np.column_stack((t, -t)), columns=["a", "b"])
    with open_viewer({"signal": signal}, center=3, span=4) as v:
        v.inspect("signal")
        assert lines(v)[-2:] == ["a | ", "b | "]  # nothing has been read so far
        draw(v)
        for center, told in ((4, "a | 4.00"), (40, "a | ")):
            v.center = center
            with pending_read(v, v.panels[0].track):
                assert lines(v)[-2] == told
            draw(v)
        assert lines(v)[-2:] == ["a | 40.00", "b | -40.00"]


def test_only_the_rows_in_sight_cost_anything(widgets, monkeypatch):
    calls = Counter()

    def count_calls(owner, name):
        method = getattr(owner, name)

        def counted(self, *args):
            calls[name] += 1
            return method(self, *args)

        monkeypatch.setattr(owner, name, counted)

    count_calls(Field, "text")
    count_calls(Field, "order")
    count_calls(Panel, "row_name")
    count, columns = 100_000, 400
    starts = np.arange(count)
    trials = nap.IntervalSet(
        starts,
        starts + 0.5,
        metadata={"side": np.array(["L", "R"])[starts % 2], "score": starts[::-1]},
    )
    scores = {f"score_{i}": np.arange(columns)[::-1] for i in range(40)}
    wide = nap.TsdFrame(t=np.arange(20) / 10, d=np.ones((20, columns)), metadata=scores)
    with open_viewer({"wide": wide, "trials": trials}, center=1, span=2) as v:
        for name, field, last in (("trials", "score", count), ("wide", "score_0", columns)):
            inspect(v, widgets, name)
            menu(v, widgets, field)
            assert rows(widgets)[0] == last - 1
            calls.clear()
            v.figure.canvas.draw()
            assert calls["text"] and sum(calls.values()) < 250 and not calls["order"]


def test_hashes_in_names_are_shown_and_keep_rows_apart(widgets):
    names = ["a##b", "c##b", "a###b", "c###b", "#", "##"]
    with open_viewer({"A##probe": frame(names)}, center=0.5, span=1) as v:
        inspect(v, widgets, "A##probe")
        for i, name in enumerate(names):
            assert any(line.startswith(f"{name} | {i}") for line in lines(v))
            menu(v, widgets, name)
            assert v.panels[0].picked == i


def test_fields_whose_names_end_alike_after_hashes_sort_on_their_own(widgets):
    fields = {"p###q": [2, 1], "r###q": [1, 2]}
    with pytest.warns(UserWarning, match="special character"):
        signal = frame("ab", metadata=fields)
    with open_viewer({"signal": signal}, center=0.5, span=1) as v:
        inspect(v, widgets, "signal")
        for name in fields:
            y, x, _ = next(found for found in texts(v) if found[-1] == name)
            drag(v, y, x + 5)
            assert v.panels[0].sort_field == name


def test_a_missing_value_has_no_unit_in_the_list_of_fields(widgets):
    values = np.column_stack((np.full(11, np.nan), np.arange(11.0)))
    fields = {"depth": [1, 2], "area": [3, 4]}
    lfp = nap.TsdFrame(np.arange(11) / 10, values, columns=["dead", "live"], metadata=fields)
    with open_viewer({"lfp": lfp}, center=0.5, span=1, units={"lfp": "mV"}) as v:
        inspect(v, widgets, "lfp")
        for row, told in (("row0", "✓ | now"), ("row1", "✓ | now | 5.0 mV")):
            menu(v, widgets, row, "fields")
            assert told in lines(v, "##Popup")
            strike(v, "Escape")
            refresh(v, widgets)


def test_missing_values_are_blank_and_dates_and_yes_or_no_are_words(widgets):
    fields = {
        "region": ["CA1", None, "CA3"],
        "depth": [1.25, np.nan, 3],
        "good": pd.array([True, None, False], dtype="boolean"),
        "day": pd.to_datetime(["2026-01-03", None, "2026-01-02"]),
    }
    with open_viewer({"units": raster(3, **fields)}, center=1, span=2) as v:
        v.show_fields("units", "region", "depth", "good")
        inspect(v, widgets, "units")
        assert lines(v)[-3:] == ["0 | CA1 | 1.25 | yes", "10 |  |  | ", "20 | CA3 | 3.00 | no"]
        v.show_fields("units", "day")
        refresh(v, widgets)
        for order in ([2, 0, 1], [0, 2, 1]):  # missing last in both directions
            menu(v, widgets, "day")
            assert rows(widgets) == order
        assert lines(v)[-3:] == [
            "0 | 2026-01-03 00:00:00",
            "20 | 2026-01-02 00:00:00",
            "10 | ",
        ]


def test_a_tooltip_has_the_whole_text_and_the_digits_that_were_left_out(widgets):
    note = "100% of the ##spikes were kept, 5 %s too many for one line of the inspector"
    more = {"sites": [1.5, 2.5], "quality": ["good", "mua"]}
    units = raster(2, note=[note, "short"], depth=[1234.56789, 2], **more)
    with open_viewer({"units": units}, center=1, span=2) as v:
        v.show_fields("units", "note", "depth")
        inspect(v, widgets, "units")
        menu(v, widgets, "row0")
        assert note not in " ".join(lines(v))
        assert tooltip(v, widgets["field note"]) == note
        assert "field depth" not in widgets  # the table has room for it
        assert tooltip(v, cell(v, widgets, 0, "depth")) == "1234.56789"
        assert tooltip(v, cell(v, widgets, 0, "note")) == note
        menu(v, widgets, "row1")
        assert "field note" not in widgets
        assert tooltip(v, cell(v, widgets, 1, "depth")) is None
        v.show_fields("units", "note", "region", "depth", "rate", "sites", "quality")
        refresh(v, widgets)
        assert tooltip(v, widgets["field quality"]) == "Sort by it"


def test_a_long_tooltip_shows_all_of_its_text(widgets):
    note = " ".join(["word"] * 80)
    with open_viewer({"units": raster(2, note=[note, "short"])}, center=1, span=2) as v:
        inspect(v, widgets, "units")
        menu(v, widgets, "row0")
        hover(v, widgets["field note"])
        end = perf_counter() + 10
        while (tip := imgui.internal.find_window_by_name("##Tooltip_00")) is None:
            assert perf_counter() < end
            sleep(0.05)
            v.figure.canvas.draw()
        v.figure.canvas.draw()  # its first frame only measures it
        assert tip.active and tip.scroll_max.x == tip.scroll_max.y == 0


def test_a_text_with_line_breaks_stays_in_its_line(widgets):
    with open_viewer({"units": raster(note=["one\ntwo"] * 6)}, center=1, span=2) as v:
        v.show_fields("units", "note", "depth")
        inspect(v, widgets, "units")
        menu(v, widgets, "row0")
        assert not any("\n" in line for line in lines(v))


def test_a_chosen_field_of_objects_is_in_the_list_too(widgets):
    with open_viewer({"units": raster(notes=[{"a": 1}] * 6)}, center=1, span=2) as v:
        v.show_fields("units", "region", "depth", "rate", "notes")
        inspect(v, widgets, "units")
        menu(v, widgets, "fields", "notes")
        assert v.panels[0].shown_fields == ["region", "depth", "rate"]


def test_an_input_without_rows_has_an_empty_table(widgets):
    trials = nap.IntervalSet([0, 3], [2, 5], metadata={"outcome": ["hit", "hit"]})
    objects = {
        "licks": nap.Ts([], time_support=nap.IntervalSet(0, 1)),
        "sniffs": nap.Ts([]),
        "laps": nap.IntervalSet([], []),
        "misses": trials[trials["outcome"] == "miss"],
    }
    with open_viewer({"signal": frame("ab")} | objects, center=0.5, span=1) as v:
        for name in objects:
            v.show(name)
            inspect(v, widgets, name)
            assert {"interval", "event"} & widgets.keys()
            assert not rows(widgets) and "play" in widgets  # the bar below is there as well


def test_body_parts_tell_their_pixel_and_have_neither_an_order_nor_eyes(
    widgets, monkeypatch, mp4_path
):
    monkeypatch.setattr(
        "asyncvideo.AsyncVideoReader", lambda *a, **k: FakeReader((2, 12, 16, 3))
    )
    columns = ["nose_x", "nose_y", "ear_x", "ear_y"]
    pose = nap.TsdFrame(t=[1, 2], d=[[12, 2, 3, 4], [5, 6, np.nan, 7]], columns=columns)
    with open_viewer({"camera": viz.Video(mp4_path, pose.t, pose=pose)}, center=1, span=2) as v:
        inspect(v, widgets, "camera")
        assert lines(v)[-3:] == ["point | x | y", "nose | 12 | 2", "ear | 3 | 4"]
        menu(v, widgets, "row1", "column0", "column1")
        assert rows(widgets) == [0, 1] and v.cameras["camera"].picked == 1
        assert "swatch1" in widgets and "eye1" not in widgets
        v.seek(2)
        draw(v)
        assert {"nose | 5 | 6", "ear |  | "} <= set(lines(v))
    names = [f"part{i}_{axis}" for i in range(13) for axis in "xy"]
    pose = nap.TsdFrame(t=[1, 2], d=np.ones((2, 26)), columns=names)
    objects = {"camera": viz.Video(mp4_path, pose.t, pose=pose), "units": raster(3)}
    with open_viewer(objects, center=1, span=2) as v:
        inspect(v, widgets, "units")
        eye(v, widgets, 1)
        v.inspect("camera")  # with the pointer still over the table
        refresh(v, widgets)
        click(v, widgets["##rows"])
        write(v, "part1")
        refresh(v, widgets)
        assert rows(widgets) == [1, 10, 11, 12] and "found" not in widgets


def filters_of(v, widgets, name, *path):
    """Click in the list below the head of a column and close it."""
    menu(v, widgets, f"More about {name}", *path)
    strike(v, "Escape")
    refresh(v, widgets)


def test_the_head_of_a_column_filters_the_units_by_labels_and_numbers(widgets):
    fields = {"region": ["CA1", "CA3", None] * 2, "depth": [10.0, 20, 30, 40, 50, np.nan]}
    with open_viewer({"units": raster(6, **fields)}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        filters_of(v, widgets, "region", "CA3")
        assert panel.columns == (0, 2, 3, 5) and "4 of 6 units" in lines(v)
        menu(v, widgets, "More about depth")
        enter(v, widgets, "end0", "20")
        for _ in range(3):
            draw(v)
        assert panel.columns == (2, 3)  # and not the one without a depth
        assert panel.filters.chosen["depth"] == (20, np.inf)  # the other end stays open
        strike(v, "Escape")
        refresh(v, widgets)
        filters_of(v, widgets, "region", "CA3")  # takes its filter back
        assert panel.columns == (1, 2, 3, 4) and list(panel.filters.chosen) == ["depth"]
        menu(v, widgets, "More about depth")
        (left, top), (right, bottom) = widgets["filter"]
        drag(v, (top + bottom) / 2, right - 8, (left + right) / 2)
        low, high = panel.filters.chosen["depth"]
        assert (
            low == 20 and 25 < high < 35 and panel.columns == ((1, 2) if high >= 30 else (1,))
        )


def test_a_filter_leaves_rows_hidden_by_hand_alone_and_ends_when_a_row_comes_back(widgets):
    units = raster(6, depth=np.arange(6.0))
    with open_viewer({"units": units}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        eye(v, widgets, 4)
        v.filter_rows("units", "depth", low=2)
        refresh(v, widgets)
        assert panel.columns == (2, 3, 5)
        eye(v, widgets, 3)  # hides another one that the filter lets through
        assert panel.filters.chosen and panel.columns == (2, 5)
        v.filter_rows("units", "depth")
        assert not panel.filters.chosen and panel.columns == (0, 1, 2, 5)
        v.filter_rows("units", "depth", high=1)
        refresh(v, widgets)
        eye(v, widgets, 5)  # a filter that still counted would be wrong about this one
        assert not panel.filters.chosen and set(panel.columns) == {0, 1, 5}


def test_a_filter_refuses_what_it_cannot_mean():
    units = raster(4, depth=np.arange(4.0), region=["CA1", "CA3"] * 2)
    with open_viewer(
        {"units": units, "speed": nap.Tsd([0, 1], [0, 1]), "path": frame("ab")},
        center=1,
        span=2,
    ) as v:
        v.set_state_space("path", "a", "b")
        for name, field, options in (
            ("units", "region", {"low": 1}),
            ("units", "region", {"labels": ["CA2"]}),
            ("units", "region", {"labels": "CA1"}),
            ("units", "depth", {"low": 2, "high": 1}),
            ("units", "depth", {"low": np.nan}),
            ("units", "depth", {"low": 1, "labels": [2.0]}),
            ("units", None, {"low": 1}),
            ("speed", None, {}),
            ("path", "depth", {"low": 1}),
        ):
            with pytest.raises(ValueError):
                v.filter_rows(name, field, **options)
        assert v.views["units"].columns is None


def test_the_head_of_a_column_colors_the_units_and_gives_them_a_scale(widgets):
    with open_viewer({"units": raster(6, depth=[3.0, 1, 2, 9, 5, 4])}, center=1, span=2) as v:
        panel = v.panels[0]
        inspect(v, widgets, "units")
        menu(v, widgets, "More about depth", "color by", "on scale")
        assert panel.paint.by == "depth" and panel.axis is not None
        assert panel.order.tolist() == [3, 4, 5, 0, 2, 1]  # the highest on top
        menu(v, widgets, "color by", "on scale")
        assert panel.paint.by == "one color" and panel.axis is None


def test_the_head_of_a_column_filters_channels_in_every_look_that_has_rows(widgets):
    lfp = frame("abcd", metadata={"region": ["CA1", "CA3"] * 2, "depth": [10.0, 20, 30, 40]})
    with open_viewer({"lfp": lfp}, center=0.5, span=1) as v:
        panel = v.panels[0]
        inspect(v, widgets, "lfp")
        filters_of(v, widgets, "region", "CA3")
        assert panel.columns == (0, 2) and sorted(panel.order) == [0, 2]
        v.set_heatmap("lfp")
        refresh(v, widgets)
        draw(v)
        assert panel.columns == (0, 2) and sorted(panel.order) == [0, 2]
        filters_of(v, widgets, "region", "CA3", "CA1")
        assert panel.columns == (1, 3)
        v.set_heatmap("lfp", statistic="rms", columns=["a", "b"])  # one of each region
        assert panel.columns == (0, 1) and not panel.filters.chosen
