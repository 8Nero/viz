"""The list that finds views, rows, intervals, times and actions."""

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import corner_menu, draw, menu, open_viewer, point, send, strike, write

pytestmark = pytest.mark.usefixtures("offscreen")


def session(count=6, laps=5):
    spikes = {i: nap.Ts(np.arange(0.5, 50, 1 + i)) for i in range(count)}
    starts = np.arange(laps) * 2.0
    sides = np.array(["Left", "Right"])[np.arange(laps) % 2]
    return {
        "units": nap.TsGroup(spikes, metadata={"region": ["CA1", "CA3"] * (count // 2)}),
        "laps": nap.IntervalSet(starts, starts + 1.5, metadata={"side": sides}),
        "speed": nap.Tsd(np.arange(0, 50, 0.1), np.arange(500.0)),
    }


def press(viewer, key, *characters, modifiers=()):
    """ImGui takes the modifiers, the press and the release one draw after the other."""
    strike(viewer, key, *characters, modifiers=modifiers)
    for _ in range(3):
        draw(viewer)


def search(viewer, text):
    """Open the list by its key, type and return the texts and the hints of the lines."""
    press(viewer, "/", "/")
    write(viewer, text)
    draw(viewer)
    return {item.text: item.hint for item in viewer.controls.find._items}


def test_a_search_finds_views_rows_intervals_and_times_and_enter_takes_them(widgets):
    with open_viewer(session(), center=20, span=4) as v:
        draw(v)
        found = search(v, "laps")
        assert list(found)[:3] == ["laps", "laps 0", "laps 1"]
        assert (found["laps"], found["laps 1"]) == ("IntervalSet", "Right, 2.00 s")
        press(v, "ArrowDown")
        press(v, "ArrowDown")
        press(v, "Enter")
        laps, units = v.views["laps"], v.views["units"]
        assert (v.selected, laps.picked, v.time) == (laps, 1, 2) and not v.controls.find.opened
        draw(v)
        press(v, "Backspace")
        assert v.time == 20

        v.hide("units")
        draw(v)
        found = search(v, "ca3 5")  # 5 is a unit, and not a digit of a region
        assert found == {"units 5": "region CA3"}  # what matched
        press(v, "Enter")
        assert (v.selected, units.picked, units.visible) == (units, 5, True)
        draw(v)

        v.maximize("laps")
        draw(v)
        assert next(iter(search(v, "units"))) == "units"
        press(v, "Enter")
        assert units.visible and v.controls.inspector.view is units
        draw(v)

        assert search(v, "12,5 s") == {"Go to 12.5 s": "time"}
        press(v, "Enter")
        assert v.time == 12.5
        draw(v)
        assert search(v, "900") == {f"Go to {v.stop:g} s": "end of the data"}
        menu(v, widgets, "item0")
        assert v.time == v.stop


def test_a_time_since_1970_is_offered_as_it_was_typed():
    trace = nap.Tsd(t=1.7e9 + np.arange(100.0), d=np.arange(100.0))
    with open_viewer({"speed": trace}) as v:
        v.controls.find._search("1700000012.345")
        assert v.controls.find._items[0].text == "Go to 1700000012.345 s"


def test_times_less_than_a_millisecond_apart_look_different():
    trace = nap.Tsd(t=1.7e9 + np.arange(5.0), d=np.arange(5.0))
    with open_viewer({"speed": trace}) as v:
        for typed in ("1700000002.0001", "1700000002.0004"):
            v.controls.find._search(typed)
            assert v.controls.find._items[0].text == f"Go to {typed} s"


@pytest.mark.parametrize("opener", ["/", "?"])
@pytest.mark.parametrize("draws", [0, 1, 2, 3])
def test_what_is_typed_right_after_the_key_is_kept(opener, draws):
    with open_viewer(session(), center=20, span=4) as v:
        draw(v)
        canvas = v.figure.canvas

        def type_at_once(text):
            """All before the next draw, as on a slow computer."""
            for key in text:
                for kind, field in ("key_down", "key"), ("char", "data"), ("key_up", "key"):
                    canvas.submit_event({"event_type": kind, field: key, "modifiers": ()})
            canvas._process_events()

        type_at_once(opener)
        for _ in range(draws):
            canvas.draw()
        type_at_once("30.5")
        for _ in range(12):  # ImGui takes one key after the other
            canvas.draw()
        assert v.controls.find._text == "30.5"
        press(v, "Enter")
        assert v.time == 30.5


def test_a_long_field_leaves_room_for_the_name_of_a_row(monkeypatch):
    objects = session(count=2)
    area = "Ventral posteromedial nucleus of the thalamus, parvicellular part"
    objects["units"]["region"] = [f"{area}, {side} hemisphere" for side in ("left", "right")]
    with open_viewer(objects) as v:
        draw(v)
        assert list(search(v, "thalamus")) == ["units 0", "units 1"]
        painted, write_text = [], v.controls.widgets.text

        def record(x, y, text, *args, **options):
            painted.append(text)
            return write_text(x, y, text, *args, **options)

        monkeypatch.setattr(v.controls.widgets, "text", record)
        draw(v)
        assert {"units 0", "units 1"} <= set(painted)
        assert sum(text.startswith("region Ventral") for text in painted) == 2


def test_a_row_that_was_left_out_comes_back_when_it_is_chosen():
    objects = session()
    objects["lfp"] = nap.TsdFrame(np.arange(500) / 10, np.ones((500, 20)))
    objects["units"]["region"] = ["CA1", None, "CA3", "CA1", "", "CA3"]
    with open_viewer(objects) as v:
        v.set_columns("lfp", [0, 1, 15])
        draw(v)
        assert search(v, "lfp 12") == {"lfp 12": "column, hidden"}
        press(v, "Enter")
        lfp = v.views["lfp"]
        assert (v.selected, lfp.picked, lfp.columns) == (lfp, 12, (0, 1, 12, 15))
        draw(v)
        regions = {0: "CA1", 2: "CA3", 3: "CA1", 5: "CA3"}
        found = {f"units {i}": f"region {region}" for i, region in regions.items()}
        assert search(v, "units ca") == found
        press(v, "Escape")

        v.set_state_space("lfp", 0, 1)  # a path has no rows to select
        assert not search(v, "lfp 12")


def test_digits_after_a_word_find_the_label_that_has_both():
    objects = session(count=12)
    objects["units"]["layer"] = [f"Layer {i}" for i in (1, 5, 4) * 4]
    with open_viewer(objects) as v:
        draw(v)
        for text in "layer 5", "units layer 5", "LAYER  5":
            found = {f"units {i}": "layer Layer 5" for i in (1, 4, 7, 10)}
            assert search(v, text) == found
            press(v, "Escape")
        assert [*search(v, "layer 5 10")] == ["units 10"]  # the other number is of a row
        press(v, "Escape")
        assert [*search(v, "layer 7")] == ["units 7"]  # there is no such layer
        press(v, "Escape")
        assert [*search(v, "units 5")] == ["units 5"]


def test_opening_the_list_ends_a_drag():
    with open_viewer(session(), center=20, span=4) as v:
        draw(v)
        for held in (), ("Shift",):
            for key in held:
                send(v, "key_down", key=key, modifiers=held)
            send(v, "pointer_move", x=600, y=100, button=0, buttons=(), modifiers=held)
            send(v, "pointer_down", x=600, y=100, button=1, buttons=(1,), modifiers=held)
            send(v, "pointer_move", x=640, y=100, button=0, buttons=(1,), modifiers=held)
            assert bool(v.range) == bool(held)
            window = v._window
            v.controls.find.open()
            send(v, "pointer_move", x=800, y=100, button=0, buttons=(1,), modifiers=held)
            assert v._window == window and v.range is None and v.controls.find.opened
            send(v, "pointer_up", x=800, y=100, button=1, buttons=(), modifiers=held)
            for key in held:
                send(v, "key_up", key=key)
            press(v, "Escape")


def test_a_search_in_large_data_tells_how_many_rows_it_leaves_out():
    with open_viewer(session(laps=5000)) as v:
        draw(v)
        found = search(v, "right 9")
        rows = [name for name in found if name.startswith("laps ")]
        right = [i for i in range(1, 5000, 2) if "9" in str(i)]
        assert rows[:2] == ["laps 9", "laps 19"] and len(rows) == 40
        more = next(line for line in found if line.endswith("Type more of a name or a label"))
        assert int("".join(filter(str.isdigit, more))) == len(right) - 40

        v.set_category_visible("laps", "Right", False)
        press(v, "Escape")
        assert "laps 9" not in search(v, "laps 9")


def test_the_list_of_keys_has_every_key_that_does_something_now(widgets, mp4_path):
    from viz.interface.controls import KEYS

    camera = viz.Video(mp4_path, t=[10, 11])
    with open_viewer(session() | {"camera": camera}) as v:
        v.hide("camera")
        v.editing = "laps"
        v.remove_interval("laps", 0)
        v.remove_interval("laps", 0)
        v.undo()  # one edit is left to take back and one to make again
        draw(v)

        def listed():
            press(v, "?", "?", modifiers=("Shift",))
            assert v.controls.find.opened and not v.controls.find._text
            press(v, "Escape")
            assert not v.controls.find.opened
            return {item.text for item in v.controls.find._items}

        rows, measure = (
            "Select another row of the view clicked last",
            "Measure a time. Drag its ends to adjust it",
        )
        keys = {key.description for key in KEYS if key.action != "keys"}
        assert listed() >= keys | {measure, "Light theme"}
        v.hide("units")
        assert rows not in listed() and measure in listed()
        v.set_layout("camera")
        draw(v)
        assert measure not in listed()
        assert search(v, "camera")["camera"] == "Video"  # without body parts to look through


def test_the_empty_list_begins_with_what_was_clicked_last(widgets):
    def opened():
        press(v, "/", "/")
        return [item.text for item in v.controls.find._items]

    with open_viewer(session(), center=20, span=4) as v:
        v._select(v.views["laps"], 1)
        v._focus(v.views["laps"])
        draw(v)
        lines = opened()
        assert lines[:2] == ["laps 1", "Fit interval"]
        assert lines.index("laps") < lines.index("Edit its intervals") < lines.index("Inputs")
        assert lines[lines.index("Inputs") + 1 :][:3] == ["units", "laps", "speed"]
        press(v, "ArrowDown")
        press(v, "Enter")
        assert v.center == 2.75 and 1.5 < v.span < 3
        v._select()
        v._focus(v.views["units"])
        assert opened()[0] == "units"
        press(v, "ArrowUp")  # the last line leads to all keys
        press(v, "Enter")
        assert v.controls.find.opened
        assert "Play or pause" in {item.text for item in v.controls.find._items}


def test_every_line_of_the_list_of_keys_fits(monkeypatch):
    from viz.interface import find

    probe = viz.Probe("probe", tuple(range(6)), [(0, 20 * i) for i in range(6)])
    objects = session()
    objects["units"]["peak_contact"] = np.arange(6)
    cut, fit = [], find.fit
    monkeypatch.setattr(
        find, "fit", lambda text, room: cut.append((text, fit(text, room))) or cut[-1][1]
    )
    with open_viewer(objects, probes={"units": probe}) as v:
        draw(v)
        press(v, "?", "?", modifiers=("Shift",))
        point(v, 640, 400)
        send(v, "wheel", x=640, y=400, dx=0, dy=5000)
        draw(v)
        assert {text for text, _ in cut} >= {
            "Measure a time. Drag its ends to adjust it",
            "Click to show the view, drag to place it",
        }
        assert not [(whole, text) for whole, text in cut if text != whole]


def test_actions_without_a_key_are_in_the_list(widgets):
    probe = viz.Probe("probe", tuple(range(6)), [(0, 20 * i) for i in range(6)])
    objects = session()
    objects["units"]["peak_contact"] = np.arange(6)
    with open_viewer(objects, probes={"units": probe}) as v:
        draw(v)

        def do(text):
            search(v, text)
            press(v, "Enter")
            assert not v.controls.find.opened

        do("light")
        do("guides of all")
        assert (v.theme, v.guides) == ("light", True)
        v.select_contacts("probe", [0, 1])
        do("swap")
        assert v.selected_contacts("probe") == (2, 3, 4, 5)
        do("keep all contacts")
        assert len(v.selected_contacts(probe)) == 6
        do("lay probe")
        assert v.views["probe"].orientation == "sideways" and "sideways" in v.code()
        do("turn probe as")
        assert v.views["probe"].orientation == "auto"

        v.set_marks("units", height=2)
        v.set_color("units", "red")
        v.set_scale("speed", limits=(0, 9), gain=2)
        v.set_layout(["speed", "units"])
        do("reset sizes")
        speed = v.views["speed"].scale
        assert v.views["units"].marks.height == 1 and not v.views["units"].rules
        assert speed.gain == 1 and not speed.locked and speed.span > 9
        do("reset layout")
        assert v.views["laps"].visible
        v.jump(30, span=3)
        opening = v._clock._opening[1]
        do("reset the window")
        assert (v.time, v.span) == (30, opening)
        do("faster")
        do("faster")
        assert v.speed == 4


def test_the_plots_get_neither_the_keys_nor_the_pointer_of_the_list(widgets):
    with open_viewer(session(), center=20, span=4) as v:
        draw(v)
        before = v._window, v.speed, v.loop, v.selected
        search(v, "l [ ")
        press(v, "End")
        press(v, "Home")
        point(v, 100, 300)
        assert (v._window, v.speed, v.loop, v.selected) == before and v.controls.pointer is None
        press(v, "Escape")
        corner_menu(v, widgets, v.views["laps"])
        press(v, "/", "/")
        assert not v.controls.find.opened  # a menu has the keys
