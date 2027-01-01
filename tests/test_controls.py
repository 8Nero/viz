"""The bar, corner tools, right-click menus, layout gestures and keys."""

from unittest.mock import Mock

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    carry,
    click,
    closing_viewer,
    corner_menu,
    double_click,
    drag,
    draw,
    enter,
    hold,
    inspect,
    log_reads,
    menu,
    middle,
    open_viewer,
    overlaid,
    point,
    pull_to,
    refresh,
    release,
    right_click,
    send,
    strike,
    sweep,
    told,
    write,
)

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def entries(monkeypatch):
    """The hint, the check mark and the use of every menu entry that was drawn."""
    menu_item, entries = imgui.menu_item, {}

    def record(label, hint, on, enabled=True):
        entries[label.partition("##")[0]] = hint, on, enabled
        return menu_item(label, hint, on, enabled)

    monkeypatch.setattr(imgui, "menu_item", record)
    return entries


def spot(view, x=0.5, y=0.6):
    """A place in a plot, by the share of its width and height."""
    left, top, width, height = view.subplot.viewport.rect
    return left + x * width, top + y * height


def scroll(viewer, view, notches, *held, sideways=False):
    """Turn the wheel up over a plot, or down, while modifier keys are held."""
    x, y = spot(view)
    point(viewer, x, y)
    for key in held:
        send(viewer, "key_down", key=key, modifiers=held)
    turn = {"dx": 100 * notches, "dy": 0} if sideways else {"dx": 0, "dy": -100 * notches}
    send(viewer, "wheel", x=x, y=y, modifiers=held, **turn)
    for key in held:
        send(viewer, "key_up", key=key)


def test_a_name_moves_its_view_without_seeking_or_moving_hidden_views():
    objects = {name: nap.Tsd(t=[0, 1, 2], d=[1, 2, 1]) for name in "abcd"}
    with open_viewer(objects, center=1, span=2) as v:
        v.hide("b")
        draw(v)
        a, _, c, d = v.panels
        window, reads = v._window, log_reads(v)
        below = spot(d, 0.5, 0.95)
        hold(v, a, below)
        strike(v, "Escape")
        release(v, below[0], below[1])
        assert v.time_panels == [a, c, d] and v.controls.inspector.view is None
        carry(v, a, *below)
        assert v.time_panels == [c, d, a]
        carry(v, a, *spot(c, 0.02))
        assert v.time_panels[0] is a and a.subplot.viewport.rect[1] == 0
        (x, _, width, _), beside = a.subplot.viewport.rect, c.subplot.viewport.rect
        assert x == 0 and beside[0] == width + 1
        assert v._window == window and v.time_panels.count(a) == 1
        v.show("b")
        draw(v)
        assert v.views["b"].visible and set(reads) <= {"a", "b", "c", "d"}


def test_the_middle_of_a_view_puts_a_trace_on_top_and_else_swaps(monkeypatch):
    t = np.arange(20) / 10
    objects = {
        "speed": nap.Tsd(t, np.sin(t)),
        "rate": nap.Tsd(t, np.cos(t)),
        "units": nap.TsGroup({i: nap.Ts(t[i::3]) for i in range(3)}),
        "laps": nap.IntervalSet(0.2, 0.9),
    }
    with open_viewer(objects, center=1, span=2, units={"speed": "cm/s", "rate": "Hz"}) as v:
        draw(v)
        speed, rate, units, laps = v.panels
        words, painter = [], imgui.get_foreground_draw_list

        def record(*args):
            overlay = Mock(wraps=painter(*args))
            overlay.add_text = lambda *text: words.append(text[-1])
            return overlay

        monkeypatch.setattr(imgui, "get_foreground_draw_list", record)

        def over(view, target):
            """What the tooltip says in the middle of the target."""
            x, y = spot(target, 0.5, 0.5)
            hold(v, view, (x, y))
            release(v, x, y)
            draw(v)
            return words[-1]

        height = laps.subplot.viewport.rect[3]
        assert over(speed, rate) == "Swap speed and rate"  # their units differ
        assert v.time_panels == [rate, speed, units, laps]
        assert over(laps, rate) == "Swap laps and rate"
        assert v.time_panels[0] is laps and laps.subplot.viewport.rect[3] == height
        assert over(speed, units) == "speed on top of units"
        assert not speed.visible and units.layers["speed"].graphic.visible
        # The line has a scale of its own and the full height. The spikes keep their rows.
        y = units.layers["speed"].graphic.data.value[: len(t), 1]
        assert -2.5 < y.min() < -2 and 0 < y.max() < 0.5
        assert not units.can_adjust_gain and len(units.labels) == 3
        assert told(v, "units", 0.5).endswith("speed  0.479 cm/s")
        assert over(units, rate) == "Swap units and rate"
        v.show("speed")
        draw(v)
        assert speed.visible and "speed" in units.layers


def test_a_click_on_a_name_inspects_and_a_view_alone_stays_where_it_is():
    trace = nap.Tsd(t=[0, 1, 2], d=[0, 1, 2])
    with open_viewer({"Speed": trace, "Pupil": trace}, center=1, span=2) as v:
        speed, pupil = v.panels
        draw(v)
        # Apart from each other, or two clicks on one name would be a double click.
        for x, view, opened in ((20, pupil, pupil), (20, speed, speed), (32, speed, None)):
            drag(v, view.subplot.viewport.rect[1] + 14, x)
            assert v.controls.inspector.view is opened
        v.maximize("Speed")
        draw(v)
        carry(v, speed, 600, 700)
        assert v.maximized is speed
        v.maximize()
        v.hide("Pupil")
        draw(v)
        carry(v, speed, 600, 700)
        assert v.time_panels == [speed] and v.controls.inspector.view is None


def test_borders_and_maximize_keep_time_and_reset_brings_back_the_layout(widgets):
    objects = {
        "raw": nap.Tsd(t=[0, 1, 2], d=[1, 2, 1]),
        "rate": nap.Tsd(t=[0, 1, 2], d=[4, 1, 3]),
        "hidden": nap.Ts(t=[0, 2]),
        "trials": nap.IntervalSet(0.5, 1.5),
    }
    with open_viewer(objects, center=1, span=2) as v:
        v.hide("hidden")
        draw(v)
        a, b, hidden, trials = v.panels
        window, loaded = v._window, a.primary.data
        reads = log_reads(v)
        original, thin = b.subplot.frame.rect[1], trials.subplot.viewport.rect[3]
        for cancel in (True, False):
            sweep(v, (200, original), (400, original + 80))
            send(v, "pointer_leave")  # the drag goes on out there
            assert b.subplot.frame.rect[1] == pytest.approx(original + 80)
            if cancel:
                strike(v, "Escape")
                assert b.subplot.frame.rect[1] == pytest.approx(original)
            release(v, 400, original + 80)

        point(v, 250, original + 120)
        menu(v, widgets, icons.ICON_FA_EXPAND)
        assert v.time_panels == [b] and not trials.visible and b.tints
        point(v)
        menu(v, widgets, icons.ICON_FA_COMPRESS)
        assert v.time_panels == [a, b, trials] and not hidden.visible
        assert trials.subplot.viewport.rect[3] == thin
        assert v._window == window and a.primary.data is loaded and not reads
        v.reset_layout()
        draw(v)
        assert v.time_panels == [a, b, hidden, trials]
        assert b.subplot.frame.rect[1] < original
        assert v._window == window and reads == ["hidden"]


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_lock_holds_fit_across_large_peaks_but_allows_gain(mode):
    data = nap.TsdFrame(t=[0, 1, 2, 3], d=[[1, 0], [2, 4], [100, 400], [200, 800]])
    with open_viewer({"signal": data}, center=0.5, span=1) as v:
        v.set_scale("signal", mode, locked=True)
        draw(v)
        panel = v.panels[0]

        def ranges():
            return [(panel.scale.row(i).center, panel.scale.row(i).span) for i in (0, 1)]

        opening = ranges()
        spacing = panel.scale.row(0).spacing
        v.seek(2.5)
        draw(v)
        assert ranges() == opening
        panel.set_gain(2)
        assert ranges() == opening and panel.scale.row(0).spacing == spacing / 2
        v.set_scale("signal", mode)  # fits the whole session and keeps the gain
        fits = [(0, 1760)] * 2 if mode == "shared" else [(100.5, 218.9), (400, 880)]
        np.testing.assert_allclose(ranges(), fits)
        v.set_scale("signal", limits=(700, 900))
        v.set_scale("signal")
        np.testing.assert_allclose(ranges(), [(0, 1760)] * 2)


def test_a_locked_stack_keeps_its_ranges_when_columns_change():
    loud = np.r_[np.ones(10), np.full(10, 10)] * (-1) ** np.arange(20)
    data = nap.TsdFrame(t=np.arange(20), d=loud[:, None] * [1, 2, 3], columns=list("abc"))
    with open_viewer({"signal": data}, center=4, span=6) as v:
        v.set_scale("signal", "independent")
        v.refit("signal")
        v.set_columns("signal", ["b", "c"])
        draw(v)
        panel = v.panels[0]
        v.seek(15)
        v.set_columns("signal", ["a", "b"])
        draw(v)
        # Column b keeps its range. Column a is new, so it fits once and then holds.
        assert panel.scale.locked
        assert [row.span for row in panel.scale._rows] == pytest.approx([22, 4.4])
        v.seek(4)
        draw(v)
        assert [row.span for row in panel.scale._rows] == pytest.approx([22, 4.4])


def test_widgets_use_the_palette_and_tooltips_have_room(monkeypatch):
    padding = {}
    tooltip = imgui.set_item_tooltip

    def record(text):
        padding[text.partition(" (")[0]] = tuple(imgui.get_style().window_padding)
        tooltip(text)

    monkeypatch.setattr(imgui, "set_item_tooltip", record)
    with open_viewer(
        {"signal": nap.Tsd(t=[0, 1], d=[0, 1])}, center=0.5, span=1, theme="light"
    ) as v:
        draw(v)
        point(v)
        assert padding["Close"] == padding["Play or pause"] == (8, 8)

        def color(style, slot):
            return tuple(style.color_(getattr(imgui.Col_, slot)))

        style, default = imgui.get_style(), imgui.Style()
        for slot in (
            "input_text_cursor",
            "text_selected_bg",
            "scrollbar_bg",
            "scrollbar_grab",
            "nav_cursor",
        ):
            assert color(style, slot) != color(default, slot)
        # Selected text shows that typing replaces the time.
        assert color(style, "text_selected_bg") != color(style, "frame_bg")


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_quiet_words_are_readable_on_every_menu_surface(theme):
    from viz.style.theme import mesh_colors, palette, rgba

    colors = palette(theme)
    surfaces = colors.surface, colors.raised, colors.hover
    light = mesh_colors(rgba([colors.hint, *surfaces]))[:, :3] @ [0.2126, 0.7152, 0.0722] + 0.05
    ratios = light[0] / light[1:]
    assert np.maximum(ratios, 1 / ratios).min() >= 4.5  # WCAG AA for small text


def test_literal_names_in_the_session_and_corner(widgets):
    # A double hash hides text in ImGui and a triple hash resets the widget ID.
    names = ("A##probe", "A###second", "B###second")
    with open_viewer({name: nap.Ts(t=[0, 2]) for name in names}, center=1, span=2) as v:
        strike(v, "d", "d")
        refresh(v, widgets)
        for i, name in enumerate(names):
            menu(v, widgets, f"shown{i}")
            assert not v.views[name].visible
            assert sum(p.visible for p in v.panels) == 2
            menu(v, widgets, f"view{i}")
            assert v.views[name].visible
        strike(v, "Escape")
        first, second, third = v.panels
        corner_menu(v, widgets, second, "Hide")
        assert v.time_panels == [first, third]
        point(v, *spot(third))
        menu(v, widgets, icons.ICON_FA_XMARK)
        assert v.time_panels == [first]


def test_the_bar_plays_and_takes_back_a_speed_or_a_loop(widgets, wall):
    with open_viewer({"lfp": nap.Tsd(t=np.arange(200) / 10, d=np.arange(200.0))}) as v:
        refresh(v, widgets)
        assert "looping" not in widgets
        for press in (lambda: strike(v, " ", " "), lambda: click(v, widgets["play"])):
            for playing in (True, False):
                press()
                assert v.playing == playing
        enter(v, widgets, "speed", "4")
        assert v.speed == 4
        time, step = v.time, v.span / 4
        menu(v, widgets, "next", "next", "previous")
        assert v.time == pytest.approx(time + step)
        v.loop = 4, 6
        strike(v, "Escape")
        refresh(v, widgets)
        double_click(v, widgets["speed"])
        menu(v, widgets, "looping")
        assert v.speed == 1 and v.loop is None


def test_the_bar_takes_the_length_of_the_window(widgets):
    """It changes around the cursor, and no length leaves the window without any time."""
    with open_viewer({"lfp": nap.Tsd(t=np.arange(60000) / 100, d=np.zeros(60000))}) as v:
        refresh(v, widgets)
        opening = v.span
        v.seek(300)
        v.figure.imgui_renderer.backend.io.mouse_double_click_time = 0  # one click at a time
        for typed, seconds in {
            "2": 2,
            "500 ms": 0.5,
            "2 min": 120,
            "-3": 120,
            "x": 120,
        }.items():
            enter(v, widgets, "span", typed)
            assert v.span == pytest.approx(seconds) and v.time == 300
            assert v._window.bounds[0] <= 300 <= v._window.bounds[1]
        x, y = middle(widgets["span"])
        drag(v, y, x, x - 60)
        assert v.span == pytest.approx(120 / np.e)
        refresh(v, widgets)
        double_click(v, widgets["span"])
        assert v.span == pytest.approx(opening)


def test_a_right_click_on_a_name_offers_only_what_its_view_can_do(widgets, entries):
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 4], [2, 6], [3, 5]])
    objects = {
        "Place": frame,
        "Speed": frame,
        "Units": nap.TsGroup({0: nap.Ts(t=[0, 1]), 1: nap.Ts(t=[0, 2])}),
        "Licks": nap.Ts(t=[0, 2]),
    }
    with open_viewer(objects, center=1, span=2) as v:
        v.set_state_space("Place", 0, 1)
        draw(v)

        def offered(name):
            """The entries of its menu, and whether they can be chosen."""
            entries.clear()
            corner_menu(v, widgets, v.views[name])
            strike(v, "Escape")
            return {label: enabled for label, (_, _, enabled) in entries.items()}

        place, speed, units, licks = map(offered, objects)
        assert "Fit to the data" in place and "Fit to the data" in speed
        assert "Fit to the data" not in units | licks  # ticks have no range to fit
        v.maximize("Speed")
        assert set(offered("Speed")) == {
            "Inspect",
            "Fit to the data",
            "Bring the others back",
            "Hide",
            "Copy as Python",
        }
        for name in ("Place", "Speed", "Units"):
            v.hide(name)
        assert set(offered("Licks")) == {"Inspect", "Hide", "Copy as Python"}


def test_the_menu_of_a_name_inspects_maximizes_and_hides_that_view(widgets, entries):
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 4], [2, 6], [3, 5]])
    objects = dict.fromkeys(("Paw", "Nose", "Speed", "Pupil"), frame)
    with open_viewer(objects, center=1, span=2) as v:
        for name in ("Paw", "Nose"):
            v.set_state_space(name, 0, 1)
        draw(v)
        paw, nose, speed, pupil = v.panels
        inspector = v.controls.inspector

        corner_menu(v, widgets, pupil, "Inspect")
        assert inspector.view is pupil
        corner_menu(v, widgets, speed)
        assert entries["Inspect"] == ("I", False, True)
        strike(v, "Escape")
        corner_menu(v, widgets, pupil)
        assert entries["Inspect"] == ("I", True, True)  # checked while it is open
        menu(v, widgets, "Inspect")
        assert inspector.view is None

        corner_menu(v, widgets, pupil, "Fill the window")
        assert v.time_panels == [pupil] and not v.tiles
        corner_menu(v, widgets, pupil, "Bring the others back")
        assert v.time_panels == [speed, pupil] and v.tiles == [paw, nose]

        v.inspect("Speed")
        draw(v)
        corner_menu(v, widgets, pupil, "Hide")
        assert v.time_panels == [speed] and inspector.view is speed
        corner_menu(v, widgets, speed, "Hide")
        assert not v.time_panels and inspector.view is None


def test_areas_offer_no_fit_because_their_shares_always_fill_the_plot(widgets):
    share = np.linspace(0.1, 0.9, 50)
    states = nap.TsdFrame(t=np.arange(50), d=np.c_[share, 1 - share], columns=["Rest", "Run"])
    with open_viewer({"States": states}, center=25, span=50) as v:
        draw(v)
        states = v.panels[0]
        before = np.array(v.figure.canvas.draw())
        v.refit("States")
        draw(v)
        np.testing.assert_array_equal(v.figure.canvas.draw(), before)
        corner_menu(v, widgets, states)
        assert "Hide" in widgets and "Fit to the data" not in widgets


def test_the_name_of_bands_without_their_own_view_leads_to_all_of_them(widgets):
    trace = nap.Tsd(t=[0, 5, 10], d=[0, 1, 0])
    laps = nap.IntervalSet([1, 6], [3, 9])
    with open_viewer({"Speed": trace, "Laps": laps}, center=5, span=10) as v:
        v.add_layer("Speed", source="Laps")
        v.hide("Laps")
        draw(v)
        _, laps = v.panels
        calls = overlaid(v)  # the second name in the corner, after a value
        x, y = next(q[0] for name, q in calls if name == "add_text" and q[2] == "Laps")
        drag(v, y + 6, x + 4)
        assert v.controls.inspector.view is laps and not laps.visible
        v.inspect()
        right_click(v, x + 4, y + 6)
        refresh(v, widgets)
        assert "Inspect" in widgets
        menu(v, widgets, "Show in its own view")
        assert laps.visible


def open_laps():
    """A trace of 10 s and two laps on top of it, the second one from 6 to 9 s."""
    trace = nap.Tsd(t=np.linspace(0, 10, 101), d=np.zeros(101))
    laps = nap.IntervalSet([1, 6], [3, 9], metadata={"side": ["Left", "Right"]})
    viewer = viz.show({"Speed": trace, "Laps": laps}, center=5, span=10)
    viewer.add_layer("Speed", source="Laps")
    return closing_viewer(viewer)


def test_a_right_click_on_an_interval_frames_all_of_it(widgets):
    with open_laps() as v:
        v.seek(6, span=2)
        draw(v)
        speed = v.views["Speed"]
        right_click(v, *spot(speed, x=0.3))  # at 5.6 s, before the lap
        refresh(v, widgets)
        assert "Fit interval" not in widgets
        right_click(v, *spot(speed, x=0.9))  # at 6.8 s, while its end is out of view
        refresh(v, widgets)
        menu(v, widgets, "Fit interval")
        assert v.center == 7.5 and v.span == pytest.approx(1.3 * 3)
        assert "Fit interval" not in widgets
        strike(v, "Backspace")
        assert (v.center, v.span) == (6, 2)


def test_the_menu_of_an_interval_closes_once_its_label_is_hidden(widgets):
    with open_laps() as v:
        draw(v)
        right_click(v, *spot(v.views["Speed"], x=0.75))
        v.set_category_visible("Laps", "Left", False)
        refresh(v, widgets)
        assert "Fit interval" in widgets  # another label
        v.show_categories("Laps")
        v.set_category_visible("Laps", "Right", False)
        refresh(v, widgets)
        assert "Fit interval" not in widgets


def test_the_menu_of_an_interval_closes_with_its_plot(widgets):
    with open_laps() as v:
        draw(v)
        right_click(v, *spot(v.views["Speed"], x=0.75))
        refresh(v, widgets)
        assert "Fit interval" in widgets
        v.hide("Speed")
        refresh(v, widgets)
        assert "Fit interval" not in widgets


def test_the_key_i_opens_the_view_clicked_last_and_closes_it():
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 4], [2, 6], [3, 5]])
    objects = dict.fromkeys(("Speed", "Pupil", "Paw"), frame)
    with open_viewer(objects, center=1, span=2) as v:
        draw(v)
        speed, pupil, paw = v.panels

        def press_i():
            strike(v, "i", "i")
            return v.controls.inspector.view

        assert press_i() is speed and press_i() is None
        click(v, (spot(paw), spot(paw)))
        strike(v, "Escape")
        point(v, *spot(speed))  # the pointer chooses no view
        assert v.selected is None and press_i() is paw and press_i() is None
        v.inspect("Pupil")
        v.inspect()
        assert press_i() is pupil and press_i() is None
        v.hide("Pupil")
        assert press_i() is speed and press_i() is None


def test_escape_lets_go_of_one_thing_at_a_time_and_never_of_the_window(widgets):
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 4], [2, 6], [3, 5]])
    with open_viewer({"Speed": frame, "Pupil": frame}, center=1, span=2) as v:
        draw(v)
        pupil = v.views["Pupil"]
        click(v, (spot(pupil), spot(pupil)))
        v.maximize("Pupil")
        inspect(v, widgets, "Pupil")
        menu(v, widgets, "source")

        def held():
            refresh(v, widgets)
            states = {
                "list": bool(v.controls.pickers.open),
                "find": v.controls.find.opened,
                "selection": v.selected is pupil,
                "maximized": v.maximized is pupil,
                "inspector": v.controls.inspector.view is pupil,
            }
            return [name for name, on in states.items() if on]

        assert held() == ["list", "selection", "maximized", "inspector"]
        strike(v, "Escape")
        draw(v)  # the field gives the keyboard back
        strike(v, "?", "?")
        rest = ["find", "selection", "maximized", "inspector"]
        while rest:
            assert held() == rest
            strike(v, "Escape")
            rest.pop(0)
        for _ in range(2):
            strike(v, "Escape")
        assert not held() and not v.figure.canvas.get_closed()


def test_escape_skips_a_selection_that_is_out_of_sight():
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 4], [2, 6], [3, 5]])
    with open_viewer({"Speed": frame, "Pupil": frame}, center=1, span=2) as v:
        draw(v)
        speed = v.views["Speed"]
        click(v, (spot(speed), spot(speed)))
        assert v.selected is speed
        v.inspect("Pupil")
        v.hide("Speed")
        draw(v)
        strike(v, "Escape")
        assert v.controls.inspector.view is None


def test_escape_in_the_drag_of_a_divider_lets_go_of_the_drag_alone():
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 4], [2, 6], [3, 5]])
    with open_viewer({"Speed": frame, "Pupil": frame}, center=1, span=2) as v:
        v.inspect("Speed")
        draw(v)
        speed, pupil = v.panels
        click(v, (spot(speed), spot(speed)))
        assert v.selected is speed
        y = pupil.subplot.frame.rect[1]
        sweep(v, (200, y), (200, y + 80))
        assert pupil.subplot.frame.rect[1] == pytest.approx(y + 80)
        strike(v, "Escape")
        assert pupil.subplot.frame.rect[1] == pytest.approx(y)
        assert v.selected is speed and v.controls.inspector.view is speed


def test_a_click_on_a_border_chooses_no_sizes():
    trace = nap.Tsd(t=np.arange(20), d=np.arange(20))
    with open_viewer({"Speed": trace, "Pupil": trace}, center=10, span=4) as v:
        draw(v)
        y = v.panels[1].subplot.frame.rect[1]
        sweep(v, (200, y), (200, y))
        release(v, 200, y)
        assert v.layout.automatic and v.code() == ""


def test_escape_ends_a_drag_alone_also_beside_another_viewer():
    trace = nap.Tsd(t=np.arange(20), d=np.arange(20))
    objects = {"Speed": trace, "licks": nap.Ts([9, 10, 11])}
    with open_viewer(objects, center=10, span=4) as v, open_viewer({"Pupil": trace}) as other:
        draw(v)
        v._select(v.views["licks"], 1)
        x, y = spot(v.views["Speed"])
        sweep(v, (x, y), (x - 80, y))
        draw(other)
        strike(v, "Escape")
        release(v, x - 80, y)
        assert v.selected is v.views["licks"]


def test_a_border_follows_its_own_button_alone_and_notices_a_lost_release():
    trace = nap.Tsd(t=np.arange(20), d=np.arange(20))
    with open_viewer({"Speed": trace, "Pupil": trace}, center=10, span=4) as v:
        draw(v)
        speed, pupil = v.panels
        y = pupil.subplot.frame.rect[1]
        sweep(v, (200, y), (200, y + 40))
        send(v, "pointer_down", x=200, y=y + 40, button=2, buttons=(1, 2))
        send(v, "pointer_up", x=200, y=y + 40, button=2, buttons=(1,))
        pull_to(v, 200, y + 80)
        assert pupil.subplot.frame.rect[1] == pytest.approx(y + 80)
        point(v, 200, y + 160)  # without a button, so another window got the release
        assert pupil.subplot.frame.rect[1] == pytest.approx(y + 80)
        drag(v, 14, 20)  # a click on the first name
        assert v.controls.inspector.view is speed


def test_hiding_a_view_while_its_name_is_held_leaves_the_others_usable():
    trace = nap.Tsd(t=np.arange(20), d=np.arange(20))
    with open_viewer({"Speed": trace, "Pupil": trace, "Paw": trace}, center=10, span=4) as v:
        draw(v)
        hold(v, v.views["Speed"], (300, 600))
        v.hide("Speed")
        draw(v)
        release(v, 300, 600)
        assert not v.views["Speed"].visible
        drag(v, 300, 400, 420, 480)
        assert v.center < 10


def test_a_drag_from_the_first_column_of_the_window_pans_without_a_warning(recwarn):
    trace = nap.Tsd(t=np.arange(20), d=np.arange(20))
    with open_viewer({"Speed": trace}, center=10, span=4) as v:
        draw(v)
        drag(v, 200, 0, 60, 120)
        assert v.center < 10
        assert not [w.message for w in recwarn if w.category is RuntimeWarning]


def test_shortcuts_wait_while_a_field_or_a_list_has_the_keyboard(widgets):
    from viz.interface.controls import KEYS

    count = 14  # enough rows and fields for a search field
    frame = nap.TsdFrame(
        t=np.arange(20), d=np.ones((20, 1)) * np.arange(count), metadata={"depth": range(count)}
    )
    objects = {"Signals": frame, "Laps": nap.IntervalSet([4, 12], [8, 18])}
    with open_viewer(objects, center=6, span=4) as v:
        draw(v)
        signals = v.views["Signals"]
        click(v, (spot(signals), spot(signals)))
        inspect(v, widgets, "Signals")

        def state():
            look = v.guides, v.theme, v.controls.find.opened, signals.scale.gain
            clock = v._window, v.playing, v.speed, v.loop
            return *clock, *look, v.selected, v.controls.inspector.view

        before = state()
        assert v.selected is signals
        for open_it in (
            lambda: click(v, widgets["ruler1"]),  # on the time of the cursor
            lambda: click(v, widgets["##rows"]),
            lambda: menu(v, widgets, "color"),  # has a text field
            lambda: menu(v, widgets, "source"),  # has none
            lambda: corner_menu(v, widgets, signals),
        ):
            while imgui.get_current_context().input_events_queue.size():
                draw(v)  # ImGui spreads keys that come at once over several frames
            refresh(v, widgets)
            open_it()
            for _ in range(2):
                draw(v)  # the time field gets the keyboard two frames later
            is_open = imgui.is_popup_open("", imgui.PopupFlags_.any_popup)
            assert is_open or imgui.get_io().want_text_input
            for event in (event for shortcut in KEYS for event in shortcut.events):
                if event.endswith("Tab"):
                    continue  # it leaves a field, see test_steps.py
                *held, key = [event] if len(event) == 1 else event.split("+")
                strike(v, key, *(key if len(key) == 1 else ()), modifiers=tuple(held))
                assert state() == before, event


def test_a_number_typed_at_once_reaches_its_field_alone(widgets):
    trace = nap.Tsd(t=np.arange(-20, 20), d=np.arange(40))
    with open_viewer({"Speed": trace}, center=6, span=4) as v:
        refresh(v, widgets)
        click(v, widgets["ruler0"])
        draw(v)  # from here on the field takes what is typed
        write(v, "-3")
        strike(v, "Enter")
        assert v.center == -3 and v.views["Speed"].scale.gain == 1


def test_alt_scroll_sizes_what_lies_under_the_pointer_without_zooming():
    t = np.linspace(0, 10, 201)
    frame = nap.TsdFrame(t=t, d=np.c_[np.sin(t), np.cos(t)])
    objects = {
        "Traces": frame,
        "Image": frame,
        "Units": nap.TsGroup({0: nap.Ts(t[::9]), 1: nap.Ts(t[::7])}),
        "Laps": nap.IntervalSet([1, 6], [3, 9]),
        "Naps": nap.IntervalSet([3], [5]),
    }
    with open_viewer(objects, center=5, span=10) as v:
        v.set_heatmap("Image")
        draw(v)
        traces, image, units, laps, _ = v.panels
        window, reads = v._window, log_reads(v)
        low, high = image.paint.limits

        scroll(v, traces, 1, "Alt")
        assert traces.scale.gain == pytest.approx(np.exp(0.4)) and traces.marks.width == 1
        scroll(v, image, 1, "Alt")
        assert low < image.paint.limits[0] < image.paint.limits[1] < high
        assert image.scale.gain == 1
        scroll(v, units, 1, "Alt")
        assert units.marks.height > 1 and units.marks.width == 1
        scroll(v, units, 1, "Alt", "Shift", sideways=True)  # how macOS turns it with Shift
        assert units.marks.width > 1
        v.set_marks("Units", height=6)  # more than the wheel would give
        scroll(v, units, 1, "Alt")
        assert units.marks.height == 6
        scroll(v, traces, -1, "Alt", "Shift")
        assert traces.marks.width < 1
        scroll(v, laps, 1, "Alt")  # a band has no height of its own
        assert v._window == window and not reads
        scroll(v, laps, 1)
        assert v.span < 10


def test_a_modifier_that_changed_in_another_window_is_known_here():
    """A notebook sees only the keys that go down or up while its figure has them."""
    speed = nap.Tsd(t=np.arange(20.0), d=np.arange(20.0))
    with open_viewer({"speed": speed}, center=10, span=4) as v:
        draw(v)
        view = v.views["speed"]
        x, y = spot(view)
        send(v, "key_down", key="Alt", modifiers=("Alt",))
        scroll(v, view, -4)
        assert v.span == 8 and view.scale.gain == 1
        send(v, "key_down", key="Shift", modifiers=("Shift",))
        drag(v, y, x, x - 100)
        assert v.range is None and v.center > 10
        send(v, "wheel", x=x, y=y, dx=0, dy=100, modifiers=("Alt",))
        assert v.span == 8 and view.scale.gain != 1
        send(v, "key_down", key="Control", modifiers=("Control",))
        strike(v, "/", "/")
        draw(v)
        strike(v, "s", "s")
        assert v.controls.find._text == "s"


def test_alt_scroll_leaves_an_angle_its_whole_turn():
    phase = np.linspace(0, 6.28, 50)
    frame = nap.TsdFrame(t=np.arange(50), d=np.c_[phase, phase[::-1]])
    with open_viewer({"Phase": frame}, center=25, span=50, units={"Phase": "rad"}) as v:
        v.set_heatmap("Phase")
        draw(v)
        phase = v.panels[0]
        assert phase.paint.map.kind == "cyclic"
        assert phase.paint.limits == pytest.approx((0, 2 * np.pi))
        scroll(v, phase, 1, "Alt")
        assert phase.paint.limits == pytest.approx((0, 2 * np.pi))


def test_alt_scroll_never_squeezes_the_colors_of_an_image_into_one_value():
    data = np.linspace(1000, 1010, 100).reshape(50, 2)
    with open_viewer(
        {"Voltage": nap.TsdFrame(t=np.arange(50), d=data)}, center=25, span=50
    ) as v:
        v.set_heatmap("Voltage")
        draw(v)
        voltage = v.panels[0]
        for _ in range(20):
            scroll(v, voltage, 5, "Alt")
        low, high = voltage.paint.limits
        assert low < high


def test_a_refused_order_does_not_break_the_next_change_of_the_view():
    frame = nap.TsdFrame(t=[0, 1, 2], d=[[1, 4], [2, 6], [3, 5]])
    with open_viewer({"Place": frame, "Speed": frame}, center=1, span=2) as v:
        with pytest.raises(ValueError, match="dpeth"):
            v.sort_by("Place", "dpeth")
        v.set_state_space("Place", 0, 1)
        draw(v)
        v.set_heatmap("Place")
        draw(v)
        assert v.views["Place"].view_type == "Image"
