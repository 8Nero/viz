"""The inspector: its place beside the plots, and the controls of a view and its layers."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

from tests._offscreen import (
    click,
    corner_menu,
    double_click,
    drag,
    draw,
    enter,
    hover,
    inspect,
    log_reads,
    menu,
    middle,
    open_viewer,
    pending_read,
    point,
    refresh,
    send,
    start_typing,
    strike,
    value_range,
    write,
)
from viz.style.overlays import corner

pytestmark = pytest.mark.usefixtures("offscreen")

TIMES = np.arange(0, 20, 0.1)


def wave(low=0.0, high=10.0):
    """A trace that switches between two values, so that its fitted range is exact."""
    return nap.Tsd(TIMES, np.where(np.arange(len(TIMES)) % 20 < 10, low, high))


def frame(columns="abc", **fields):
    """Columns of different sizes, so that rows of their own look unlike a shared range."""
    values = np.sin(TIMES)[:, None] * np.arange(1, len(columns) + 1)
    return nap.TsdFrame(TIMES, values, columns=list(columns), metadata=fields)


def shares(columns):
    """Probabilities: the columns add up to one at every time."""
    values = np.random.default_rng(0).random((len(TIMES), len(columns)))
    return nap.TsdFrame(TIMES, values / values.sum(axis=1, keepdims=True), columns=columns)


def raster():
    """Units that fire one after the other, two times each."""
    return nap.TsGroup(
        {unit: nap.Ts([unit, unit + 0.5]) for unit in (2, 5, 7, 9)},
        time_support=nap.IntervalSet(0, 10),
        metadata={"depth": [30.5, np.nan, 10.5, 40.5], "region": ["b", "a", "b", "c"]},
    )


def heights(panel):
    """Where each unit of the raster is drawn, in rows from the top."""
    return (-panel.primary.graphic.data.value[:8:2, 1]).tolist()


def laps(*starts):
    starts = np.array(starts or (1, 5, 12), dtype=float)
    return nap.IntervalSet(starts, starts + 1)


@contextmanager
def inspected(widgets, objects, name, size=None, **options):
    """A viewer with an open inspector, where two presses in a row are no double-click."""
    with open_viewer(objects, **options) as v:
        v.figure.imgui_renderer.backend.io.mouse_double_click_time = 0
        if size:
            v.figure.canvas.set_logical_size(*size)
        inspect(v, widgets, name)
        yield v


@contextmanager
def nothing_read(v):
    """Neither move the clock nor read the data again."""
    reads, window = log_reads(v), v._window
    yield
    assert not reads and v._window == window


def pull(v, widgets, role, pixels):
    """Drag a control sideways."""
    x, y = middle(widgets[role])
    drag(v, y, x, x + pixels / 2, x + pixels)
    refresh(v, widgets)


def type_in(v, widgets, role, text):
    enter(v, widgets, role, text)
    for _ in text:  # ImGui takes one key per frame
        draw(v)
    refresh(v, widgets)


def twice(v, widgets, role):
    double_click(v, widgets[role])
    refresh(v, widgets)


def edges(v):
    """How far the plots on screen reach to the right."""
    rects = [view.subplot.viewport.rect for view in v.views.values() if view.visible]
    return {left + width for left, _, width, _ in rects}


def line(layer):
    """The vertices of a line as they are drawn."""
    data = layer.graphic.data
    return data.value[: data.buffer.draw_range[1], :2]


# Its place.


def test_the_plots_give_up_the_width_of_the_inspector_and_get_it_back(widgets):
    objects = {"speed": wave(), "place": frame("xy"), "licks": nap.Ts(TIMES[::7])}
    with open_viewer(objects) as v:
        v.set_state_space("place", "x", "y")
        draw(v)
        time = v.center, v.span
        assert max(edges(v)) == 1280
        for name in objects:
            inspect(v, widgets, name)
            assert v.controls.inspector.view is v.views[name]
            assert max(edges(v)) == 1280 - v.controls.inspector.size < 1280
            assert widgets["close"][1].x <= 1280
        v.inspect()
        draw(v)
        assert max(edges(v)) == 1280 and (v.center, v.span) == time


def test_only_a_view_on_screen_can_be_inspected():
    with open_viewer({"speed": wave(), "licks": nap.Ts(TIMES[::7])}) as v:
        v.hide("licks")
        for before in (None, "speed"):
            v.inspect(before)
            with pytest.raises(ValueError, match="Show licks"):
                v.inspect("licks")
            with pytest.raises(ValueError, match="No view is called 'lick'"):
                v.inspect("lick")
            draw(v)
            assert v.controls.inspector.view is v.views.get(before)


def test_the_border_moves_between_two_limits_and_a_double_click_resets_it(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v:
        inspector, time = v.controls.inspector, (v.center, v.span)
        usual = inspector.size
        pull(v, widgets, "###border", -60)
        assert inspector.size == usual + 60 and edges(v) == {1280 - usual - 60}
        found = []
        for pixels in (-2000, -300, 2000, 300):  # the long ones end outside of the window
            pull(v, widgets, "###border", pixels)
            found.append(inspector.size)
        widest, still_widest, narrowest, still_narrowest = found
        assert narrowest == still_narrowest < usual < widest == still_widest < 0.6 * 1280
        twice(v, widgets, "###border")
        assert inspector.size == usual and (v.center, v.span) == time


def test_a_small_window_keeps_two_fifths_for_the_plots(widgets):
    with inspected(widgets, {"speed": wave(), "lfp": frame()}, "lfp") as v:
        inspector = v.controls.inspector
        pull(v, widgets, "###border", -300)
        wide = inspector.size
        for size in ((640, 420), (380, 280)):
            v.figure.canvas.set_logical_size(*size)
            refresh(v, widgets)
            assert edges(v) == {size[0] - inspector.size}
            assert inspector.size == int(0.6 * size[0])
            assert all(right.x <= size[0] for _, right in widgets.values())
        v.figure.canvas.set_logical_size(1280, 800)
        draw(v)
        assert inspector.size == wide


def test_the_border_follows_the_pointer_after_the_window_shrank(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v:
        pull(v, widgets, "###border", -300)
        v.figure.canvas.set_logical_size(640, 420)
        refresh(v, widgets)
        before = v.controls.inspector.size
        pull(v, widgets, "###border", 50)
        assert v.controls.inspector.size == before - 50


def test_a_click_on_the_border_leaves_the_width_alone(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v:
        usual = v.controls.inspector.size
        v.figure.canvas.set_logical_size(380, 280)
        refresh(v, widgets)
        click(v, widgets["###border"])
        v.figure.canvas.set_logical_size(1280, 800)
        draw(v)
        assert v.controls.inspector.size == usual


def test_the_inspector_goes_along_with_maximize_and_closes_with_its_view(widgets):
    objects = {"raw": wave(), "filtered": wave(), "licks": nap.Ts(TIMES[::7])}
    with inspected(widgets, objects, "raw") as v:
        inspector = v.controls.inspector
        v.maximize("licks")
        draw(v)
        assert inspector.view is v.views["licks"]
        v.maximize()
        draw(v)
        assert inspector.view is v.views["licks"]
        v.hide("licks")
        draw(v)
        assert inspector.view is None and edges(v) == {1280}
        # A view without a plot of its own is on screen for as long as another one draws it.
        v.add_layer("raw", source="filtered")
        v.hide("filtered")
        v.inspect("filtered")
        draw(v)
        assert inspector.view is v.views["filtered"]
        v.remove_layer("raw", "filtered")
        draw(v)
        assert inspector.view is None and edges(v) == {1280}


def test_each_view_keeps_its_place_in_a_long_inspector(widgets):
    objects = dict.fromkeys(("lfp", "again"), frame("abcdefgh", depth=np.arange(8) / 2))
    with inspected(widgets, objects, "lfp", size=(640, 420)) as v:

        def top():
            refresh(v, widgets)
            return widgets["close"][0].y

        start, span = top(), v.span
        point(v, 560, 200)  # over the settings, because the table scrolls by itself
        for _ in range(3):
            send(v, "wheel", x=560, y=200, dx=0, dy=60)
        scrolled = top()
        assert scrolled < start and v.span == span
        v.inspect("again")
        assert top() == start
        v.inspect("lfp")
        assert top() == scrolled


def test_a_second_click_on_the_cross_does_nothing_to_the_plot_below(widgets):
    """The cross that hides the first plot lies where the one of the inspector was."""
    with inspected(widgets, {"speed": wave(), "lfp": frame()}, "lfp") as v:
        clock = v.center, v.span
        twice(v, widgets, "close")
        assert v.controls.inspector.view is None and (v.center, v.span) == clock
        assert all(view.visible for view in v.views.values())


# How a view is drawn.


def test_frames_offer_the_looks_that_suit_their_columns(widgets):
    objects = {
        "plain": (frame(), ["Traces", "Image", "Path"]),
        "single": (frame("a"), ["Traces", "Image"]),
        "twins": (frame("aa"), ["Traces", "Image"]),
        "states": (shares(["rest", "run", "groom"]), ["Traces", "Image", "Areas", "Path"]),
        "decoded": (shares(np.arange(20) * 5 + 2.5), ["Traces", "Image", "Areas", "Path"]),
    }
    data = {name: source for name, (source, _) in objects.items()}
    with inspected(widgets, data, "plain", theme="light") as v:
        for name, (_, looks) in objects.items():
            inspect(v, widgets, name)
            offered = {"Areas", "Traces", "Image", "Path"} & widgets.keys()
            assert sorted(offered, key=lambda look: widgets[look][0].x) == looks
            opened = {"states": "Areas", "decoded": "Image"}.get(name, "Traces")
            assert v.views[name].view_type == opened
            for look in reversed(looks):
                menu(v, widgets, look)
                assert v.views[name].view_type == look


def test_every_look_keeps_its_own_settings(widgets):
    with inspected(widgets, {"lfp": frame("abcd", depth=[4.5, 1.5, 3.5, 2.5])}, "lfp") as v:
        panel = v.views["lfp"]

        def settings():
            """What was chosen for the look in use, after its colors and the order of all."""
            paint = panel.paint
            kept = paint.by, paint.map.name, paint.limits, panel.order.tolist()
            if panel.view_type == "Image":
                return *kept, panel.statistic
            if panel.view_type == "Path":
                return *kept, panel.state.options
            scale, rows = panel.scale, [panel.scale.row(i) for i in range(4)]
            ranges = [(row.center, row.span) for row in rows]
            return *kept, scale.independent, scale.locked, scale.gain, ranges, panel.marks

        chosen = {}
        menu(v, widgets, "depth", "depth", "Each row", "style", "Dots")
        v.set_scale("lfp", "independent", locked=True)
        refresh(v, widgets)
        type_in(v, widgets, "width", "3")
        strike(v, "Escape")
        refresh(v, widgets)
        type_in(v, widgets, "gain", "2")
        v.set_color("lfp", by="depth", cmap="magma", limits=(1, 4))
        chosen["Traces"] = settings()
        menu(v, widgets, "Image", "RMS")
        v.set_color("lfp", cmap="cividis", limits=(0, 2))
        chosen["Image"] = settings()
        menu(v, widgets, "Path", "X", "c", "style", "equal")
        strike(v, "Escape")
        refresh(v, widgets)
        type_in(v, widgets, "trail", "3")
        v.set_color("lfp", by="time", cmap="plasma")
        chosen["Path"] = settings()
        assert chosen["Traces"][:-2] == ("depth", "magma", (1, 4), [0, 2, 3, 1], True, True, 2)
        assert chosen["Image"] == ("value", "cividis", (0, 2), [0, 2, 3, 1], "rms")
        for look in ("Traces", "Path", "Image", "Traces"):
            menu(v, widgets, look)
            assert settings() == chosen[look]


def test_the_ends_of_a_trace_can_be_dragged_typed_and_let_go(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v, nothing_read(v):
        panel = v.views["speed"]
        fitted = value_range(panel)
        assert fitted == pytest.approx((-0.5, 10.5))
        pull(v, widgets, "range1", 80)  # half of the range
        assert value_range(panel) == pytest.approx((-0.5, 16)) and panel.scale.locked
        pull(v, widgets, "range0", -80)
        assert value_range(panel) == pytest.approx((-8.75, 16))
        type_in(v, widgets, "range0", "-5")
        type_in(v, widgets, "range1", "15")
        assert value_range(panel) == pytest.approx((-5, 15))
        for role, texts in {
            "range0": ("15", "20", "nan"),
            "range1": ("-5", "-9", "1e999"),
        }.items():
            for text in texts:
                type_in(v, widgets, role, text)
                assert value_range(panel) == pytest.approx((-5, 15))
        # A quarter of the row from the bottom is 0, three quarters are 10.
        drawn = line(panel.primary)[:, 1]
        assert np.unique(drawn[np.isfinite(drawn)]) == pytest.approx([-0.25, 0.25])
        twice(v, widgets, "range1")
        assert value_range(panel) == pytest.approx(fitted) and not panel.scale.locked


def test_a_typed_range_can_be_much_smaller_than_the_present_one(widgets):
    data = np.sin(TIMES)
    data[30] = 1000  # an artifact that hides the signal
    with inspected(widgets, {"speed": nap.Tsd(TIMES, data)}, "speed") as v:
        type_in(v, widgets, "range0", "-2")
        type_in(v, widgets, "range1", "2")
        assert value_range(v.views["speed"]) == pytest.approx((-2, 2))


def test_a_long_number_is_typed_with_all_of_its_digits(widgets):
    clock = wave(12_345_678.0, 12_345_702.0)
    with inspected(widgets, {"clock": clock}, "clock") as v:
        v.set_scale("clock", limits=(12_345_678, 12_345_702))
        type_in(v, widgets, "range0", "")  # Enter at once keeps the number on show
        assert value_range(v.views["clock"]) == (12_345_678, 12_345_702)


def test_an_empty_number_and_a_double_click_are_automatic(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v:
        panel = v.views["speed"]
        for free in "empty", "double":
            type_in(v, widgets, "range1", "20")
            assert panel.scale.locked
            if free == "empty":
                start_typing(v, widgets, "range1", "")
                strike(v, "Backspace")
                strike(v, "Enter")
            else:  # the first of the two opens the field, which the second one meets
                twice(v, widgets, "range1")
            refresh(v, widgets)
            assert (
                not panel.scale.locked and "range1" in widgets and not v.controls.widgets.typing
            )


def test_rows_share_one_range_that_a_number_holds(widgets):
    with inspected(widgets, {"lfp": frame(range(400))}, "lfp") as v, nothing_read(v):
        scale = v.views["lfp"].scale
        fitted = scale.spacing
        type_in(v, widgets, "range", "50")
        assert value_range(v.views["lfp"]) == (-50, 50) and v.views["lfp"].scale.locked
        for text in ("0", "-3", "nan"):
            type_in(v, widgets, "range", text)
            assert value_range(v.views["lfp"]) == (-50, 50)
        pull(v, widgets, "range", -45)
        low, high = value_range(v.views["lfp"])
        assert -low == pytest.approx(high) and high == pytest.approx(50 * np.exp(0.5))
        twice(v, widgets, "range")
        assert v.views["lfp"].scale.spacing == fitted and not v.views["lfp"].scale.locked


def test_a_number_holds_the_range_of_rows_far_from_zero_around_each_of_them(widgets):
    t = np.arange(0, 10, 0.01)
    data = nap.TsdFrame(t=t, d=np.sin(9 * t)[:, None] + [1000, 2000, 3000])
    with inspected(widgets, {"raw": data}, "raw") as v, nothing_read(v):
        view = v.views["raw"]
        fitted = view.scale.spacing
        assert fitted == pytest.approx(2.2, rel=0.01)
        type_in(v, widgets, "range", "5")
        assert view.scale.locked and view.scale.spacing == pytest.approx(10)
        centers = [view.scale.row(i).center for i in range(3)]
        assert centers == pytest.approx([1000, 2000, 3000], abs=0.01)
        assert 'viewer.set_scale("raw", locked=True, gain=0.22)' in v.code()
        twice(v, widgets, "range")
        assert view.scale.spacing == fitted and not view.scale.locked


def test_gain_and_fit_follow_the_scale_in_use(widgets):
    data = nap.TsdFrame(t=[0, 1, 2], d=[[1, 100], [2, 102], [3, 101]])
    with inspected(widgets, {"place": data}, "place", center=1, span=2) as v:
        panel = v.views["place"]
        loaded = panel.primary.data
        with nothing_read(v):
            assert "range" in widgets and "gain" not in widgets
            menu(v, widgets, "Each row")
            assert "gain" in widgets and "range" not in widgets
            pull(v, widgets, "gain", 80)
            assert panel.scale.gain == pytest.approx(np.e)
            twice(v, widgets, "gain")
            assert panel.scale.gain == 1 and panel.scale.independent
            type_in(v, widgets, "gain", "2")
            for text in ("0", "-1", "nan"):
                type_in(v, widgets, "gain", text)
            v.set_scale("place", "independent", locked=True)
            refresh(v, widgets)
            assert panel.scale.locked and panel.scale.gain == 2
            # Each row fills half of its height with 2 or with 102 - 100.
            drawn = line(panel.primary)[:, 1].reshape(2, -1)[:, :3]
            assert np.ptp(drawn, axis=1) == pytest.approx(2 / 1.1, rel=1e-5)
            twice(v, widgets, "gain")
            assert not panel.scale.locked and panel.scale.gain == 1
            assert panel.scale.independent
            v.set_scale("place", "independent", locked=True)
            panel.set_gain(3)
            corner_menu(v, widgets, panel, "Fit to the data")
            assert panel.scale.locked and panel.scale.gain == 1
            assert panel.scale.independent and panel.primary.data is loaded
            menu(v, widgets, "Shared")
            assert not panel.scale.independent and "range" in widgets


def test_a_double_click_frees_a_range_that_was_fitted_to_a_window(widgets):
    data = nap.Tsd(TIMES, np.where(TIMES < 10, 1, 100) * np.sign(np.sin(3 * TIMES)))
    with inspected(widgets, {"speed": data}, "speed", center=4, span=4) as v:
        panel = v.views["speed"]
        usual = value_range(panel)
        assert usual == pytest.approx((-110, 110))
        v.refit("speed")
        small = value_range(panel)
        assert small == pytest.approx((-1.1, 1.1)) and panel.scale.locked
        v.seek(15)
        refresh(v, widgets)
        assert value_range(panel) == small
        twice(v, widgets, "spread")
        assert value_range(panel) == usual and not panel.scale.locked


def test_a_single_trace_offers_only_what_it_can_use(widgets):
    trace = nap.Tsd(t=[0, 1, 2], d=[0, 1, 2])
    objects = {"voltage": trace, "rate": trace, "trials": nap.IntervalSet(0.2, 0.8)}
    units = {"voltage": "V", "rate": "Hz"}
    with inspected(widgets, objects, "voltage", center=1, span=2, units=units) as v:
        assert {"range0", "range1", "spread", "style", "add"} <= widgets.keys()
        assert not {"Shared", "Each row", "gain", "range", "Traces"} & widgets.keys()
        menu(v, widgets, "add")
        assert "trials" in widgets and "rate" not in widgets  # which has another unit


def test_units_sort_turn_around_and_lie_on_a_scale(widgets):
    with inspected(widgets, {"units": raster()}, "units") as v, nothing_read(v):
        panel = v.views["units"]
        v.show_fields("units", "region", "depth")
        refresh(v, widgets)
        assert heights(panel) == [0, 1, 2, 3]
        menu(v, widgets, "region")
        assert heights(panel) == [1, 0, 2, 3]
        menu(v, widgets, "depth")
        assert heights(panel) == [1, 3, 0, 2]  # the one without a depth stays last
        menu(v, widgets, "depth")
        assert heights(panel) == [1, 3, 2, 0]
        menu(v, widgets, "More about depth", "on scale")
        strike(v, "Escape")
        refresh(v, widgets)
        first, missing, second, third = heights(panel)
        assert third < first < second < missing
        assert (second - first) / (first - third) == pytest.approx(
            (30.5 - 10.5) / (40.5 - 30.5)
        )
        v.sort_by("units", "depth", scale=True)
        menu(v, widgets, "depth")  # as for a depth below the surface
        turned = heights(panel)
        assert turned[2] < turned[0] < turned[3] < turned[1] == missing
        assert panel.order.tolist() == [2, 0, 3, 1]
        menu(v, widgets, "More about depth", "on scale")
        strike(v, "Escape")
        menu(v, widgets, "depth")
        assert heights(panel) == [1, 3, 2, 0]
        menu(v, widgets, "depth")
        assert heights(panel) == [0, 1, 2, 3]
        for by in ([], ["region"]):  # the scale brings its own order
            menu(v, widgets, *by, "More about depth", "on scale")
            strike(v, "Escape")
            refresh(v, widgets)
            assert panel.sort_field == "depth"
            assert heights(panel) == [first, missing, second, third]
            v.sort_by("units", None)


def test_units_in_their_given_order_turn_around_with_their_names(widgets):
    with inspected(widgets, {"units": raster()}, "units") as v, nothing_read(v):
        panel = v.views["units"]
        menu(v, widgets, "column0")
        assert list(panel.labels) == [9, 7, 5, 2]
        assert heights(panel) == [3, 2, 1, 0]


def test_sizes_reach_what_is_drawn_until_a_double_click_makes_them_automatic(widgets):
    units = nap.TsGroup({key: nap.Ts(TIMES[key::9]) for key in range(3)})
    objects = {"speed": wave(), "place": frame("xy"), "units": units, "laps": laps()}
    with inspected(widgets, objects, "speed") as v:
        v.set_state_space("place", "x", "y")
        v.show("laps")
        draw(v)
        speed, laps_, ticks = (v.views[name].primary for name in ("speed", "laps", "units"))
        path = v.views["place"].state
        drawn = {
            ("speed", "width"): lambda: speed.graphic.thickness,
            ("speed", "opacity"): lambda: speed.graphic.alpha,
            ("place", "width"): lambda: path.graphic.thickness,
            ("units", "height"): lambda: ticks.tick,
            ("units", "width"): lambda: ticks.graphic.edge_width,
            ("laps", "opacity"): lambda: laps_.graphic.world_object.material.opacity,
        }
        with nothing_read(v):
            for (name, role), size in drawn.items():
                inspect(v, widgets, name)
                menu(v, widgets, "style")
                usual = size()
                pull(v, widgets, role, -70)
                factor = 0.5 if role == "opacity" else np.exp(-70 / 80)
                assert size() == pytest.approx(factor * usual, rel=0.04)
                for text in ("0.75", "0", "-2", "nan"):  # only the first one is a size
                    type_in(v, widgets, role, text)
                    assert size() == pytest.approx(0.75 * usual, rel=0.02)
                twice(v, widgets, role)
                assert size() == usual
                strike(v, "Escape")


def test_a_drag_goes_on_from_a_size_that_only_typing_reaches(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v:
        menu(v, widgets, "style")
        for role, typed, out in ("width", 7, 9), ("width", 0.1, -9), ("opacity", 0.05, -9):
            type_in(v, widgets, role, str(typed))
            pull(v, widgets, role, out)
            assert getattr(v.views["speed"].marks, role) == typed
            pull(v, widgets, role, -out)
            assert typed < getattr(v.views["speed"].marks, role) < 0.2 or typed == 7
        type_in(v, widgets, "width", "7")
        pull(v, widgets, "width", -8)
        assert v.views["speed"].marks.width == pytest.approx(7 * np.exp(-0.1))


@pytest.mark.parametrize("way", ["the name of another plot", "inspect", "hide"])
def test_the_keys_come_back_when_the_control_of_a_half_typed_number_goes(widgets, way):
    with inspected(widgets, {"speed": wave(), "units": raster()}, "speed") as v:
        fitted = value_range(v.views["speed"])
        start_typing(v, widgets, "range1", "7")
        now = v.center
        strike(v, "ArrowRight")
        assert v.center == now  # the number has the keys
        if way == "inspect":
            v.inspect("units")
        elif way == "hide":
            v.hide("speed")
        else:
            x, y = corner(v.views["units"])
            drag(v, y + 4, x + 4)
        refresh(v, widgets)
        strike(v, "ArrowRight")
        assert v.center > now
        inspect(v, widgets, "units" if way == "hide" else "speed")
        assert value_range(v.views["speed"]) == fitted


def test_a_double_click_on_a_name_leaves_the_inspector_open(widgets):
    with inspected(widgets, {"speed": wave(), "units": raster()}, "speed") as v:
        x, y = corner(v.views["units"])
        double_click(v, ((x + 4, y + 4),) * 2)
        assert v.controls.inspector.view is v.views["units"]


def test_another_line_shape_is_drawn_at_once(widgets):
    data = nap.Tsd(t=np.arange(9), d=[0, 3, 1, 4, 1, 5, 9, 2, 6])
    with inspected(widgets, {"speed": data}, "speed", center=4, span=8) as v, nothing_read(v):
        layer = v.views["speed"].primary
        plain = line(layer).copy()
        menu(v, widgets, "style", "Steps")
        moves = np.diff(line(layer)[:-1], axis=0)
        assert (moves == 0).any(axis=1).all()  # it goes straight on or straight up
        menu(v, widgets, "Dots")
        assert layer.samples.visible and not layer.graphic.visible
        menu(v, widgets, "Line")
        assert layer.graphic.visible
        np.testing.assert_array_equal(line(layer), plain)


def test_another_shape_keeps_a_size_that_python_gave(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v:
        v.set_marks("speed", width=3)
        menu(v, widgets, "style", "Steps")
        marks = v.views["speed"].marks
        assert (marks.shape, marks.width) == ("steps", 3)


def test_auto_takes_back_all_that_the_style_of_a_view_changed(widgets):
    objects = {"speed": wave(), "place": frame("xy"), "laps": laps()}
    with inspected(widgets, objects, "speed") as v:
        v.set_marks("speed", width=3, shape="steps")
        v.set_state_space("place", "x", "y", equal_aspect=False, trail=2)
        laps_ = v.views["laps"]
        laps_.named = False
        for name in objects:
            inspect(v, widgets, name)
            menu(v, widgets, "style", "auto")
            strike(v, "Escape")
        assert all(v.views[name].marks == type(laps_.marks)() for name in objects)
        options = v.views["place"].state.options
        assert options["equal_aspect"] and options["trail"] == 2
        assert laps_.named


def test_python_chooses_the_units_on_show_by_their_ids():
    with open_viewer({"units": raster()}, center=5, span=10) as v:
        v.set_columns("units", [9, 5])
        draw(v)
        panel = v.panels[0]
        assert list(panel.labels) == [9, 5] and heights(panel) == [1, 0]
        reads = log_reads(v)
        v.set_columns("units", [5, 9])
        draw(v)
        assert list(panel.labels) == [5, 9] and heights(panel) == [0, 1] and not reads
        with pytest.raises(ValueError, match="3"):
            v.set_columns("units", [5, 3])
        v.set_columns("units")
        draw(v)
        assert list(panel.labels) == [2, 5, 7, 9]


def test_keys_typed_into_a_number_reach_nothing_else(widgets):
    with inspected(widgets, {"speed": wave()}, "speed") as v:
        scale, colors, time = v.views["speed"].scale, v.palette, (v.center, v.span)
        command = "Meta" if imgui.get_io().config_mac_osx_behaviors else "Control"
        click(v, widgets["range1"], command)
        draw(v)
        draw(v)
        write(v, "-+rtl n")
        assert scale.gain == 1 and v.palette is colors and (v.center, v.span) == time
        strike(v, "Escape")
        refresh(v, widgets)
        assert "range1" in widgets and not v.views["speed"].scale.locked
        strike(v, "Escape")
        draw(v)
        assert v.controls.inspector.view is None


# Its colors, as far as numbers can be typed for them.


def test_a_search_in_one_window_is_no_shortcut_while_another_one_draws(widgets):
    units = nap.TsGroup({i: nap.Ts([i, i + 0.5]) for i in range(14)})
    with inspected(widgets, {"units": units}, "units") as v:
        search = widgets["##rows"]
        with open_viewer({"speed": wave()}) as other:
            click(v, search)
            before = v.theme, v.speed, v._window
            for character in "t]":
                draw(other)
                strike(v, character, character)
            assert (v.theme, v.speed, v._window) == before


@pytest.mark.filterwarnings("ignore:Metadata name 'depth##' contains a special character")
def test_typed_color_limits_must_increase_and_leave_the_map_alone(widgets):
    fields = {"depth##": [15, 160, 315], "type": ["a", "a", "b"]}
    with inspected(widgets, {"compass": frame("abc", **fields)}, "compass") as v:
        v.set_color("compass", by="depth##", cmap="viridis")
        refresh(v, widgets)
        panel = v.views["compass"]
        graphic, gain = panel.graphic, panel.scale.gain
        with nothing_read(v):
            for role, text, limits in (
                ("limit0", "-5", (-5, 315)),
                ("limit1", "+10", (-5, 10)),
                ("limit0", "10", (-5, 10)),
                ("limit1", "-9", (-5, 10)),
            ):
                if not v.controls.pickers.open:
                    menu(v, widgets, "color")
                hover(v, widgets["magma"])  # on the way down to the numbers
                type_in(v, widgets, role, text)
                assert panel.paint.limits == limits and panel.paint.map.name == "viridis"
            np.testing.assert_array_equal(*panel.paint.table[1:])  # both are above the limits
            assert panel.scale.gain == gain and panel.graphic is graphic


def test_a_cyclic_map_from_the_list_spans_one_turn(widgets):
    data = frame("abc", angle=[15.0, 160.0, 315.0])
    with inspected(widgets, {"compass": data}, "compass") as v, nothing_read(v):
        v.set_color("compass", by="angle", cmap="viridis", limits=(0, 90))
        menu(v, widgets, "color")
        write(v, "phase")
        strike(v, "Enter")
        draw(v)
        paint = v.views["compass"].paint
        assert paint.map.name == "phase" and paint.limits == (0, 360)


# What lies on top.


def test_only_inputs_that_fit_can_be_added_on_top(widgets):
    objects = {
        "raw": wave(),
        "filtered": wave(-20, 5),
        "rate": wave(),
        "unknown": wave(),
        "lfp": frame(),
        "laps": laps(),
    }
    units = {"raw": "V", "filtered": "V", "rate": "Hz"}
    with inspected(widgets, objects, "raw", units=units) as v, nothing_read(v):
        raw, filtered = v.views["raw"], v.views["filtered"]
        menu(v, widgets, "add")
        assert {"filtered", "unknown", "laps"} <= widgets.keys()
        assert not {"rate", "lfp", "item3"} & widgets.keys()
        menu(v, widgets, "filtered")
        assert value_range(raw) == pytest.approx((-21.5, 11.5))  # both lines fit
        layer = raw.layers["filtered"]
        menu(v, widgets, "layer filtered")
        write(v, "tomato")
        strike(v, "Enter")
        refresh(v, widgets)
        assert layer.color == filtered.primary.color == "#ff6347"
        menu(v, widgets, "eye filtered")
        assert not layer.graphic.visible and filtered.primary.graphic.visible
        menu(v, widgets, "eye filtered")
        assert layer.graphic.visible
        menu(v, widgets, "off filtered")
        assert "filtered" not in raw.layers and "eye filtered" not in widgets
        menu(v, widgets, "add", "filtered", "open filtered")
        assert v.controls.inspector.view is filtered


@pytest.mark.parametrize(
    "names", [("x##1", "y##1", "far too long for any inspector " * 9), ("x###1", "y###1")]
)
def test_every_layer_has_buttons_of_its_own_whatever_its_name(widgets, names):
    with inspected(widgets, {"raw": wave(), **dict.fromkeys(names, wave())}, "raw") as v:

        def button(word, i):
            """The one beside the layer number i from the top."""
            places = [place for key, place in widgets.items() if key.startswith(f"{word} ")]
            return sorted(places, key=lambda place: place[0].y)[i]

        for name in names:
            v.add_layer("raw", source=name)
        layers = v.views["raw"].layers
        for i, name in enumerate(names):
            inspect(v, widgets, "raw")
            assert button("open", i)[1].x <= button("eye", i)[0].x < button("off", i)[0].x
            click(v, button("eye", i))
            assert [q for q, layer in layers.items() if not layer.visible] == [name]
            click(v, button("eye", i))
            click(v, button("open", i))
            refresh(v, widgets)
            assert v.controls.inspector.view is v.views[name]
            assert widgets["close"][1].x <= 1280


def test_an_image_of_one_column_offers_no_color_where_it_is_a_line(widgets):
    t = np.arange(12) / 6
    signals = {
        "raw": nap.Tsd(t=t, d=np.sin(t)),
        "filtered": nap.TsdFrame(t=t, d=np.cos(t)[:, None], columns=["theta"]),
    }
    with open_viewer(signals, center=1, span=2) as v:
        v.add_layer("raw", source="filtered")
        inspect(v, widgets, "raw")
        assert "layer filtered" in widgets
        v.set_heatmap("filtered")
        refresh(v, widgets)
        assert "layer filtered" not in widgets and "open filtered" in widgets


def test_a_double_click_takes_off_one_layer_only(widgets):
    with inspected(widgets, {name: wave() for name in "abcd"}, "a") as v:
        for name in "bcd":
            v.add_layer("a", source=name)
        refresh(v, widgets)
        twice(v, widgets, "off b")  # the next one moves up under the pointer
        assert list(v.views["a"].layers) == ["a", "c", "d"]


def test_the_name_of_a_hidden_layer_leads_to_its_inspector(widgets):
    with inspected(widgets, {"raw": wave(), "laps": laps()}, "raw") as v:
        v.hide("laps")
        menu(v, widgets, "add", "laps", "eye laps", "open laps")
        assert v.controls.inspector.view is v.views["laps"]


def test_lines_that_wait_behind_an_image_are_not_listed_on_top(widgets):
    with inspected(
        widgets, {"raw": frame("a"), "filtered": wave(), "laps": laps()}, "raw"
    ) as v:
        v.add_layer("raw", source="laps")
        refresh(v, widgets)
        menu(v, widgets, "add", "filtered", "Image")
        assert not v.views["raw"].layers["filtered"].graphic.visible
        assert "eye laps" in widgets and "eye filtered" not in widgets
        menu(v, widgets, "Traces")
        assert "eye filtered" in widgets


def test_the_inspector_chooses_the_intervals_that_l_loops(widgets):
    objects = {"raw": wave(), "laps": laps(1, 6, 12), "rests": nap.IntervalSet([0, 5], [3, 9])}
    with inspected(widgets, objects, "raw") as v:
        v.seek(1.5)

        def looped():
            v.loop = v.selected = None
            v._focused = v.views["raw"]
            strike(v, "l")
            refresh(v, widgets)
            return v.loop

        menu(v, widgets, "add", "laps")
        assert "jump" not in widgets
        menu(v, widgets, "add", "rests")
        assert looped() == (1, 2)
        menu(v, widgets, "jump", "rests")
        assert looped() == (0, 3)
        menu(v, widgets, "eye rests")
        assert "jump" not in widgets and looped() == (1, 2)


# Without anything to show.


def test_every_view_can_be_inspected_while_the_first_window_loads(widgets):
    objects = {
        "speed": wave(100, 200),
        "lfp": frame(depth=[1.5, 2.5, 3.5]),
        "decoded": shares(np.arange(20) * 5 + 2.5),
        "states": shares(["rest", "run"]),
        "units": nap.TsGroup({1: nap.Ts(TIMES[::7]), 4: nap.Ts(TIMES[::9])}),
        "licks": nap.Ts(TIMES[::7]),
        "laps": laps(),
    }
    with open_viewer(objects) as v:
        v.show("laps")
        with pending_read(v, v.views["speed"].track):
            for name in reversed(objects):
                v.inspect(name)
                widgets.clear()
                v.figure.canvas.draw()
                assert v.error is None and "close" in widgets
            # Nobody knows the values of speed yet.
            assert not {"-0.50", "0.50"} & widgets.keys()
        refresh(v, widgets)
        assert {"95", "205"} <= widgets.keys()


def test_a_view_without_values_opens_in_every_look_and_makes_up_no_range(widgets):
    missing = np.full(len(TIMES), np.nan)
    gap = nap.IntervalSet([0, 15], [1, 20])
    empty = {"d": np.empty((0, 2)), "time_support": nap.IntervalSet(0, 20)}
    objects = {
        "missing": nap.TsdFrame(TIMES, np.column_stack((missing, missing))),
        "gap": frame().restrict(gap),
        "empty": nap.TsdFrame(np.empty(0), **empty),
        "missing trace": nap.Tsd(TIMES, missing),
        "gap trace": wave().restrict(gap),
        "empty trace": nap.Tsd(np.empty(0), np.empty(0), time_support=nap.IntervalSet(0, 20)),
    }
    made_up = set()
    with open_viewer(objects, center=8, span=4) as v:
        for name in objects:
            inspect(v, widgets, name)
            made_up |= {name} if {"-0.50", "0.50", "±0.50"} & widgets.keys() else set()
            for look in ("Image", "Path", "Traces", "Each row"):
                if look in widgets:
                    menu(v, widgets, look)
    assert not made_up


def test_every_inspector_goes_from_what_is_shown_to_its_look_and_the_other_views(widgets):
    sides = nap.IntervalSet([1, 5], [2, 7], metadata={"side": ["left", "right"]})
    objects = {"signals": frame(depth=[3, 1, 2]), "units": raster(), "sides": sides}
    orders = {
        "signals": ("look", "scale", "spread", "range", "color", "add"),
        "units": ("source", "add"),
        "sides": ("show0", "source", "shade"),
    }
    with open_viewer(objects, center=5, span=10) as v:
        v.group_intervals("sides", "side")
        for name, order in orders.items():
            inspect(v, widgets, name)
            found = [
                next(place[0].y for role, place in widgets.items() if role.startswith(part))
                for part in order
            ]
            assert found == sorted(found), (name, found)
            assert widgets["column0"][0].y > found[-1]


def test_the_ways_to_draw_a_frame_can_be_changed_from_each_to_each(widgets):
    with inspected(widgets, {"signals": frame()}, "signals") as v:
        for look in ("Path", "Image", "Path", "Traces", "Image", "Traces"):
            menu(v, widgets, look)
            assert v.views["signals"].view_type == look
            assert ("X" in widgets) == (look == "Path")


def test_the_rate_of_rounded_times_is_that_of_the_clock_behind_them():
    rates = {"15": 15, "24": 24, "30": 30, "59.94": 59.94, "240": 240, "500": 500}
    objects = {}
    for name, rate in rates.items():
        times = np.round(np.arange(2000) / rate, 3)  # whole milliseconds
        times = np.delete(times, slice(500, 520))
        objects[name] = nap.Tsd(times, np.zeros(len(times)))
    with open_viewer(objects) as v:
        for name, rate in rates.items():
            v.inspect(name)
            with patch.object(v.controls.widgets, "text") as said:
                draw(v)
            told = next(c.args[2] for c in said.call_args_list if c.args[2].endswith("Hz"))
            assert float(told.split()[-2]) == pytest.approx(rate, rel=0.003)


def test_colors_that_follow_the_labels_say_so(widgets):
    fields = {"side": ["left", "right"], "arm": ["a", "b"]}
    sides = nap.IntervalSet([1, 5], [2, 6], metadata=fields)
    with open_viewer({"sides": sides}, center=5, span=10) as v:
        v.group_intervals("sides", "side")
        inspect(v, widgets, "sides")
        assert "As labels" in widgets
        v.set_color("sides", by="arm")
        refresh(v, widgets)
        assert "As labels" not in widgets and "arm" in widgets


def test_long_names_that_differ_at_the_end_stay_apart(widgets):
    names = [f"left_hippocampus_pyramidal_layer_ch{i}" for i in range(3)]
    with inspected(widgets, {"lfp": frame(names)}, "lfp") as v:
        v.set_threshold("lfp", {names[1]: 1})
        w = v.controls.widgets
        texts, text = [], w.text

        def record(x, y, words, *args, **options):
            texts.append(words)
            return text(x, y, words, *args, **options)

        with patch.object(w, "text", record):
            draw(v)
        cut = {words for words in texts if "…" in words}
        assert {words[-3:] for words in cut} == {"ch0", "ch1", "ch2"}
        assert len([words for words in cut if words.endswith("ch1")]) == 2  # threshold and row
        v.set_state_space("lfp", *names[:2])
        refresh(v, widgets)
        texts.clear()
        with patch.object(w, "text", record):
            draw(v)
        assert {words[-3:] for words in texts if "…" in words} == {"ch0", "ch1"}
