"""Thresholds of traces, in the plots, in the inspector and from Python."""

from time import sleep

import numpy as np
import pynapple as nap
import pytest

import viz
from viz.data.adapters import ThresholdReader
from viz.data.reductions import Window

from ._offscreen import (
    click,
    double_click,
    drag,
    draw,
    inspect,
    menu,
    middle,
    open_viewer,
    overlaid,
    refresh,
    send,
    strike,
)

pytestmark = pytest.mark.usefixtures("offscreen")
T = np.linspace(0, 10, 1001)


def frame(**columns):
    return nap.TsdFrame(t=T, d=np.column_stack(list(columns.values())), columns=list(columns))


@pytest.fixture
def viewer():
    """One trace from 0 to 10, and two rows with ranges of their own."""
    rows = frame(slow=T / 10, fast=100 * np.sin(T))
    objects = {"speed": nap.Tsd(t=T, d=T.copy()), "rows": viz.Traces(rows, scale="independent")}
    with open_viewer(objects, center=5, span=10) as v:
        draw(v)
        yield v


def notify():
    """Let the listeners have what they wait for, as a running loop does."""
    import fastplotlib as fpl

    fpl.loop._process_tasks()


def line(v, name, column=0):
    """The height of a threshold on the canvas, or None if none is drawn."""
    view = v.views[name]
    return view.threshold_y(column, view.thresholds[column])


def drag_handle(v, widgets, *shares):
    """Drag the handle of a trace to shares of its histogram, one after the other."""
    (x0, _), (x1, _) = widgets["spread"]
    left, width, y = x0 + 8, x1 - x0 - 16, middle(widgets["spread"])[1]
    places = [left + width * share for share in shares]
    fields = {"y": y, "modifiers": ()}
    send(v, "pointer_move", x=places[0], button=0, buttons=(), **fields)
    send(v, "pointer_down", x=places[0], button=1, buttons=(1,), **fields)
    for x in places[1:]:
        send(v, "pointer_move", x=x, button=0, buttons=(1,), **fields)
        notify()
    send(v, "pointer_up", x=places[-1], button=1, buttons=(), **fields)
    draw(v)


def test_thresholds_come_back_as_they_were_given(viewer):
    viewer.set_threshold("speed", 4)
    viewer.set_threshold("rows", {"slow": 0.5})
    viewer.set_threshold("rows", {"fast": np.float32(20)})
    assert viewer.thresholds == {"speed": 4.0, "rows": {"slow": 0.5, "fast": 20.0}}
    viewer.set_threshold("rows", {"slow": None})
    viewer.set_threshold("speed", None)
    assert viewer.thresholds == {"rows": {"fast": 20.0}}


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("speed", np.nan),
        ("speed", "high"),
        ("speed", {"slow": 1}),
        ("rows", 1),
        ("rows", {"other": 1}),
        ("rows", {"slow": 0.1, "fast": np.inf}),
    ],
)
def test_a_wrong_threshold_changes_nothing(viewer, name, value):
    viewer.set_threshold("rows", {"slow": 0.5})
    with pytest.raises(ValueError):
        viewer.set_threshold(name, value)
    assert viewer.thresholds == {"rows": {"slow": 0.5}}


def test_a_line_ends_with_the_row_that_it_belongs_to(viewer):
    viewer.set_threshold("rows", {"slow": 0.5, "fast": 0})
    draw(viewer)
    row = viewer.views["rows"].threshold_row(0)
    assert row.top < line(viewer, "rows") < row.bottom
    viewer.set_threshold("rows", {"slow": -0.5})  # it would lie in the row below
    assert line(viewer, "rows") is None
    assert line(viewer, "rows", 1) is not None


def test_a_drag_on_the_line_moves_the_threshold_within_its_row(viewer, widgets):
    def pull(y, *stops):
        fields = {"x": 300, "modifiers": ()}
        send(viewer, "pointer_move", y=y, button=0, buttons=(), **fields)
        send(viewer, "pointer_down", y=y, button=1, buttons=(1,), **fields)
        for stop in stops:
            send(viewer, "pointer_move", y=stop, button=0, buttons=(1,), **fields)

    def let_go(y):
        send(viewer, "pointer_up", x=300, y=y, button=1, buttons=(), modifiers=())
        draw(viewer)

    viewer.set_threshold("speed", 5)
    viewer.set_threshold("rows", {"slow": 0.5})
    draw(viewer)
    window, view = viewer._window, viewer.views["speed"]
    y, goal = line(viewer, "speed"), view.threshold_y(0, 7)
    pull(y, goal)
    let_go(goal)
    assert viewer.thresholds["speed"] == pytest.approx(7, abs=0.05)
    assert viewer._window == window and viewer.range is None
    row = viewer.views["rows"].threshold_row(0)
    pull(line(viewer, "rows"), row.bottom + 60)  # far into the next row
    low = row.scale.center - row.scale.spacing / 2
    assert viewer.thresholds["rows"]["slow"] == pytest.approx(low, abs=0.01)
    strike(viewer, "Escape")
    let_go(row.bottom + 60)
    assert viewer.thresholds["rows"]["slow"] == 0.5
    pull(line(viewer, "speed") + 30, line(viewer, "speed") + 60)  # beside the line
    let_go(line(viewer, "speed") + 60)
    assert viewer.thresholds["speed"] == pytest.approx(7, abs=0.05)


@pytest.mark.parametrize("look", ["image", "path", "hidden column"])
def test_a_threshold_waits_while_there_is_no_line_for_it(viewer, look):
    viewer.set_threshold("rows", {"slow": 0.5})
    if look == "image":
        viewer.set_heatmap("rows")
    elif look == "path":
        viewer.set_state_space("rows", "slow", "fast")
    else:
        viewer.set_columns("rows", ["fast"])
    draw(viewer)
    assert line(viewer, "rows") is None
    assert viewer.thresholds == {"rows": {"slow": 0.5}}
    viewer.set_traces("rows")
    viewer.set_columns("rows", None)
    draw(viewer)
    assert line(viewer, "rows") is not None


def test_the_line_is_drawn_dashed(viewer):
    def dashes():
        calls = overlaid(viewer)
        return sum(n == "add_rect_filled" and a[1][0] - a[0][0] == 6 for n, a in calls)

    before = dashes()
    viewer.set_threshold("speed", 5)
    assert dashes() > before + 20


def test_the_inspector_puts_moves_and_takes_away_a_threshold(viewer, widgets):
    inspect(viewer, widgets, "speed")
    x0, x1 = (corner[0] for corner in widgets["spread"])
    click(viewer, widgets["spread"])
    assert viewer.thresholds["speed"] == pytest.approx(5, abs=0.2)
    y = middle(widgets["spread"])[1]
    at = (x0 + x1) / 2
    fields = {"y": y, "modifiers": ()}
    send(viewer, "pointer_down", x=at, button=1, buttons=(1,), **fields)
    send(viewer, "pointer_move", x=at + (x1 - x0 - 16) / 4, button=0, buttons=(1,), **fields)
    send(viewer, "pointer_up", x=at + (x1 - x0 - 16) / 4, button=1, buttons=(), **fields)
    draw(viewer)
    assert viewer.thresholds["speed"] == pytest.approx(7.75, abs=0.2)
    double_click(viewer, widgets["threshold0"])
    assert viewer.thresholds == {}


def test_the_inspector_lists_the_columns_with_a_threshold_and_the_selected_one(viewer, widgets):
    inspect(viewer, widgets, "rows")
    assert "threshold0" not in widgets and "threshold1" not in widgets
    viewer.set_threshold("rows", {"fast": 50})
    draw(viewer)
    assert "threshold1" in widgets and "threshold0" not in widgets
    viewer._select(viewer.views["rows"], 0)
    draw(viewer)
    assert "threshold0" in widgets


def bars(v, name):
    """How many values each bar of the histogram stands for, and the ends of its axis."""
    view = v.views[name]
    column = v.controls.ranges.column(view)
    spread = v.controls.ranges._spread(view, column, view.thresholds.get(column))
    return spread.counts, spread.ends


def test_a_histogram_shows_the_whole_recording_also_of_a_file(viewer, widgets, tmp_path):
    viewer.span = 1
    draw(viewer)
    assert bars(viewer, "speed")[0].sum() == len(T) + 2  # and both extremes again
    np.save(tmp_path / "big.npy", T)
    mapped = nap.Tsd(t=T, d=np.load(tmp_path / "big.npy", mmap_mode="r"), load_array=False)
    with open_viewer({"mapped": mapped}, center=5, span=1) as v:
        inspect(v, widgets, "mapped")
        counts, ends = bars(v, "mapped")
        assert np.count_nonzero(counts) > 45 and ends == pytest.approx((-0.5, 10.5))
        click(v, widgets["spread"])
        assert v.thresholds["mapped"] == pytest.approx(5, abs=0.2)


def test_the_histogram_shows_rare_values_that_the_automatic_range_leaves_out(widgets):
    trace = np.sin(40 * np.linspace(0, 10, 10_001))
    trace[5000:5010] = 2.5
    with open_viewer({"lfp": nap.Tsd(np.linspace(0, 10, 10_001), trace)}) as v:
        inspect(v, widgets, "lfp")
        scale = v.views["lfp"].scale
        high = scale.center + scale.spacing / 2
        counts, ends = bars(v, "lfp")
        assert high < 2.4 < ends[1] and counts[-1] >= 10
        (x0, _), (x1, _) = widgets["spread"]
        left, width = x0 + 8, x1 - x0 - 16
        at = left + width * (high - ends[0]) / (ends[1] - ends[0])
        drag(v, middle(widgets["spread"])[1], at, at + 8, left + width)
        scale = v.views["lfp"].scale
        assert scale.center + scale.spacing / 2 == pytest.approx(2.5, abs=0.05)
        assert scale.locked and not v.thresholds


def test_a_double_click_beside_the_line_frees_the_range_and_keeps_the_line(viewer, widgets):
    viewer.set_threshold("speed", 2)
    viewer.set_scale("speed", limits=(-5, 15))
    inspect(viewer, widgets, "speed")
    double_click(viewer, widgets["spread"])
    assert viewer.thresholds == {"speed": 2} and not viewer.views["speed"].scale.locked


def test_handles_of_a_stack_move_together_and_need_no_selected_row(viewer, widgets):
    rows = frame(a=np.sin(T), b=3 * np.sin(T))
    with open_viewer({"rows": rows}, center=5, span=10) as v:
        inspect(v, widgets, "rows")
        scale = v.views["rows"].scale
        before = scale.spacing
        (x0, _), (x1, _) = widgets["spread"]
        drag(v, middle(widgets["spread"])[1], x1 - 8, x1 - 30, (x0 + 3 * x1) / 4)
        scale = v.views["rows"].scale
        assert scale.center == 0 and scale.spacing == pytest.approx(before / 2, rel=0.1)
        assert not v.thresholds
        refresh(v, widgets)
        menu(v, widgets, "Each row")
        (x0, _), (x1, _) = widgets["spread"]
        drag(v, middle(widgets["spread"])[1], x1 - 8, x1 - 30, (x0 + 3 * x1) / 4)
        assert v.views["rows"].scale.gain == pytest.approx(2, rel=0.1)


def test_a_reload_counts_the_values_again(viewer):
    assert bars(viewer, "speed")[1][1] < 11
    viewer.views["speed"].track.source.values[-20:] = 30
    viewer.reload()
    draw(viewer)
    assert bars(viewer, "speed")[1][1] > 29


def test_an_input_brings_its_threshold_and_the_code_tells_what_changed(viewer):
    rows = frame(slow=T, fast=-T)
    given = {"rows": viz.Traces(rows, threshold={"slow": 2, "fast": -3})}
    with open_viewer(given) as v:
        assert v.thresholds == {"rows": {"slow": 2, "fast": -3}}
        assert v.code() == ""
        v.set_threshold("rows", {"slow": None, "fast": -4})
        text = v.code()
        assert text == 'viewer.set_threshold("rows", {"slow": None, "fast": -4.0})'
        with open_viewer(given) as other:
            exec(text, {"viewer": other})
            assert other.thresholds == v.thresholds
        v.set_threshold("rows", None)
        assert v.code() == 'viewer.set_threshold("rows", None)'


def test_intervals_can_follow_the_handle_while_it_moves(widgets):
    speed = nap.Tsd(t=T, d=T)
    runs = speed.threshold(5).time_support
    told = []
    with open_viewer({"speed": viz.Traces(speed, threshold=5), "runs": runs}, span=10) as v:

        def changed(change):
            if "thresholds" in change:
                told.append(change["thresholds"]["speed"])
                v.replace("runs", v.threshold_intervals("speed"))

        v.on_change(changed)
        inspect(v, widgets, "speed")
        drag_handle(v, widgets, 0.5, 0.6, 0.7, 0.8)
        notify()
        assert len(told) >= 3 and told == sorted(told)  # new intervals do not end the drag
        assert v.thresholds["speed"] == pytest.approx(8.3, abs=0.2)
        assert v.data("runs").start[0] == pytest.approx(v.thresholds["speed"], abs=0.02)
        assert found(v, "speed")[0, 0] == pytest.approx(v.thresholds["speed"], abs=0.02)


def labeled(starts, ends, labels):
    return nap.IntervalSet(starts, ends, metadata={"state": labels})


def test_intervals_can_start_again_from_others_and_come_back(widgets):
    mine, found = labeled([0], [2], ["a"]), labeled([1, 5], [3, 8], ["b", "a"])
    plain = nap.IntervalSet(4, 6)
    with open_viewer({"mine": mine, "found": found, "plain": plain}) as v:
        v.editing = "mine"
        inspect(v, widgets, "mine")
        click(v, widgets["take"])
        draw(v)
        click(v, widgets["found"])
        draw(v)
        assert v.data("mine").values.tolist() == found.values.tolist()
        assert list(v.data("mine")["state"]) == ["b", "a"]
        assert v.unsaved == ["mine"]
        v.remove_interval("mine", 0)
        assert len(v.data("found")) == 2  # the other ones stay as they are
        v.undo()
        v.undo()
        assert v.data("mine").values.tolist() == [[0, 2]]
        with pytest.raises(ValueError, match="state"):
            v.take_intervals("mine", "plain")
        assert v.data("mine").values.tolist() == [[0, 2]]


def found(v, name, column=0):
    """The bands on show for a threshold, in session seconds."""
    _, bands = v.views[name].found[column]
    return bands.bounds + bands.window.center


@pytest.mark.parametrize("method", ["above", "below"])
def test_the_plot_is_shaded_where_pynapple_finds_something(method):
    # Two epochs with a gap, over which nothing may reach.
    support = nap.IntervalSet([0, 6], [4, 10])
    wave = nap.Tsd(t=T, d=np.sin(3 * T)).restrict(support)
    with open_viewer({"wave": wave}, center=5, span=10) as v:
        v.set_threshold("wave", 0.3, method)
        draw(v)
        expected = wave.threshold(0.3, method).time_support
        assert np.allclose(found(v, "wave"), expected.values)
        assert np.allclose(v.threshold_intervals("wave").values, expected.values)
        # A window that cuts through them finds the same ones, up to its edges.
        v.center, v.span = 3.1, 1.7
        draw(v)
        cut = expected.intersect(nap.IntervalSet(3.1 - 0.85, 3.1 + 0.85))
        assert np.allclose(found(v, "wave"), cut.values)


def test_a_window_in_a_gap_and_a_value_out_of_reach_find_nothing():
    trace = nap.Tsd(t=T, d=T).restrict(nap.IntervalSet([0, 8], [2, 10]))
    with open_viewer({"trace": trace}, center=5, span=2) as v:
        v.set_threshold("trace", 1)
        draw(v)
        assert not len(found(v, "trace")) and v.error is None
        v.set_threshold("trace", 50)
        v.span = 10
        draw(v)
        assert not len(found(v, "trace")) and v.error is None
        assert not len(v.threshold_intervals("trace"))


def test_the_shade_keeps_up_with_a_line_that_never_rests(viewer):
    viewer.set_threshold("speed", 2)
    draw(viewer)
    seen = set()
    for value in np.linspace(3, 7, 60):
        viewer.set_threshold("speed", value)
        viewer.figure.canvas.draw()
        seen.add(round(float(found(viewer, "speed")[0, 0]), 1))
        sleep(0.003)
    assert len(seen) > 5
    draw(viewer)
    assert found(viewer, "speed")[0, 0] == pytest.approx(7, abs=0.02)


def test_the_shade_lies_in_the_row_of_its_column(viewer):
    viewer.set_threshold("rows", {"fast": 50})
    draw(viewer)
    view = viewer.views["rows"]
    row = view.threshold_row(1)
    tall = pytest.approx(row.height, abs=0.5)
    drawn = [
        a
        for n, a in overlaid(viewer)
        if n == "add_rect_filled" and a[1][1] - a[0][1] == tall and a[1][0] - a[0][0] > 6
    ]
    assert len(drawn) >= len(found(viewer, "rows", 1)) > 0
    assert min(a[0][1] for a in drawn) == pytest.approx(row.top, abs=0.5)
    viewer.set_threshold("rows", {"fast": None})
    assert not view.found and not view.methods


def test_a_threshold_keeps_its_method_until_it_goes(viewer):
    viewer.set_threshold("speed", 4, "below")
    viewer.set_threshold("speed", 5)
    assert viewer.threshold_methods == {"speed": "below"}
    viewer.set_threshold("speed", None)
    viewer.set_threshold("speed", 5)
    assert viewer.threshold_methods == {"speed": "above"}
    with pytest.raises(ValueError, match="above"):
        viewer.set_threshold("speed", 6, "over")
    assert viewer.thresholds == {"speed": 5}


def test_intervals_of_a_threshold_need_one(viewer):
    viewer.set_threshold("rows", {"slow": 0.5})
    for args in (("speed",), ("rows",), ("rows", "fast"), ("speed", "slow")):
        with pytest.raises(ValueError):
            viewer.threshold_intervals(*args)
    source = viewer.data("rows")
    expected = source.loc["slow"].threshold(0.5).time_support
    assert np.allclose(viewer.threshold_intervals("rows", "slow").values, expected.values)


def test_the_method_comes_back_from_code(viewer):
    given = {"rows": viz.Traces(frame(a=T, b=T), threshold={"a": 2}, threshold_method="below")}
    with open_viewer(given) as v:
        assert v.code() == ""
        v.set_threshold("rows", {"a": 2}, "above")
        v.set_threshold("rows", {"b": 3}, "below")
        with open_viewer(given) as other:
            exec(v.code(), {"viewer": other})
            assert other.thresholds == v.thresholds
            assert other.threshold_methods == v.threshold_methods


def test_the_inspector_chooses_the_side_and_copies_python_that_runs(viewer, widgets):
    copied = []
    viewer.set_threshold("rows", {"fast": 50})
    inspect(viewer, widgets, "rows")
    click(viewer, widgets["method1"])
    assert viewer.threshold_methods == {"rows": {"fast": "below"}}
    viewer.controls.copy = lambda write: copied.append(write())
    draw(viewer)
    click(viewer, widgets["found1"])
    session = {"rows": viz.Traces(viewer.data("rows"))}
    again = eval(copied[0], {"session": session})
    assert np.allclose(again.values, viewer.threshold_intervals("rows", "fast").values)


def test_an_empty_set_takes_what_a_threshold_finds(widgets):
    speed = viz.Traces(nap.Tsd(t=T, d=T), threshold=5)
    with open_viewer({"speed": speed, "runs": nap.IntervalSet([], [])}, span=10) as v:
        v.editing = "runs"
        inspect(v, widgets, "runs")
        click(v, widgets["take"])
        draw(v)
        click(v, widgets["speed above 5"])
        draw(v)
        assert v.data("runs").start[0] == pytest.approx(5, abs=0.02)
        v.set_threshold("speed", 8)
        draw(v)
        assert v.data("runs").start[0] == pytest.approx(5, abs=0.02)
        v.undo()
        assert not len(v.data("runs"))


def test_a_threshold_reads_a_file_only_in_view(tmp_path):
    np.save(tmp_path / "big.npy", np.column_stack([T, -T]))
    values = np.load(tmp_path / "big.npy", mmap_mode="r")
    mapped = nap.TsdFrame(t=T, d=values, columns=["a", "b"], load_array=False)
    with open_viewer({"mapped": mapped}, center=5, span=2) as v:
        v.set_threshold("mapped", {"b": -5}, "below")
        draw(v)
        assert found(v, "mapped", 1)[0, 0] == pytest.approx(5, abs=0.02)
        assert v.threshold_intervals("mapped", "b").end[0] == pytest.approx(10)


def test_every_window_finds_what_the_whole_recording_does():
    """Also with edges in gaps, on samples and between them."""
    rng = np.random.default_rng(1)
    support = nap.IntervalSet([0, 3, 5.5, 8], [2, 5, 7, 10])
    trace = nap.Tsd(t=T, d=rng.standard_normal(len(T)).cumsum()).restrict(support)
    for method in ("above", "below"):
        reader = ThresholdReader(trace, None, float(np.median(trace.d)), method)
        whole = reader.whole()
        for _ in range(200):
            low, high = np.sort(rng.choice(np.linspace(-1, 11, 2401), 2, replace=False))
            bands = reader.read(Window((low + high) / 2, high - low, 500))
            kept = whole.values.clip(low, high)
            kept = kept[kept[:, 1] - kept[:, 0] > 1e-9]
            here = bands.bounds + bands.window.center
            here = here[here[:, 1] - here[:, 0] > 1e-9]
            assert np.allclose(here, kept), (method, low, high)
