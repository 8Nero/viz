"""Change intervals by hand, with the pointer, the keys, the inspector and from Python."""

import numpy as np
import pandas as pd
import pynapple as nap
import pytest

import viz

from ._offscreen import (
    draw,
    inspect,
    menu,
    on_ruler,
    open_viewer,
    place,
    point,
    pull_to,
    refresh,
    release,
    send,
    strike,
    sweep,
    told,
    write,
)

pytestmark = pytest.mark.usefixtures("offscreen")
COMMAND = ("Control",)


@pytest.fixture
def viewer():
    """Sleep stages, of which the first two touch, below a trace of 10 s."""
    t = np.linspace(0, 10, 1001)
    stages = nap.IntervalSet(
        [1, 3 + 1e-6, 7],
        [3, 5, 9],
        metadata={"stage": ["Wake", "REM", "Wake"], "score": [1, 2, 3]},
    )
    objects = {"lfp": nap.Tsd(t=t, d=np.sin(t)), "stages": stages}
    with open_viewer(objects, center=5, span=10) as v:
        draw(v)
        yield v


def ends(v, name="stages"):
    return np.round(v.data(name).values, 2).tolist()


def stage(v):
    return [None if pd.isna(q) else str(q) for q in v.data("stages")["stage"]]


def pull(v, name, start, stop, held=(), y=0.5):
    """Drag from one time to another in a plot."""
    x, y = place(v, name, start, y)
    for key in held:
        send(v, "key_down", key=key, modifiers=held)
    fields = {"y": y, "modifiers": held}
    send(v, "pointer_move", x=x, button=0, buttons=(), **fields)
    send(v, "pointer_down", x=x, button=1, buttons=(1,), **fields)
    end = place(v, name, stop)[0]
    for at in (x + (end - x) / 2, end):
        send(v, "pointer_move", x=at, button=0, buttons=(1,), **fields)
    send(v, "pointer_up", x=end, button=1, buttons=(), **fields)
    for key in held:
        send(v, "key_up", key=key)
    draw(v)


def choose(v, t, name="stages"):
    x, y = place(v, name, t)
    sweep(v, (x, y))
    release(v, x, y)


def test_nothing_changes_before_editing_begins(viewer):
    before = viewer.data("stages")
    pull(viewer, "stages", 9, 8)  # moves the window as ever
    assert viewer.data("stages") is before and viewer.center > 5
    choose(viewer, 8)
    strike(viewer, "Delete")
    strike(viewer, "a", "a")
    assert viewer.data("stages") is before and viewer.edits == 0


@pytest.mark.parametrize("plot", ["stages", "lfp"])
def test_an_end_can_be_dragged_in_every_plot_that_shows_it(viewer, plot):
    """The trace has the intervals as a tint."""
    strike(viewer, "e", "e")
    assert viewer.editing == "stages"
    pull(viewer, plot, 9, 8)
    assert ends(viewer) == [[1, 3], [3, 5], [7, 8]]
    assert viewer.center == 5 and viewer.edits == 1
    assert viewer.selection == ("stages", 2)
    pull(viewer, plot, 7, 6)
    assert ends(viewer)[2] == [6, 8]
    pull(viewer, plot, 4, 3.5)  # the middle of an interval is no end
    assert viewer.center > 5 and viewer.edits == 2


def test_an_end_on_a_layer_can_be_dragged(viewer):
    viewer.add_layer("lfp", source="stages")
    viewer.editing = "stages"
    draw(viewer)
    pull(viewer, "lfp", 9, 8)
    assert ends(viewer)[2] == [7, 8]


def test_neighbors_that_touch_move_together_unless_alt_is_down(viewer):
    viewer.editing = "stages"
    pull(viewer, "stages", 3, 2)
    assert ends(viewer)[:2] == [[1, 2], [2, 5]]
    viewer.undo()
    pull(viewer, "stages", 3.02, 4, held=("Alt",))
    assert ends(viewer)[:2] == [[1, 3], [3.98, 5]]  # as far as the pointer went


def test_an_end_stops_at_its_neighbor_at_its_other_end_and_at_the_data(viewer):
    viewer.editing = "stages"
    pull(viewer, "stages", 7, 4)
    assert ends(viewer)[1:] == [[3, 5], [5, 9]]
    pull(viewer, "stages", 9, 1)
    start, stop = viewer.data("stages").values[2]
    assert 0 < stop - start < 1e-3
    viewer.undo()
    viewer.seek(9, span=4)
    draw(viewer)
    pull(viewer, "stages", 9, 10.9)
    assert ends(viewer)[2] == [5, 10]


def test_an_end_snaps_to_the_cursor(viewer):
    viewer.editing = "stages"
    viewer.seek(8.123456)
    draw(viewer)
    pull(viewer, "stages", 9, 8.14)
    assert viewer.data("stages").end[2] == pytest.approx(8.123456, abs=1e-9)


def test_one_undo_takes_back_a_whole_drag_and_escape_drops_it(viewer):
    viewer.editing = "stages"
    before = viewer.data("stages")
    pull(viewer, "stages", 9, 8)
    strike(viewer, "z", modifiers=COMMAND)
    assert viewer.data("stages") is before
    strike(viewer, "z", modifiers=("Control", "Shift"))
    assert ends(viewer)[2] == [7, 8]
    strike(viewer, "z", modifiers=COMMAND)
    sweep(viewer, place(viewer, "stages", 9), place(viewer, "stages", 8))
    draw(viewer)  # ImGui takes the pointer a frame later after a key
    assert ends(viewer)[2] == [7, 8]  # while it is held
    strike(viewer, "Escape")
    assert viewer.data("stages") is before
    pull_to(viewer, *place(viewer, "stages", 6))
    release(viewer, *place(viewer, "stages", 6))
    assert viewer.data("stages") is before and viewer.center == 5
    assert not viewer._changes.done and viewer.editing == "stages"


def test_a_measured_time_becomes_an_interval_with_the_last_label(viewer, widgets):
    viewer.editing = "stages"
    pull(viewer, "lfp", 5.5, 6.5, held=("Shift",))
    strike(viewer, "a", "a")
    assert ends(viewer)[2] == [5.5, 6.5] and stage(viewer)[2] is None
    assert viewer.selection == ("stages", 2) and viewer.range is None
    inspect(viewer, widgets, "stages")
    menu(viewer, widgets, "give", "REM")
    assert stage(viewer) == ["Wake", "REM", "REM", "Wake"]
    viewer.range = 9.2, 9.8
    strike(viewer, "a", "a")
    assert stage(viewer)[-1] == "REM"
    strike(viewer, "a", "a")  # without a measured time it only tells what to do
    assert viewer.data("stages").shape == (5, 2)


def test_a_new_interval_fills_the_room_between_its_neighbors(viewer):
    viewer.add_interval("stages", 4, 8, "REM")
    assert ends(viewer) == [[1, 3], [3, 5], [5, 7], [7, 9]]
    for taken in ((1.5, 2), (0, 10), (4, 6)):
        with pytest.raises(ValueError, match="interval"):
            viewer.add_interval("stages", *taken)
    assert viewer.edits == 1


@pytest.mark.parametrize("key", ["Delete", "Backspace"])
def test_a_key_deletes_the_selected_interval(viewer, key):
    viewer.editing = "stages"
    choose(viewer, 4)
    strike(viewer, key)
    assert ends(viewer) == [[1, 3], [7, 9]] and viewer.selection is None
    strike(viewer, key)  # nothing is selected any more
    assert viewer.data("stages").shape == (2, 2)


def test_the_inspector_edits_and_offers_a_new_label(viewer, widgets):
    inspect(viewer, widgets, "stages")
    assert "give" not in widgets
    menu(viewer, widgets, "edit")
    assert viewer.editing == "stages"
    choose(viewer, 8)
    refresh(viewer, widgets)
    menu(viewer, widgets, "give")
    write(viewer, "Drowsy")
    strike(viewer, "Enter")
    draw(viewer)
    assert stage(viewer) == ["Wake", "REM", "Drowsy"]
    refresh(viewer, widgets)
    menu(viewer, widgets, "remove edit")
    assert stage(viewer) == ["Wake", "REM"]
    menu(viewer, widgets, "edit")
    assert viewer.editing is None


def test_the_strip_labels_adds_deletes_and_takes_back(viewer, widgets):
    viewer.editing = "stages"
    viewer.range = 5.5, 6.5
    refresh(viewer, widgets)
    menu(viewer, widgets, "REM")
    assert ends(viewer) == [[1, 3], [3, 5], [5.5, 6.5], [7, 9]]
    assert stage(viewer) == ["Wake", "REM", "REM", "Wake"]
    menu(viewer, widgets, "undo edit")
    assert stage(viewer) == ["Wake", "REM", "Wake"]
    viewer.range = None
    choose(viewer, 8)
    menu(viewer, widgets, "remove edit")
    assert stage(viewer) == ["Wake", "REM"]
    menu(viewer, widgets, "edit edit")
    assert viewer.editing is None and "edit edit" not in widgets


def test_the_strip_offers_the_labels_it_has_no_room_for_in_the_inspector(widgets):
    names = [f"a rather long label {i}" for i in range(12)]
    bouts = nap.IntervalSet(np.arange(12), np.arange(12) + 0.5, metadata={"kind": names})
    with open_viewer({"bouts": bouts}, center=6, span=12) as v:
        v.editing = "bouts"
        refresh(v, widgets)
        assert names[0] in widgets and names[-1] not in widgets
        assert widgets["more labels"][1].x < widgets["add edit"][0].x
        menu(v, widgets, "more labels")
        assert v.controls.inspector.view is v.views["bouts"]


def test_labels_keep_their_rows_and_colors_until_they_come_back(viewer):
    viewer.group_intervals("stages", "stage", separate=True)
    viewer.set_color("stages", {"REM": "red"})
    names = viewer.views["stages"].track.groups.names
    viewer.remove_interval("stages", 1)
    assert viewer.views["stages"].track.groups.names == names
    assert '"REM", "Wake"]' in viewer.code()  # a figure with these intervals knows no REM
    viewer.undo()
    draw(viewer)
    assert viewer.views["stages"].primary.paint.table[1].tolist() == [1, 0, 0, 1]
    assert "REM" in viewer.code()


def test_the_other_fields_stay_with_their_intervals(viewer):
    viewer.add_interval("stages", 5.5, 6, "REM")
    viewer.move_interval("stages", 0, start=0.5)
    viewer.remove_interval("stages", 1)
    score = viewer.data("stages")["score"]
    assert score[[0, 2]].tolist() == [1, 3] and np.isnan(score[1])


def test_intervals_without_labels_get_a_field_for_them(viewer):
    viewer.replace("stages", nap.IntervalSet([1, 4], [2, 5]))
    viewer.label_interval("stages", 1, "good")
    assert viewer.views["stages"].track.groups.name == "label"
    assert viewer.data("stages")["label"][1] == "good"


def test_all_intervals_can_go_and_come_again(viewer):
    for _ in range(3):
        viewer.remove_interval("stages", 0)
        draw(viewer)
    assert not len(viewer.data("stages"))
    viewer.add_interval("stages", 2, 3, "REM")
    draw(viewer)
    assert stage(viewer) == ["REM"]
    assert viewer.data("stages").metadata_columns == ["stage", "score"]
    for _ in range(4):
        viewer.undo()
    assert stage(viewer) == ["Wake", "REM", "Wake"]


def test_labels_of_numbers_stay_numbers():
    stages = nap.IntervalSet(np.arange(8), np.arange(8) + 0.5, metadata={"label": [1, 2] * 4})
    with open_viewer({"stages": stages}) as v:
        v.label_interval("stages", 0, 2)
        assert v.data("stages")["label"].dtype == stages["label"].dtype
        assert v.data("stages")["label"][0] == 2


@pytest.mark.parametrize(
    "labels, new, kept",
    [
        ([1, 2, 3], 2.5, True),
        (np.array([1, 2, 3], "int8"), 300, True),
        ([1, 2, 3], "wake", False),
        ([True, False, True], "wake", False),
        ([True, False, True], 2, False),
    ],
)
def test_a_new_label_is_kept_as_given_or_refused(labels, new, kept):
    given = nap.IntervalSet([0, 2, 4], [1, 3, 5], metadata={"label": labels})
    calls = (
        lambda v: v.label_interval("s", 2, new),
        lambda v: v.add_interval("s", 5.2, 5.6, new),
        lambda v: v.paint_interval("s", 5.2, 5.6, new),
    )
    for call in calls:
        with open_viewer({"s": given, "x": nap.Ts([0, 6])}) as v:
            if kept:
                call(v)
                assert v.data("s")["label"].tolist()[-1] == new
            else:
                with pytest.raises(ValueError, match="cannot be one"):
                    call(v)
                assert v.data("s") is given


@pytest.mark.parametrize("change", [{"start": 4}, {"stop": 3.5}, {"start": float("nan")}])
def test_a_wrong_move_changes_nothing(viewer, change):
    before = viewer.data("stages")
    with pytest.raises(ValueError):
        viewer.move_interval("stages", 0, **change)
    with pytest.raises(ValueError, match="none at"):
        viewer.remove_interval("stages", 3)
    assert viewer.data("stages") is before and viewer.edits == 0


def test_the_result_can_be_saved_and_loaded(viewer, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    viewer.add_interval("stages", 5.5, 6)  # without a label
    viewer.editing = "stages"
    (tmp_path / "stages.npz").touch()
    strike(viewer, "s", modifiers=COMMAND)  # never over a file of somebody else
    viewer.remove_interval("stages", 1)
    strike(viewer, "s", modifiers=COMMAND)  # but over its own
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stages-1.npz", "stages.npz"]
    assert not (tmp_path / "stages.npz").stat().st_size
    loaded = nap.load_file(str(tmp_path / "stages-1.npz"))
    np.testing.assert_allclose(loaded.values, viewer.data("stages").values)
    assert loaded["stage"][0] == "Wake"
    assert viewer.save("stages", tmp_path / "mine").name == "mine.npz"
    viewer.remove_interval("stages", 0)
    strike(viewer, "s", modifiers=COMMAND)
    assert len(nap.load_file(str(tmp_path / "mine.npz"))) == viewer.views["stages"].count


def test_dots_in_a_name_tell_files_apart(viewer, tmp_path):
    names = [viewer.save("stages", tmp_path / name).name for name in ("a.01", "a.02", "a.npz")]
    assert names == ["a.01.npz", "a.02.npz", "a.npz"]
    assert sorted(path.name for path in tmp_path.iterdir()) == names


def test_a_failed_save_leaves_the_file_from_before(viewer, tmp_path, monkeypatch):
    path = viewer.save("stages", tmp_path / "a")
    before = path.read_bytes()
    viewer.remove_interval("stages", 0)

    def fail(_, name):
        with open(name, "wb") as file:
            file.write(b"half")
        raise OSError("No space left on device")

    monkeypatch.setattr(nap.IntervalSet, "save", fail)
    with pytest.raises(OSError, match="No space"):
        viewer.save("stages")
    assert [*tmp_path.iterdir()] == [path] and path.read_bytes() == before
    assert viewer.unsaved == ["stages"]


def test_an_edit_is_told_once(viewer):
    import fastplotlib as fpl

    calls = []
    viewer.editing = "stages"
    fpl.loop._process_tasks()
    viewer.on_change(calls.append)
    pull(viewer, "stages", 9, 8)
    fpl.loop._process_tasks()
    assert [call["edits"] for call in calls if "edits" in call] == [1]


def test_python_can_replace_what_the_pointer_holds(viewer):
    viewer.editing = "stages"
    sweep(viewer, place(viewer, "stages", 9), place(viewer, "stages", 8))
    viewer.replace("stages", nap.IntervalSet([2], [3], metadata={"stage": ["REM"]}))
    pull_to(viewer, *place(viewer, "stages", 6))
    release(viewer, *place(viewer, "stages", 6))
    assert ends(viewer) == [[2, 3]] and not viewer._changes.done


def test_the_view_tells_that_it_is_under_edit_and_escape_ends_it(viewer):
    assert "editing" not in told(viewer, "stages")
    viewer.editing = "stages"
    assert "editing" in told(viewer, "stages")
    point(viewer, *on_ruler(viewer, "stages", 5))
    strike(viewer, "Escape")
    assert viewer.editing is None


def test_the_text_of_a_selection_runs_after_an_edit(viewer):
    viewer.remove_interval("stages", 0)
    viewer._select(viewer.views["stages"], 1)
    from viz.code import selection

    found = eval(selection(viewer), {"viewer": viewer, "session": {}, "nap": nap})
    assert found.start[0] == 7


def test_an_edit_in_crowded_data_needs_a_closer_look(viewer):
    starts = np.arange(10_000) / 1000
    viewer.replace("stages", nap.IntervalSet(starts, starts + 0.0005))
    viewer.editing = "stages"
    draw(viewer)
    before = viewer.data("stages")
    pull(viewer, "stages", 9, 8)
    assert viewer.data("stages") is before and viewer.center > 5  # it moves the window
    viewer.seek(5, span=0.01)
    draw(viewer)
    pull(viewer, "stages", 5.0005, 5.0007)
    assert viewer.data("stages").end[5000] == pytest.approx(5.0007)


# Labels that are painted over what is there.


def test_painting_cuts_splits_and_replaces_what_was_there(viewer):
    viewer.paint_interval("stages", 4, 8, "Drowsy")
    assert ends(viewer) == [[1, 3], [3, 4], [4, 8], [8, 9]]
    assert stage(viewer) == ["Wake", "REM", "Drowsy", "Wake"]
    viewer.paint_interval("stages", 5, 6, "REM")
    assert ends(viewer)[2:5] == [[4, 5], [5, 6], [6, 8]]
    assert stage(viewer)[2:5] == ["Drowsy", "REM", "Drowsy"]
    assert viewer.selection == ("stages", 3)
    viewer.paint_interval("stages", 0, 10, "Wake")
    assert ends(viewer) == [[0, 10]]
    for _ in range(3):
        viewer.undo()
    assert ends(viewer) == [[1, 3], [3, 5], [7, 9]]


def test_a_neighbor_with_the_same_label_joins_in(viewer):
    viewer.paint_interval("stages", 5, 7, "Wake")
    assert ends(viewer) == [[1, 3], [3, 5], [5, 9]]
    viewer.paint_interval("stages", 3, 5, "Wake")
    assert ends(viewer) == [[1, 9]] and stage(viewer) == ["Wake"]
    assert viewer.data("stages")["score"].tolist() == [1]  # of the first one
    viewer.paint_interval("stages", 2, 4, "Wake")  # says nothing new
    assert ends(viewer) == [[1, 9]]


def test_painted_parts_keep_what_else_is_known_and_its_type(viewer):
    viewer.paint_interval("stages", 1.5, 2, "REM")
    score = viewer.data("stages")["score"]
    assert score[[0, 2, 3, 4]].tolist() == [1, 1, 2, 3] and np.isnan(score[1])
    viewer.undo()
    viewer.paint_interval("stages", 1, 3, "REM")  # one interval, only labeled anew
    assert ends(viewer) == [[1, 5], [7, 9]]
    viewer.undo()
    viewer.paint_interval("stages", 7, 9, "REM")
    score = viewer.data("stages")["score"]
    assert score.tolist() == [1, 2, 3] and score.dtype.kind == "i"


def test_a_cleared_time_holds_nothing(viewer):
    viewer.clear_intervals("stages", 2, 8)
    assert ends(viewer) == [[1, 2], [8, 9]] and stage(viewer) == ["Wake", "Wake"]
    viewer.clear_intervals("stages", 4, 5)  # nothing is there
    assert viewer.edits == 1
    viewer.clear_intervals("stages", 0, 10)
    draw(viewer)
    assert not len(viewer.data("stages"))
    viewer.paint_interval("stages", 2, 3, "REM")
    assert stage(viewer) == ["REM"]


def test_painting_is_what_a_vector_of_labels_would_give():
    """As in editors that keep one label for each bin, against random edits."""
    rng, count = np.random.default_rng(0), 60
    names = np.array(["a", "b", "c"])
    states = viz.Intervals(nap.IntervalSet([], []), label_by="state", labels=names)
    objects = {"x": nap.Tsd(t=np.arange(count + 1.0), d=np.zeros(count + 1)), "states": states}
    bins = np.full(count, -1)
    with open_viewer(objects) as v:
        for _ in range(150):
            start, stop = np.sort(rng.choice(count + 1, 2, replace=False))
            code = rng.integers(-1, 3)
            bins[start:stop] = code
            if code < 0:
                v.clear_intervals("states", start, stop)
            else:
                v.paint_interval("states", start, stop, names[code])
            edges = np.flatnonzero(np.diff(bins, prepend=-2, append=-2))
            spans = [(a, b, bins[a]) for a, b in zip(edges, edges[1:]) if bins[a] >= 0]
            found = v.data("states")
            assert len(found) == len(spans)
            if spans:
                np.testing.assert_allclose(found.values, [q[:2] for q in spans], atol=1e-5)
                assert list(found["state"]) == [names[q[2]] for q in spans]


def test_a_number_labels_the_measured_time(viewer):
    viewer.group_intervals("stages", "stage", labels=["Wake", "NREM", "REM"])
    viewer.editing = "stages"
    pull(viewer, "lfp", 2, 7.98, held=("Shift",))
    strike(viewer, "2", "2")
    assert ends(viewer) == [[1, 2], [2, 7.98], [7.98, 9]]
    assert stage(viewer) == ["Wake", "NREM", "Wake"] and viewer.range is None
    strike(viewer, "3", "3")  # the selected one
    assert stage(viewer) == ["Wake", "REM", "Wake"]
    strike(viewer, "7", "7")  # there is no such label
    assert viewer.edits == 2
    strike(viewer, "0", "0")
    assert ends(viewer) == [[1, 2], [7.98, 9]]


def test_a_painted_time_meets_a_border_that_was_aimed_at(viewer):
    viewer.editing = "stages"
    pull(viewer, "lfp", 5.02, 6.98, held=("Shift",))  # 3 pixels away
    strike(viewer, "1", "1")
    assert ends(viewer) == [[1, 3], [3, 7], [7, 9]]
    assert stage(viewer) == ["Wake", "REM", "Wake"]


def test_a_border_never_takes_back_what_was_painted_beyond_it(viewer):
    viewer.editing = "stages"
    viewer.group_intervals("stages", "stage", labels=["REM", "Wake"])
    viewer.range = 7, 9.02
    strike(viewer, "2", "2")  # it is Wake already up to 9 s
    assert ends(viewer)[2:] == [[7, 9.02]]


def test_after_painting_a_drag_moves_the_interval_and_not_the_measured_time(viewer):
    viewer.editing = "stages"
    pull(viewer, "lfp", 5.5, 6.5, held=("Shift",))
    strike(viewer, "1", "1")
    assert [5.5, 6.5] in ends(viewer)
    pull(viewer, "lfp", 6.5, 6.8)
    assert [5.5, 6.8] in ends(viewer)


def test_the_closer_end_of_a_measured_time_goes_before_that_of_an_interval(viewer):
    viewer.editing = "stages"
    viewer.range = 5.04, 6  # 5 pixels beside the end at 5 s
    draw(viewer)
    before = ends(viewer)
    pull(viewer, "lfp", 5.04, 5.5)
    assert ends(viewer) == before
    assert viewer.range == pytest.approx((5.5, 6), abs=0.02)


def test_numbers_do_nothing_without_an_edit_or_during_a_drag(viewer):
    viewer.range = 5.5, 6
    strike(viewer, "1", "1")
    assert viewer.edits == 0
    viewer.range, viewer.editing = None, "stages"
    sweep(viewer, place(viewer, "stages", 9), place(viewer, "stages", 8))
    draw(viewer)
    strike(viewer, "1", "1")
    strike(viewer, "Delete")
    release(viewer, *place(viewer, "stages", 8))
    assert viewer.edits == 1 and ends(viewer)[2] == [7, 8]


def test_a_label_that_was_hidden_shows_once_it_is_painted(viewer):
    viewer.set_category_visible("stages", "REM", False)
    viewer.paint_interval("stages", 5.5, 6, "REM")
    assert viewer.views["stages"].track.groups.shown.all()


def test_scoring_can_begin_without_any_interval(widgets):
    trace = nap.Tsd(t=np.arange(11.0), d=np.zeros(11))
    states = viz.Intervals(nap.IntervalSet([], []), labels=["Wake", "REM"])
    with open_viewer({"lfp": trace, "states": states}, center=5, span=10) as v:
        draw(v)
        assert v.views["states"].track.groups.names == ("Wake", "REM")
        v.editing, v.range = "states", (2, 4)
        strike(v, "2", "2")
        assert v.data("states")["label"].tolist() == ["REM"]
        inspect(v, widgets, "states")
        assert {"show0", "show1"} <= widgets.keys()


def test_defined_labels_keep_their_order_when_other_intervals_come(viewer):
    viewer.group_intervals("stages", "stage", labels=["REM", "Wake", "NREM"])
    names = "REM", "Wake", "NREM"
    assert viewer.views["stages"].track.groups.names == names
    viewer.set_color("stages", {"NREM": "red"})
    found = nap.IntervalSet([2, 5], [3, 6], metadata={"stage": ["Odd", "NREM"]})
    viewer.replace("stages", found)
    draw(viewer)
    assert viewer.views["stages"].track.groups.names == (*names, "Odd")
    assert 'labels=["REM", "Wake", "NREM", "Odd"]' in viewer.code()
    assert viewer.views["stages"].primary.paint.swatches[2].tolist() == [1, 0, 0, 1]


def test_a_new_order_moves_colors_and_hidden_labels_with_their_labels(viewer):
    viewer.set_color("stages", {"REM": "red"})
    viewer.set_category_visible("stages", "Wake", False)
    viewer.group_intervals("stages", "stage", labels=["Wake", "NREM", "REM"])
    draw(viewer)
    assert viewer.views["stages"].track.groups.shown.tolist() == [False, True, True]
    assert viewer.views["stages"].primary.paint.swatches[2].tolist() == [1, 0, 0, 1]
    assert viewer.edits == 0 and not viewer.unsaved


@pytest.mark.parametrize("labels", [[], [None], [["a"]]])
def test_wrong_labels_are_refused(viewer, labels):
    before = viewer.views["stages"].track.groups.names
    with pytest.raises(ValueError):
        viewer.group_intervals("stages", "stage", labels=labels)
    with pytest.raises(ValueError):
        viewer.group_intervals("stages", "start", labels=["a"])
    assert viewer.views["stages"].track.groups.names == before


def test_an_undo_that_is_refused_stays_in_the_history():
    objects = {"x": nap.Tsd(t=np.arange(11.0), d=np.zeros(11)), "bouts": nap.IntervalSet(1, 2)}
    with open_viewer(objects) as v:
        v.add_interval("bouts", 3, 4)
        v.paint_interval("bouts", 5, 6, "run")  # the first label, which makes the field
        v.group_intervals("bouts", "label", separate=True)
        with pytest.raises(ValueError, match="need the field 'label'"):
            v.undo()
        assert ends(v, "bouts") == [[1, 2], [3, 4], [5, 6]]
        v.group_intervals("bouts", "label")
        v.undo()
        assert ends(v, "bouts") == [[1, 2], [3, 4]]
        v.redo()
        assert ends(v, "bouts") == [[1, 2], [3, 4], [5, 6]]


# What is not saved.


def test_only_edits_that_no_file_has_are_unsaved(viewer, tmp_path):
    assert viewer.unsaved == [] and viewer._on_want_close()
    viewer.remove_interval("stages", 0)
    assert viewer.unsaved == ["stages"]
    viewer.undo()
    assert viewer.unsaved == []
    viewer.redo()
    viewer.save("stages", tmp_path / "a")
    assert viewer.unsaved == []
    viewer.undo()  # the file has the other ones now
    assert viewer.unsaved == ["stages"]
    viewer.replace("stages", viewer.data("stages"))
    assert viewer.unsaved == []


@pytest.fixture
def closing(viewer, tmp_path, monkeypatch):
    """A figure with an edit whose window is asked to close, and whether it did."""
    monkeypatch.chdir(tmp_path)
    closed = []
    monkeypatch.setattr(viewer, "quit", lambda: closed.append(True))
    viewer.remove_interval("stages", 0)
    assert not viewer._on_want_close()
    return viewer, closed, tmp_path


@pytest.mark.parametrize(
    "role, closes, files", [("save", 1, 1), ("discard", 1, 0), ("stay", 0, 0)]
)
def test_a_window_with_edits_asks_before_it_closes(closing, widgets, role, closes, files):
    viewer, closed, folder = closing
    refresh(viewer, widgets)
    menu(viewer, widgets, role)
    draw(viewer)
    assert len(closed) == closes and len(list(folder.iterdir())) == files


@pytest.mark.parametrize("key, closes", [("Enter", 1), ("Escape", 0)])
def test_the_question_answers_to_the_keys(closing, widgets, key, closes):
    viewer, closed, folder = closing
    refresh(viewer, widgets)
    strike(viewer, "1", "1")  # the plots behind it do not listen
    strike(viewer, key)
    draw(viewer)
    assert len(closed) == len(list(folder.iterdir())) == closes and viewer.edits == 1
    refresh(viewer, widgets)
    assert "stay" not in widgets


def test_a_window_stays_when_saving_fails(closing, widgets, monkeypatch):
    viewer, closed, _ = closing

    def fail(*_):
        raise OSError("The disk is full")

    monkeypatch.setattr(viewer, "save", fail)
    refresh(viewer, widgets)
    menu(viewer, widgets, "save")
    draw(viewer)
    assert not closed and "disk is full" in viewer.controls._told[0]


def test_a_figure_without_controls_closes_at_once():
    with open_viewer({"stages": nap.IntervalSet([1], [2])}, controls=False) as v:
        v.remove_interval("stages", 0)
        assert v.unsaved and v._on_want_close()
