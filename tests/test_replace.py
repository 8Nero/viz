"""Exchange an interval set in an open figure, which then looks as if it had opened with it."""

import gc

import numpy as np
import pynapple as nap
import pytest

import viz

from ._offscreen import (
    draw,
    inspect,
    log_reads,
    open_viewer,
    pending_read,
    place,
    point,
    refresh,
    right_click,
    strike,
    told,
    write,
)

pytestmark = pytest.mark.usefixtures("offscreen")


def epochs(starts, ends, **metadata):
    return nap.IntervalSet(starts, ends, metadata=metadata or None)


def before():
    return epochs([1, 4, 7], [2, 6, 9], stage=["Wake", "REM", "NREM"], depth=[0.5, 1.5, 2.5])


def after():
    """Fewer and more in one: other times, another order of labels and one label is new."""
    return epochs(
        [0, 2.5, 4, 8],
        [1, 3, 6, 8.5],
        stage=["REM", "Drowsy", "REM", "Wake"],
        depth=[4, 3, 2, 1],
    )


def session(stages):
    t = np.linspace(0, 10, 1001)
    return {"speed": nap.Tsd(t=t, d=np.sin(t)), "stages": stages}


def opened(stages, **options):
    return open_viewer(session(stages), center=5, span=10, **options)


def picture(viewer):
    """What a figure shows once nothing moves any more."""
    draw(viewer)
    draw(viewer)
    return np.asarray(viewer.figure.canvas.draw()).copy()


CHOICES = {
    "nothing": lambda v: None,
    "rows": lambda v: v.group_intervals("stages", "stage", separate=True),
    "no labels": lambda v: v.group_intervals("stages"),
    "a hidden label": lambda v: v.set_category_visible("stages", "REM", False),
    "colors of labels": lambda v: v.set_color("stages", {"Wake": "red", "REM": "lime"}),
    "colors by a number": lambda v: v.set_color("stages", by="depth", cmap="viridis"),
    "one color": lambda v: v.set_color("stages", "orange"),
    "lengths": lambda v: v.show_lengths("stages", 0.9),
    "a layer": lambda v: (v.add_layer("speed", source="stages"), v.hide("stages")),
    "an open session": lambda v: v.controls.timeline.toggle(),
    "an inspector": lambda v: v.inspect("stages"),
}


@pytest.mark.parametrize("choice", CHOICES.values(), ids=CHOICES)
def test_a_figure_looks_as_if_it_had_opened_with_the_new_intervals(choice):
    with opened(after()) as viewer:
        choice(viewer)
        wanted, text = picture(viewer), viewer.code()
    with opened(before()) as viewer:
        choice(viewer)
        old = picture(viewer)
        viewer.replace("stages", after())
        found = picture(viewer)
        assert viewer.code() == text
    assert (old != wanted).any()
    np.testing.assert_array_equal(found, wanted)


def test_the_new_intervals_are_in_the_very_next_draw():
    """Without waiting for the worker, so the bands never blink."""
    with opened(before()) as viewer:
        draw(viewer)
        viewer.replace("stages", after())
        reads = log_reads(viewer)
        band = viewer.views["stages"].primary
        assert band.graphic.visible and len(band.data.bounds) == 4
        draw(viewer)
        assert not reads  # and nothing else is read again


def test_a_choice_for_a_label_goes_with_it_and_not_with_its_place():
    with opened(before()) as viewer:
        viewer.set_color("stages", {"Wake": "red", "NREM": "blue"})
        viewer.set_category_visible("stages", "Wake", False)
        viewer.replace("stages", after())
        track = viewer.views["stages"].track
        names = np.array(track.groups.names)
        assert names[~track.groups.shown].tolist() == ["Wake"]
        assert track.visible.tolist() == [True, True, True, False]
        own = viewer.views["stages"].chosen.own
        assert [names[code] for _, code in own] == ["Wake"]


def test_a_filter_goes_with_its_field_and_hides_no_label_that_is_new():
    first = epochs([1, 4], [2, 6], stage=["Wake", "REM"], depth=[1.0, 5])
    with opened(first) as viewer:
        viewer.filter_rows("stages", "stage", labels=["REM"])
        viewer.filter_rows("stages", "depth", low=2)
        more = epochs(
            [1, 4, 7, 9], [2, 6, 8, 10], stage=["Wake", "REM", "A", "A"], depth=[9.0, 5, 3, 1]
        )
        viewer.replace("stages", more)
        assert viewer.views["stages"].track.visible.tolist() == [False, True, True, False]
        with pytest.raises(ValueError, match="needs the field 'depth'"):
            viewer.replace("stages", epochs([1], [2], stage=["REM"]))


def test_a_color_of_missing_labels_stays_theirs():
    gaps = epochs([1, 4], [2, 6], stage=["Wake", None])
    more = epochs([1, 4, 7], [2, 6, 8], stage=["Wake", None, "A"])
    with opened(gaps) as viewer:
        viewer.group_intervals("stages", "stage")
        viewer.set_color("stages", {None: "red"})
        viewer.replace("stages", more)
        table = viewer.views["stages"].primary.paint.table
        assert table[1].tolist() == [1, 0, 0, 1]
        assert (table[[0, 2]] != table[1]).any(axis=1).all()


def test_a_selection_stays_with_its_interval():
    with opened(before()) as viewer:
        draw(viewer)
        view = viewer.views["stages"]
        viewer._select(view, 1)  # from 4 to 6 s, which is the third one after it
        viewer.replace("stages", after())
        assert viewer.selection == ("stages", 2)
        viewer.replace("stages", epochs([4], [5.5]))
        assert viewer.selection is None and view.picked is None
        draw(viewer)


def test_a_change_of_the_selection_is_told():
    import fastplotlib as fpl

    with opened(before(), controls=False) as viewer:
        draw(viewer)
        viewer._select(viewer.views["stages"], 1)
        fpl.loop._process_tasks()
        calls = []
        viewer.on_change(calls.append)
        viewer.replace("stages", after())
        fpl.loop._process_tasks()
        assert calls == [{"selection": ("stages", 2), "edits": 1}]


def test_time_loop_and_layout_stay():
    with opened(before(), layout=["stages", "speed"]) as viewer:
        viewer.seek(4, span=3)
        viewer.loop = 4, 6
        draw(viewer)
        viewer.play()
        known = viewer.span, viewer.loop, viewer.code()
        viewer.replace("stages", after())
        assert viewer.playing and (viewer.span, viewer.loop, viewer.code()) == known
        viewer.pause()
        draw(viewer)


def test_no_intervals_at_all_and_some_again():
    """What a detector returns for a threshold that is too high, also without its metadata."""
    with opened(before()) as viewer:
        viewer.group_intervals("stages", "stage", separate=True)
        viewer.set_color("stages", {"Wake": "red"})
        viewer.inspect("stages")
        for nothing in (nap.IntervalSet([], []), before()[np.zeros(3, dtype=bool)]):
            viewer.replace("stages", nothing)
            draw(viewer)
            point(viewer, *place(viewer, "stages", 5))
            assert not len(viewer.views["stages"].primary.data.bounds)
        viewer.replace("stages", before())
        draw(viewer)
        view = viewer.views["stages"]
        assert view.track.groups.separate and view.lanes == 3
        assert [color for color in view.chosen.own.values()] == ["#ff0000"]


@pytest.mark.parametrize(
    "source, error, words",
    [
        (nap.Ts([1, 2]), TypeError, "needs an IntervalSet"),
        (viz.Intervals(after()), TypeError, "must be a"),
        (epochs([1], [11]), ValueError, "within the session"),
        (epochs([1], [2]), ValueError, "'stage'"),
        (epochs([1], [2], stage=["REM"]), ValueError, "'depth'"),
    ],
)
def test_a_call_that_fails_changes_nothing(source, error, words):
    with opened(before()) as viewer:
        viewer.group_intervals("stages", "stage", separate=True)
        viewer.set_color("stages", by="depth")
        known, text = picture(viewer), viewer.code()
        with pytest.raises(error, match=words):
            viewer.replace("stages", source)
        assert viewer.code() == text
        np.testing.assert_array_equal(picture(viewer), known)


def test_only_intervals_can_be_replaced():
    with opened(before()) as viewer:
        with pytest.raises(ValueError, match="is not an IntervalSet"):
            viewer.replace("speed", after())
        with pytest.raises(ValueError, match="No view is called"):
            viewer.replace("sleep", after())


def test_labels_that_viz_chose_give_way_and_those_of_the_user_do_not():
    with opened(before()) as viewer:
        assert viewer.views["stages"].track.groups.name == "stage"
        viewer.replace("stages", epochs([1, 3], [2, 4], label=["a", "b"]))
        assert viewer.views["stages"].track.groups.name == "label"
        viewer.replace("stages", epochs([1, 3], [2, 4]))
        assert viewer.views["stages"].track.groups is None
        draw(viewer)


def test_a_state_keeps_the_color_of_its_stack():
    t = np.linspace(0, 10, 101)
    shares = nap.TsdFrame(t=t, d=np.column_stack((t / 10, 1 - t / 10)), columns=["on", "off"])
    objects = {"states": shares, "found": epochs([1], [2], label=["off"])}
    with open_viewer(objects, center=5, span=10) as viewer:
        viewer.replace("found", epochs([1, 4], [2, 5], label=["off", "on"]))
        assert viewer.views["found"].track.groups.names == ("on", "off")


def test_one_object_with_two_names_changes_under_one_of_them():
    same = before()
    objects = {"speed": session(same)["speed"], "a": same, "b": same}
    with open_viewer(objects, center=5, span=10) as viewer:
        draw(viewer)
        viewer.replace("a", after())
        draw(viewer)
        counts = [len(viewer.views[name].primary.data.bounds) for name in "ab"]
        assert counts == [4, 3]


def test_a_read_under_way_brings_nothing_old_back():
    with opened(before()) as viewer:
        draw(viewer)
        track = viewer.views["stages"].track
        viewer.seek(3, span=4)
        with pending_read(viewer, track):
            viewer.replace("stages", after())
        viewer.figure.canvas.draw()
        assert track.read_key.source == id(track.source)
        draw(viewer)
        assert len(viewer.views["stages"].primary.data.bounds) == 3  # from 1 to 5 s


def test_replaced_intervals_can_be_freed():
    import weakref

    with opened(before()) as viewer:
        viewer.inspect("stages")
        draw(viewer)
        old = weakref.ref(viewer.views["stages"].track.source)
        viewer.replace("stages", after())
        draw(viewer)
        gc.collect()
        assert old() is None


def test_open_menus_lists_and_searches_let_go_of_the_old_intervals(widgets):
    with opened(before()) as viewer:
        draw(viewer)
        right_click(viewer, *place(viewer, "stages", 8))  # the last of three
        refresh(viewer, widgets)
        assert viewer.controls.menus._entries is not None
        viewer.replace("stages", epochs([1], [2], stage=["Wake"]))
        draw(viewer)
        assert viewer.controls.menus._entries() is False
        inspect(viewer, widgets, "stages")
        viewer.controls.find.open()
        draw(viewer)
        write(viewer, "stages")
        viewer.replace("stages", after())
        draw(viewer)
        strike(viewer, "Escape")
        assert told(viewer, "stages", 2.7).endswith("1  0.50 s")
