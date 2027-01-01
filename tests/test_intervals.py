"""Exercise the rows, labels, colors and lengths of interval sets on synthetic epochs."""

from unittest.mock import patch

import numpy as np
import pynapple as nap
import pytest

from tests._offscreen import (
    click,
    double_click,
    drag,
    draw,
    inspect,
    leave,
    log_reads,
    menu,
    open_viewer,
    overlaid,
    place,
    point,
    pull_to,
    refresh,
    release,
    rgb,
    right_click,
    send,
    strike,
    sweep,
    told,
    write,
)

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def annotations():
    """Independent scorings, with an unscored gap during Wake and a bout across stages."""
    sleep = nap.IntervalSet(
        start=[0, 153, 183, 276, 318, 360],
        end=[152, 182, 275, 317, 359, 600],
        metadata={"stage": ["NREM", "REM", "Wake", "REM", "NREM", "Wake"]},
    )
    behavior = nap.IntervalSet(
        start=[0, 30, 60, 207, 264, 362],
        end=[29, 59, 195, 261, 362 - 1e-6, 600],
        metadata={
            "action": ["Explore", "Groom", "Feed", "Rest", "Rest", "Explore"],
            "location": ["Arena", "Nest", "Feeder", "Nest", "Nest", "Arena"],
        },
    )
    with open_viewer({"Sleep": sleep, "Behavior": behavior}, center=300, span=600) as v:
        v.group_intervals("Sleep", "stage")
        v.group_intervals("Behavior", "action", separate=True)
        draw(v)
        yield v, *v.time_panels


@pytest.fixture
def laps(widgets):
    """Five laps of 0.5 to 4 s in a row below a signal, open in the inspector."""
    t = np.arange(0, 20, 0.05)
    epochs = nap.IntervalSet(
        [0, 3, 6, 10, 15],
        [2, 3.5, 9, 11, 19],
        metadata={
            "side": ["left", "right", "left", "right", "left"],
            "place": ["nest", "nest", "arena", "arena", "arena"],
            "score": [1.5, 2.5, 9.25, 4.0, 0.25],
        },
    )
    objects = {"signal": nap.Tsd(t, np.sin(t)), "laps": epochs}
    with open_viewer(objects, center=10, span=20) as viewer:
        viewer.show("laps")
        inspect(viewer, widgets, "laps")
        yield viewer, log_reads(viewer)


def legend_items(viewer):
    """Capture labels and hollow markers while still drawing the real overlays."""
    draw(viewer)
    calls = overlaid(viewer)
    words = [args for name, args in calls if name == "add_text"]
    return words, [args[0] for name, args in calls if name == "add_circle"]


def drawn(viewer, name, over=None):
    """The start of each band that a set paints in its own plot, or behind another."""
    panel = viewer.views[over or name]
    mesh = (panel.layers | panel.tints)[name].graphic
    if mesh is None or not mesh.visible:
        return []
    starts = mesh.positions.value[: 4 * mesh.indices.buffer.draw_range[1] : 4, 0]
    return sorted(np.round(viewer._window.center + starts, 3).tolist())


def inks(viewer, name, *times):
    """The colors on screen at these times, below the names on the bands of a set."""
    _, top, width, height = viewer.views[name].subplot.viewport.rect
    columns = [round(width * (0.5 + (t - viewer.center) / viewer.span)) for t in times]
    image = np.asarray(viewer.figure.canvas.draw())
    return [tuple(color) for color in image[round(top + 0.8 * height), columns, :3].tolist()]


def words_on(viewer, name):
    """What is written in a plot of bands."""
    _, top, _, height = viewer.views[name].subplot.viewport.rect
    words, _ = legend_items(viewer)
    return [text for (_, y), _, text in words if top <= y < top + height]


def look_at(viewer, widgets, name):
    """Leave only this column in the table, so that no other moves it out of sight."""
    viewer.show_fields(viewer.controls.inspector.view.name, name)
    refresh(viewer, widgets)


def head(viewer, widgets, name, *path):
    """Open what the head of a column offers, click some of it and close it again."""
    look_at(viewer, widgets, name)
    menu(viewer, widgets, f"More about {name}", *path)
    strike(viewer, "Escape")
    refresh(viewer, widgets)


def handles(viewer, widgets):
    """The x of both handles at rest and the y of the histogram of lengths."""
    if "filter" not in widgets:
        look_at(viewer, widgets, "length")
        menu(viewer, widgets, "More about length")
    (left, _), (right, bottom) = widgets["filter"]
    return left + 8, right - 8, bottom - 10


def test_two_interval_sets_share_time_but_navigate_independently(annotations):
    v, sleep, behavior = annotations
    assert not v.cameras and not v.loader.decoders
    assert (v.start, v.center, v.stop, v.span) == (0, 300, 600, 600)
    assert sleep.lanes == 1 and behavior.lanes == 4

    # The same bout continues across the transition from REM to NREM.
    v.seek(300, span=60)
    draw(v)
    assert (sleep.primary.data.first, len(sleep.primary.data.bounds)) == (2, 3)
    assert (behavior.primary.data.first, len(behavior.primary.data.bounds)) == (4, 1)
    np.testing.assert_allclose(behavior.primary.data.bounds, [[-30, 30]])
    v.controls.steps.step(True)
    assert v.time == 318 and "NREM" in told(v, "Sleep", v.time)
    click(v, (place(v, "Behavior", 318, 0.05),) * 2)  # nothing is there
    assert v.time == 318 and v.focused is behavior
    v.controls.steps.step(True)
    assert v.time == 362 and "Explore" in told(v, "Behavior", v.time)

    v.center, v.span = 201, 10
    draw(v)
    assert not behavior.graphic.visible and behavior.track.interval_at(201) is None
    assert behavior.track.neighbor(201, True) == 207


def test_labels_rows_and_filter_are_local_and_preserve_layout(annotations, widgets):
    v, sleep, behavior = annotations
    inspect(v, widgets, "Behavior")
    reads = log_reads(v)
    window, sizes = v._window, [p.subplot.viewport.rect for p in v.time_panels]
    head(v, widgets, "location", "label by")
    groups = behavior.track.groups
    assert groups.name == "location" and groups.names == ("Arena", "Feeder", "Nest")
    assert behavior.lanes == 3 and behavior.paint.by == "location"
    head(v, widgets, "location", "label by")
    assert behavior.track.groups is None and behavior.lanes == 1
    head(v, widgets, "action", "rows")
    loaded = behavior.primary.data
    menu(v, widgets, "source", "location")
    stages, actions = sleep.track.groups, behavior.track.groups
    assert behavior.paint.by == "location" and actions.name == "action"
    assert stages.name == "stage" and "Sleep" not in reads

    inspect(v, widgets, "Sleep")
    head(v, widgets, "stage", "rows")
    assert sleep.lanes == 3 and behavior.lanes == 4
    menu(v, widgets, "show1")  # REM
    assert sleep.lanes == 2 and behavior.lanes == 4
    assert len(sleep.track.starts) == 4
    assert sleep.track.interval_at(300) is None
    assert actions.shown.all() and behavior.primary.data is loaded
    assert behavior.track.interval_at(300) == pytest.approx((264, 362 - 1e-6))
    menu(v, widgets, "every")
    assert stages.shown.all() and sleep.lanes == 3
    head(v, widgets, "stage", "rows")
    assert sleep.lanes == 1 and behavior.lanes == 4 and sleep.graphic.visible
    assert sizes == [p.subplot.viewport.rect for p in v.time_panels] and v._window == window


def test_interval_labels_and_legend_follow_available_space(annotations, widgets):
    v, sleep, behavior = annotations

    def read_text():
        words, _ = legend_items(v)
        height = sleep.subplot.viewport.rect[3]
        header = {s for (_, y), _, s in words if y < 24}
        bands = {s for (_, y), _, s in words if 24 <= y < height}
        return header, bands

    inspect(v, widgets, "Sleep")
    header, bands = read_text()
    assert bands == {"Wake", "NREM", "REM"}
    assert any("REM" in item for item in header)
    menu(v, widgets, "style", "names")
    strike(v, "Escape")
    assert not sleep.named and behavior.named
    assert not read_text()[1]
    assert "3" in told(v, "Sleep", 300)
    point(v)

    # Drag the divider up, then restore the full key without resetting the labels.
    y = behavior.subplot.frame.rect[1]
    sweep(v, (200, y), (200, 100))
    release(v, 200, 100)
    assert sleep.subplot.viewport.rect[3] <= 100
    assert read_text()[0] == {"Sleep"}
    v.reset_layout()
    assert "152.00 s" in told(v, "Sleep")  # the length of what is under the pointer now
    send(v, "pointer_leave")
    draw(v)
    assert read_text() == (header, set())
    v.inspect()
    v.figure.canvas.set_logical_size(200, 680)
    draw(v)
    assert read_text()[0] == {"Sleep"}


def test_the_names_of_a_set_go_in_every_plot_of_intervals(annotations, widgets):
    v, _, _ = annotations
    v.add_layer("Behavior", source="Sleep")
    inspect(v, widgets, "Sleep")

    def count():
        return [words_on(v, name).count("REM") for name in ("Sleep", "Behavior")]

    named = count()
    assert min(named) >= 2  # on both bands
    menu(v, widgets, "style", "names")
    strike(v, "Escape")
    assert max(count()) <= 1  # at most in the key beside the name


def test_a_name_on_a_band_starts_where_the_line_above_it_ends_now():
    laps = nap.IntervalSet([0, 6], [5, 9], metadata={"side": ["Left", "Right"]})
    rest = nap.IntervalSet([20], [21])
    with open_viewer({"laps": laps, "rest": rest}, center=5, span=10) as v:
        v.set_layout(["laps:200", "rest"])
        draw(v)

        def start():
            draw(v)
            return min(
                args[0][0]
                for kind, args in overlaid(v)
                if kind == "add_text" and args[-1] == "Left" and args[0][1] > 24
            )

        alone = start()
        v.add_layer("laps", source="rest")  # the key of the colors makes room
        assert start() < alone


def test_rows_of_intervals_begin_below_the_name_and_its_labels(widgets):
    names = ["aborted", "correct", "early", "late", "missed"]
    starts = np.arange(20.0)
    trials = nap.IntervalSet(starts, starts + 0.9, metadata={"outcome": names * 4})
    with open_viewer({"trials": trials}, center=10, span=20) as v:
        view = v.views["trials"]
        v.group_intervals("trials", "outcome", separate=True)
        draw(v)
        for wanted in 142, 100, 60:  # the last one has no room to spare
            v.figure.canvas.set_logical_size(900, 60 + wanted)
            draw(v)
            _, top, _, height = view.subplot.viewport.rect
            edges = height * np.array([view.primary.edges(code) for code in range(5)])
            head = 28 if height >= 100 else 0
            assert edges[0, 0] > head and edges[-1, 1] < height
            assert (np.diff(edges.ravel()) > 0).all()
            np.testing.assert_allclose(np.diff(edges[:, 0]), (height - head) / 5)
            # What is painted, what is pointed at and what the clicks find lie at one place.
            draw(v)
            image = np.asarray(v.figure.canvas.draw())[..., :3].astype(int)
            for code in range(5):
                _, y = place(v, "trials", code + 10.45, edges[code].mean() / height)
                left = round(place(v, "trials", code + 10.05, 0)[0])
                ink = image[round(y), left] - rgb(v.palette.surface)
                assert abs(ink).max() > 20
                assert view.primary.near(code + 10.45, (y - top) / height) == code + 10


def test_legend_marks_a_hidden_category_with_a_hollow_dot(annotations):
    from viz.style.theme import u32

    v, _, _ = annotations
    v.set_category_visible("Behavior", "Rest", False)
    draw(v)
    words, circles = legend_items(v)
    names = [(x + 8, y - 7.5) for x, y in circles]
    marked = {(text, color) for pos, color, text in words if pos in names}
    assert marked == {("Rest", u32(v.controls.colors.hint))}


def test_fit_uses_the_pointed_row_and_original_bounds(annotations, widgets):
    v, sleep, behavior = annotations
    v.seek(300, span=10)
    draw(v)
    top = behavior.subplot.viewport.rect[1]
    click(v, ((18, top + 12), (18, top + 12)))
    refresh(v, widgets)
    assert v.controls.inspector.view is behavior
    menu(v, widgets, "style", "names")
    strike(v, "Escape")
    _, top, width, h = behavior.subplot.viewport.rect
    # There is a Rest bout, but no Explore bout at this time.
    right_click(v, width / 2, top + 0.20 * h)
    assert "Fit interval" not in widgets
    rest = behavior.track.groups.field.code_for("Rest")
    edges = behavior.primary.edges(rest)
    geometry = behavior.graphic.positions.value.copy()
    for mode in (True, False):
        v.guides = mode
        draw(v)
        assert behavior.primary.edges(rest) == edges
        np.testing.assert_array_equal(behavior.graphic.positions.value, geometry)
    right_click(v, width / 2, top + np.mean(edges) * h)
    menu(v, widgets, "Fit interval")
    start, end = behavior.track.support[4]
    assert v.center == pytest.approx((start + end) / 2)
    assert v.span == pytest.approx(1.3 * (end - start))
    assert sleep.track.interval_at(v.center) is not None
    point(v, *place(v, "Behavior", 300, np.mean(edges)))
    assert told(v, "Behavior").endswith("4  98.00 s")


def test_a_label_field_or_else_the_first_text_names_and_colors_a_set_by_itself():
    starts, sides, kinds = np.arange(13), "lrlrlrlrlrlrl", "aabbaabbaabba"

    def epochs(**metadata):
        fields = {name: list(values) for name, values in metadata.items()}
        return nap.IntervalSet(starts, starts + 0.8, metadata=fields)

    sets = {
        "named": epochs(side=sides, label=kinds),
        "sorted": epochs(side=sides, category=kinds),
        "first": epochs(note="x" * 13, side=sides, kind=kinds),
        "many": epochs(name="abcdefghijklm"),
        "none": epochs(),
    }
    with open_viewer(sets, center=6.5, span=13) as v:
        draw(v)
        groups = [panel.track.groups for panel in v.panels]
        fields = [g and g.name for g in groups]
        assert fields == ["label", "category", "side", None, None]
        assert {"a", "b"} < set(words_on(v, "named"))
        assert {"l", "r"} < set(words_on(v, "first")) and not {"a", "b"} & set(
            words_on(v, "many")
        )
        a, b, c = inks(v, "named", 0.4, 1.4, 2.4)
        assert a == b != c
        a, b, c = inks(v, "first", 0.4, 1.4, 2.4)
        assert a == c != b
        many, none = (inks(v, name, 0.4, 1.4, 2.4) for name in ("many", "none"))
        assert len(set(many)) == len(set(none)) == 1 and many != none


def test_numbers_do_not_label_a_set_in_place_of_its_first_text():
    trials = nap.IntervalSet(
        [0, 3, 6], [2, 5, 8], metadata={"block": [1, 1, 2], "side": ["left", "right", "left"]}
    )
    with open_viewer({"trials": trials}) as v:
        assert v.panels[0].track.groups.name == "side"


def test_a_label_hides_on_a_click_and_with_alt_stays_alone(laps, widgets):
    v, reads = laps
    window = v._window
    for role, held, left in (
        ("show1", (), [0, 6, 15]),
        ("show1", (), [0, 3, 6, 10, 15]),
        ("show1", ("Alt",), [3, 10]),
        ("show0", ("Alt",), [0, 6, 15]),
        ("show0", ("Alt",), [0, 3, 6, 10, 15]),
    ):
        click(v, widgets[role], *held)
        leave(v)
        assert drawn(v, "laps") == drawn(v, "laps", over="signal") == left
    assert v._window == window and not reads


def test_a_label_keeps_the_color_picked_from_its_swatch(laps, widgets):
    v, reads = laps
    left, right, last = before = inks(v, "laps", 1, 3.25, 17)
    assert left == last != right
    menu(v, widgets, "label1", "swatch0")
    picked = inks(v, "laps", 1, 3.25, 17)
    assert picked[1] != right and (picked[0], picked[2]) == (left, last)
    assert inks(v, "laps", 10.5) == [picked[1]]
    menu(v, widgets, "label1", "auto")
    assert inks(v, "laps", 1, 3.25, 17) == before and not reads


def test_shade_the_other_views_covers_every_other_time_plot(widgets):
    t = np.arange(0, 10, 0.1)
    objects = {
        "speed": nap.Tsd(t, np.sin(t)),
        "licks": nap.Ts([1, 3]),
        "laps": nap.IntervalSet([1, 6], [4, 9]),
    }
    with open_viewer(objects, center=5, span=10) as v:
        inspect(v, widgets, "laps")
        reads, window = log_reads(v), v._window
        others = v.views["speed"], v.views["licks"]
        for shaded in (True, False, True):
            for panel in others:
                assert (
                    drawn(v, "laps", over=panel.name) == [1, 6] if shaded else not panel.tints
                )
            assert drawn(v, "laps") == [1, 6] and all("laps" not in p.layers for p in others)
            menu(v, widgets, "shade", "All others")
            strike(v, "Escape")
            refresh(v, widgets)
        menu(v, widgets, "shade", "speed")
        assert "laps" in v.views["speed"].layers and "laps" not in v.views["licks"].layers
        assert 'viewer.add_layer("speed", source="laps")' in v.code()
        menu(v, widgets, "licks")  # the list stays open for the next one
        assert not v.views["laps"].shades and "laps" in v.views["licks"].layers
        menu(v, widgets, "auto")
        assert v.views["laps"].shades and all("laps" not in p.layers for p in others)
        assert v._window == window and not reads


def test_only_the_first_set_shades_until_it_is_closed_and_a_plot_with_its_bands_needs_no_tint():
    t = np.arange(0, 10, 0.1)
    objects = {
        "speed": nap.Tsd(t, np.sin(t)),
        "place": nap.TsdFrame(t, np.c_[np.sin(t), np.cos(t)]),
        "laps": nap.IntervalSet([1, 6], [4, 9]),
        "sleep": nap.IntervalSet(2, 3),
    }
    with open_viewer(objects, center=5, span=10) as v:
        v.set_state_space("place", 0, 1)

        def tints():
            draw(v)
            return {panel.name: sorted(panel.tints) for panel in v.time_panels if panel.tints}

        assert tints() == {"speed": ["laps"], "sleep": ["laps"]}
        v.shade("sleep")
        assert tints() == {
            "speed": ["laps", "sleep"], "sleep": ["laps"], "laps": ["sleep"]
        }  # fmt: skip
        v.hide("laps")
        assert tints() == {"speed": ["sleep"]}
        v.add_layer("speed", source="sleep")
        assert tints() == {}
        v.show("laps")
        v.shade("sleep", False)
        assert tints() == {"speed": ["laps"], "sleep": ["laps"]}
        with pytest.raises(ValueError):
            v.shade("speed")


def test_a_selected_interval_stands_out_in_the_tint_of_every_view():
    objects = {
        "speed": nap.Tsd([0, 10], [0, 0]),
        "laps": nap.IntervalSet([1, 6], [4, 9]),
    }
    with open_viewer(objects, center=5, span=10) as v:
        draw(v)
        speed, _ = v.panels
        _, top, width, height = speed.subplot.viewport.rect

        def light():
            """The brightness between two intervals, in the first and in the second."""
            image = np.asarray(v.figure.canvas.draw()).astype(int)
            row = image[round(top + height / 4), :, 1]
            return [row[round(width * t / 10)] for t in (4.5, 2, 8)]

        gap, first, second = light()
        assert gap < first == second
        click(v, (place(v, "laps", 8), place(v, "laps", 8)))
        assert light()[:2] == [gap, first] and light()[2] > second


def test_the_selected_interval_has_its_own_faint_color_in_every_other_time_plot():
    """Also one of a set that does not shade the others, and one without a view."""
    t = np.arange(0, 100, 0.1)
    objects = {
        "speed": nap.Tsd(t, np.zeros(len(t))),
        "laps": nap.IntervalSet([1, 60], [4, 90]),
        "side": nap.IntervalSet([2, 6], [4, 9], metadata={"label": ["left", "right"]}),
    }
    with open_viewer(objects, center=5, span=10) as v:
        v.shade("laps", False)
        speed, side = v.views["speed"], v.views["side"]

        def ground(time, name="speed"):
            draw(v)
            x, y = map(round, place(v, name, time, 0.25))
            return np.asarray(v.figure.canvas.draw())[y, x, :3].astype(float)

        plain = ground(8)
        for i, inside, outside in (0, 3, 8), (1, 8, 3):
            v._select(side, i)
            ink = 255 * side.primary.ink(i)[0, :3]
            tone = (ground(inside) - plain) / (ink - plain)
            assert 0.08 < tone.mean() < 0.22 and np.ptp(tone) < 0.08  # the band has 0.36
            assert ground(outside).tolist() == plain.tolist()
        assert abs(ground(8, "laps") - ground(8)).max() <= 1  # also between other intervals

        shaded = ground(8)
        v.controls.focus(side)  # its row in the bar still tells what is selected
        v.hide("side")
        assert ground(8).tolist() == shaded.tolist()
        v.show("side")
        v.set_color("side", "#ff0000")
        red = ground(8) - plain
        assert red[0] > 5 and abs(red[1:]).max() < red[0] / 2
        v.center = 9  # the light goes along with the data
        assert (ground(8) - plain)[0] > 5 and ground(5).tolist() == plain.tolist()

        v.add_layer("speed", source="side")  # its band is there now
        draw(v)
        assert not speed.glow.graphic.visible
        v.set_layer_visible("speed", "side", False)
        draw(v)
        assert speed.glow.graphic.visible  # a hidden band tells nothing
        v.remove_layer("speed", "side")
        draw(v)
        assert speed.glow.graphic.visible
        v._select()
        assert ground(8).tolist() == plain.tolist()


def test_the_tint_is_as_light_with_many_labels_as_with_one():
    start = np.arange(0, 3600, 0.5)
    objects = {"speed": nap.Tsd([0, 3600], [0, 0])}
    for count in (1, 6):
        label = np.array(list("abcdef"))[np.arange(len(start)) % count]
        objects[f"laps{count}"] = nap.IntervalSet(start, start + 0.4, metadata={"label": label})
    with open_viewer(objects, center=1800, span=3600) as v:
        lights = []
        for name, other in (("laps1", "laps6"), ("laps6", "laps1")):
            v.shade(name)
            v.shade(other, False)
            draw(v)
            _, _, width, height = v.panels[0].subplot.viewport.rect
            image = np.asarray(v.figure.canvas.draw())
            lights.append(image[round(height / 4), round(width / 4), :3].tolist())
        assert lights[0] == lights[1] != rgb(v.palette.surface)


def test_missing_values_and_the_text_missing_hide_independently(widgets):
    epochs = nap.IntervalSet(
        [0, 2, 4], [1, 3, 5], metadata={"mode": ["Missing", None, "kept"], "side": list("aba")}
    )
    with open_viewer({"Periods": epochs}, center=2.5, span=5) as v:
        track = v.panels[0].track
        v.group_intervals("Periods", "mode")
        inspect(v, widgets, "Periods")
        assert len(set(track.groups.names)) == 3 and track.groups.codes.tolist() == [0, 2, 1]
        menu(v, widgets, "show2")  # None
        assert drawn(v, "Periods") == [0, 4]
        assert track.neighbor(0.5, True) == 4 and track.interval_at(2.5) is None
        menu(v, widgets, "show2", "show0")
        assert drawn(v, "Periods") == [2, 4]
        v.group_intervals("Periods", "side")  # other labels bring nothing back
        draw(v)
        assert drawn(v, "Periods") == [2, 4] and track.groups.shown.all()
        menu(v, widgets, "every")
        assert drawn(v, "Periods") == [0, 2, 4]


def test_a_number_can_be_taken_off_as_label_while_python_uses_it_and_rows_stay_apart(widgets):
    fields = {
        "score": [0.5, 1.25],
        "mixed": np.array(["left", 1], dtype=object),
        "side": ["a", "b"],
    }
    epochs = nap.IntervalSet([0, 2], [1, 3], metadata=fields)
    with open_viewer({"Periods": epochs}, center=1.5, span=3) as v:
        panel = v.panels[0]
        v.group_intervals("Periods", "score", separate=True)
        inspect(v, widgets, "Periods")
        head(v, widgets, "score", "label by")
        assert panel.track.groups is None and panel.lanes == 1
        v.group_intervals("Periods", "score", separate=True)
        head(v, widgets, "side", "label by")
        assert panel.track.groups.name == "side" and panel.lanes == 2
        look_at(v, widgets, "score")
        menu(v, widgets, "More about score")
        assert "filter" in widgets and "label by" not in widgets


def test_a_search_finds_one_of_569_labels_in_a_small_light_window(widgets):
    starts = np.arange(569)
    names = [f"Phase {i}" for i in starts]
    epochs = nap.IntervalSet(starts, starts + 0.5, metadata={"state": names})
    frame = nap.TsdFrame(t=[0, 1, 4], d=[[1, 2], [2, 3], [3, 4]])
    objects = {"Readings": frame, "Cycles": epochs}
    with open_viewer(objects, center=2.1, span=4.2, theme="light") as v:
        v.figure.canvas.set_logical_size(380, 280)
        v.group_intervals("Cycles", "state")
        inspect(v, widgets, "Cycles")
        track, window = v.views["Cycles"].track, v._window
        reads = log_reads(v)

        def turn(distance):
            """Turn the wheel over the inspector or over the list in front of it."""
            point(v, 300, 200)
            send(v, "wheel", x=300, y=200, dx=0, dy=distance)
            refresh(v, widgets)

        def lines():
            return {name for name in names if name in widgets}

        turn(60)
        click(v, widgets["shown"])
        refresh(v, widgets)
        first = lines()
        assert names[0] in first and len(first) < 10
        buttons = [widgets[role] for role in ("##search", "none")]
        assert all(0 < top.y and bottom.y < 280 for top, bottom in buttons)
        menu(v, widgets, names[0])
        assert drawn(v, "Cycles", over="Readings") == [1, 2, 3, 4]
        turn(300)
        assert lines() - first and len(lines()) < 10
        assert [widgets[role] for role in ("##search", "all")] == buttons
        write(v, "568")
        refresh(v, widgets)
        assert lines() == {names[-1]}
        menu(v, widgets, names[-1])
        assert np.flatnonzero(~track.groups.shown).tolist() == [0, 568]
        assert track.neighbor(567, True) is None
        menu(v, widgets, "all")
        assert track.groups.shown.all() and track.neighbor(567, True) == 568
        menu(v, widgets, "none")
        assert not drawn(v, "Cycles", over="Readings")
        assert v._window == window and not reads


@pytest.mark.parametrize("field", ["half", None])
def test_an_open_list_of_labels_goes_along_with_a_change_from_python(widgets, field):
    starts = np.arange(10) * 2
    fields = {"state": list("abcdefghij"), "half": list("xxxxxyyyyy")}
    bouts = nap.IntervalSet(starts, starts + 1, metadata=fields)
    with open_viewer({"bouts": bouts}, center=10, span=20) as v:
        inspect(v, widgets, "bouts")
        menu(v, widgets, "shown")
        assert "item9" in widgets
        v.group_intervals("bouts", field)
        refresh(v, widgets)
        assert "item9" not in widgets


def test_lengths_leave_out_intervals_in_every_plot_and_under_the_pointer(laps):
    v, reads = laps
    own = v.views["laps"]
    window = v.center, v.span
    v.show_lengths("laps", 1, 3)
    draw(v)
    assert drawn(v, "laps") == drawn(v, "laps", over="signal") == [0, 6, 10]
    y = sum(own.subplot.viewport.rect[1::2]) - 5
    assert own.interval_hit(7, y)[1] == 2 and own.interval_hit(16, y) is None
    _, top, width, height = own.subplot.viewport.rect
    for t, picked in ((16, None), (7, (6, 9))):
        place = width * t / 20, top + 0.8 * height
        click(v, (place, place))
        selected = v._picked_interval
        assert selected is None if picked is None else tuple(selected) == picked
    v.show_lengths("laps", 4)
    draw(v)
    assert drawn(v, "laps") == [15] and v._picked_interval is None
    for name, lengths in (("laps", (3, 1)), ("laps", (-1, None)), ("signal", (1, None))):
        with pytest.raises(ValueError):
            v.show_lengths(name, *lengths)
    v.show_lengths("laps")
    draw(v)
    assert drawn(v, "laps") == [0, 3, 6, 10, 15] and tuple(v._picked_interval) == (6, 9)
    assert (v.center, v.span) == window and not reads


def test_intervals_without_a_label_are_hidden_by_none():
    bouts = nap.IntervalSet([0, 2, 4], [1, 3, 5], metadata={"action": ["Rest", None, "Run"]})
    with open_viewer({"bouts": bouts}, center=3, span=6) as v:
        track = v.views["bouts"].track
        v.set_category_visible("bouts", None, False)
        assert dict(zip(track.groups.names, track.groups.shown)) == {
            "Rest": True,
            "Run": True,
            "Missing": False,
        }
        v.show_categories("bouts")
        assert track.groups.shown.all()
        with pytest.raises(ValueError, match="Name the field"):
            v.group_intervals("bouts", separate=True)
        assert track.groups.name == "action"
        v.group_intervals("bouts", None)
        with pytest.raises(ValueError, match="Choose a field"):
            v.set_category_visible("bouts", "Rest", False)


def test_trials_can_be_labeled_and_filtered_by_a_few_directions(widgets):
    start = np.arange(16.0)
    fields = {"orientation": np.tile([0, 45, 90, 135], 4), "phase_deg": start * 20}
    trials = nap.IntervalSet(start, start + 0.5, metadata=fields)
    with open_viewer({"trials": trials}, center=8, span=16) as v:
        inspect(v, widgets, "trials")
        view = v.views["trials"]
        assert view.track.groups is None
        look_at(v, widgets, "phase_deg")
        menu(v, widgets, "More about phase_deg")
        assert "filter" in widgets and "label by" not in widgets  # there are too many
        strike(v, "Escape")
        refresh(v, widgets)
        head(v, widgets, "orientation", "rows")
        assert view.lanes == 4 and view.track.groups.names == ("0", "45", "90", "135")
        menu(v, widgets, "show1")
        assert view.lanes == 3 and len(view.track.starts) == 12


def test_jumps_and_loops_skip_intervals_by_length(laps):
    v, _ = laps
    v.show_lengths("laps", 1, 3)
    v.seek(1)
    v._focused = v.views["laps"]
    strike(v, "l")
    assert v.loop == (0, 2)
    for forward, time, loop in (
        (True, 6, (6, 9)),
        (True, 10, (10, 11)),
        (True, 10, (10, 11)),  # the last one takes too long
        (False, 6, (6, 9)),
    ):
        v.controls.steps.step(forward)
        assert v.time == time and v.loop == loop
    v.loop = v.selected = None
    v.center, v.span = 16, 2
    strike(v, "l")
    assert v.loop == (15, 17)  # the window, for want of an interval at the cursor


def test_the_table_and_the_label_counts_follow_the_filters_until_show_all(laps, widgets):
    v, reads = laps
    groups = v.views["laps"].track.groups

    def rows():
        refresh(v, widgets)
        return [i for i in range(5) if f"row{i}" in widgets]

    def hidden():
        """Those that stay in the table in gray, below the others."""
        assert rows() == [0, 1, 2, 3, 4]
        below = sorted(range(5), key=lambda i: widgets[f"row{i}"][0].y)
        return sorted(below[v.views["laps"].shown_count :])

    assert rows() == [0, 1, 2, 3, 4] and groups.counts.tolist() == [3, 2]
    assert "every" not in widgets
    v.show_lengths("laps", 1, 3)
    assert hidden() == [1, 4] and groups.counts.tolist() == [2, 1]
    click(v, widgets["show1"])  # right
    assert hidden() == [1, 3, 4] and groups.counts.tolist() == [2, 1]
    assert drawn(v, "laps") == drawn(v, "laps", over="signal") == [0, 6]
    click(v, widgets["every"])
    assert rows() == [0, 1, 2, 3, 4] and "every" not in widgets
    assert drawn(v, "laps") == [0, 3, 6, 10, 15] and not reads


def test_any_column_filters_the_intervals_in_every_plot_whatever_their_labels(laps, widgets):
    v, _ = laps
    head(v, widgets, "place", "nest")  # takes it out
    assert drawn(v, "laps") == drawn(v, "laps", over="signal") == [6, 10, 15]
    assert v.views["laps"].track.groups.counts.tolist() == [2, 1]
    code = v.code()
    v.group_intervals("laps", None)
    v.filter_rows("laps", "score", low=1)
    draw(v)
    assert drawn(v, "laps") == [6, 10]  # without labels the other filter still counts
    v.filter_rows("laps")
    v.group_intervals("laps", "side")
    exec(code, {"viewer": v})
    draw(v)
    assert drawn(v, "laps") == [6, 10, 15]


def test_a_field_called_length_does_not_stand_in_for_the_time_that_intervals_take():
    runs = nap.IntervalSet([0, 4], [1, 7], metadata={"length": [90.0, 20.0]})  # in cm
    with open_viewer({"runs": runs}, center=5, span=10) as v:
        v.show_lengths("runs", shortest=2)
        draw(v)
        assert drawn(v, "runs") == [4]


def test_the_eye_behind_a_long_count_stays_in_reach_in_a_small_window(widgets):
    starts = np.arange(12_000)
    epochs = nap.IntervalSet(starts, starts + 0.1 + starts % 7 / 10)
    with open_viewer({"epochs": epochs}, center=10, span=20) as v:
        v.figure.canvas.set_logical_size(380, 480)
        v.show_lengths("epochs", shortest=0.3)
        inspect(v, widgets, "epochs")
        menu(v, widgets, "every")
        assert "every" not in widgets and v.panels[0].shown_count == 12_000


def test_length_handles_filter_while_they_move_and_a_double_click_lets_go(laps, widgets):
    v, reads = laps
    window = v._window
    left, right, y = handles(v, widgets)

    def press(x):
        sweep(v, (x, y))

    def move(share):
        x = left + share * (right - left)
        pull_to(v, x, y)
        return drawn(v, "laps")

    # The axis goes from the shortest lap to the longest but a few, 0.5 to 3.9 s.
    press(right)
    assert move(0.9) == [0, 3, 6, 10]
    assert move(0.5) == [0, 3, 10]
    assert move(0.3) == [3, 10]
    assert move(-9) == [3]  # far outside the window
    release(v, 0, y)
    assert drawn(v, "laps", over="signal") == [3]
    double_click(v, ((right, y),) * 2)
    assert drawn(v, "laps") == [0, 3, 6, 10, 15]
    press(left)
    assert move(0.5) == [6, 15]
    release(v, left, y)
    assert v._window == window and not reads


def test_length_handles_split_lengths_that_differ_by_little(widgets):
    # Trials of 10 s that end up to 90 ms late.
    starts = np.arange(10) * 11
    trials = nap.IntervalSet(starts, starts + 10 + np.arange(10) / 100)
    with open_viewer({"trials": trials}, center=55, span=110) as v:
        inspect(v, widgets, "trials")
        left, right, y = handles(v, widgets)
        drag(v, y, left, left + 12, (left + right) / 2)
        assert drawn(v, "trials") == starts[5:].tolist()


def test_a_length_handle_leaves_the_other_bound_as_it_is(laps, widgets):
    v, _ = laps
    left, right, y = handles(v, widgets)
    v.show_lengths("laps", shortest=2.004)
    draw(v)
    drag(v, y, right, right - 12, right - 20)
    assert drawn(v, "laps") == [6]
    v.show_lengths("laps", longest=3.9)
    draw(v)
    drag(v, y, left, left + 12, left + 20)
    assert drawn(v, "laps") == [0, 6, 10]


def test_a_length_handle_tells_the_new_length_from_its_first_move_on(laps, widgets):
    v, _ = laps
    left, right, y = handles(v, widgets)
    sweep(v, (right, y))
    knobs = v.controls.widgets.knobs
    with patch.object(v.controls.widgets, "knobs", side_effect=knobs) as said:
        pull_to(v, (left + right) / 2, y)
    told = {call.args[1][1] for call in said.call_args_list if call.args[0] == "end"}
    _, longest = v.views["laps"].filters.chosen["length"]
    assert told == {longest}


def test_a_band_shorter_than_a_pixel_shows_where_its_neighbors_are_filtered_out():
    # Bouts of 10 ms every 20 ms cover 38 to 42 s without a gap at 78 ms per pixel.
    starts = 38 + np.arange(200) / 50
    lengths = np.full(200, 0.01)
    lengths[[50, 150]] = 0.015
    kinds = np.where(np.arange(200) == 150, "b", "a")
    ripples = nap.IntervalSet(starts, starts + lengths, metadata={"kind": kinds})
    with open_viewer({"ripples": ripples}, center=40, span=100) as v:
        draw(v)
        panel, pixel = v.panels[0], v._window.pixel
        whole = inks(v, "ripples", 38.5, 40.5, 41.5)
        assert len(set(whole)) == 1 and drawn(v, "ripples")[0] == pytest.approx(38, abs=pixel)
        v.show_lengths("ripples", 0.012)
        draw(v)
        np.testing.assert_allclose(drawn(v, "ripples"), [39, 41], atol=pixel)
        gap = inks(v, "ripples", 38.5, 41.5)
        assert whole[0] not in gap
        ends = panel.graphic.positions.value[:8, 0].reshape(2, 4)
        np.testing.assert_allclose(np.ptp(ends, axis=1), pixel, rtol=1e-3)
        assert panel.primary.near(39.005) == 50 and panel.primary.near(39.5) is None
        v.set_category_visible("ripples", "b", False)
        draw(v)
        np.testing.assert_allclose(drawn(v, "ripples"), [39], atol=pixel)


def test_every_band_reaches_the_screen_when_the_rows_are_thinner_than_a_pixel():
    starts = np.arange(400)
    states = [f"Phase {i}" for i in starts]
    epochs = nap.IntervalSet(starts, starts + 0.8, metadata={"state": states})
    with open_viewer({"Cycles": epochs}, center=9.9, span=20) as v:
        v.figure.canvas.set_logical_size(1280, 280)
        v.group_intervals("Cycles", "state", separate=True)
        draw(v)
        _, top, width, height = v.panels[0].subplot.viewport.rect
        middles = 0.5 + (starts[1:19] + 0.4 - v.center) / v.span
        image = np.asarray(v.figure.canvas.draw())[round(top) : round(top + height), :, :3]
        columns = image[:, np.rint(width * middles).astype(int)].astype(int)
        assert np.ptp(columns, axis=0).max(axis=1).min() > 20


def test_colors_follow_another_field_while_the_labels_stay_on_the_bands(laps, widgets):
    v, reads = laps
    v.show_lengths("laps", shortest=1)
    v.set_category_visible("laps", "right", False)
    draw(v)
    assert drawn(v, "laps") == [0, 6, 15]
    same = {"length": (), "score": (), "place": (1, 2)}
    for by, pair in same.items():
        menu(v, widgets, "source", by)
        colors = inks(v, "laps", 1, 7, 18)
        assert len(set(colors)) == 3 - bool(pair)
        assert not pair or colors[pair[0]] == colors[pair[1]]
        assert words_on(v, "laps").count("left") == 3
        assert drawn(v, "laps") == drawn(v, "laps", over="signal") == [0, 6, 15]
        # The labels keep their eyes, and lose the squares that would tell their colors.
        assert "show1" in widgets and "label1" not in widgets
    assert not reads


def test_yes_and_no_a_single_value_and_no_value_can_all_be_labels():
    fields = {
        "correct": [True, False, True],
        "note": ["same"] * 3,
        "empty": [None] * 3,
    }
    trials = nap.IntervalSet([0, 3, 6], [2, 5, 8], metadata=fields)
    with open_viewer({"trials": trials}, center=4, span=8) as v:
        track = v.panels[0].track
        for field, label, left in (
            ("correct", False, [0, 6]),
            ("note", "same", []),
            ("empty", "Missing", []),
        ):
            v.group_intervals("trials", field)
            v.set_category_visible("trials", label, False)
            draw(v)
            assert drawn(v, "trials") == left
            assert track.neighbor(1, True) == (6 if left else None)
            v.show_categories("trials")
        draw(v)
        assert drawn(v, "trials") == [0, 3, 6]


def test_the_inspector_opens_for_labels_without_a_single_value(widgets):
    signal = nap.Tsd(t=np.arange(6), d=np.arange(6))
    trials = nap.IntervalSet([0, 3], [2, 5], metadata={"label": [None, None]})
    with open_viewer({"signal": signal, "trials": trials}, center=3, span=6) as v:
        v.group_intervals("trials", "label")
        for name in ("trials", "signal"):
            inspect(v, widgets, name)
            assert "close" in widgets


def test_a_set_with_one_interval_has_a_table_and_loops_but_no_lengths_to_choose(widgets):
    signal = nap.Tsd(t=np.arange(6), d=np.arange(6))
    with open_viewer({"signal": signal, "rest": nap.IntervalSet(1, 3)}, center=5, span=10) as v:
        inspect(v, widgets, "rest")
        assert {"row0", "shade"} <= set(widgets) and "More about length" not in widgets
        menu(v, widgets, "row0")
        assert v.time == 1 and tuple(v._picked_interval) == (1, 3)
        strike(v, "l")
        assert v.loop == (1, 3)


@pytest.mark.parametrize("others", [2, 5])
def test_pointing_at_an_interval_outlines_none_of_a_set_in_the_lane_below(others):
    laps, naps = (nap.IntervalSet(4 * np.arange(n), 4 * np.arange(n) + 2) for n in (5, others))
    with open_viewer(
        {"laps": laps, "naps": naps}, center=10, span=20, layout=["laps + naps"]
    ) as v:
        draw(v)
        point(v, *place(v, "laps", 13, 0.25))
        outlines = [args[:2] for name, args in overlaid(v) if name == "add_rect"]
        ((left, _), (right, bottom)) = max(outlines, key=lambda ends: ends[1][0] - ends[0][0])
        assert (left, right) == pytest.approx(
            (place(v, "laps", 12)[0], place(v, "laps", 14)[0])
        )
        below, _ = v.views["laps"].layers["naps"].edges(None)
        assert bottom <= place(v, "laps", 13, below)[1]
        assert sum(end[0] - start[0] > 50 for start, end in outlines) == 1


def test_two_intervals_that_touch_stay_apart_for_jumps_loops_and_the_pointer(widgets):
    # Pynapple would take this microsecond off by itself, with a warning.
    states = nap.IntervalSet([0, 4], [4 - 1e-6, 8], metadata={"state": ["NREM", "REM"]})
    with open_viewer({"states": states}, center=0, span=16) as v:
        inspect(v, widgets, "states")
        assert drawn(v, "states") == [0, 4] and "More about length" not in widgets
        strike(v, "l")
        assert v.loop == (0, 4 - 1e-6)
        v.controls.steps.step(True)
        assert v.time == 4 and v.loop == (4, 8)
        draw(v)
        assert [v.panels[0].hover_at(t, 0.5).item for t in (4, 3.9999)] == [1, 0]
        v.controls.steps.step(False)
        assert v.time == 0 and v.loop == (0, 4 - 1e-6)


@pytest.mark.filterwarnings("ignore:Some starts and ends are equal")
def test_touching_intervals_of_one_length_pass_the_length_filter_together():
    starts = np.arange(0, 80, 4)
    with open_viewer({"bins": nap.IntervalSet(starts, starts + 4)}, center=40, span=80) as v:
        v.show_lengths("bins", shortest=4)
        draw(v)
        assert drawn(v, "bins") == starts.tolist()


def test_a_label_under_the_pointer_stands_out_until_the_pointer_leaves(laps, widgets):
    v, reads = laps
    bands, window = v.views["laps"], v._window
    v.shade("laps")
    draw(v)
    times = 1.8, 3.4, 8.8, 10.9, 18.8
    left, right, *_ = before = inks(v, "laps", *times)
    tinted = drawn(v, "laps", "signal")
    assert before == [left, right, left, right, left] and len(tinted) == 5

    # The pointer rests on the count, beside the button of the name and the eye.
    (_, top), (right_end, bottom) = widgets["show0"]
    point(v, right_end - 30, (top + bottom) / 2)
    draw(v)
    draw(v)
    lit = inks(v, "laps", *times)
    assert lit[0] == lit[2] == lit[4] == left and lit[1] == lit[3]
    surface = np.array(rgb(v.palette.surface))
    assert np.abs(lit[1] - surface).sum() < np.abs(np.array(right) - surface).sum()
    assert drawn(v, "laps", "signal") == [0, 6, 15]

    point(v, *place(v, "signal", 5))
    draw(v)
    draw(v)
    assert inks(v, "laps", *times) == before
    assert drawn(v, "laps", "signal") == tinted
    # Pointing keeps nothing: no selection, filter, move or read.
    assert v.selected is None and bands.track.groups.n_visible == 2
    assert v._window == window and not reads


def test_a_hidden_label_under_the_pointer_leaves_the_others_as_they_are(laps, widgets):
    v, _ = laps
    menu(v, widgets, "show1")
    leave(v)
    before = inks(v, "laps", 1.8, 8.8)
    (_, top), (right, bottom) = widgets["show1"]
    point(v, right - 30, (top + bottom) / 2)
    draw(v)
    draw(v)
    assert v.views["laps"].pointed_label == 1
    assert inks(v, "laps", 1.8, 8.8) == before
