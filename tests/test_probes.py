"""Probe geometry, original row identity and the view of the contacts."""

from unittest.mock import patch

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import (
    carry,
    click,
    double_click,
    drag,
    draw,
    hover,
    inspect,
    inspect_all,
    menu,
    open_viewer,
    overlaid,
    pending_read,
    place,
    point,
    refresh,
    release,
    rgb,
    strike,
    sweep,
    told,
)
from viz.data.adapters import EventReader
from viz.layout import LENGTH
from viz.style.theme import rgba

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def probe():
    return viz.Probe(
        "Probe##A",
        [10, 20, 30, 40, 50, 60],
        [[0, 0], [0, 15], [0, 30], [0, 0], [0, 15], [0, 30]],
        [0, 0, 0, 1, 1, 1],
    )


@pytest.fixture
def sources():
    frame = nap.TsdFrame(
        t=[0, 1, 2],
        d=np.arange(15).reshape(3, 5),
        columns=list("abcde"),
        metadata={"contact_id": [50, 10, 40, 20, 30]},
    )
    group = nap.TsGroup(
        {
            4: nap.Ts(t=[0.3, 0.4]),
            8: nap.Ts(t=[1, 1, 1.5]),
            21: nap.Ts(t=[]),
            35: nap.Ts(t=[0, 1, 2]),
        },
        time_support=nap.IntervalSet(0, 2),
        metadata={"peak_contact": [10, 20, 20, 40]},
    )
    return {"LFP": frame, "Units": group}


def linked(sources, probe, **kwargs):
    return open_viewer(
        sources, center=1, span=2, probes=dict.fromkeys(sources, probe), **kwargs
    )


def test_geometry_is_copied_and_joins_are_validated_before_opening(probe, sources):
    xy = np.array([[2, 3]])
    single = viz.Probe("S", ["S0"], xy)
    xy[:] = -1
    assert single.positions == ((2, 3),) and single.shank_ids == (0,)
    with pytest.raises(AttributeError):
        single.name = "new"
    with pytest.raises(ValueError, match="unique"):
        viz.Probe("A", [2, 2], [[0, 1], [2, 3]])
    with pytest.raises(ValueError, match="finite"):
        viz.Probe("A", [2], [[0, np.nan]])
    with pytest.raises(ValueError, match="shank"):
        viz.Probe("A", [2], [[0, 1]], [0, 1])
    with pytest.raises(ValueError, match="Unknown contact"):
        linked(sources, single)
    with pytest.raises(TypeError, match="TsGroup"):
        linked({"times": nap.Ts(t=[1, 2])}, probe)
    with pytest.raises(ValueError, match="peak_contact"):
        linked({"events": nap.TsGroup({9: nap.Ts(t=[1, 2])})}, probe)
    with pytest.raises(ValueError, match="shank"):
        linked(
            {
                "events": nap.TsGroup(
                    {9: nap.Ts(t=[1, 2])}, metadata={"x_um": [0], "y_um": [10]}
                )
            },
            probe,
        )
    with pytest.raises(ValueError, match="Unknown or repeated"):
        viz.show(sources, center=1, span=2, probes={"missing": probe})


def test_filtered_raster_preserves_ids_colors_sorting_and_events(sources, probe):
    with linked(sources, probe, guides=True) as v:
        a, b = v.panels
        assert "shank" not in sources["LFP"].metadata
        for name in sources:
            v.set_color(name, by="shank", cmap="Set2")
        channels, units = (panel.primary.paint.table for panel in v.panels)
        np.testing.assert_equal(channels[0], units[3])
        v.sort_by("Units", "y_um")
        v.sort_by("LFP", "y_um", descending=True)
        v.select_contacts(probe, [40, 20])
        draw(v)
        assert v.selected_contacts(probe) == (20, 40)
        assert list(a.labels) == ["d", "c"] and list(b.labels) == [35, 8, 21]
        assert "d  8" in told(v, "LFP", 1) and "21" in told(v, "Units", 1, 2)
        assert b.primary.data.xy[:, 0].tolist() == [-1, 0, 0, 0, 0.5, 1]
        rows = -b.primary.data.xy[:, 1].astype(int)
        assert set(rows) == {1, 3}
        np.testing.assert_equal(b.graphic.data.value[:6, 1], -b.rows.places[rows])
        np.testing.assert_equal(b.graphic.edge_colors.buffer.data[:6], units[rows])
        click(v, (place(v, "Units", 1),) * 2)
        assert b.row_name(b.picked) == "8" and v.time == 1
        strike(v, "ArrowRight")
        assert v.time == 1.5  # its next spike, not that of another row
        v._select()
        v.sort_by("Units", None)
        assert list(b.labels) == [8, 21, 35]
        rows = -b.primary.data.xy[:, 1].astype(int)
        np.testing.assert_equal(b.graphic.data.value[: len(rows), 1], -b.rows.places[rows])
        v.set_heatmap("LFP")
        draw(v)
        assert list(a.labels) == ["d", "c"]
        v.select_contacts(probe, [60])
        draw(v)
        assert not len(a.order) and not len(b.order) and not v._requests()
        assert not b.graphic.visible and not a.graphic.visible
        point(v, y=90)
        v.select_contacts(probe)
        draw(v)
        assert len(a.labels) == 5 and len(b.labels) == 4


def test_stride_nearest_same_shank_independent_panels_and_figures(sources, probe):
    positions = nap.TsGroup(
        {3: nap.Ts(t=[0, 1]), 13: nap.Ts(t=[1, 2])},
        time_support=nap.IntervalSet(0, 2),
        metadata={"shank": [1, 0], "x_um": [0, 0], "y_um": [14, 14]},
    )
    sources["positions"] = positions
    other = viz.Probe("another", probe.contact_ids, probe.positions, probe.shank_ids)
    with (
        open_viewer(
            dict(sources, copy=sources["LFP"]),
            center=1,
            span=2,
            probes={**dict.fromkeys(sources, probe), "copy": other},
        ) as v,
        linked(sources, probe) as second,
    ):
        a, b, c, d = v.panels
        v.select_contacts(probe, step=2)
        draw(v)
        assert list(a.labels) == ["b", "c", "e"] and len(b.labels) == 4
        assert len(c.labels) == 2 and len(d.labels) == 5
        v.select_contacts(probe, [50], targets=["positions", "LFP"])
        draw(v)
        assert list(c.labels) == [3] and list(a.labels) == ["a"]
        assert len(b.labels) == 4 and len(d.labels) == 5
        assert len(second.selected_contacts(probe)) == 6
        assert len(v.selected_contacts(other)) == 6
        with pytest.raises(ValueError, match="positive"):
            v.select_contacts(probe, step=0)
        with pytest.raises(ValueError, match="Unknown contact"):
            v.select_contacts(probe, [99])
        with pytest.raises(ValueError, match="mask"):
            v.select_contacts(probe, np.array(probe.contact_ids) > 20)
        for call in v.select_contacts, v.selected_contacts:
            with pytest.raises(ValueError, match="Pass a Probe"):
                call("copy")
        with pytest.raises(ValueError, match="attached"):
            v.select_contacts(probe, targets=["copy"])
        assert v.selected_contacts(probe) == (50,)
        v.set_state_space("LFP", "b", "c")
        draw(v)
        v.select_contacts(probe, [10, 30])
        draw(v)
        assert a.state.reader.columns == ("b", "c")
        v.set_traces("LFP")
        draw(v)
        assert list(a.labels) == ["b", "e"]
        assert list(c.labels) == []


def test_columns_can_rejoin_the_current_probe_selection(sources, probe, widgets):
    with linked(sources, probe) as v:
        frame, units = v.panels
        link = v._probe_for["LFP"]
        v.select_contacts(probe, [10, 20, 30], step=2)
        draw(v)
        assert list(frame.labels) == ["b", "e"]
        v.set_columns("LFP", ["e", "b"])
        assert list(frame.labels) == ["e", "b"] and link.targets == {"LFP", "Units"}
        inspect(v, widgets, "LFP")
        original = v._window
        hover(v, widgets["row4"])
        menu(v, widgets, "eye4")
        assert list(frame.labels) == ["b"] and link.targets == {"Units"}
        assert list(units.labels) == [4, 8, 21]
        menu(v, widgets, "follow")
        assert list(frame.labels) == ["b", "e"] and link.targets == {"LFP", "Units"}
        menu(v, widgets, "every")
        assert len(frame.labels) == 5 and link.targets == {"Units"}
        menu(v, widgets, "follow", "follow")
        assert list(frame.labels) == ["b", "e"] and link.targets == {"Units"}
        v.select_contacts(probe, [40, 50, 60], step=2, targets=["Units"])
        draw(v)
        assert list(frame.labels) == ["b", "e"] and list(units.labels) == [35]
        menu(v, widgets, "follow")
        assert list(frame.labels) == ["c"] and list(units.labels) == [35]
        assert v.selected_contacts(probe) == (40, 50, 60)
        assert link.step == 2 and v._window == original

        v.set_heatmap("LFP")
        v.select_contacts(probe, [])
        v.inspect()
        draw(v)
        assert not len(frame.labels)
        drag(
            v, 14, place(v, "LFP", 0)[0] + 14
        )  # the name still opens the inspector without any rows
        refresh(v, widgets)
        menu(v, widgets, "every")
        assert len(frame.labels) == 5 and not len(units.labels)
        assert link.targets == {"Units"} and v._window == original
        v.select_contacts(probe, [10, 20, 30], step=2)
        v.set_heatmap("LFP", columns=["b"])
        draw(v)
        assert list(frame.labels) == ["b"] and link.targets == {"Units"}


def test_a_probe_and_a_filter_count_together_in_either_order(sources, probe, widgets):
    with linked(sources, probe) as v:
        frame, link = v.views["LFP"], v._probe_for["LFP"]
        v.select_contacts(probe, [10, 20, 40])
        assert list(frame.labels) == ["b", "c", "d"]
        v.filter_rows("LFP", "contact_id", low=20)
        assert list(frame.labels) == ["c", "d"] and link.targets == {"LFP", "Units"}
        contacts = v.probe_views[0]
        contacts.chosen_input = "LFP"
        lit = [i for i in range(contacts.count) if contacts.shows(i)]
        assert [probe.contact_ids[i] for i in lit] == [20, 40]  # as the traces
        v.select_contacts(probe, [10, 20, 30])
        assert list(frame.labels) == ["d", "e"] and frame.filters.chosen
        code = v.code()
        assert "select_contacts" in code and "filter_rows" in code and "set_columns" not in code
        v.filter_rows("LFP", "contact_id")
        assert list(frame.labels) == ["b", "d", "e"]  # those of the contacts again
        v.filter_rows("LFP", "contact_id", low=20)
        inspect(v, widgets, "LFP")
        menu(v, widgets, "follow")
        v.select_contacts(probe, [40, 50], targets=["Units"])
        assert list(frame.labels) == ["d", "e"]
        refresh(v, widgets)
        menu(v, widgets, "follow")
        assert list(frame.labels) == ["a", "c"] and link.targets == {"LFP", "Units"}


def test_the_contacts_are_filtered_in_their_table_for_every_view(sources, probe, widgets):
    with linked(sources, probe) as v:
        (frame, units), contacts = v.panels, v.probe_views[0]
        inspect(v, widgets, probe.name)
        menu(v, widgets, "More about shank", "1")  # takes it out
        strike(v, "Escape")
        refresh(v, widgets)
        assert v.selected_contacts(probe) == (10, 20, 30)
        assert list(frame.labels) == ["b", "d", "e"] and list(units.labels) == [4, 8, 21]
        v.filter_rows(probe.name, "y_um", low=10)
        refresh(v, widgets)
        assert v.selected_contacts(probe) == (20, 30)
        hover(v, widgets["row1"])
        menu(v, widgets, "eye1")  # a contact that both filters let through
        assert v.selected_contacts(probe) == (30,) and len(contacts.filters.chosen) == 2
        code = v.code()
        v.filter_rows(probe.name)
        assert v.selected_contacts(probe) == (10, 30, 40, 50, 60)  # without the hidden one
        v.select_contacts(probe)
        exec(code, {"viewer": v})
        assert v.selected_contacts(probe) == (30,) and v.code() == code
        refresh(v, widgets)
        menu(v, widgets, "every")
        assert len(v.selected_contacts(probe)) == 6 and not contacts.filters.chosen
        with pytest.raises(ValueError, match="Choose from shank"):
            v.filter_rows(probe.name, "LFP", labels=["a"])


def test_pointing_at_a_contact_in_the_table_lights_its_rows(
    sources, probe, widgets, monkeypatch
):
    with linked(sources, probe) as v:
        frame, units = v.panels
        inspect(v, widgets, probe.name)
        in_frame, in_units = lit(monkeypatch, frame), lit(monkeypatch, units)
        hover(v, widgets["row1"])
        draw(v)
        assert in_frame[-1] == ["d"] and in_units[-1] == [8, 21]
        inspect(v, widgets, "Units")
        in_frame.clear()
        hover(v, widgets["row3"])
        draw(v)
        assert in_frame[-1] == ["c"]  # of the unit 35


def test_contacts_picked_on_the_probe_replace_what_a_filter_left(sources, probe):
    with linked(sources, probe) as v:
        filters = v.probe_views[0].filters
        v.filter_rows(probe.name, "y_um", low=10)
        v.select_contacts(probe, [20, 50], step=2)
        assert filters.chosen and v.selected_contacts(probe) == (20, 50)
        v.filter_rows(probe.name)
        assert v.selected_contacts(probe) == (20, 50) and v._probes[probe].step == 2
        v.filter_rows(probe.name, "y_um", low=10)
        v.select_contacts(probe, [10, 20])  # the first one is too deep for it
        assert not filters.chosen and v.selected_contacts(probe) == (10, 20)


def test_pending_event_subset_cannot_replace_new_selection(sources, probe):
    with linked(sources, probe) as v:
        draw(v)
        v.select_contacts(probe, [20])
        units = v.views["Units"]
        with pending_read(v, EventReader):
            assert units.primary.reader.indices == (1, 2)
            v.select_contacts(probe, [40])
        v.figure.canvas.draw()
        assert units.primary.data is None and not units.graphic.visible
        draw(v)
        assert list(units.labels) == [35]
        assert units.primary.data.xy[:, 1].tolist() == [-3, -3, -3]


def test_every_view_follows_and_opens_the_view_of_its_own_probe(sources, probe, widgets):
    other = viz.Probe("Tetrode", list("wxyz"), [[0, 0], [0, 9], [9, 0], [9, 9]])
    tetrode = nap.TsdFrame(t=[0, 1, 2], d=np.eye(3, 4), columns=list("zyxw"))
    objects = sources | {"tetrode": tetrode, "speed": nap.Tsd(t=[0, 2], d=[0, 1])}
    probes = dict.fromkeys(sources, probe) | {"tetrode": other}
    with open_viewer(objects, center=1, span=2, probes=probes) as v:
        inspect(v, widgets, "speed")
        assert not {"probe", "follow"} & widgets.keys()
        inspect(v, widgets, "tetrode")
        v.select_contacts(probe, [10])
        v.select_contacts(other, ["w", "z"])
        draw(v)
        labels = [list(v.views[name].labels) for name in ("LFP", "Units", "tetrode")]
        assert labels == [["b"], [4], ["z", "w"]]
        menu(v, widgets, "follow")
        v.select_contacts(other, ["x"], targets=[])
        menu(v, widgets, "follow")
        assert list(v.views["tetrode"].labels) == ["x"]
        assert v.selected_contacts(probe) == (10,) and list(v.views["LFP"].labels) == ["b"]
        v.hide("Tetrode")
        menu(v, widgets, "probe")
        assert v.views["Tetrode"].visible
        assert v.controls.inspector.view is v.views["Tetrode"]


def test_contacts_at_one_depth_share_a_color_across_the_shanks(sources, probe, widgets):
    with linked(sources, probe) as v:
        frame, units = v.panels
        inspect(v, widgets, "LFP")
        menu(v, widgets, "source", "y_um")
        depths = [15, 0, 0, 15, 30]  # of the contacts 50, 10, 40, 20 and 30
        paint = frame.primary.paint
        assert paint.limits == (0, 30) and paint.field.unit == "µm"
        np.testing.assert_array_equal(paint.table, paint.map.at(np.array(depths) / 30))
        v.set_color("Units", by="y_um")  # none of them peaks at the deepest contact
        same = units.primary.paint
        np.testing.assert_array_equal(same.table, same.map.at(np.array([0, 15, 15, 0]) / 30))

        menu(v, widgets, "source", "shank")
        v.set_color("Units", by="shank")
        channels, cells = frame.primary.paint.table, units.primary.paint.table
        assert (channels[[1, 3, 4]] == cells[0]).all()  # shank 0
        assert (channels[[0, 2]] == cells[3]).all() and (cells[0] != cells[3]).any()


def on(v, probe, *ids):
    """The middle of some contacts on the canvas."""
    view = v.views[probe.name]
    return [(view.places.x[i], view.places.y[i]) for i in view.link.indices(ids)]


def number(v, probe, k):
    """The middle of the number below a shank."""
    view = v.views[probe.name]
    return view.places.shanks[k], view.places.lowest + 40


def words(v):
    """Everything that is written over the plots."""
    return [args[2] for name, args in overlaid(v) if name == "add_text" and len(args) == 3]


def lit(monkeypatch, panel):
    """The rows of a panel that each later draw brings out."""
    rows = []
    monkeypatch.setattr(
        panel, "highlight_rows", lambda mask: rows.append(panel.labels[mask].tolist())
    )
    return rows


def test_a_probe_is_a_narrow_view_beside_what_follows_it(sources, probe):
    with linked(sources, probe) as v:
        draw(v)
        contacts, (frame, units) = v.views[probe.name], v.panels
        assert contacts in v.tiles and contacts not in v.time_panels
        left, _, width, _ = contacts.subplot.viewport.rect
        assert left < 4 and 180 <= width <= 190  # with room for the bars of units
        assert frame.subplot.viewport.rect[0] == units.subplot.viewport.rect[0] > width
        v.maximize(probe.name)
        draw(v)
        assert not frame.visible and contacts.subplot.viewport.rect[2] > 1200
        v.maximize()
        v.hide(probe.name)
        draw(v)
        assert not contacts.visible and frame.subplot.viewport.rect[0] < 4
        v.show(probe.name)
        draw(v)
        assert contacts.subplot.viewport.rect[0] < 4
        right = units.subplot.viewport.rect
        carry(v, contacts, right[0] + right[2] - 20, 400)
        assert contacts.subplot.viewport.rect[0] > frame.subplot.viewport.rect[0]
        v.set_layout(([probe.name], ["Units"]))
        draw(v)
        assert not frame.visible and contacts.visible and units.visible
        with pytest.raises(ValueError, match="only one look"):
            v.set_layout([f"{probe.name}:path"])
        with pytest.raises(ValueError, match="cannot lie on top"):
            v.set_layout([f"Units + {probe.name}"])
        with pytest.raises(ValueError, match="no range"):
            v.refit(probe.name)


def test_a_probe_has_a_row_without_times_among_the_inputs(sources, probe, widgets):
    with linked(sources, probe) as v:
        draw(v)
        contacts, timeline = v.views[probe.name], v.controls.timeline
        strike(v, "d", "d")
        draw(v)
        refresh(v, widgets)
        assert {"view2", "shown2", "times1"} <= widgets.keys()
        assert "times2" not in widgets
        # The unit on a selected contact stands out in the row of its group.
        plain = timeline._drawn("Units", 14)
        click(v, (on(v, probe, 20)[0],) * 2)
        draw(v)
        assert v.focused is contacts and timeline._drawn("Units", 14) != plain

        menu(v, widgets, "shown2")
        assert not contacts.visible and timeline._drawn("Units", 14) == plain
        menu(v, widgets, "view2")
        assert contacts.visible and v.focused is contacts


def test_a_probe_needs_a_name_of_its_own(sources, probe):
    namesake = viz.Probe("LFP", probe.contact_ids, probe.positions, probe.shank_ids)
    with pytest.raises(ValueError, match="'LFP' is taken"):
        linked(sources, namesake)
    twin = viz.Probe(probe.name, probe.contact_ids, probe.positions, probe.shank_ids)
    with pytest.raises(ValueError, match="is taken"):
        open_viewer(sources, center=1, span=2, probes={"LFP": probe, "Units": twin})


def test_a_box_keeps_its_contacts_once_it_is_let_go(sources, probe):
    with linked(sources, probe) as v:
        v.select_contacts(probe, step=2)
        draw(v)
        frame, units = v.panels
        original, contacts = v._window, v.views[probe.name]
        (x, y), (end, bottom) = on(v, probe, 30, 50)
        sweep(v, (x - 9, y - 9), (x, y), (end + 9, bottom + 7))
        assert contacts.trial.tolist() == [False, True, True, False, True, True]
        lit = contacts.lit_by(contacts.trial)  # as they will be once the box is let go
        assert lit.tolist() == [False, True, False, False, True, False]
        assert "4 of 6" in words(v)
        assert v.selected_contacts(probe) == (10, 20, 30, 40, 50, 60)
        strike(v, "Escape")
        release(v, end + 9, bottom + 7)
        assert contacts.trial is None and len(v.selected_contacts(probe)) == 6

        v._select(contacts, 3)
        sweep(v, (x - 9, y - 9), (x, y), (end + 9, bottom + 7))
        assert "4 of 6" in words(v)  # rather than the selected contact
        release(v, end + 9, bottom + 7)
        assert v.selected_contacts(probe) == (20, 30, 50, 60)
        assert v.focused is contacts and v.selected is None  # its contact is left out
        assert list(frame.labels) == ["a", "d"]  # still every other row, from the lowest kept
        assert list(units.labels) == [8, 21] and v._window == original
        point(v, 600, 799)
        assert "4 of 6" not in words(v)  # the strengths of the contacts show it

        sweep(v, (x + 15, y), (x + 20, y + 10), (x + 25, y + 30))  # a box between the shanks
        release(v, x + 25, y + 30)
        assert len(v.selected_contacts(probe)) == 6


@pytest.mark.parametrize("change", ["hide", "resize"])
def test_a_box_ends_when_the_probe_moves_away_under_it(sources, probe, change):
    with linked(sources, probe) as v:
        draw(v)
        (x, y), (end, bottom) = on(v, probe, 30, 20)
        sweep(v, (x - 9, y - 9), (x, y), (end + 9, bottom + 9))
        if change == "hide":
            v.hide(probe.name)
        else:
            v.figure.canvas.set_logical_size(700, 400)
        draw(v)
        assert v.views[probe.name].trial is None
        frame = v.panels[0].subplot.viewport.rect
        boxes = [args for name, args in overlaid(v) if name == "add_rect_filled"]
        assert not any(low == (x - 9, y - 9) for low, *_ in boxes), frame
        release(v, end + 9, bottom + 9)
        assert len(v.selected_contacts(probe)) == 6


def test_shank_numbers_keep_a_shank_and_a_double_click_all(sources, probe):
    with linked(sources, probe) as v:
        draw(v)
        v.figure.imgui_renderer.backend.io.mouse_double_click_time = 0
        shanks = [(number(v, probe, k),) * 2 for k in (0, 1)]
        click(v, shanks[1])
        assert v.selected_contacts(probe) == (40, 50, 60)
        assert list(v.panels[1].labels) == [35]
        click(v, shanks[0], "Shift")
        assert len(v.selected_contacts(probe)) == 6
        click(v, shanks[1], "Shift")
        assert v.selected_contacts(probe) == (10, 20, 30)
        click(v, shanks[0], "Shift")  # nothing is left, so all are back
        assert len(v.selected_contacts(probe)) == 6
        click(v, shanks[0])
        click(v, shanks[0])
        assert len(v.selected_contacts(probe)) == 6 and v.selected is None
        v.select_contacts(probe, [50])
        v.controls.invert_contacts(v.views[probe.name])
        assert v.selected_contacts(probe) == (10, 20, 30, 40, 60)
        double_click(v, (on(v, probe, 20)[0],) * 2)
        assert len(v.selected_contacts(probe)) == 6
        v.controls.invert_contacts(v.views[probe.name])  # which would leave none
        assert len(v.selected_contacts(probe)) == 6


def test_contacts_and_their_rows_find_each_other(sources, probe, widgets, monkeypatch):
    with linked(sources, probe) as v:
        v.sort_by("LFP", "y_um")
        draw(v)
        contacts, (frame, units) = v.views[probe.name], v.panels
        in_frame, in_units = lit(monkeypatch, frame), lit(monkeypatch, units)
        point(v, *on(v, probe, 20)[0])
        assert in_frame[-1] == ["d"] and in_units[-1] == [8, 21]
        assert {"20", "15"} <= set(words(v))
        point(v, 600, 5)
        in_frame.clear()
        point(v, *place(v, "Units", 1, units.row_center(3)))  # the unit 35 on contact 40
        assert in_frame[-1] == ["c"]

        time = v.time
        click(v, (on(v, probe, 20)[0],) * 2)
        assert v.selected is contacts and contacts.row_name(contacts.picked) == "20"
        assert v.focused is contacts and v.time == time
        draw(v)
        # The selected rows stand out without a band. The other unit on the contact has one.
        assert in_frame[-1] == [] and in_units[-1] == [21]
        in_frame.clear()
        point(v, 600, 799)
        assert not in_frame  # the rows are selected now, the first one of each view
        assert frame.row_name(frame.picked) == "d" and units.row_name(units.picked) == "8"
        assert told(v, "LFP") == "LFP" and "d" in words(v)  # beside its line
        point(v, *place(v, "Units", v.time))
        assert told(v, "LFP").startswith("LFP  d  8")
        v.set_columns("Units", [4, 21, 35])
        draw(v)
        assert units.row_name(units.picked) == "21"
        v.set_columns("Units")
        inspect(v, widgets, probe.name)
        assert "row1" in widgets
        assert contacts.fields["Units"].text(contacts.picked) == "8, 21"
        strike(v, "ArrowDown")
        assert contacts.row_name(contacts.picked) == "10"
        strike(v, "Escape")
        assert v.selected is None and contacts.picked is None
        assert frame.picked is None and units.picked is None

        v._select(units, 3)
        draw(v)
        assert contacts.row_name(contacts.picked) == "40" and "40" in words(v)
        assert frame.row_name(frame.picked) == "c"
        v.select_contacts(probe, [10, 20], targets=["LFP"])
        assert v.selected is units  # still on show, unlike the channel
        v.hide("Units")
        draw(v)
        assert contacts.row_name(contacts.picked) == "40"  # its row on the timeline tells it
        strike(v, "Escape")
        assert contacts.picked is None and frame.picked is None
        v.show("Units")
        v.select_contacts(probe, [10, 20])
        assert v.selected is None


def test_the_inspector_of_a_probe_sets_what_python_does(sources, probe, widgets):
    with linked(sources, probe) as v:
        frame, units = v.panels
        inspect(v, widgets, probe.name)
        v.select_contacts(probe, [10, 20, 30])
        menu(v, widgets, "every1")
        assert list(frame.labels) == ["b", "e"] and list(units.labels) == [4, 8, 21]
        with patch.object(v.controls.widgets, "text") as said:
            draw(v)
        assert "3 of 6 contacts, 2 shanks" in [call.args[2] for call in said.call_args_list]
        v.select_contacts(probe, [10, 20, 30], step=2, targets=["LFP"])
        v.select_contacts(probe, step=2, targets=["LFP"])
        assert list(frame.labels) == ["b", "c", "e"] and list(units.labels) == [4, 8, 21]
        inspect(v, widgets, "Units")
        menu(v, widgets, "follow")
        assert len(units.labels) == 4


def test_contacts_take_the_colors_of_their_rows(sources, probe, widgets):
    with linked(sources, probe) as v:
        contacts, (frame, units) = v.views[probe.name], v.panels
        v.set_color("LFP", by="shank", cmap="Set2")
        colors = frame.primary.paint.table
        # The channels a to e lie on the contacts 50, 10, 40, 20 and 30. None is on 60.
        np.testing.assert_array_equal(contacts.paint.table[[4, 0, 3, 1, 2]], colors)
        assert contacts.paint.table[5].tolist() not in colors.tolist()
        v.set_color(probe.name, {30: "#ff0000"})
        assert contacts.paint.table[2].tolist() == [1, 0, 0, 1]
        v.select_contacts(probe, targets=["Units"])
        v.set_color("Units", {21: "#00ff00", 8: "#0000ff"})
        assert contacts.paint.table[1].tolist() == [0, 0, 1, 1]  # of the first unit on it
        v.select_contacts(probe, targets=[])
        v.set_color(probe.name)
        paint = contacts.paint  # without a view to follow it is the depth
        assert paint.by == "y_um" and paint.limits == (0, 30)
        np.testing.assert_array_equal(paint.table[:3], paint.table[3:])
        inspect(v, widgets, probe.name)
        v.select_contacts(probe)
        refresh(v, widgets)
        menu(v, widgets, "color", "reverse")  # of the rows, and so of the contacts on them
        assert frame.chosen.maps["shank"].endswith("_r") and not contacts.chosen.maps
        np.testing.assert_array_equal(
            contacts.paint.table[[4, 0, 3, 1, 2]], frame.primary.paint.table
        )
        strike(v, "Escape")
        v.hide("LFP")
        refresh(v, widgets)
        menu(v, widgets, "color", "reverse")  # with their view hidden as well
        assert not frame.chosen.maps["shank"].endswith("_r")
        strike(v, "Escape")
        v.show("LFP")
        refresh(v, widgets)
        menu(v, widgets, "source", "shank")
        assert contacts.paint.by == "shank"
        v.set_color(probe.name, "tomato")
        assert contacts.paint.color is not None
        v.select_contacts(probe)
        v.set_color(probe.name)
        with pytest.raises(ValueError, match="colors of their rows"):
            v.set_color(probe.name, cmap="viridis")
        v.set_heatmap("LFP")
        assert contacts.host is units  # an image has no color for each row


def test_a_probe_shows_the_input_that_was_chosen(sources, probe, widgets):
    # The channels a to e lie on the contacts 50, 10, 40, 20 and 30, and the units 4, 8, 21 and
    # 35 on 10, 20, 20 and 40.
    with linked(sources, probe) as v:
        contacts, (frame, units) = v.views[probe.name], v.panels
        grey = rgba([v.palette.contact])[0].tolist()
        v.set_color("LFP", "#ff0000")
        v.set_color("Units", {8: "#00ff00", 21: "#0000ff"})
        red, green, blue = (rgba([c])[0].tolist() for c in ("#ff0000", "#00ff00", "#0000ff"))
        assert contacts.host is frame and told(v, probe.name) == f"{probe.name}  LFP"
        v.set_probe(probe, shows="Units")
        assert contacts.host is units and told(v, probe.name) == f"{probe.name}  Units"
        table = contacts.paint.table.tolist()
        assert table[1] == green and [table[i] for i in (2, 4, 5)] == [grey] * 3
        # A unit that is left out makes room for the color of the next one on its contact.
        v.set_columns("Units", [21])
        assert contacts.paint.table[1].tolist() == blue
        assert np.flatnonzero(contacts.lit_by()).tolist() == [1, 2, 4, 5]  # 10 and 40 are out
        v.set_columns("Units", [])
        assert np.flatnonzero(contacts.lit_by()).tolist() == [2, 4, 5]
        v.select_contacts(probe, [10, 20, 30], step=2)
        assert np.flatnonzero(contacts.lit_by()).tolist() == [0, 1, 2]  # a step skips no unit

        v.set_probe(probe, shows="LFP")
        assert np.flatnonzero(contacts.lit_by()).tolist() == [0, 2]
        v.select_contacts(probe)
        v.set_columns("LFP", ["a", "b"])  # which no longer follows, but is still on show
        assert contacts.host is frame and contacts.paint.table[0].tolist() == red
        assert np.flatnonzero(contacts.lit_by()).tolist() == [0, 4, 5]
        v.set_heatmap("LFP")
        assert contacts.paint.table[0].tolist() == red  # as the same rows have as traces
        with pytest.raises(ValueError, match="their rows in LFP"):
            v.set_color(probe.name, by="rows", cmap="viridis")
        with pytest.raises(ValueError, match="'rows', 'shank'"):
            v.set_color(probe.name, by="depth")
        with pytest.raises(ValueError, match="can show 'LFP', 'Units'"):
            v.set_probe(probe, shows="speed")
        inspect_all(v, widgets)


def test_bars_beside_the_shanks_count_the_units_on_show(sources, probe):
    with linked(sources, probe) as v:
        view = v.views[probe.name]
        draw(v)
        assert not view.bars()  # it shows the LFP
        v.set_probe(probe, shows="Units")
        v.set_color("Units", {8: "#00ff00", 21: "#0000ff"})
        for layout in (probe.name, ["LFP", "Units"]), [probe.name, "LFP", "Units"]:
            v.set_layout(layout)
            draw(v)
            view, lies = v.views[probe.name], v.views[probe.name].places.lies
            bars = view.bars()
            assert len(bars) == 4 and len({ink for *_, ink in bars}) == 3
            along, across = (0, 1) if lies else (1, 0)
            depth = view.places.x if lies else view.places.y
            middles = [(low[along] + high[along]) / 2 for low, high, _ in bars]
            assert sorted(middles) == pytest.approx(sorted(depth[[0, 1, 1, 3]]))
            pair = [b for b, m in zip(bars, middles) if abs(m - depth[1]) < 0.1]
            (a, b), (c, d) = sorted((low[across], high[across]) for low, high, _ in pair)
            assert a < b <= c < d  # side by side
        lit = view.lit_by()
        v.set_color(probe.name, by="shank")  # the color changes only the color
        assert (
            view.bars() == bars and (view.lit_by() == lit).all() and view.shown.name == "Units"
        )
        v.set_columns("Units", [8])
        assert len(view.bars()) == 1
        v.set_columns("Units", [])
        assert not view.bars()


def test_the_input_of_a_probe_is_chosen_beside_its_name(sources, probe, widgets):
    with linked(sources, probe) as v:
        contacts = v.views[probe.name]
        draw(v)
        click(v, ((contacts.line_end - 12, contacts.subplot.viewport.rect[1] + 34),) * 2)
        refresh(v, widgets)
        assert {"Auto", "LFP", "Units"} <= set(widgets) and v.selected is None
        menu(v, widgets, "LFP")
        assert contacts.chosen_input == "LFP"  # it stays, also when only the units follow
        v.select_contacts(probe, targets=["Units"])
        assert contacts.host is v.views["LFP"]
        inspect(v, widgets, probe.name)
        menu(v, widgets, "input", "Auto")
        assert contacts.chosen_input is None and contacts.host is v.views["Units"]


def test_pointing_at_a_contact_tells_every_row_on_it(sources, probe):
    with linked(sources, probe) as v:
        point(v, *on(v, probe, 20)[0])
        assert told(v, probe.name) == f"{probe.name}  20  15 µm  LFP d"  # as much as fits
        assert v.views[probe.name].places.highest > 48  # below both lines
        v.set_layout([probe.name, "LFP", "Units"])
        draw(v)
        point(v, *on(v, probe, 20)[0])
        assert told(v, probe.name) == f"{probe.name}  20  15 µm  LFP d  Units 8, 21"
        v.set_probe(probe, shows="Units")
        assert told(v, probe.name) == f"{probe.name}  20  15 µm  Units 8, 21  LFP d"
        point(v, *on(v, probe, 60)[0])
        assert told(v, probe.name) == f"{probe.name}  60  30 µm"


@pytest.mark.parametrize("theme, least", [("dark", 25), ("light", 25)])
def test_contacts_left_out_are_dim_but_never_gone(sources, probe, theme, least):
    with linked(sources, probe) as v:
        v.theme = theme
        v.select_contacts(probe, [10, 20, 30], step=2)
        draw(v)
        image = np.asarray(v.figure.canvas.draw())[:, :, :3].astype(int)
        view = v.views[probe.name]
        shown, stepped_over, off = (image[int(y), int(x)] for x, y in on(v, probe, 10, 20, 50))
        x, y = on(v, probe, 10)[0]
        inside = image[int(y) + 9, int(x)]  # of the outline, below the lowest contact
        contrast = [abs(color - inside).sum() for color in (off, shown)]
        assert least < contrast[0] < contrast[1]
        assert (stepped_over == off).all()
        # The raster shows the units of every kept contact, so without the frame none is skipped.
        v.select_contacts(probe, [10, 20, 30], step=2, targets="Units")
        draw(v)
        image = np.asarray(v.figure.canvas.draw())[:, :, :3].astype(int)
        shown, between, off = (image[int(y), int(x)] for x, y in on(v, probe, 10, 20, 50))
        assert (between != off).any()
        assert view.colors is v.palette


@pytest.mark.parametrize("name", ["Probe", "Neuropixels 2.0, left"])
def test_the_name_line_covers_no_shank(name):
    ids = np.arange(1000, 1064)
    shank, site = divmod(ids - 1000, 16)
    probe = viz.Probe(name, ids, np.column_stack((site % 2, site // 2)), shank)
    frame = nap.TsdFrame(t=[0, 1, 2], d=np.zeros((3, 64)), columns=ids)
    with open_viewer({"LFP": frame}, center=1, span=2, probes={"LFP": probe}) as v:
        draw(v)
        point(v, *on(v, probe, 1015)[0])
        at = v.views[name].places
        texts = [args for call, args in overlaid(v) if call == "add_text" and len(args) == 3]
        told = {text: y + 13 for (_, y), _, text in texts}
        assert told["1015"] == told["7"] < at.highest - 12  # where the shanks begin


@pytest.mark.parametrize("shanks, count", [(1, 384), (4, 1536), (8, 512)])
def test_a_large_probe_picks_exactly_and_keeps_its_contacts_apart(shanks, count):
    ids = np.arange(count)
    shank, site = divmod(ids, count // shanks)
    row, side = divmod(site, 2)
    probe = viz.Probe("P", ids, np.column_stack((shank * 250 + side * 32, row * 20)), shank)
    frame = nap.TsdFrame(t=[0, 1, 2], d=np.zeros((3, count)))
    with open_viewer({"LFP": frame}, center=1, span=2, probes={"LFP": probe}) as v:
        draw(v)
        view = v.views["P"]
        at = view.places
        for i in range(0, count, 37):
            assert view.hover_at(at.x[i], at.y[i]).item == i
        assert view.hover_at(at.x[0], at.lowest + 40).item is None
        left, _, width, _ = view.subplot.viewport.rect
        assert left < at.x.min() - at.wide / 2 and at.x.max() + at.wide / 2 < left + width
        assert at.wide < at.x[1] - at.x[0]
        assert at.high < at.y[0] - at.y[2]


def neuropixels(kind, shanks=1, name="P"):
    """Contacts of a shank of a Neuropixels 1.0 or 2.0 as they lie on it."""
    row, side = divmod(np.arange(48), 2)
    pitch, across = (20, 16 * (row % 2 == 0) + 32 * side) if kind == 1 else (15, 32 * side)
    places = [np.column_stack((250 * k + across, 1000 + pitch * row)) for k in range(shanks)]
    return viz.Probe(
        name, np.arange(48 * shanks), np.concatenate(places), np.repeat(range(shanks), 48)
    )


def channels(probe, *others):
    """A frame for each probe, and the probes, for `open_viewer`."""
    probes = {f"LFP {p.name}": p for p in (probe, *others)}
    frames = {
        name: nap.TsdFrame(
            t=[0, 1, 2], d=np.zeros((3, len(p.contact_ids))), columns=p.contact_ids
        )
        for name, p in probes.items()
    }
    return {"objects": frames, "probes": probes, "center": 1, "span": 2}


@pytest.mark.parametrize("kind, columns", [(1, 4), (2, 2)])
@pytest.mark.parametrize("ratio", [1, 1.25, 2])
def test_contacts_lie_in_their_columns_and_on_whole_pixels(kind, columns, ratio):
    with open_viewer(**channels(neuropixels(kind))) as v:
        v.figure.canvas.set_pixel_ratio(ratio)
        for lies in (False, True):
            draw(v)
            at = v.views["P"].places
            assert at.lies == lies
            across, along = (at.y, at.x) if lies else (at.x, at.y)
            places = np.unique(across.round(6))
            assert len(places) == columns
            size = (at.high, at.wide) if lies else (at.wide, at.high)
            assert (np.diff(places) > size[0]).all()
            for edge in (across - size[0] / 2, along - size[1] / 2):
                np.testing.assert_allclose(edge * ratio, np.rint(edge * ratio), atol=1e-6)
            steps = np.diff(np.unique(along.round(6)))
            assert steps.max() - steps.min() < 1e-6  # no stripes that are not in the data
            v.set_layout(["P", "LFP P"])


def test_contacts_along_a_pointed_shank_stay_large():
    # None of them are at one depth, so they need no columns of their own.
    across = [0, 8.5, -8.5, 12.5, -12.5, 16.5, -16.5, 20.5]
    places = [(200 * k + x, 20 * i) for k in range(8) for i, x in enumerate(across)]
    probe = viz.Probe("P", range(64), places, np.repeat(range(8), 8))
    with open_viewer(**channels(probe)) as v:
        for layout in (("P", "LFP P"), ["P", "LFP P"]):
            v.set_layout(layout)
            draw(v)
            at = v.views["P"].places
            assert at.wide >= 8 and at.high >= 8
            across, along = (at.y, at.x) if at.lies else (at.x, at.y)
            assert (np.diff(np.sort(along[:8])) >= 8).all()  # and do not overlap
            assert len(np.unique(across[:8])) == 8
            assert (abs(across - np.repeat(at.shanks, 8)) < at.half).all()


def test_contacts_at_one_depth_never_overlap():
    rows = (0, 6, 100), (0, 7, 11, 60)
    turned = 2 * np.pi * np.arange(24) / 24  # its sine is not quite 0 at half a turn
    ring = np.column_stack((100 * np.cos(turned), 100 * np.sin(turned)))
    uneven = [[(x, 20 * i) for i in range(6) for x in row] for row in rows]
    for places in (*uneven, ring):
        probe = viz.Probe("P", range(len(places)), places)
        with open_viewer(**channels(probe)) as v:
            draw(v)
            view = v.views["P"]
            at = view.places
            assert min(at.wide, at.high) >= 2
            for i, (x, y) in enumerate(zip(at.x, at.y)):
                assert view.hover_at(x, y).item == i
                away = np.delete(
                    np.maximum(abs(at.x - x) / at.wide, abs(at.y - y) / at.high), i
                )
                assert away.min() >= 1


def test_a_line_over_the_units_of_a_probe_is_none_of_it():
    probe, t = neuropixels(2), np.arange(0, 2, 0.01)
    units = nap.TsGroup(
        {i: nap.Ts(t[i::9]) for i in range(3)}, metadata={"peak_contact": [0, 5, 9]}
    )
    objects = {"units": units, "speed": nap.Tsd(t, np.sin(t))}
    with open_viewer(objects, probes={"units": probe}, layout="units + speed") as v:
        draw(v)
        rows, line = v.views["units"].primary, v.views["units"].layers["speed"]
        assert rows.color == v.palette.probes[0] and line.color == v.palette.trace


def test_a_shank_with_fewer_columns_has_them_in_its_middle():
    places = [(32, 15 * i) for i in range(8)] + [
        (250 + 32 * (i % 2), 15 * (i // 2)) for i in range(16)
    ]
    probe = viz.Probe("P", range(24), places, [0] * 8 + [1] * 16)
    with open_viewer(**channels(probe)) as v:
        draw(v)
        at = v.views["P"].places
        assert (abs(at.x[:8] - at.shanks[0]) <= 0.5).all()
        assert abs(at.x[8:].mean() - at.shanks[1]) <= 0.5 and len(np.unique(at.x[8:])) == 2


def test_shanks_without_contacts_are_on_the_map_and_keep_their_colors():
    ids, xy = range(4), [[500, 0], [500, 15], [750, 0], [750, 15]]
    probe = viz.Probe("P", ids, xy, [2, 2, 3, 3], range(4))
    assert probe.shanks == (0, 1, 2, 3) and viz.Probe("P", ids, xy, [3, 3, 2, 2]).shanks == (
        3,
        2,
    )
    for wrong in ([2], [2, 3, 3], [0, 1]):
        with pytest.raises(ValueError, match="every shank ID once"):
            viz.Probe("P", ids, xy, [2, 2, 3, 3], wrong)
    with open_viewer(**channels(probe)) as v:
        draw(v)
        view = v.views["P"]
        assert len(view.places.shanks) == 4 and {"0", "1", "2", "3"} <= set(words(v))
        shades = [rgb(color) for color in v.palette.shanks[0]]
        v.set_color("LFP P", by="shank")
        table = np.rint(255 * v.panels[0].paint.table[:, :3]).astype(int).tolist()
        assert table == [shades[2], shades[2], shades[3], shades[3]]
        for shank, item in ((2, 0), (3, 2)):
            x, _ = on(v, probe, item)[0]
            assert abs(x - view.places.shanks[shank]) < 1
        click(v, (number(v, probe, 1),) * 2)  # nothing is there to keep
        assert len(v.selected_contacts(probe)) == 4
        click(v, (number(v, probe, 3),) * 2)
        assert v.selected_contacts(probe) == (2, 3)


def test_each_probe_has_a_color_and_its_shanks_have_shades_of_it():
    first, second = neuropixels(2, 4, "A"), neuropixels(2, 6, "B")
    with open_viewer(**channels(first, second)) as v:
        for theme in ("dark", "light"):
            v.theme = theme
            for k, panel in enumerate(v.panels):
                assert panel.primary.paint.color == v.palette.probes[k]
                contacts = np.rint(255 * v.probe_views[k].paint.table[:, :3]).astype(int)
                assert (contacts == rgb(v.palette.probes[k])).all()
        for k, (panel, shanks) in enumerate(zip(v.panels, (4, 6))):
            v.set_color(panel.name, by="shank")
            paint = panel.primary.paint
            assert paint.map.key == f"probe{k + 1}"
            table = np.rint(255 * paint.table[::48, :3]).astype(int).tolist()
            assert len({*map(tuple, table)}) == shanks  # also more than the map has
            assert table[0] == rgb(v.palette.shanks[k][0])
            assert table[-1] == rgb(v.palette.shanks[k][3])
        v.set_color("LFP A", by="shank", cmap="probe2")
        assert v.panels[0].primary.paint.table[0].tolist() == (
            v.panels[1].primary.paint.table[0].tolist()
        )
        assert 'cmap="probe2"' in v.code()


def test_reversed_shades_still_tell_all_shanks_apart(widgets):
    with open_viewer(**channels(neuropixels(2, 6))) as v:
        v.set_color("LFP P", by="shank")
        draw(v)
        shades = v.panels[0].primary.paint.table[::48].tolist()
        inspect(v, widgets, "LFP P")
        menu(v, widgets, "color", "reverse")
        assert v.panels[0].primary.paint.table[::48].tolist() == shades[::-1]
        refresh(v, widgets)
        menu(v, widgets, "reverse")
        assert v.panels[0].primary.paint.table[::48].tolist() == shades


def test_the_shades_of_a_probe_go_for_numbers_of_any_kind():
    t = np.arange(0, 10, 0.1)
    units = nap.TsGroup({i: nap.Ts(t[i:]) for i in range(8)}, metadata={"tile": range(8)})
    with open_viewer({"units": units}) as v:
        v.set_color("units", by="tile", cmap="probe1")
        draw(v)
        assert len(np.unique(v.panels[0].primary.paint.table, axis=0)) == 8


def test_a_probe_lies_on_its_side_where_there_is_more_width():
    probe = neuropixels(2, 4)
    with open_viewer(**channels(probe)) as v:
        draw(v)
        view, lfp = v.views["P"], v.views["LFP P"]
        stands = view.places
        assert not stands.lies and stands.y[0] > stands.y[46]  # the tip is down
        carry(v, view, 640, 5)
        left, top, width, height = view.subplot.viewport.rect
        at = view.places
        assert (left, top, width) == (0, 0, 1280) and height < 220
        assert lfp.subplot.viewport.rect[1] > height
        assert at.lies and at.x[0] < at.x[46] and (np.diff(at.shanks) > 0).all()  # tips left
        assert at.wide == at.high > 8
        for i in range(0, 192, 29):
            assert view.hover_at(at.x[i], at.y[i]).item == i
        inside = (at.x > left) & (at.x < width) & (at.y > top + 28) & (at.y < height - 20)
        assert inside.all()
        # The numbers lie left of the tips, and the depth below the shanks.
        texts = {a[2]: a[0] for n, a in overlaid(v) if n == "add_text" and len(a) == 3}
        assert texts["0"][0] < at.lowest - 26 and texts["1300"][1] > at.y.max()
        assert "1000 µm" in texts
        assert view.shank_at(at.lowest - 34, at.shanks[2]) == 2
        click(v, ((at.lowest - 34, at.shanks[2]),) * 2)
        assert v.selected_contacts(probe) == tuple(range(96, 144))
        v.select_contacts(probe)
        (x, y), (end, bottom) = on(v, probe, 2, 7)
        sweep(v, (x - 7, y - 5), (x, y), (end + 7, bottom + 5))
        release(v, end + 7, bottom + 5)
        assert v.selected_contacts(probe) == (2, 3, 4, 5, 6, 7)
        v.maximize("P")
        v.figure.canvas.set_logical_size(500, 900)
        draw(v)
        assert not view.places.lies


@pytest.mark.parametrize("orientation, lies", [("upright", False), ("sideways", True)])
def test_a_probe_keeps_its_orientation_wherever_it_is(
    sources, probe, widgets, orientation, lies
):
    with linked(sources, probe) as v:
        view = v.views[probe.name]
        v.set_orientation(probe.name, orientation)
        beside, above = (probe.name, ["LFP", "Units"]), [probe.name, "LFP", "Units"]
        for layout in beside, above:
            v.set_layout(layout)
            draw(v)
            assert view.places.lies is lies
            # It has room along the depth, also where it would lie in a low row or stand narrow.
            _, _, width, height = view.subplot.viewport.rect
            assert (width if lies else height) >= LENGTH
            click(v, (on(v, probe, 20)[0],) * 2)
            assert view.row_name(view.picked) == "20"
        # The code gives the orientation first, so that the pixels are for a probe that has it.
        v.set_layout([f"{probe.name}:300", "LFP", "Units"])
        before, code = v.placed.views[probe.name], v.code()
        v.reset_layout()
        draw(v)
        assert view.orientation == "auto" and not view.places.lies
        exec(code, {"viewer": v})  # noqa: S102
        draw(v)
        assert v.placed.views[probe.name] == before and view.places.lies is lies
        v.set_orientation(probe)
        draw(v)
        assert view.places.lies  # as it is above the others now
        with pytest.raises(ValueError, match="'auto', 'upright', 'sideways'"):
            v.set_orientation(probe.name, "down")


def test_the_scale_tells_the_depth_of_the_contacts():
    probe = neuropixels(1)  # from 1000 to 1460 µm
    with open_viewer(**channels(probe)) as v:
        draw(v)
        at = v.views["P"].places
        texts = {a[2]: a[0][1] for n, a in overlaid(v) if n == "add_text" and len(a) == 3}
        assert {"1000", "1100", "1200", "1300", "1400", "µm"} <= texts.keys()
        assert "900" not in texts and "1500" not in texts
        middle = texts["1200"] + 8  # of the number, beside the contacts of its depth
        assert abs(middle - on(v, probe, 20)[0][1]) < 1.5
        assert texts["1000"] - texts["1100"] == pytest.approx(100 * at.scale, abs=1.01)


@pytest.mark.parametrize("ratio", [1, 2])
def test_the_scale_has_room_for_its_numbers(ratio):
    below = [(200 * k + 20 * (i % 2), 15 * i - 4000) for k in range(8) for i in range(8)]
    deep = viz.Probe("P", range(64), below, np.repeat(range(8), 8))
    # No round number lies between the contacts of these two.
    small = viz.Probe("P", range(2), [(0, 3810), (0, 3835)])
    fine = viz.Probe("P", range(2), [(0, -1021.37), (0, -1008.87)])
    for probe, number in ((deep, "-4000"), (small, "3810"), (fine, "-1021")):
        with open_viewer(**channels(probe)) as v:
            v.figure.canvas.set_pixel_ratio(ratio)
            for layout, unit in ((("P", "LFP P"), ""), (["P", "LFP P"], " µm")):
                v.set_layout(layout)
                draw(v)
                texts = {a[2]: a[0] for n, a in overlaid(v) if n == "add_text" and len(a) == 3}
                assert texts[number + unit][0] > 0 and (unit or "µm" in texts)


def test_a_long_shank_id_can_be_clicked_from_its_first_letter():
    places = [(200 * k, 20 * i) for k in range(2) for i in range(8)]
    probe = viz.Probe("P", range(16), places, ["medial"] * 8 + ["lateral"] * 8)
    with open_viewer(**channels(probe)) as v:
        for layout in (("P", "LFP P"), ["P", "LFP P"]):
            v.set_layout(layout)
            v.select_contacts(probe)
            draw(v)
            texts = {a[2]: a[0] for n, a in overlaid(v) if n == "add_text" and len(a) == 3}
            x, y = texts["lateral"]
            click(v, ((x + 2, y + 8),) * 2)
            assert v.selected_contacts(probe) == tuple(range(8, 16))


@pytest.mark.parametrize("orientation", ["auto", "upright", "sideways"])
def test_a_probe_of_any_size_fits_its_place(orientation):
    tetrode = viz.Probe("T", list("wxyz"), [[0, 0], [0, 25], [25, 0], [25, 25]])
    single = viz.Probe("S", ["only"], [[3, 4]])
    line = viz.Probe("L", range(64), np.column_stack((np.zeros(64), 0.01 * np.arange(64))))
    ultra = viz.Probe("U", range(384), [(6 * (i % 8), 6 * (i // 8)) for i in range(384)])
    for probe in (tetrode, single, line, ultra):
        with open_viewer(**channels(probe)) as v:
            v.set_orientation(probe, orientation)
            for layout in (
                (probe.name, f"LFP {probe.name}"),
                [probe.name, f"LFP {probe.name}"],
            ):
                for size in ((1280, 800), (260, 160), (90, 60)):
                    v.figure.canvas.set_logical_size(*size)
                    v.set_layout(layout)
                    draw(v)
                    view = v.views[probe.name]
                    if not view.visible:
                        continue
                    at, count = view.places, len(probe.contact_ids)
                    assert np.isfinite(at.x).all() and np.isfinite(at.y).all()
                    assert 0 < at.wide <= 12 and 0 < at.high <= 12
                    if size[0] == 1280 and probe is not line:
                        assert [view.hover_at(*p).item for p in zip(at.x, at.y)] == [
                            *range(count)
                        ]
