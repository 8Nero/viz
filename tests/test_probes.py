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
    menu,
    open_viewer,
    overlaid,
    pending_read,
    place,
    point,
    refresh,
    release,
    strike,
    sweep,
    told,
)
from viz.adapters import EventReader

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
    with linked(sources, probe, guides="axes") as v:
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
        np.testing.assert_equal(b.graphic.data.value[:6, 1], -b.positions[rows])
        np.testing.assert_equal(b.graphic.edge_colors.buffer.data[:6], units[rows])
        click(v, (place(v, "Units", 1),) * 2)
        assert b.row_name(b.picked) == "8" and v.time == 1
        strike(v, "ArrowRight")
        assert v.time == 1.5  # its next spike, not that of another row
        v._select()
        v.sort_by("Units", None)
        assert list(b.labels) == [8, 21, 35]
        rows = -b.primary.data.xy[:, 1].astype(int)
        np.testing.assert_equal(b.graphic.data.value[: len(rows), 1], -b.positions[rows])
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
        original = v.window
        hover(v, widgets["row4"])
        menu(v, widgets, "eye4")
        assert list(frame.labels) == ["b"] and link.targets == {"Units"}
        assert list(units.labels) == [4, 8, 21]
        menu(v, widgets, "Rows follow the probe")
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
        assert link.step == 2 and v.window == original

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
        assert link.targets == {"Units"} and v.window == original
        v.select_contacts(probe, [10, 20, 30], step=2)
        v.set_heatmap("LFP", columns=["b"])
        draw(v)
        assert list(frame.labels) == ["b"] and link.targets == {"Units"}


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
        assert "follow LFP" not in widgets
        menu(v, widgets, "follow tetrode")
        assert not v._probe_for["tetrode"].targets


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
    _, top, _, height = view.subplot.viewport.rect
    return view.places.shanks[k], top + height - 10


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
        assert left < 4 and 100 <= width <= 108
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
        assert timeline._instead(probe.name)[0] == "No times. It follows LFP and Units."
        assert {"view2", "shown2", "times1"} <= widgets.keys()
        assert not {"pin2", "times2"} & widgets.keys()
        with pytest.raises(ValueError, match="no times"):
            v.pin(probe.name)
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
        original, contacts = v.window, v.views[probe.name]
        (x, y), (end, bottom) = on(v, probe, 30, 50)
        sweep(v, (x - 9, y - 9), (x, y), (end + 9, bottom + 9))
        assert contacts.trial.tolist() == [False, True, True, False, True, True]
        assert "4 of 6" in words(v)
        assert v.selected_contacts(probe) == (10, 20, 30, 40, 50, 60)
        strike(v, "Escape")
        release(v, end + 9, bottom + 9)
        assert contacts.trial is None and len(v.selected_contacts(probe)) == 6

        v._select(contacts, 3)
        sweep(v, (x - 9, y - 9), (x, y), (end + 9, bottom + 9))
        assert "4 of 6" in words(v)  # rather than the selected contact
        release(v, end + 9, bottom + 9)
        assert v.selected_contacts(probe) == (20, 30, 50, 60)
        assert v.focused is contacts and v.selected is None  # its contact is left out
        assert list(frame.labels) == ["a", "d"]  # still every other row, from the lowest kept
        assert list(units.labels) == [8, 21] and v.window == original
        point(v, 600, 799)
        assert "4 of 6" in words(v)

        sweep(v, (x, y + 60), (x + 5, y + 70), (x + 9, y + 75))  # a box between the contacts
        release(v, x + 9, y + 75)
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
        assert told(v, "LFP").startswith("LFP  d  8")
        v.set_columns("Units", [4, 21, 35])
        draw(v)
        assert units.row_name(units.picked) == "21"
        v.set_columns("Units")
        inspect(v, widgets, probe.name)
        assert "field Units" in widgets and "row0" not in widgets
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
        v.pin()
        draw(v)
        assert contacts.picked is None and frame.picked is None
        v.show("Units")
        v.select_contacts(probe, [10, 20])
        assert v.selected is None


def test_the_inspector_of_a_probe_sets_what_python_does(sources, probe, widgets):
    with linked(sources, probe) as v:
        frame, units = v.panels
        inspect(v, widgets, probe.name)
        menu(v, widgets, "shank1")
        assert v.selected_contacts(probe) == (10, 20, 30)
        menu(v, widgets, "every1")
        assert list(frame.labels) == ["b", "e"] and list(units.labels) == [4, 8, 21]
        with patch.object(v.controls.widgets, "text") as said:
            draw(v)
        assert "2 shown of 3 kept" in [call.args[2] for call in said.call_args_list]
        menu(v, widgets, "follow Units")
        menu(v, widgets, "shank1")
        assert len(v.selected_contacts(probe)) == 6
        assert list(frame.labels) == ["b", "c", "e"] and list(units.labels) == [4, 8, 21]
        menu(v, widgets, "follow Units")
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


@pytest.mark.parametrize("theme, least", [("dark", 25), ("light", 25)])
def test_contacts_left_out_are_dim_but_never_gone(sources, probe, theme, least):
    with linked(sources, probe) as v:
        v.theme = theme
        v.select_contacts(probe, [10, 20, 30], step=2)
        draw(v)
        image = np.asarray(v.figure.canvas.draw())[:, :, :3].astype(int)
        view = v.views[probe.name]
        shown, skipped, off = (image[int(y), int(x)] for x, y in on(v, probe, 10, 20, 50))
        x, y = on(v, probe, 10)[0]
        inside = image[int(y) - 40, int(x)]  # of the outline, between two contacts
        contrast = [abs(color - inside).sum() for color in (off, skipped, shown)]
        assert least < contrast[0] < contrast[1] < contrast[2]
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
        assert told["1015"] == told["7"] < at.top - 12  # where the shanks begin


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
        assert view.hover_at(at.x[0], at.bottom + 40).item is None
        left, _, width, _ = view.subplot.viewport.rect
        assert left < at.x.min() - at.wide / 2 and at.x.max() + at.wide / 2 < left + width
        assert at.wide < at.x[1] - at.x[0]
        assert at.high < at.y[0] - at.y[2]
