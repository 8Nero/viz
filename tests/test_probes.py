"""Probe geometry, original row identity and the real floating selector."""

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

import viz
from tests._offscreen import (
    click,
    describe,
    drag,
    draw,
    menu,
    open_viewer,
    pending_read,
    point,
    send,
    sliders,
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
            v.color_by(name, "shank", palette="Set2")
        np.testing.assert_equal(a.row_colors[0], b.row_colors[3])
        v.sort_by("Units", "y_um")
        v.sort_by("LFP", "y_um", descending=True)
        v.select_contacts(probe, [40, 20])
        draw(v)
        assert v.selected_contacts(probe) == (20, 40)
        assert list(a.labels) == ["d", "c"] and list(b.labels) == [35, 8, 21]
        assert "LFP d" in describe(a, 1, 0) and "8 a.u." in describe(a, 1, 0)
        assert "Units 21" in describe(b, 1, 2)
        assert b.primary.data.xy[:, 0].tolist() == [-1, 0, 0, 0, 0.5, 1]
        rows = -b.primary.data.xy[:, 1].astype(int)
        assert set(rows) == {1, 3}
        np.testing.assert_equal(b.graphic.data.value[:6, 1], -b.positions[rows])
        np.testing.assert_equal(b.graphic.edge_colors.buffer.data[:6], b.row_colors[rows])
        _, top, _, height = b.subplot.viewport.rect
        point(v, y=top + height / 2)
        send(v, "key_down", key="n")
        assert v.center == 1.5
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
        send(v, "key_down", key="Shift")
        point(v, y=90)
        send(v, "key_up", key="Shift")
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
        original = v.window
        v.select_contacts(probe, [10, 20, 30], step=2)
        draw(v)
        assert list(frame.labels) == ["b", "e"]
        v.set_columns("LFP", ["e", "b"])
        assert list(frame.labels) == ["e", "b"] and link.targets == {"LFP", "Units"}
        sliders(v, widgets, "Columns", "e")
        assert list(frame.labels) == ["b"] and link.targets == {"Units"}
        assert list(units.labels) == [4, 8, 21]
        menu(v, widgets, "Follow Probe##A")
        assert list(frame.labels) == ["b", "e"] and link.targets == {"LFP", "Units"}
        menu(v, widgets, "Show all")
        assert len(frame.labels) == 5 and link.targets == {"Units"}
        menu(v, widgets, "Follow Probe##A", "Follow Probe##A")
        assert list(frame.labels) == ["b", "e"] and link.targets == {"Units"}
        v.select_contacts(probe, [40, 50, 60], step=2, targets=["Units"])
        draw(v)
        assert list(frame.labels) == ["b", "e"] and list(units.labels) == [35]
        menu(v, widgets, "Follow Probe##A")
        assert list(frame.labels) == ["c"] and list(units.labels) == [35]
        assert v.selected_contacts(probe) == (40, 50, 60)
        assert link.step == 2 and v.window == original

        drag(v, 110, 300)
        v.set_heatmap("LFP")
        v.select_contacts(probe, [])
        draw(v)
        assert not len(frame.labels)
        widgets.clear()
        drag(v, 14, 20)  # The name is still active with no image rows.
        draw(v)
        menu(v, widgets, "Columns", "Show all")
        assert len(frame.labels) == 5 and not len(units.labels)
        assert link.targets == {"Units"} and v.window == original
        v.select_contacts(probe, [10, 20, 30], step=2)
        v.set_heatmap("LFP", columns=["b"])
        draw(v)
        assert list(frame.labels) == ["b"] and link.targets == {"Units"}


def test_selector_mouse_capture_targets_and_hover(sources, probe, widgets, monkeypatch):
    with linked(sources, probe) as v:
        draw(v)
        a, b = v.panels
        window = next(iter(v.controls.probe_windows.values()))
        sliders(v, widgets, "Probe…")
        assert window.visible
        original = v.window
        menu(v, widgets, "S0")
        assert v.selected_contacts(probe) == (40, 50, 60)
        assert list(b.labels) == [35]
        click(v, widgets["Units"])
        click(v, widgets["All"])
        assert len(a.labels) == 5 and list(b.labels) == [35]
        click(v, widgets["Units"])
        assert len(b.labels) == 4
        xs, ys = window.sites
        drag(v, ys[1], xs[1], xs[4])
        assert v.selected_contacts(probe) == (20, 50)
        assert list(a.labels) == ["a", "d"] and list(b.labels) == [8, 21]
        highlighted = []
        monkeypatch.setattr(b, "highlight_rows", lambda mask: highlighted.append(mask.tolist()))
        point(v, x=xs[1], y=ys[1])
        assert highlighted[-1] == [True, True]
        send(v, "wheel", x=xs[1], y=ys[1], dx=0, dy=-100)
        assert np.ptp(window.bounds) < np.ptp(window.fit)
        assert v.window == original
        click(v, widgets["Fit"])
        v.set_columns("LFP", ["e"])
        draw(v)
        click(v, widgets["All"])
        assert list(a.labels) == ["e"]
        click(v, widgets["LFP"])
        assert len(a.labels) == 5
        click(v, widgets["2"])
        assert list(a.labels) == ["b", "c", "e"] and len(b.labels) == 4
        point(v, x=300, y=120)
        send(v, "wheel", x=300, y=120, dx=0, dy=-100)
        assert v.span < original.span
        v.show_probe(probe, False)
        draw(v)
        assert not window.visible


@pytest.mark.parametrize("theme, least", [("dark", 200), ("light", 100)])
def test_unselected_contacts_show_but_never_outshine_selected_ones(
    sources, probe, theme, least
):
    with linked(sources, probe, theme=theme) as v:
        v.select_contacts(probe, [10, 20, 30], step=2)
        v.show_probe(probe)
        draw(v)
        draw(v)
        image = np.asarray(v.figure.canvas.draw())[:, :, :3].astype(int)
        xs, ys = next(iter(v.controls.probe_windows.values())).sites
        sampled, skipped, off = image[ys[[0, 1, 4]].astype(int), xs[[0, 1, 4]].astype(int)]
        surface = image[int(ys[0]), int(xs[0] + xs[4]) // 2]
        contrast = [abs(color - surface).sum() for color in (off, skipped, sampled)]
        assert least < contrast[0] <= contrast[1] < contrast[2]


def test_map_pan_follows_the_pointer_beyond_its_edge(sources, probe, widgets):
    with linked(sources, probe) as v:
        v.show_probe(probe)
        draw(v)
        window = next(iter(v.controls.probe_windows.values()))
        (left, top), (_, bottom) = widgets["##contacts"]
        x, y = left + 60, (top + bottom) / 2
        point(v, x, y)
        send(v, "wheel", x=x, y=y, dx=0, dy=-300)
        lo, hi = window.bounds
        send(v, "pointer_down", x=x, y=y, button=2, buttons=(2,))
        for target, step in ((x, 3), (x, 12), (left - 90, 30)):
            send(v, "pointer_move", x=target, y=y + step, button=0, buttons=(2,))
        send(v, "pointer_up", x=target, y=y + step, button=2, buttons=())
        assert window.bounds[0] == pytest.approx(lo + 30 * (hi - lo) / (bottom - top))


def test_isolate_contact_and_follow_it_across_views(sources, probe, widgets, monkeypatch):
    with linked(sources, probe) as v:
        v.select_contacts(probe, step=2)
        v.show_probe(probe)
        draw(v)
        frame, group = v.panels
        window = next(iter(v.controls.probe_windows.values()))
        assert window.visible and (len(frame.order), len(group.order)) == (3, 4)
        menu(v, widgets, "1")
        assert (len(frame.order), len(group.order)) == (5, 4)
        xs, ys = window.sites
        point(v, xs[0], ys[0])
        send(v, "key_down", key="Alt")
        drag(v, ys[0], xs[0])
        send(v, "key_up", key="Alt")
        assert v.selected_contacts(probe) == (10,)
        assert frame.track.fields["contact_id"].iat[frame.order[0]] == 10
        assert list(group.labels) == [4]
        np.testing.assert_array_equal(group.primary.data.times, [0.3, 0.4])
        highlighted = []
        monkeypatch.setattr(
            frame, "highlight_rows", lambda mask: highlighted.append(mask.tolist())
        )
        point(v, x=100, y=500)
        assert highlighted[-1] == [True]
        v.show_probe(probe, False)
        highlighted.clear()
        draw(v)
        assert not highlighted
        send(v, "key_down", key="Shift")
        assert highlighted[-1] == [True]
        send(v, "key_up", key="Shift")
        menu(v, widgets, "###menu", "Probes", probe.name)
        assert window.visible


def test_map_drag_adds_and_removes_physical_rows(sources, widgets):
    probe = viz.Probe(
        "Double column",
        [10, 20, 30, 40, 50, 60],
        [(x, y) for y in (0, 15, 30) for x in (0, 32)],
    )
    with linked(sources, probe) as v:
        v.show_probe(probe)
        draw(v)
        click(v, widgets["2"])
        assert list(v.views["LFP"].labels) == ["a", "b", "d"]
        xs, ys = next(iter(v.controls.probe_windows.values())).sites
        drag(v, ys[0], xs[0], xs[1])
        assert v.selected_contacts(probe) == (10, 20)
        send(v, "key_down", key="Shift")
        drag(v, ys[2], xs[2], xs[3])
        send(v, "key_up", key="Shift")
        assert v.selected_contacts(probe) == (10, 20, 30, 40)
        modifier = "Meta" if imgui.get_io().config_mac_osx_behaviors else "Control"
        send(v, "key_down", key=modifier)
        drag(v, ys[0], xs[0], xs[1])
        send(v, "key_up", key=modifier)
        assert v.selected_contacts(probe) == (30, 40)
        click(v, widgets["Invert"])
        assert v.selected_contacts(probe) == (10, 20, 50, 60)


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
