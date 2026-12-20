"""Layer placement, shared reads and scene geometry on a real offscreen figure."""

from collections import Counter
from threading import Event

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import draw

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def comparison():
    support = nap.IntervalSet([0, 6], [2, 10])
    objects = {
        "raw": nap.Tsd(
            t=[0, 1, 2, 6, 7, 8, 9, 10], d=[0, 1, 2, 3, 4, 5, 6, 7], time_support=support
        ),
        "filtered": nap.Tsd(t=[0.5, 1.5, 6.5, 8.5], d=[1, 8, 3, 6], time_support=support),
        "licks": nap.Ts(t=[1, 1, 8]),
        "trials": nap.IntervalSet([0, 7], [6, 9], metadata={"choice": ["left", "right"]}),
    }
    viewer = viz.show(objects, center=4, span=8, units={"raw": "mV"})
    reads = []
    for track in viewer.tracks:

        def logged(window, read=track.read, name=track.name):
            reads.append(name)
            return read(window)

        track.read = logged
    try:
        yield viewer, reads
    finally:
        viewer.close()


def test_same_scale_native_times_and_one_band_read(comparison):
    v, reads = comparison
    raw, filtered, licks, trials = v.panels
    v.add_layer("raw", source="filtered", kind="trace")
    v.hide("filtered")
    v.add_layer("raw", source="trials", kind="bands")
    v.add_layer("licks", source="trials", kind="bands")
    draw(v)
    assert Counter(reads) == Counter(["raw", "filtered", "licks", "trials"])
    assert not trials.visible and not filtered.visible
    assert set(raw.layers) == {"raw", "filtered", "trials"}
    assert raw.shade is not licks.shade
    assert raw.layers["trials"].data is licks.layers["trials"].data
    other = raw.layers["filtered"]
    assert raw.scale.center == 4 and raw.scale.spacing == pytest.approx(8.8)
    assert other.color != raw.layers["raw"].color
    xy = other.graphic.data.value[:4, :2]
    np.testing.assert_allclose(xy[:, 0], [-3.5, -2.5, np.nan, 2.5])
    np.testing.assert_allclose(xy[:, 1], (np.array([1, 8, np.nan, 3]) - 4) / 8.8)
    assert raw.graphic.data.value[1, 1] == xy[0, 1]
    assert np.isnan(raw.graphic.data.value[3, :2]).all()
    np.testing.assert_array_equal(licks.graphic.data.value[:3, 0], [-3, -3, 4])
    assert "1.50000 s" in raw.describe(1.6, 0) and "8 mV" in raw.describe(1.6, 0)
    assert "1.50000 s" not in raw.describe(4, 0)  # no nearest sample across a gap

    reads.clear()
    raw.amplitude(1)
    assert raw.scale.gain == 2
    assert raw.graphic.data.value[1, 1] == pytest.approx(-6 / 8.8)
    assert other.graphic.data.value[0, 1] == raw.graphic.data.value[1, 1]
    graphics = raw.graphic, other.graphic, raw.shade
    v.add_layer("raw", source="filtered", kind="trace")
    v.add_layer("raw", source="trials", kind="bands")
    v.set_layer_color("raw", "filtered", "#00ff00")
    v.theme = "light"
    v.show("filtered")
    draw(v)
    assert other.data is filtered.layers["filtered"].data
    assert graphics == (raw.graphic, other.graphic, raw.shade)
    assert other.color == "#00ff00"
    v.set_layer_visible("raw", "filtered", False)
    draw(v)
    assert filtered.graphic.visible and not other.graphic.visible
    assert raw.scale.gain == 2 and raw.scale.center == 2.5
    v.set_layer_visible("raw", "filtered", True)
    v.hide("filtered")
    v.hide("raw")
    draw(v)
    assert licks.shade.visible
    v.show("raw")
    draw(v)
    assert raw.shade.visible and other.graphic.visible and not reads
    v.set_layer_visible("raw", "filtered", False)
    v.set_layer_visible("raw", "trials", False)
    v.hide("licks")
    v.seek(3, 1)
    draw(v)
    assert reads == ["raw"] and not raw.graphic.visible
    v.set_layer_visible("raw", "trials", True)
    draw(v)
    assert reads == ["raw", "trials"]
    np.testing.assert_array_equal(raw.layers["trials"].data.bounds, [[-0.5, 0.5]])
    assert "0.00000 – 6.00000" in raw.describe(3, 0)
    v.show("trials")
    v.show("licks")
    draw(v)
    assert reads == ["raw", "trials", "licks"]
    assert trials.bands is licks.layers["trials"].data


def test_explicit_destination_replaces_default_and_removal_detaches(comparison):
    v, reads = comparison
    draw(v)
    raw, filtered, _, _ = v.panels
    auto = raw.shade
    reads.clear()
    v.add_layer("licks", source="trials")
    assert "trials" not in raw.layers and auto not in raw.subplot.graphics
    v.hide("licks")
    draw(v)
    assert "trials" not in raw.layers
    v.add_layer("raw", source="filtered")
    line = raw.layers["filtered"].graphic
    v.remove_layer("raw", "filtered")
    draw(v)
    assert line not in raw.subplot.graphics and filtered.graphic.visible and not reads
    with pytest.raises(ValueError, match="primary"):
        v.remove_layer("raw", "raw")


def test_claiming_automatic_bands_is_idempotent_and_pins_destination(comparison):
    v, reads = comparison
    draw(v)
    raw, filtered, _, _ = v.panels
    mesh = raw.shade
    reads.clear()
    v.add_layer("raw", source="trials", kind="bands")
    draw(v)
    assert raw.shade is mesh and len(raw.layers) == 2
    v.hide("raw")
    draw(v)
    assert "trials" not in filtered.layers and not reads


def test_moving_bands_does_not_accumulate_scene_objects(comparison):
    v, reads = comparison
    draw(v)

    def sizes():
        return [
            (
                len(p.subplot.scene.children),
                len(p.subplot.camera.children),
                len(p.subplot.graphics),
            )
            for p in v.panels
        ]

    initial = sizes()
    reads.clear()
    for _ in range(3):
        v.hide("raw")
        draw(v)
        v.show("raw")
        draw(v)
    assert sizes() == initial and not reads


def test_seek_uses_current_placements_and_keeps_the_completed_origin(comparison):
    v, reads = comparison
    raw, filtered, licks, _ = v.panels
    draw(v)
    v.add_layer("raw", source="filtered")
    v.hide("filtered")
    v.hide("licks")
    reads.clear()
    read = filtered.track.read
    entered, release = Event(), Event()

    def slow(window):
        entered.set()
        assert release.wait(5)
        return read(window)

    filtered.track.read = slow
    try:
        v.seek(7, 2)
        v.figure.canvas.draw()
        assert entered.wait(2)
        v.remove_layer("raw", "filtered")
        v.show("licks")
        v.add_layer("licks", source="trials")
        v.hide("raw")
        v.show("raw")
        v.seek(8)
        release.set()
        v._pending.result(5)
        v.figure.canvas.draw()
        assert v.offset == 1 and v._loaded.center == 7
        assert raw.graphic.data.value[0, 0] == -1
        assert set(raw.layers) == {"raw"}
        assert not licks.graphic.visible and licks.shade.visible
        draw(v)
        assert not v.offset and licks.graphic.visible
        assert Counter(reads) == Counter(raw=2, filtered=1, trials=2, licks=1)
    finally:
        release.set()


def test_overlapping_sets_and_interval_navigation():
    a = nap.IntervalSet([0, 6], [4, 9], metadata={"stage": ["REM", "wake"]})
    b = nap.IntervalSet([1, 7], [3, 10], metadata={"choice": ["left", "right"]})
    v = viz.show(
        {"signal": nap.Tsd(t=[0, 10], d=[0, 1]), "sleep": a, "trials": b}, center=2, span=10
    )
    try:
        panel = v.panels[0]
        for name in ("sleep", "trials"):
            v.add_layer("signal", source=name, kind="bands")
            v.hide(name)
        draw(v)
        info = panel.describe(2, 0)
        assert "stage   REM" in info and "choice   left" in info
        v.controls._row = panel.track, 0
        v.select_interval("signal", "trials")
        v.controls._loop()
        assert v.loop == (1, 3)
        v.controls._jump(1)
        assert v.center == 7
        v.set_layer_visible("signal", "trials", False)
        assert "choice" not in panel.describe(2, 0)
        v.controls._jump(-1)
        assert v.center == 6
    finally:
        v.close()


def test_invalid_placements_and_conflicting_units():
    trace = nap.Tsd(t=[0, 1], d=[0, 1])
    stack = nap.TsdFrame(t=[0, 1], d=[[0, 0], [1, 1]])
    v = viz.show(
        {"a": trace, "b": trace, "c": trace, "stack": stack, "licks": nap.Ts(t=[0, 1])},
        center=0.5,
        span=1,
        units={"b": "mV", "c": "px"},
    )
    try:
        for dest, source in [("a", "stack"), ("stack", "a"), ("licks", "a"), ("a", "licks")]:
            with pytest.raises(ValueError):
                v.add_layer(dest, source=source)
        with pytest.raises(ValueError, match="bands"):
            v.add_layer("a", source="b", kind="bands")
        with pytest.raises(ValueError, match="units"):
            v.add_layer("b", source="c")
        v.add_layer("a", source="b")
        with pytest.raises(ValueError, match="units"):
            v.add_layer("a", source="c")
        with pytest.raises(ValueError, match="color"):
            v.set_layer_color("a", "b", "unrecognized")
        draw(v)
        assert v.panels[0].layers["a"].data is v.panels[1].layers["b"].data
    finally:
        v.close()


def test_export_contains_both_lines_and_aligned_bands_in_each_theme():
    objects = {
        "raw": nap.Tsd(t=[0, 4], d=[0, 0]),
        "other": nap.Tsd(t=[0.5, 3.5], d=[1, 1]),
        "licks": nap.Ts(t=[1, 2, 3]),
        "trials": nap.IntervalSet(1, 3),
    }
    v = viz.show(objects, center=2, span=4)
    try:
        v.hide("other")
        v.add_layer("raw", source="other")
        for name in ("raw", "licks"):
            v.add_layer(name, source="trials")
        for theme in ("dark", "light"):
            v.theme = theme
            draw(v)
            image = v.figure.export_numpy()[:, :, :3]
            raw, _, licks, _ = v.panels
            width = image.shape[1]
            band = list(bytes.fromhex(v.palette.interval[1:]))
            for panel in (raw, licks):
                _, top, _, height = panel.subplot.viewport.rect
                pixels = image[round(top + height / 4)]
                coverage = np.flatnonzero(np.all(pixels == band, axis=1))
                np.testing.assert_allclose(
                    coverage[[0, -1]], [width / 4, width * 3 / 4], atol=1
                )
            column = image[: int(raw.subplot.viewport.rect[3]), width // 2]
            for name in ("raw", "other"):
                ink = list(bytes.fromhex(raw.layers[name].color[1:]))
                assert np.any(np.all(column == ink, axis=1))
    finally:
        v.close()


def test_independent_fits_sort_and_color_stay_in_source_coordinates():
    frame = nap.TsdFrame(
        t=[0, 1, 2, 3, 4],
        d=[[100, 20, 0], [104, 30, 1], [102, 40, 2], [500, 30, 4], [502, 50, 5]],
        columns=["y", "x", "z"],
        metadata={"group": [2, 1, 2], "channel": [11, 7, 23]},
    )
    v = viz.show({"pose": frame}, center=1, span=2, scales=True)
    try:
        draw(v)
        panel = v.panels[0]
        graphic = panel.graphic
        loaded = v._loaded
        v.set_scale("pose", "independent")
        v.sort_by("pose", "group")
        v.color_by("pose", "group")
        draw(v)
        assert v._loaded is loaded and panel.graphic is graphic
        assert list(panel.labels) == ["x", "y", "z"]
        assert "channel   7" in panel.describe(1, 0) and "30" in panel.describe(1, 0)
        xy = graphic.data.value[:12, :2].reshape(3, 4, 2)
        np.testing.assert_allclose(xy[:, 0, 1], -np.arange(3) - 1 / 2.2)
        colors = graphic.colors.value
        assert not np.array_equal(colors[0], colors[4])
        np.testing.assert_array_equal(colors[4], colors[8])
        assert panel.scale.row(0).center == 102  # source y
        assert panel.scale.row(1).spacing == pytest.approx(22)
        v.set_scale("pose", "independent", locked=True)
        v.seek(3)
        draw(v)
        assert panel.scale.row(0).center == 102
        v.refit("pose")
        assert panel.scale.row(0).center == 302
        v.set_scale("pose", limits=(0, 600))
        assert panel.scale.center == 300 and panel.scale.spacing == 600
        v.sort_by("pose", None)
        v.color_by("pose", None)
        v.seek(2, span=4)
        draw(v)
        assert panel.scale.spacing == 600
        assert list(panel.labels) == ["y", "x", "z"]
        assert panel.graphic is graphic
        with pytest.raises(ValueError):
            v.set_scale("pose", limits=(3, 2))
        with pytest.raises(ValueError):
            v.sort_by("pose", "unknown")
    finally:
        v.close()


def test_metadata_sort_missing_last_and_original_event_identity():
    group = nap.TsGroup(
        {
            4: nap.Ts(t=[0, 2, 2, 4]),
            7: nap.Ts(t=[1, 3]),
            9: nap.Ts(t=[0, 4]),
            31: nap.Ts(t=[0, 4]),
        }
    )
    group.set_info(order=[np.nan, 1, 0, 1], peak=[0, 2 * np.pi, np.pi, np.nan])
    v = viz.show({"units": group}, center=2, span=2)
    try:
        draw(v)
        panel = v.panels[0]
        graphic = panel.graphic
        loaded = v._loaded
        v.color_by("units", "peak", mode="cyclic", limits=(0, 2 * np.pi))
        v.sort_by("units", "order")
        draw(v)
        assert list(panel.labels) == [9, 7, 31, 4]  # two silent rows, one tie
        assert "units 7" in panel.describe(2, 1)
        assert "peak" in panel.describe(2, 1)
        np.testing.assert_array_equal(graphic.data.value[:4, 1], [-1, -3, -3, -1])
        colors = graphic.edge_colors.value[:4].copy()
        np.testing.assert_allclose(colors, np.repeat(colors[:1], 4, axis=0))
        v.sort_by("units", "order", descending=True)
        assert list(panel.labels) == [7, 31, 9, 4]
        np.testing.assert_array_equal(graphic.edge_colors.value[:4], colors)
        assert v._loaded is loaded and graphic is panel.graphic
        v.controls._row = panel.track, 0
        v.controls._jump(1)
        assert v.center == 3
        v.controls._row = panel.track, 3
        v.controls._jump(-1)
        assert v.center == 2
        v.theme = "light"
        draw(v)
        assert list(panel.labels) == [7, 31, 9, 4]
    finally:
        v.close()


def test_interval_categories_share_one_read_and_preserve_original_ids():
    a = nap.IntervalSet([0, 4, 8], [3, 7, 11], metadata={"state": ["A", "B", "A"]})
    b = nap.IntervalSet([1, 9], [2, 10], metadata={"choice": [1, -1]})
    v = viz.show(
        {"signal": nap.Tsd(t=[0, 12], d=[1, 0]), "sleep": a, "trials": b}, center=5, span=12
    )
    try:
        v.add_layer("signal", source="sleep")
        v.add_layer("sleep", source="trials")
        v.hide("trials")
        v.group_intervals("sleep", "state")
        draw(v)
        signal, sleep, _ = v.panels
        data = sleep.bands
        assert data is signal.layers["sleep"].data
        assert sleep.lanes == 2
        assert "state   A" in sleep.describe(1.5, 0) and "choice   1" in sleep.describe(1.5, 0)
        assert sleep.track.groups.names == ("A", "B")
        np.testing.assert_array_equal(data.codes, [0, 1, 0])
        mesh = sleep.graphic
        colors = mesh.colors.value[:12].copy()
        np.testing.assert_array_equal(colors[0], colors[8])
        assert not np.array_equal(colors[0], colors[4])
        v.group_intervals("sleep", "state", separate=True)
        draw(v)
        assert sleep.lanes == 3 and sleep.bands is data
        assert sleep.graphic is mesh and mesh.positions.value[0, 1] > mesh.positions.value[4, 1]
        v.set_category_visible("sleep", "B", False)
        draw(v)
        assert sleep.lanes == 2 and sleep.graphic.indices.buffer.draw_range == (0, 2)
        assert "state   B" not in signal.describe(5, 0)
        assert sleep.track.neighbor(1, True) == 8 and sleep.track.interval_at(5) is None
        assert "#2" in signal.describe(9, 0)
        np.testing.assert_array_equal(mesh.colors.value[4], colors[8])
        v.set_category_visible("sleep", "A", False)
        v.seek(7)
        draw(v)
        assert sleep.bands is None and sleep.track.read_key not in v._results
        v.show_categories("sleep")
        draw(v)
        assert sleep.track.interval_at(5) == (4, 7)
        v.group_intervals("sleep", None)
        draw(v)
        assert sleep.track.groups is None and sleep.bands.codes is None
    finally:
        v.close()


def test_interval_field_change_during_read_cannot_relabel_old_codes():
    trials = nap.IntervalSet(
        [0, 3, 6],
        [2, 5, 8],
        metadata={"first": ["A", "B", "C"], "second": ["X", "X", "Y"]},
    )
    v = viz.show({"trials": trials}, center=3, span=6)
    entered, release = Event(), Event()
    try:
        v.group_intervals("trials", "first")
        draw(v)
        panel = v.panels[0]
        read = panel.track.read

        def slow(window):
            entered.set()
            assert release.wait(5)
            return read(window)

        panel.track.read = slow
        v.seek(5)
        v.figure.canvas.draw()
        assert entered.wait(2)
        v.group_intervals("trials", "second", separate=True)
        assert panel.bands is None
        release.set()
        v._pending.result(5)
        v.figure.canvas.draw()
        assert panel.bands is None
        draw(v)
        np.testing.assert_array_equal(panel.bands.codes, [0, 0, 1])
        assert panel.lanes == 2 and len(v._results) == 1
    finally:
        release.set()
        v.close()


def test_overlapping_bands_blend_in_scene_and_combined_panel_uses_selection():
    objects = {
        "trace": nap.Tsd(t=[0, 5], d=[0, 1]),
        "a": nap.IntervalSet(1, 3),
        "b": nap.IntervalSet(2, 4),
    }
    v = viz.show(objects, center=2.5, span=5)
    try:
        for name in ("a", "b"):
            v.add_layer("trace", source=name)
        v.add_layer("a", source="b")
        v.hide("b")
        draw(v)
        image = v.figure.export_numpy()
        width = image.shape[1]
        pixels = image[40, [width * i // 10 for i in (1, 3, 5, 7)], :3]
        assert len(np.unique(pixels, axis=0)) == 4
        v.controls._row = v.views["a"].track, 0
        v.select_interval("a", "b")
        v.controls._loop()
        assert v.loop == (2, 4)
    finally:
        v.close()
