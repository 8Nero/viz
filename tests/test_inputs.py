"""Data that brings its settings along: the same picture as the calls, and code that knows it."""

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import draw, open_viewer, raster

pytestmark = pytest.mark.usefixtures("offscreen")
T = np.arange(0, 3, 0.01)


def data():
    """One plain object for each way to draw."""
    waves = np.sin(T[:, None] * np.arange(3, 9)) + 0.1 * np.arange(6)
    shares = np.random.default_rng(0).dirichlet([1, 1, 1], size=len(T))
    trials = {"side": ["L", "R", "L"], "choice": ["go", "stop", "stop"]}
    return {
        "lfp": nap.TsdFrame(T, waves, metadata={"group": [1, 0, 1, 0, 1, 0]}),
        "power": nap.TsdFrame(T, waves**2, columns=np.arange(6) * 10.0),
        "states": nap.TsdFrame(T, shares, columns=["rest", "run", "groom"]),
        "position": nap.TsdFrame(T, np.c_[np.cos(T), np.sin(T)], columns=["x", "y"]),
        "speed": nap.Tsd(T, 20 * abs(np.sin(T))),
        "units": raster(),
        "trials": nap.IntervalSet([0, 1, 2], [0.8, 1.7, 2.9], metadata=trials),
    }


def settled(plain):
    """The same data with settings of every kind."""
    return plain | {
        "lfp": viz.Traces(
            plain["lfp"],
            unit="µV",
            sort_by="group",
            descending=True,
            color_by="group",
            cmap="Set2",
            scale="independent",
        ),
        "power": viz.Image(
            plain["power"], statistic="rms", scale=True, cmap="magma", limits=(0, 2)
        ),
        "states": viz.Areas(plain["states"], color={"run": "tomato"}),
        "position": viz.Path(
            plain["position"],
            "y",
            "x",
            unit="cm",
            trail=1,
            reference=plain["trials"],
            equal_aspect=False,
            follow=True,
            color_by="speed",
        ),
        "speed": viz.Traces(plain["speed"], unit="cm/s", color="gold"),
        "units": viz.Raster(plain["units"], sort_by="depth", scale=True, color_by="region"),
        "trials": viz.Intervals(
            plain["trials"], label_by="choice", separate=True, named=False, color_by="side"
        ),
    }


def called(v, plain):
    """The calls that these settings stand for."""
    v.sort_by("lfp", "group", descending=True)
    v.set_color("lfp", by="group", cmap="Set2")
    v.set_scale("lfp", "independent")
    v.set_heatmap("power", statistic="rms", scale=True)
    v.set_color("power", cmap="magma", limits=(0, 2))
    v.set_color("states", {"run": "tomato"})
    v.set_state_space(
        "position",
        "y",
        "x",
        trail=1,
        reference=plain["trials"],
        equal_aspect=False,
        follow=True,
    )
    v.set_color("position", by="speed")
    v.set_color("speed", "gold")
    v.sort_by("units", "depth", scale=True)
    v.set_color("units", by="region")
    v.group_intervals("trials", "choice", separate=True, named=False)
    v.set_color("trials", by="side")


def pictures_differ(*viewers):
    """The largest difference of a pixel once all have loaded."""
    for v in viewers:
        draw(v)
    one, other = (np.asarray(v.figure.canvas.draw()).astype(int) for v in viewers)
    return abs(one - other).max()


def test_settings_beside_the_data_draw_what_the_calls_draw():
    plain, units = data(), {"lfp": "µV", "position": "cm", "speed": "cm/s"}
    with open_viewer(settled(plain)) as one, open_viewer(plain, units=units) as other:
        called(other, plain)
        assert pictures_differ(one, other) == 0
        assert [t.source for t in one.tracks] == list(plain.values())
        assert not one.code() and len(other.code().splitlines()) == 13


def untouched(v):
    """The figure is as it opened."""


def automatic(v):
    """Take back every setting that an input came with."""
    v.reset_style()
    v.sort_by("lfp", None)
    v.set_heatmap("power")
    v.set_traces("position")
    v.sort_by("units", None)
    v.group_intervals("trials", "side")


def other(v):
    """Choose something else instead, or on top."""
    v.set_scale("lfp", limits=(-2, 3))
    v.set_color("lfp", {2: "red"})
    v.set_traces("power")
    v.set_columns("power", [10, 30])
    v.set_heatmap("states")
    v.set_state_space("position", "x", "y")
    v.set_color("position", "white")
    v.set_color("speed", by="value")
    v.set_color("units", {10: "red"})
    v.set_color("trials", {"stop": "navy"}, by="choice")
    v.set_layout([("position", "power"), "lfp", "units + speed", "states", "trials"])


def unfolded(v):
    """A path as an image of one of its columns, and an image as a path."""
    v.set_traces("position")
    v.set_columns("position", ["y"])
    v.set_heatmap("position", statistic="rms")
    v.sort_by("position", None, descending=True)
    v.set_state_space("power", 0, 20)
    v.set_traces("states")


@pytest.mark.parametrize("change", [untouched, automatic, other, unfolded])
def test_the_code_of_a_look_starts_from_the_settings_of_the_inputs(change):
    given = settled(data())
    with open_viewer(given) as one, open_viewer(given) as twin:
        draw(one)
        change(one)
        text = one.code()
        assert bool(text) == (change is not untouched) and "#" not in text
        exec(text, {"viewer": twin, "session": given, "nap": nap})  # noqa: S102
        assert twin.code() == text
        assert pictures_differ(one, twin) <= 2


def test_a_color_on_top_leaves_a_map_without_a_name_alone():
    mine = {0: "navy", 0.2: "white", 1: "gold"}
    given = {"units": viz.Raster(raster(), color_by="depth", cmap=mine)}
    with open_viewer(given) as v:
        assert not v.code()
        v.set_color("units", {10: "red"})
        assert v.code() == 'viewer.set_color("units", {10: "red"})'
        v.set_color("units")
        assert v.code() == 'viewer.set_color("units")'


def test_the_code_of_a_selection_reaches_the_data():
    given = settled(data())
    with open_viewer(given) as v:
        draw(v)
        v._select(v.views["units"], 2)
        assert v.code(selection=True) == 'session["units"].data[20]'
        v._select(v.views["lfp"], 1)
        found = eval(v.code(selection=True), {"session": given})
        np.testing.assert_array_equal(found.d, given["lfp"].data.d[:, 1])
        v.set_state_space("position", "x", "y", reference=given["position"].data.time_support)
        assert 'reference=session["position"].data.time_support' in v.code()


def test_inputs_share_a_probe_and_what_show_gets_by_name_wins():
    probe, spare = (
        viz.Probe(name, tuple(range(6)), [(0, 20 * i) for i in range(6)]) for name in "AB"
    )
    lfp, units = data()["lfp"], raster(peak_contact=np.arange(6))
    look = {"probe": probe, "color_by": "shank"}
    given = {3: viz.Traces(lfp, unit="µV", **look), "units": viz.Raster(units, **look)}
    with open_viewer(given) as v:
        assert v.views["A"].link.targets == {"3", "units"} and v._units["3"] == "µV"
        assert v.views["units"].follows("rows") == "shank" and not v.code()
    with open_viewer(given, units={3: "mV"}, probes={"units": spare}, layout=["3:image"]) as v:
        assert v._units["3"] == "mV" and v.views["3"].view_type == "Image"
        assert v.views["A"].link.targets == {"3"} and v.views["B"].link.targets == {"units"}


def test_probes_still_have_to_be_a_mapping():
    with pytest.raises(TypeError, match="probes must map"):
        viz.show({"units": raster()}, probes=[])


def test_one_object_can_have_settings_for_two_views():
    frame = data()["position"]
    given = {"path": viz.Path(frame, "x", "y"), "x and y": viz.Traces(frame), "plain": frame}
    with open_viewer(given) as v:
        draw(v)
        assert [p.view_type for p in v.panels] == ["Path", "Traces", "Traces"]
        assert v.views["plain"].primary.data is v.views["x and y"].primary.data


@pytest.mark.parametrize(
    ("kind", "name", "wanted"),
    [
        (viz.Traces, "units", "Tsd or TsdFrame data, not TsGroup"),
        (viz.Image, "speed", "TsdFrame data, not Tsd"),
        (viz.Raster, "speed", "Ts or TsGroup data, not Tsd"),
        (viz.Intervals, "lfp", "IntervalSet data, not TsdFrame"),
    ],
)
def test_data_of_another_type_is_refused_at_once(kind, name, wanted):
    with pytest.raises(TypeError, match=f"viz.{kind.__name__} is for {wanted}"):
        kind(data()[name])


@pytest.mark.parametrize(
    ("name", "wrong", "reason"),
    [
        ("lfp", lambda x: viz.Traces(x, color_by="depth"), "can follow .*, not 'depth'"),
        ("lfp", lambda x: viz.Areas(x), "do not add up to one"),
        ("speed", lambda x: viz.Traces(x, scale="independent"), "several traces"),
        ("position", lambda x: viz.Path(x, "x", "z"), "Unknown column 'z'"),
        ("units", lambda x: viz.Raster(x, scale=True), "no numbers for a scale"),
        ("trials", lambda x: viz.Intervals(x, label_by="reward"), "reward"),
    ],
)
def test_a_wrong_setting_leaves_no_window_behind(monkeypatch, name, wrong, reason):
    closed, close = [], viz.Viewer.close
    monkeypatch.setattr(viz.Viewer, "close", lambda v: (close(v), closed.append(v)))
    plain = data()
    with pytest.raises(ValueError, match=reason):
        viz.show(plain | {name: wrong(plain[name])})
    (viewer,) = closed
    assert viewer.figure.canvas.get_closed()
