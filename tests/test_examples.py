"""The example scripts. One with a recording runs once the recording is in examples/data."""

import hashlib
import re
from importlib import import_module
from pathlib import Path

import av
import numpy as np
import pynapple as nap
import pytest

from examples.recordings.download import fetch
from tests._offscreen import closing_viewer, draw, inspect, inspect_all, menu

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
FOLDERS = EXAMPLES / "basics", EXAMPLES / "recordings"
SCRIPTS = {path.stem: path for folder in FOLDERS for path in sorted(folder.glob("*.py"))}
SCRIPTS.pop("download")
SCRIPTS.pop("tour")  # plays the steps of the others
STEPS = [name for name, path in SCRIPTS.items() if "def steps(" in path.read_text()]

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def example(request, monkeypatch):
    """The module of an example. A test never downloads what the example needs."""
    for folder in FOLDERS:
        monkeypatch.syspath_prepend(folder)
    download = import_module("download")

    def refuse(*_):
        script = SCRIPTS[request.param].relative_to(EXAMPLES.parent)
        pytest.skip(f"Run {script} once to download its recording")

    monkeypatch.setattr(download, "_excerpt", refuse)
    monkeypatch.setattr(download, "fetch", lambda path, source: path.exists() or refuse())
    return import_module(request.param)


# "embed" has no controls, so no inspector either.
@pytest.mark.parametrize("example", sorted(SCRIPTS.keys() - {"embed"}), indirect=True)
def test_every_view_of_an_example_has_an_inspector(example, widgets):
    with closing_viewer(example.demo()) as viewer:
        draw(viewer)
        # A layout hides what it leaves out. An input can also be drawn on top of another.
        shown = {name for name, view in viewer.views.items() if view.visible}
        shown |= {name for panel in viewer.panels if panel.visible for name in panel.layers}
        assert shown == viewer.views.keys()
        inspect_all(viewer, widgets)


@pytest.mark.parametrize("example", STEPS, indirect=True)
def test_the_steps_of_an_example_run_to_the_end(example):
    import fastplotlib as fpl

    take = import_module("tour").take
    with closing_viewer(example.demo()) as viewer:
        draw(viewer)
        steps = example.steps(viewer)
        while code := take(steps):
            fpl.loop._process_tasks()
            if not viewer.playing:
                draw(viewer)
            assert viewer.error is None, code


@pytest.mark.parametrize("example", ["head_direction"], indirect=True)
def test_the_heading_is_decoded_from_spikes_that_the_curves_never_saw(example):
    inputs = example.session()
    posterior, heading = inputs["decoded"].data, inputs["heading"].data
    epochs = nap.load_file(example.recording("Mouse32-140822.nwb"))["epochs"]
    wake = epochs[epochs["lab_epoch"] == "wakeEp"]
    awake = posterior.restrict(wake)
    assert awake.t[0] > wake.start[0] + wake.tot_length() / 2
    decoded = awake.columns.to_numpy()[awake.d.argmax(axis=1)]
    error = decoded - awake.value_from(heading).d  # NaN where the camera lost an LED
    error = abs((error + np.pi) % (2 * np.pi) - np.pi)
    assert np.degrees(np.nanmedian(error)) < 10  # 90 by chance

    # At the time in the docs the head is still, and what its cells tell turns.
    shown = nap.IntervalSet(13300, 13340)
    assert np.degrees(np.ptp(heading.restrict(shown).d)) < 15
    asleep = posterior.restrict(shown)
    assert np.ptp(asleep.columns.to_numpy()[asleep.d.argmax(axis=1)]) > np.pi


@pytest.mark.parametrize("example", ["calcium"], indirect=True)
def test_the_heading_of_a_fly_is_decoded_during_its_movie_and_not_learned_there(example):
    inputs = example.session()
    likeness, heading = inputs["likeness"].data, inputs["heading"].data
    frames = example.fly_25()["frames"]
    assert frames.t[0] <= likeness.t[0] and likeness.t[-1] <= frames.t[-1]
    with av.open(inputs["microscope"].path) as movie:
        assert movie.streams.video[0].frames == len(frames)
    decoded = likeness.columns.to_numpy()[likeness.d.argmax(axis=1)]
    facing = likeness.value_from(heading).d

    def error(shift):
        away = (decoded - np.roll(facing, shift) + np.pi) % (2 * np.pi) - np.pi
        return np.degrees(np.median(abs(away)))

    assert error(0) < 15 and error(len(facing) // 2) > 70


@pytest.mark.parametrize("example", ["running"], indirect=True)
def test_runs_hold_no_jumps_of_the_tracking_and_units_follow_them(example):
    inputs, trunk = example.session(), example.rat_1()["trunk"]
    runs, speed = inputs["runs"].data, inputs["speed"].data
    steps = nap.Tsd(t=trunk.t[1:], d=np.hypot(*np.diff(trunk.d[:, :2], axis=0).T))
    assert steps.max() > 30 and steps.restrict(runs).max() < 3  # cm in 20 ms
    still = speed.threshold(3, "below").time_support

    def following(units):
        odd, even = (example.gain(units, runs[i::2], still) for i in (0, 1))
        return (np.minimum(odd, even) > 2).mean()

    units, length = inputs["units"].data, speed.t[-1] - speed.t[0]
    shifted = {i: nap.Ts(np.sort((units[i].t + 600) % length)) for i in units}
    assert following(units) > 0.9 and following(nap.TsGroup(shifted)) < 0.2


@pytest.mark.parametrize("example", ["reaching"], indirect=True)
def test_the_cortex_tells_a_reach_before_it_begins(example, capsys):
    inputs = example.session()
    assert int(re.search(r"Median error (\d+)°", capsys.readouterr().out)[1]) < 25
    cortex, reaches = inputs["cortex"].data, inputs["reaches"].data
    assert len(cortex.restrict(reaches)) <= len(reaches)  # no more than the first moment
    # The hand has not left yet.
    hand = nap.load_file(example.recording("Jenkins-small.nwb"))["hand_pos"]
    moved = [np.ptp(hand.restrict(plan).d, axis=0).max() for plan in cortex.time_support]
    assert np.median(moved) < 10  # mm, of more than 100


@pytest.mark.parametrize("example", ["ring"], indirect=True)
def test_the_activity_goes_around_one_ring_awake_and_in_rem_sleep(example):
    inputs = example.session()
    activity, heading, units, sleep = (view.data for view in inputs.values())
    wake, rem = inputs["activity"].reference, sleep[sleep["label"] == "REMstate"]
    awake, asleep = activity.restrict(wake), activity.restrict(rem)
    facing = np.degrees(awake.value_from(heading).d)  # NaN where the camera lost an LED

    def learn(part):
        return np.array([awake.d[part & (facing // 10 == i)].mean(axis=0) for i in range(36)])

    def nearest(states, ring):
        away = np.linalg.norm(states[:, None] - ring, axis=2)
        return away.argmin(axis=1), away.min(axis=1)

    first = awake.t < wake.start[0] + wake.tot_length() / 2
    place, _ = nearest(awake.d[~first], learn(first))
    error = abs((10 * place + 5 - facing[~first] + 180) % 360 - 180)
    assert np.nanmedian(error) < 12  # 90 by chance
    ring = learn(np.isfinite(facing))
    close = np.quantile(nearest(awake.d, ring)[1], 0.95)

    # Headings 60° apart or more never meet, though two of them do on the first two axes.
    steps = abs(np.subtract.outer(range(36), range(36)))
    far = np.minimum(steps, 36 - steps) >= 6
    apart = [np.linalg.norm(ring[:, None, :n] - ring[:, :n], axis=2) for n in (2, 3)]
    flat, solid = (between[far].min() / between.max() for between in apart)
    assert flat < 0.05 and solid > 0.1

    # REM sleep is as close to the ring, but not with each axis at a time of its own.
    shifted = np.column_stack([np.roll(axis, 5000 * i) for i, axis in enumerate(asleep.d.T)])
    assert (nearest(asleep.d, ring)[1] < close).mean() > 0.7
    assert (nearest(shifted, ring)[1] < close).mean() < 0.5

    # There each unit fires at the same part of the ring as awake.
    def rates(epochs):
        part = nearest(activity.restrict(epochs).d, ring)[0] // 3
        fired = units.count(0.1).restrict(epochs).d
        return np.array([fired[part == i].mean(axis=0) for i in range(12)]).T

    assert min(np.corrcoef(*unit)[0, 1] for unit in zip(rates(wake), rates(rem))) > 0.9

    # At the time in the docs the head is still, and the activity visits the whole ring.
    shown = nap.IntervalSet(7425, 7525)
    assert np.degrees(np.ptp(heading.restrict(shown).d)) < 15
    place, away = nearest(activity.restrict(shown).d, ring)
    visits = np.bincount(place[away < close] // 3, minlength=12)
    assert visits.min() > 20  # of 0.1 s to each 30°


@pytest.mark.parametrize("example", ["grid_cells"], indirect=True)
def test_grid_cells_tell_more_about_the_place_than_chance(example):
    units = example.session()["units"].data
    bits = units["bits_above_chance"]
    assert (bits > 0).all()
    assert np.argsort(-bits).tolist() == [3, 2, 1, 4, 5, 0]


@pytest.mark.parametrize("example", ["ripples"], indirect=True)
def test_cells_fire_together_in_the_detected_ripples(example):
    inputs = example.session()
    ripples, units, sleep = inputs["ripples"], inputs["units"].data, inputs["sleep"].data
    assert len(ripples) == 72
    others = sleep[sleep["state"] == "NREM"].set_diff(ripples)
    for kind, least in ("pyramidal cell", 5), ("interneuron", 2):
        cells = units[units["cell_type"] == kind]
        inside, outside = (
            sum(map(len, cells.restrict(epochs).values())) / epochs.tot_length()
            for epochs in (ripples, others)
        )
        assert inside / outside > least


@pytest.mark.parametrize("example", ["theta"], indirect=True)
def test_a_running_rat_has_a_theta_rhythm_that_interneurons_follow(example):
    inputs = example.session()
    running = inputs["spectrogram"].data.restrict(inputs["laps"].data)
    assert 8 <= running.columns[running.d.mean(axis=0).argmax()] <= 10
    units = inputs["units"].data
    assert set(units["cell_type"]) == {"interneuron"}
    assert np.median(units["phase_locking"]) > 0.25


@pytest.mark.parametrize("example", ["decision_task"], indirect=True)
def test_spikes_tell_of_turns_and_licks_in_minutes_that_were_not_learned_from(example):
    inputs = example.session()
    for name in "turning", "licking":
        truth, decoded = inputs[name].data, inputs[f"{name} decoded"].data
        later = truth.t > example.LEARN.end[0]
        assert np.corrcoef(truth.d[later], decoded.d[later])[0, 1] > 0.75


@pytest.mark.parametrize("example", ["neuropixels"], indirect=True)
def test_theta_is_strong_only_where_the_atlas_has_the_hippocampus(example):
    lfp = example.session()["LFP"].data
    assert len(lfp.columns) == 383  # without the reference of the chip
    strong = lfp["strength"] > lfp["strength"].max() / 2
    assert set(lfp["region"][strong]) == {"CA1", "DG"}


@pytest.mark.parametrize("example", ["pose_video"], indirect=True)
def test_the_pose_keeps_its_graphics_and_leaves_out_unlikely_parts(example, widgets):
    with closing_viewer(example.demo()) as viewer:
        draw(viewer)
        traces, camera = viewer.views["pose"], viewer.cameras["video"]
        assert traces.scale.independent and len(traces.labels) == 8
        # An offset coordinate should use most of its row once it is fitted to the window.
        viewer.refit("pose")
        draw(viewer)
        count = traces.graphic.data.buffer.draw_range[1]
        y = traces.graphic.data.value[:count, 1].reshape(len(traces.labels), -1)
        snout = y[list(traces.labels).index("snout_y")]
        assert 0.85 < np.nanmax(snout) - np.nanmin(snout) < 1

        original, points, lines = camera.graphic, camera.points, camera.connections
        assert viewer.frame_indices == {"video": 1230}
        assert points.visible and lines.visible
        assert points.data.buffer.draw_range == (0, 4)
        assert lines.data.buffer.draw_range == (0, 12)
        inspect(viewer, widgets, "video")
        menu(viewer, widgets, "points")
        assert not points.visible and lines.visible
        menu(viewer, widgets, "links", "points")
        assert points.visible and not lines.visible

        viewer.seek(5)
        draw(viewer)
        assert viewer.frame_indices == {"video": 150}
        assert camera.graphic is original
        assert points is camera.points and lines is camera.connections
        assert points.visible and not lines.visible
        # The traces go up where the image goes down. The tail base is unlikely here.
        expected = traces.track.source.d[150].reshape(4, 2).copy()
        expected[:, 1] = 480 - expected[:, 1]
        assert np.isnan(expected[3]).all() and points.data.buffer.draw_range == (0, 3)
        np.testing.assert_allclose(points.data.value[:3, :2], expected[:3])
        np.testing.assert_allclose(expected[0], [620.18787, 84.67725])  # from the table
        menu(viewer, widgets, "links")
        assert lines.visible and lines.data.buffer.draw_range == (0, 6)
        np.testing.assert_allclose(lines.data.value[:2, :2], expected[[0, 1]])


def test_a_recording_arrives_once_and_is_checked(tmp_path):
    original, path = tmp_path / "original", tmp_path / "data" / "copy"
    original.write_bytes(bytes(range(256)) * 100)
    content = original.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    source = {"url": original.as_uri(), "bytes": len(content), "sha256": digest}
    path.parent.mkdir()
    path.with_name("copy.part").write_bytes(content[:1000])  # of an interrupted transfer
    fetch(path, source)
    assert path.read_bytes() == content and [*path.parent.iterdir()] == [path]
    original.unlink()
    fetch(path, source)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        fetch(path, source)
    assert path.read_bytes() == b"changed"


@pytest.mark.parametrize("example", ["sleep_scoring"], indirect=True)
def test_sleep_states_have_no_gaps_and_theta_stands_out_in_rem(example):
    inputs = example.session()
    states = inputs["states"].data
    assert len(states) == 10 and np.all(np.diff(states.values.ravel())[1::2] < 1e-5)
    ratio = inputs["theta / slow"]
    rem, nrem = (ratio.restrict(states[states["state"] == q]).d for q in ("REM", "NREM"))
    assert np.median(rem) > 1.5 * np.median(nrem)
    with closing_viewer(example.demo()) as viewer:
        draw(viewer)
        assert viewer.editing == "states"
        assert viewer.views["states"].track.groups.names == tuple(example.STATES)
        viewer.paint_interval("states", 17725, 17732.5, "REM")
        assert viewer.data("states").values[2] == pytest.approx([17725, 17746.5], abs=1e-3)
