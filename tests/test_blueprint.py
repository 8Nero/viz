"""Sessions of a NeuroBlueprint project: names, clocks and what is left out."""

import json
import shutil
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pynapple as nap
import pytest

import viz
from tests._offscreen import draw, open_viewer
from viz import cli
from viz.data.blueprint import read_probe
from viz.project import tree as folder_tree

T = np.arange(0, 3, 0.01)
RATE, CHANNELS = 100.0, 6
SPEED = nap.Tsd(T, np.sin(T))
# Two shanks of three contacts. The file has them in the order of the channels.
IDS = ["b2", "a1", "a3", "b1", "a2", "b3"]
SHANKS = ["10", "2", "2", "10", "2", "10"]
XY = [[250, 20], [0, 0], [0, 40], [250, 0], [0, 20], [250, 40]]
FROM_THE_TOP = ["a3", "a2", "a1", "b3", "b2", "b1"]


@pytest.fixture
def project(tmp_path):
    """An empty project with one session in each tree. The names differ in what follows."""
    root = tmp_path / "project"
    for tree in ("rawdata", "derivatives"):
        for kind in ("behav", "ephys"):
            (root / tree / "sub-007" / "ses-02_date-20261015" / kind).mkdir(parents=True)
    return root


def file(project, name, tree="derivatives", ses="ses-02_date-20261015"):
    return project / tree / "sub-007" / ses / name


def units(**metadata):
    trains = {i: nap.Ts(np.arange(i, 30) / 10) for i in (3, 5, 8)}
    return nap.TsGroup(trains, time_support=nap.IntervalSet(0, 3), metadata=metadata)


def save_nwb(path, **times):
    """An NWB file with one series for each name, at these times."""
    from pynwb import NWBHDF5IO, NWBFile, TimeSeries

    start = datetime(2026, 10, 15, tzinfo=timezone.utc)
    nwb = NWBFile(session_description="test", identifier="7", session_start_time=start)
    for name, t in times.items():
        series = TimeSeries(name=name, data=np.arange(300.0), unit="cm", timestamps=t)
        nwb.add_acquisition(series)
    with NWBHDF5IO(path, "w") as stream:
        stream.write(nwb)


def geometry(**changes):
    probe = {
        "si_units": "um",
        "contact_positions": XY,
        "contact_ids": IDS,
        "shank_ids": SHANKS,
        "device_channel_indices": list(range(CHANNELS)),
    }
    return {"probes": [probe | changes]}


def join(project, folder="joined/ProbeA", **columns):
    """A recording of sessions 1 and 2 on a clock that runs 1% slower than that of the ADC."""
    path = project / "derivatives" / "sub-007" / folder
    path.mkdir(parents=True)
    samples = np.arange(1000 * CHANNELS, dtype="int16").reshape(-1, CHANNELS)
    samples.tofile(path / "eeg.dat")
    (path / "probe.json").write_text(json.dumps(geometry()))
    pulses = np.arange(1, 9.0)
    np.save(path / "sync_map.npy", np.column_stack((pulses, 1.01 * pulses)))
    table = {"ses": ["01", "02"], "start": [0, 400], "stop": [400, 1000]}
    table |= {"rate": RATE, "offset": [6.5, -4.0]} | columns
    pd.DataFrame(table).to_csv(path / "sessions.csv", index=False)
    return path, samples


def load(project):
    """A session that must be complete."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return viz.load_session(project, 7, 2)


def load_part(project):
    """A session with something left out, and what the warning says."""
    with pytest.warns(UserWarning, match="sub-007 ses-02") as caught:
        session = viz.load_session(project, 7, 2)
    return session, "\n".join(str(warning.message) for warning in caught)


def test_files_are_named_after_what_they_hold(project):
    for name in (
        "behav/sub-007_ses-02_data-speed.npz",
        "behav/sub-007_ses-02_date-20261015_task-maze_run-01_data-speed.npz",
        "behav/head_direction.npz",
        "ephys/sub-007_ses-02.npz",
        "ephys/._sub-007_ses-02_data-hidden.npz",
    ):
        SPEED.save(file(project, name))
    file(project, "ephys/notes.csv").write_text("not for viz")
    assert set(load(project)) == {"speed", "task-maze_run-01_speed", "head_direction", "ephys"}


def test_derivatives_take_the_place_of_raw_data(project):
    SPEED.save(file(project, "behav/data-speed.npz", tree="rawdata"))
    SPEED.save(file(project, "behav/data-raw.npz", tree="rawdata"))
    (2 * SPEED).save(file(project, "behav/data-speed.npz"))
    session = load(project)
    assert set(session) == {"speed", "raw"}
    np.testing.assert_array_equal(session["speed"].d, 2 * SPEED.d)


def test_the_same_name_in_two_folders_gets_the_folder_in_front(project):
    SPEED.save(file(project, "behav/data-events.npz"))
    nap.Ts(T).save(file(project, "ephys/data-events.npz"))
    session = load(project)
    assert {name: type(item) for name, item in session.items()} == {
        "behav/events": nap.Tsd,
        "ephys/events": nap.Ts,
    }
    SPEED.save(file(project, "ephys/events.npz"))
    with pytest.raises(ValueError, match="ephys/events: .*data-events.npz.*events.npz"):
        viz.load_session(project, 7, 2)


@pytest.mark.parametrize("raw", [{"ephys": 2}, {"behav": 3, "ephys": 2}])
def test_derivatives_replace_only_the_same_folder(project, raw):
    for folder, value in raw.items():
        nap.Tsd(T, 0 * T + value).save(file(project, f"{folder}/data-events.npz", "rawdata"))
    nap.Tsd(T, 0 * T + 4).save(file(project, "behav/data-events.npz"))
    session = load(project)
    assert {k: v.d[0] for k, v in session.items()} == {"behav/events": 4, "ephys/events": 2}


@pytest.mark.parametrize("raw, processed", [("ses-3", "ses-03"), ("ses-03", "ses-3")])
def test_derivatives_count_however_the_number_is_written(project, raw, processed):
    for tree, ses, value in ("rawdata", raw, 1), ("derivatives", processed, 2):
        file(project, "behav", tree, ses).mkdir(parents=True)
        nap.Tsd(T, 0 * T + value).save(file(project, "behav/data-speed.npz", tree, ses))
    subject = viz.load_subject(project, 7)
    assert len(subject) == 2  # with session 2 of the fixture
    assert subject[3]["speed"].d[0] == viz.load_session(project, 7, 3)["speed"].d[0] == 2


def test_a_subject_stays_in_its_project_after_a_change_of_directory(
    project, tmp_path, monkeypatch
):
    SPEED.save(file(project, "behav/data-speed.npz"))
    other = tmp_path / "other"
    shutil.copytree(project, other)
    (2 * SPEED).save(file(other, "behav/data-speed.npz"))
    monkeypatch.chdir(project)
    subject = viz.load_subject(".", 7)
    monkeypatch.chdir(other)
    np.testing.assert_array_equal(subject[2]["speed"].d, SPEED.d)


@pytest.mark.parametrize("sub", [7, "7", "007", "sub-007"])
@pytest.mark.parametrize("ses", [2, "02", "ses-02", "ses-02_date-20261015"])
def test_a_number_or_text_finds_the_folder(project, sub, ses):
    SPEED.save(file(project, "behav/data-speed.npz"))
    assert set(viz.load_session(project, sub, ses)) == {"speed"}


def test_a_dash_belongs_to_the_value_of_a_folder(project):
    for value in ("15", "2026-10-15", "pre-1"):
        path = file(project, "behav/data-speed.npz", ses=f"ses-{value}")
        path.parent.mkdir(parents=True)
        nap.Tsd(T, 0 * T + len(value)).save(path)
    for wanted in (15, "2026-10-15", "ses-2026-10-15", "pre-1", "ses-pre-1"):
        value = str(wanted).removeprefix("ses-")
        assert viz.load_session(project, 7, wanted)["speed"].d[0] == len(value)
    subject = viz.load_subject(project, 7)
    assert -15 not in subject and "pre-2" not in subject
    assert set(dict(subject)) == {"02", "15", "2026-10-15", "pre-1"}
    with pytest.raises(FileNotFoundError, match="No ses -15"):
        viz.load_session(project, 7, -15)


def test_a_wrong_folder_says_which_there_are(project, tmp_path):
    with pytest.raises(FileNotFoundError, match="No sub 8 .*Found: sub-007"):
        viz.load_session(project, 8, 2)
    with pytest.raises(FileNotFoundError, match="No ses 20 .*Found: ses-02"):
        viz.load_session(project, 7, 20)
    with pytest.raises(FileNotFoundError, match="no rawdata or derivatives"):
        viz.load_session(tmp_path, 7, 2)
    file(project, "behav", ses="ses-2").mkdir(parents=True)
    with pytest.raises(ValueError, match="needs one folder.*ses-02_date-20261015 and ses-2"):
        viz.load_session(project, 7, 2)


def test_what_cannot_be_drawn_is_left_out_and_told(project):
    SPEED.save(file(project, "behav/data-speed.npz"))
    nap.TsdTensor(T, np.zeros((len(T), 2, 2))).save(file(project, "behav/data-stack.npz"))
    nap.Tsd(T, np.exp(1j * T)).save(file(project, "behav/data-phase.npz"))
    np.savez(file(project, "behav/data-table.npz"), counts=np.arange(3))
    file(project, "behav/data-broken.npz").write_bytes(b"nothing")
    file(project, "ephys/data-broken.nwb").write_bytes(b"nothing")
    session, told = load_part(project)
    assert set(session) == {"speed"}
    for name in ("stack", "phase", "table", "broken.npz", "broken.nwb"):
        assert name in told
    assert "arrays, not a Pynapple object" in told and "np.abs" in told
    assert "allow_pickle" not in told  # it would not help


def test_a_link_to_a_file_that_is_not_here_is_told(project):
    SPEED.save(file(project, "behav/data-speed.npz"))
    for name in ("camera-top.mp4", "data-licks.npz", "sub-007.nwb", "notes.csv"):
        file(project, f"behav/{name}").symlink_to("/nowhere")
    session, told = load_part(project)
    assert set(session) == {"speed"}
    assert told.count("It is a link to a file that is not here") == 3  # all but the notes


def test_a_raw_file_that_fails_is_not_missed_if_derivatives_has_it(project):
    file(project, "behav/data-speed.npz", tree="rawdata").symlink_to("/nowhere")
    SPEED.save(file(project, "behav/data-speed.npz"))
    assert set(load(project)) == {"speed"}


def test_files_with_pickled_text_need_to_be_saved_again(project):
    arrays = {"t": T, "d": np.zeros((len(T), 1)), "start": [0], "end": [3]}
    names = {"columns": np.array(["x"], dtype=object), "type": np.array(["TsdFrame"])}
    path = file(project, "behav/data-old.npz")
    np.savez(path, **arrays, **names)
    session, told = load_part(project)
    assert not session and "nap.load_file(path, allow_pickle=True).save(path)" in told
    nap.load_file(path, allow_pickle=True).save(path)  # what the warning says
    assert list(load(project)["old"].columns) == ["x"]


def test_an_nwb_file_gives_each_of_its_objects(project):
    save_nwb(file(project, "behav/sub-007_ses-02.nwb"), speed=T, heading=T)
    session = load(project)
    assert set(session) == {"speed", "heading"}
    # The file stays open for as long as something reads from it.
    np.testing.assert_array_equal(session["speed"].get(1, 1.02).d, [100, 101, 102])


@pytest.mark.filterwarnings("ignore")  # Pynapple tells about such a time too
def test_a_missing_time_leaves_out_only_its_own_object(project):
    times = np.where(np.arange(len(T)) == 7, np.nan, T)
    save_nwb(file(project, "behav/sub-007_ses-02.nwb"), pupil=times, heading=T)
    session, told = load_part(project)
    assert set(session) == {"heading"} and "pupil has a time that is NaN" in told


def test_a_movie_takes_its_times_and_its_pose(project):
    movie = file(project, "behav/sub-007_ses-02_camera-top.mp4", tree="rawdata")
    movie.touch()
    session, told = load_part(project)
    assert not session and "sub-007_ses-02_camera-top_data-times.npz" in told

    frames = nap.Ts(T + 0.004)
    frames.save(file(project, "behav/sub-007_ses-02_camera-top_data-times.npz"))
    session = load(project)
    assert set(session) == {"camera-top"}
    assert session["camera-top"].path == movie and session["camera-top"].pose is None
    np.testing.assert_array_equal(session["camera-top"].t, frames.t)

    pose = nap.TsdFrame(frames.t, np.zeros((len(T), 2)), columns=["nose_x", "nose_y"])
    pose.save(file(project, "behav/sub-007_ses-02_camera-top_data-poses.npz"))
    session = load(project)
    assert set(session) == {"camera-top"} and session["camera-top"].parts == ("nose",)

    late = nap.TsdFrame(frames.t + 1, pose.d, columns=pose.columns)
    late.save(file(project, "behav/sub-007_ses-02_camera-top_data-poses.npz"))
    session, told = load_part(project)
    assert set(session) == {"camera-top_times", "camera-top_poses"}
    assert "matching timestamps" in told


def test_a_movie_prefers_the_times_beside_it(project):
    movie = file(project, "behav/camera-top.mp4", tree="rawdata")
    movie.touch()
    nap.Ts([0, 1, 2]).save(file(project, "behav/camera-top_data-times.npz", tree="rawdata"))
    nap.Ts([5, 6, 7]).save(file(project, "ephys/camera-top_data-times.npz"))
    session = load(project)
    assert set(session) == {"camera-top", "ephys/camera-top_times"}
    assert session["camera-top"].t.tolist() == [0, 1, 2]


def test_a_movie_named_by_its_session_alone_finds_its_times(project):
    file(project, "behav/sub-007_ses-02.mp4", tree="rawdata").touch()
    nap.Ts([5, 6]).save(file(project, "ephys/sub-007_ses-02_data-times.npz"))
    session, told = load_part(project)
    assert set(session) == {"times"} and "sub-007_ses-02_data-times.npz" in told
    nap.Ts([0, 1, 2]).save(file(project, "behav/sub-007_ses-02_data-times.npz"))
    session = load(project)
    assert set(session) == {"behav", "ephys/times"}  # the other ones belong to no movie
    assert session["behav"].t.tolist() == [0, 1, 2]


def test_copies_of_a_movie_share_the_only_times(project):
    for folder in ("behav", "ephys"):
        file(project, f"{folder}/camera-top.mp4").touch()
    nap.Ts([0, 1, 2]).save(file(project, "behav/camera-top_data-times.npz"))
    session = load(project)
    assert set(session) == {"behav/camera-top", "ephys/camera-top"}
    assert all(movie.t.tolist() == [0, 1, 2] for movie in session.values())


def test_two_movies_of_one_name_keep_their_own_times_and_pose(project):
    for folder, start in ("behav", 0), ("ephys", 10):
        file(project, f"{folder}/camera-top.mp4").touch()
        times = nap.Ts(start + np.arange(3.0))
        times.save(file(project, f"{folder}/camera-top_data-times.npz"))
    pose = nap.TsdFrame(times.t, np.zeros((3, 2)), columns=["nose_x", "nose_y"])
    pose.save(file(project, "ephys/camera-top_data-poses.npz"))
    movies = {name: (movie.t[0], movie.parts) for name, movie in load(project).items()}
    assert movies == {"behav/camera-top": (0, ()), "ephys/camera-top": (10, ("nose",))}


def test_a_joined_lfp_is_cut_and_put_on_the_clock_of_the_session(project):
    path, samples = join(project)
    lfp = load(project)["probe-A_lfp"]
    assert isinstance(lfp, viz.Image) and lfp.unit == "counts"
    np.testing.assert_array_equal(lfp.data.d, samples[400:])
    # Beyond the last pulse, at 8 s, the clock goes on at the same rate.
    np.testing.assert_allclose(lfp.data.t, 1.01 * np.arange(400, 1000) / RATE - 4, atol=1e-9)
    assert isinstance(lfp.data.d, np.memmap)  # nothing is read before it is shown
    assert list(lfp.data.metadata["contact_id"]) == IDS

    other = viz.load_subject(project, 7)
    assert list(other) == ["02"]  # a session needs a folder of its own
    file(project, "ephys", ses="ses-01").mkdir(parents=True)
    first = viz.load_session(project, 7, 1)["probe-A_lfp"].data
    np.testing.assert_array_equal(first.d, samples[:400])
    np.testing.assert_allclose(first.t[[0, -1]], [6.5, 6.5 + 1.01 * 3.99])


def test_a_recording_without_the_session_adds_nothing(project):
    join(project, ses=["01", "03"])
    assert load(project) == {}


@pytest.mark.parametrize(
    "columns, reason",
    [
        ({"stop": [400, 1001]}, "samples 400 to 1001, but it has 1000"),
        ({"ses": ["02", "2"]}, "2 rows for session 02"),
        ({"rate": [None, None]}, "increasing times"),
    ],
)
def test_a_wrong_table_of_sessions_leaves_out_the_lfp(project, columns, reason):
    join(project, **columns)
    SPEED.save(file(project, "behav/data-speed.npz"))
    session, told = load_part(project)
    assert set(session) == {"speed"}
    assert "joined/ProbeA/eeg.dat: " in told and reason in told


def test_an_lfp_says_what_it_needs(project):
    path, samples = join(project)
    samples.ravel()[:-1].tofile(path / "eeg.dat")
    assert "does not divide into the 6 channels" in load_part(project)[1]
    (path / "probe.json").unlink()
    (path / "sessions.csv").unlink()
    assert "needs probe.json and sessions.csv" in load_part(project)[1]


@pytest.mark.parametrize("name", ["probe.json", "sessions.csv", "sync_map.npy"])
@pytest.mark.parametrize("content", [b"", b"[]", b"\x93NUMPY"])
def test_a_damaged_recording_leaves_out_only_its_lfp(project, name, content):
    path, _ = join(project)
    (path / name).write_bytes(content)
    SPEED.save(file(project, "behav/data-speed.npz"))
    session, told = load_part(project)
    assert set(session) == {"speed"} and "joined/ProbeA/eeg.dat: " in told


def test_two_recordings_of_a_probe_with_the_same_session_are_told(project):
    join(project)
    join(project, "again/ProbeA")
    session, told = load_part(project)
    assert set(session) == {"probe-A_lfp"} and "Another recording of probe-A" in told


def test_contacts_follow_the_shanks_from_the_top(tmp_path):
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(geometry()))
    probe, contacts = read_probe(path, "probe-A")
    assert list(probe.contact_ids) == FROM_THE_TOP and contacts == IDS
    assert probe.shank_ids == ("2",) * 3 + ("10",) * 3
    assert probe.positions[0] == (0, 40)

    # Contacts need not be in the order of the channels, and may have no names.
    channels = [5, 4, 3, 2, 1, 0]
    path.write_text(json.dumps(geometry(device_channel_indices=channels)))
    assert read_probe(path, "probe-A")[1] == IDS[::-1]
    blank = {"contact_ids": [""] * 6, "shank_ids": [""] * 6}
    path.write_text(json.dumps(geometry(device_channel_indices=channels, **blank)))
    probe, contacts = read_probe(path, "probe-A")
    assert contacts == list("012345") and set(probe.shank_ids) == {0}

    for wrong in ({"device_channel_indices": [0] * 6}, {"si_units": "mm"}):
        path.write_text(json.dumps(geometry(**wrong)))
        with pytest.raises(ValueError):
            read_probe(path, "probe-A")


def test_units_link_to_the_probe_of_their_channel(project):
    join(project)
    save = units(nearest_channel=[2, 0, 5]).save
    save(file(project, "ephys/data-units.npz"))  # there is only one probe
    save(file(project, "ephys/probe-A_data-units.npz"))
    save(file(project, "ephys/probe-B_data-units.npz"))  # not this one
    units(depth=[1, 2, 3]).save(file(project, "ephys/data-plain.npz"))
    session = load(project)
    probe = session["probe-A_lfp"].probe
    for name in ("units", "probe-A_units"):
        assert session[name].probe is probe
        assert list(session[name].data.metadata["peak_contact"]) == ["a3", "b2", "b3"]
        assert list(session[name].data.index) == [3, 5, 8]
    assert isinstance(session["probe-B_units"], nap.TsGroup)
    assert isinstance(session["plain"], nap.TsGroup)

    units(nearest_channel=[2, 0, 6]).save(file(project, "ephys/data-units.npz"))
    session, told = load_part(project)
    assert isinstance(session["units"], nap.TsGroup)
    assert "from units to probe-A: nearest_channel" in told


@pytest.mark.parametrize("shank", [["2", "10", "10"], [2, 10, 10], [2.0, 10.0, 10.0]])
def test_units_link_whatever_the_type_of_their_shank(project, shank):
    join(project)
    save = units(nearest_channel=[2, 0, 5], shank=shank).save
    save(file(project, "ephys/data-units.npz"))
    session = load(project)
    assert session["units"].probe is session["probe-A_lfp"].probe


@pytest.mark.parametrize("contact", [["2", "0", "5"], [2, 0, 5], [2.0, 0.0, 5.0]])
def test_units_link_whatever_the_type_of_their_contact(project, contact):
    path, _ = join(project)
    numbered = geometry()
    numbered["probes"][0]["contact_ids"] = list("012345")
    (path / "probe.json").write_text(json.dumps(numbered))
    units(peak_contact=contact).save(file(project, "ephys/data-units.npz"))
    session = load(project)
    assert list(session["units"].data.metadata["peak_contact"]) == ["2", "0", "5"]


def test_a_contact_is_found_by_its_exact_text_before_its_number(project):
    path, _ = join(project)
    ids = ["1", "1.0", "2", "3", "4", "5"]
    (path / "probe.json").write_text(json.dumps(geometry(contact_ids=ids)))
    units(nearest_channel=[1, 0, 5]).save(file(project, "ephys/data-units.npz"))
    session = load(project)
    assert list(session["units"].data.metadata["peak_contact"]) == ["1.0", "1", "5"]


def test_units_on_another_shank_than_their_contact_do_not_link(project):
    join(project)
    save = units(nearest_channel=[2, 0, 5], shank=[2, 10, 3]).save
    save(file(project, "ephys/data-units.npz"))
    session, told = load_part(project)
    assert isinstance(session["units"], nap.TsGroup) and "shank metadata disagrees" in told


def test_units_called_like_their_probe_get_the_folder_in_front(project):
    join(project)
    save = units(nearest_channel=[2, 0, 5]).save
    save(file(project, "ephys/sub-007_ses-02_probe-A.npz"))
    session = load(project)
    assert set(session) == {"ephys/probe-A", "probe-A_lfp"}
    assert session["ephys/probe-A"].probe is session["probe-A_lfp"].probe


def test_a_subject_reads_a_session_when_asked(project, monkeypatch):
    file(project, "behav", ses="ses-10").mkdir(parents=True)
    SPEED.save(file(project, "behav/data-speed.npz"))
    read = []
    original = viz.data.blueprint.load_session
    monkeypatch.setattr(
        viz.data.blueprint,
        "load_session",
        lambda *a, **k: read.append(a[2]) or original(*a, **k),
    )
    subject = viz.load_subject(project, 7)
    assert list(subject) == ["02", "10"] and len(subject) == 2
    assert 2 in subject and "ses-10" in subject and 3 not in subject
    assert repr(subject) == "<sub-007 with sessions 02, 10>" and not read
    assert subject[2] is subject["02"] and set(subject[2]) == {"speed"}
    assert read == ["02"]
    with pytest.raises(KeyError):
        subject[3]


def notes(project):
    """What the printed tree says after each name that it has a word for."""
    lines = folder_tree(project, 7).splitlines()
    parts = [line.split("── ")[-1].split("  ", 1) for line in lines[1:]]
    return {part[0]: part[1] for part in parts if len(part) == 2}


def test_a_subject_prints_as_a_tree(project):
    folder = file(project, "behav")
    SPEED.save(folder / "sub-007_ses-02_data-speed.npz")
    for i in range(11):
        (file(project, "ephys") / f"{i}.npy").touch()
    (file(project, "ephys") / "phy" / "deep").mkdir(parents=True)
    shutil.rmtree(project / "rawdata")
    assert folder_tree(project, 7).splitlines() == [
        str(project),
        "└── derivatives/sub-007/",
        "    └── ses-02_date-20261015/",
        "        ├── behav/",
        "        │   └── sub-007_ses-02_data-speed.npz  → speed",
        "        └── ephys/",
        "            ├── phy/",
        "            └── (11 other files)",
    ]


def test_the_names_in_a_tree_are_those_of_the_session(project):
    SPEED.save(file(project, "behav/data-speed.npz", tree="rawdata"))
    for name in ("behav/data-speed", "behav/data-events", "ephys/data-events", "ephys/probe-A"):
        SPEED.save(file(project, f"{name}.npz"))
    join(project)
    text = folder_tree(project, 7)
    names = {
        line.split("→ ")[1].split(" in the ")[0] for line in text.splitlines() if "→" in line
    }
    assert names == set(load(project))
    assert text.count("(replaced by the one in derivatives)") == 1


def test_a_tree_tells_what_is_not_read(project):
    path, _ = join(project)
    (path / "probe.json").unlink()
    SPEED.save(file(project, "loose.npz"))
    for name in ("top.mp4", "side.mp4"):
        file(project, f"behav/{name}", tree="rawdata").touch()
    nap.Ts(T).save(file(project, "behav/top_data-times.npz"))
    file(project, "behav/gone.npz").symlink_to(project / "nowhere.npz")
    assert notes(project) == {
        "ProbeA/": "(needs probe.json)",
        "loose.npz": "(not read: it is in no folder of the session, such as behav)",
        "top.mp4": "→ top",
        "top_data-times.npz": "→ times of top",
        "side.mp4": "(needs its frame times in side_data-times.npz)",
        "gone.npz": "(a link to a file that is not here)",
    }


def test_a_tree_shows_two_folders_of_one_session(project):
    file(project, "behav", ses="ses-2").mkdir(parents=True)
    several = "(one of several folders for this session)"
    assert notes(project) == {"ses-02_date-20261015/": several, "ses-2/": several}


def test_a_session_opens_with_its_rows_from_the_top_of_the_probe(project, offscreen):
    join(project)
    save = units(nearest_channel=[0, 1, 2]).save
    save(file(project, "ephys/sub-007_ses-02_probe-A_data-units.npz"))
    session = load(project)
    with open_viewer(session, center=2, span=2) as v:
        draw(v)
        assert set(v.views) == {"probe-A_units", "probe-A_lfp", "probe-A"}
        lfp, raster = v.views["probe-A_lfp"], v.views["probe-A_units"]
        assert [IDS[i] for i in lfp.order] == FROM_THE_TOP
        assert [raster.track.labels[i] for i in raster.order] == [8, 5, 3]

    # Other settings keep the probe.
    session["probe-A_lfp"] = viz.Traces(session["probe-A_lfp"], sort_by="contact_id")
    session["probe-A_units"] = viz.Raster(session["probe-A_units"], color="gold")
    assert session["probe-A_lfp"].unit == "counts"
    with open_viewer(session, center=2, span=2) as v:
        draw(v)
        assert "probe-A" in v.views


@pytest.fixture
def shown(monkeypatch, project):
    """What the command opens, from a folder inside of the project."""
    shown = []
    monkeypatch.setattr(cli, "show", lambda session, **window: shown.append((session, window)))
    monkeypatch.setattr(cli, "run", lambda: shown.append("run"))
    monkeypatch.chdir(file(project, "ephys"))
    return shown


def test_the_command_lists_subjects_and_sessions(project, shown, capsys):
    file(project, "behav", ses="ses-10").mkdir(parents=True)
    cli.main([])
    assert capsys.readouterr().out == "sub-007\n"
    cli.main(["7"])
    out = capsys.readouterr().out
    assert out == f"{folder_tree(project, 7)}\n"
    assert out.index("ses-02_date-20261015/") < out.index("ses-10/")
    assert not shown


def test_the_command_opens_a_session(project, shown, capsys):
    SPEED.save(file(project, "behav/data-speed.npz"))
    nap.Ts(T).save(file(project, "behav/data-licks.npz"))
    np.savez(file(project, "behav/data-table.npz"), counts=np.arange(3))
    assert cli.main(["7", "2"]) is None  # else a console script would exit with an error
    (session, window), ran = shown
    assert set(session) == {"speed", "licks"} and window == {} and ran == "run"
    assert capsys.readouterr().err.startswith("viz: sub-007 ses-02_date-20261015 is shown")

    shown.clear()
    cli.main(["7", "2", "--window", "1", "2", "--only", "speed", "--project", str(project)])
    (session, window), _ = shown
    assert set(session) == {"speed"} and window == {"center": 1.5, "span": 1}


@pytest.mark.parametrize(
    "words, reason",
    [
        (["7", "3"], "Found: ses-02"),
        (["7", "2", "--only", "lfp"], "There is no lfp. The session has: speed"),
        (["7", "2", "--without", "lfp"], "There is no lfp. The session has: speed"),
        (["7", "2", "--without", "*"], "Nothing is left to show. The session has: speed"),
        (["7", "--list"], "--list needs a subject and a session"),
        (["7", "2", "--window", "2", "1"], "a start before its stop"),
    ],
)
def test_the_command_explains_a_mistake(project, shown, capsys, words, reason):
    SPEED.save(file(project, "behav/data-speed.npz"))
    with pytest.raises(SystemExit) as stop:
        cli.main(words)
    assert reason in f"{stop.value} {capsys.readouterr().err}" and not shown


@pytest.mark.parametrize(
    "words, names",
    [
        (["--only", "*s"], {"licks", "a_units"}),
        (["--only", "*s", "speed", "--without", "a_*"], {"licks", "speed"}),
        (["--without", "speed"], {"licks", "a_units"}),
    ],
)
def test_the_command_chooses_by_name_or_pattern(project, shown, words, names):
    SPEED.save(file(project, "behav/data-speed.npz"))
    nap.Ts(T).save(file(project, "behav/data-licks.npz"))
    units().save(file(project, "ephys/a_data-units.npz"))
    cli.main(["7", "2", *words])
    assert set(shown[0][0]) == names


def test_the_command_lists_what_a_session_has(project, shown, capsys):
    SPEED.save(file(project, "behav/data-speed.npz"))
    units(nearest_channel=[0, 1, 2]).save(file(project, "ephys/data-units.npz"))
    join(project)
    file(project, "behav/top.mp4").touch()
    nap.Ts(T).save(file(project, "behav/top_data-times.npz"))
    cli.main(["7", "2", "--list"])
    rows = {line.split()[0]: line.split()[1:] for line in capsys.readouterr().out.splitlines()}
    assert rows["speed"] == ["Tsd", "0.00", "to", "2.99", "s"]
    assert rows["units"] == ["TsGroup", "0.00", "to", "3.00", "s"]
    assert rows["top"] == ["Video", "0.00", "to", "2.99", "s"]
    assert rows["probe-A_lfp"][0] == "TsdFrame" and not shown


def test_the_command_finds_the_project_of_the_environment(
    project, shown, capsys, monkeypatch, tmp_path
):
    monkeypatch.setenv("VIZ_PROJECT", str(project))
    monkeypatch.chdir(tmp_path)
    cli.main([])
    assert capsys.readouterr().out == "sub-007\n"


def test_the_command_explains_what_the_window_refuses(project, monkeypatch):
    SPEED.save(file(project, "behav/data-speed.npz"))
    monkeypatch.chdir(project)
    with pytest.raises(SystemExit, match="viz: Span must be positive and finite"):
        cli.main(["7", "2", "--window", "0", "inf"])


def test_the_command_tells_only_what_concerns_the_user(project, shown, capsys, monkeypatch):
    def load(*args, **options):
        for kind in (UserWarning, DeprecationWarning, UserWarning):
            warnings.warn(f"A {kind.__name__}", kind, stacklevel=2)
        return {"speed": SPEED}

    monkeypatch.setattr(cli, "load_session", load)
    cli.main(["7", "2"])
    assert capsys.readouterr().err == "viz: A UserWarning\n" * 2


def test_the_command_needs_a_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="Pass --project"):
        cli.main(["7", "2"])
