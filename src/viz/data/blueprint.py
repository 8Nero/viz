"""Sessions of a NeuroBlueprint project, read with Pynapple and named for `viz.show`."""

import json
import re
import warnings
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import pandas as pd
import pynapple as nap

from .adapters import Track
from .inputs import Image, Raster
from .probe import Probe, ProbeSelection
from .video import Video

TREES = "rawdata", "derivatives"  # what the second has takes the place of the first
MOVIES = {".avi", ".m4v", ".mkv", ".mov", ".mp4"}
BESIDE_LFP = "probe.json", "sessions.csv", "sync_map.npy"


def load_session(project, sub, ses, *, allow_pickle=False):
    """Read one session of a NeuroBlueprint project as a dictionary for `viz.show`.

    A subject and a session are the numbers or the text in their folder names, so 23 finds
    sub-023. The keys are the rest of the file names: sub-023_ses-02_data-units.npz is "units".
    A warning lists what could not be read. Pass `allow_pickle` only for files that you trust,
    such as your own from before Pynapple 0.12.
    """
    subject = _pick(trees(project), "sub", sub)
    session = _pick(subject, "ses", ses)
    problems, read = {}, []
    for folder in reversed(session):  # what the last one has takes the place of raw files
        read.append(_read(folder, allow_pickle, problems, set().union(*read)))
    files = {key: item for found in reversed(read) for key, item in found.items()}
    recordings = list(_recordings(subject, _value(session[0]), problems))
    names = _names(files, {name for name, *_ in recordings})
    _pair_movies(files, problems)
    found = {name: files[key] for key, name in names.items() if key in files}
    probes = {}
    for name, probe, contacts, lfp in recordings:
        probes[name] = probe, contacts
        # So many channels are a solid block as traces, so they open as an image.
        look = {"unit": "counts", "probe": probe, "sort_by": "contact_id"}
        found.setdefault(f"{name}_lfp", Image(lfp, **look))
    _link_units(found, probes, problems)
    if problems:
        lines = [f"{subject[0].name} {session[0].name} is shown without:"]
        lines += [f"  {what}: {why}" for what, why in problems.items()]
        if not allow_pickle and any("allow_pickle" in why for why in problems.values()):
            lines.append("If you trust these files, use allow_pickle=True or --allow-pickle.")
        warnings.warn("\n".join(lines), stacklevel=2)
    return found


def load_subject(project, sub, *, allow_pickle=False):
    """The sessions of a subject by the value in their folder names, such as "02".

    The number 2 finds "02" as well. Each one is read by `load_session` when it is first asked
    for, and then kept. They do not share a clock, so show one at a time.
    """
    return Subject(project, sub, allow_pickle)


class Subject(Mapping):
    """Sessions that are read on demand. They do not share a clock, so show one at a time."""

    def __init__(self, project, sub, allow_pickle):
        # Sessions are read later, perhaps after a change of the working directory.
        self.project = Path(project).expanduser().absolute()
        self.allow_pickle = allow_pickle
        folders = _pick(trees(self.project), "sub", sub)
        self.sub = _value(folders[0])
        self._sessions = dict.fromkeys(level(folders, "ses"))

    def _key(self, ses):
        return next((key for key in self._sessions if _same(key, ses)), None)

    def __getitem__(self, ses):
        key = self._key(ses)
        if key is None:
            raise KeyError(ses)
        if self._sessions[key] is None:
            options = {"allow_pickle": self.allow_pickle}
            self._sessions[key] = load_session(self.project, self.sub, key, **options)
        return self._sessions[key]

    def __contains__(self, ses):
        return self._key(ses) is not None  # without reading it

    def __iter__(self):
        return iter(self._sessions)

    def __len__(self):
        return len(self._sessions)

    def __repr__(self):
        return f"<sub-{self.sub} with sessions {', '.join(self) or 'none'}>"


def trees(project):
    """The folders of a project that hold subjects."""
    project = Path(project).expanduser()
    found = [project / name for name in TREES if (project / name).is_dir()]
    if not found:
        raise FileNotFoundError(f"{project} has no {' or '.join(TREES)} folder")
    return found


def level(parents, key):
    """The folders of subjects or sessions by value, in the order of their parents.

    Folders that differ only in leading zeros go together, by the value of the first.
    """
    found, values = defaultdict(list), {}
    for parent in parents:
        for path in sorted(parent.glob(f"{key}-*")):
            if path.is_dir():
                value = _value(path)
                same = int(value) if value.isdecimal() else value
                found[values.setdefault(same, value)].append(path)
    return dict(sorted(found.items()))


def _value(path):
    """What the first pair of a folder name says: 02 for ses-02_date-20261015."""
    return path.name.split("_")[0].partition("-")[2]


def _same(value, wanted):
    """Whether 2, "02" or "ses-02" stands for the value of a folder."""
    wanted = str(wanted).split("_")[0].removeprefix("sub-").removeprefix("ses-")
    numbers = value.isdecimal() and wanted.isdecimal()
    return int(value) == int(wanted) if numbers else value == wanted


def _pick(parents, key, wanted):
    """The folder of one subject or session, in each tree that has it."""
    found = level(parents, key)
    paths = [path for value, same in found.items() if _same(value, wanted) for path in same]
    if not paths:
        known = ", ".join(f"{key}-{value}" for value in found) or "none"
        raise FileNotFoundError(f"No {key} {wanted} in {parents[-1]}. Found: {known}")
    if len({path.parent for path in paths}) < len(paths):
        names = " and ".join(sorted(path.name for path in paths))
        raise ValueError(f"{key} {wanted} needs one folder, but there are {names}")
    return paths


def _read(session, allow_pickle, problems, taken):
    """What the files one folder below a session hold, by folder and name.

    A movie is only its path yet. Nobody misses a file that fails if its name is `taken`.
    """
    known = {pair for path in (session.parent, session) for pair in path.name.split("_")}
    found, sources = {}, {}
    for path in sorted(session.glob("*/*")):
        file = path.relative_to(session)
        if path.is_dir() or any(part.startswith(".") for part in file.parts):
            continue
        try:
            for name, item in _open(path, _name(path, known), allow_pickle):
                try:
                    if item is not path:
                        Track(name, item)  # says why viz cannot draw it
                except (TypeError, ValueError) as exc:
                    problems[f"{name} in {file}"] = _reason(exc)
                else:
                    key = str(file.parent), name
                    found.setdefault(key, item)
                    sources.setdefault(key, []).append(str(file))
        except Exception as exc:  # a damaged file can fail in any way
            if (str(file.parent), _name(path, known)) not in taken:
                problems[str(file)] = _reason(exc)
    for (folder, name), files in sources.items():
        if len(files) > 1:
            both = " and ".join(files)
            raise ValueError(f"Two things in {session} are called {folder}/{name}: {both}")
    return found


def _names(files, probes):
    """What each thing from all trees is called, with the folder in front if several share it.

    One of them can be a probe, which is a view with a name of its own.
    """
    named = defaultdict(list)
    for folder, name in files:
        named[name].append(folder)
    names = {}
    for name, folders in named.items():
        alone = len(folders) == 1 and name not in probes
        for folder in folders:
            full = name if alone else f"{folder}/{name}"
            if full in names.values():
                raise ValueError(f"Two things in the session are called {full}")
            names[folder, name] = full
    return names


def _open(path, name, allow_pickle):
    """The named contents of a file, or nothing if it is of another kind."""
    suffix = path.suffix.lower()
    if suffix in MOVIES | {".npz", ".nwb"} and not path.exists():
        raise FileNotFoundError("It is a link to a file that is not here")
    if suffix in MOVIES:
        yield name, path
    elif suffix == ".npz":
        if not is_zipfile(path):
            raise ValueError("This is not an NPZ file, or it is damaged")
        item = nap.load_file(path, allow_pickle=allow_pickle)
        if isinstance(item, np.lib.npyio.NpzFile):
            raise ValueError("It holds arrays, not a Pynapple object")
        yield name, item
    elif suffix == ".nwb":
        data = nap.load_file(path)
        for key in data:
            yield key, data[key]


def _name(path, known):
    """A file name without what the folders say already, and without the key of `data-units`."""
    pairs = [
        pair.removeprefix("data-")
        for pair in path.stem.split("_")
        if not pair.startswith(("sub-", "ses-")) and not ("-" in pair and pair in known)
    ]
    return "_".join(pairs) or path.parent.name


def _reason(exc):
    return (str(exc).splitlines() or [type(exc).__name__])[0]


def _pair_movies(files, problems):
    """Give each movie its frame times and its pose, which then are no views of their own."""
    used = set()
    movies = {key: path for key, path in files.items() if isinstance(path, Path)}
    for (folder, name), path in movies.items():
        alone = sum(key[1] == name for key in movies) == 1
        beside = [_beside(files, folder, name, what, alone) for what in ("times", "poses")]
        times, pose = map(files.get, beside)
        try:
            if times is None and pose is None:
                raise ValueError(f"Save its frame times as {path.stem}_data-times.npz")
            files[folder, name] = Video(path, pose if times is None else times, pose)
        except (TypeError, ValueError) as exc:
            problems[f"{folder}/{path.name}"] = _reason(exc)
            del files[folder, name]
        else:
            used.update(beside)
    for key in used:  # after all movies, because copies in two folders can share their times
        files.pop(key, None)


def _beside(files, folder, name, what, alone):
    """Where the times or the poses of a movie are, if any: in its folder or the only other one.

    Of several movies with one name, those with either in their own folder keep to it.
    """
    own = f"{name}_{what}"
    if not alone and any((folder, f"{name}_{kind}") in files for kind in ("times", "poses")):
        return folder, own
    places = [key for key in files if key[1] == own]
    if len(places) == 1:
        return places[0]
    if name == folder and not places:
        return folder, what  # nothing but the session is in the names of both files
    return folder, own


def _recordings(subject, ses, problems):
    """The probes in recordings of joined sessions, each with its LFP in one of them."""
    names = set()
    files = [file for folder in subject for file in folder.glob("*/*/eeg.dat")]
    for path in sorted(file.parent for file in files):
        if path.parent.name.startswith(("ses-", ".")):
            continue
        place = f"{path.parent.name}/{path.name}/eeg.dat"
        name = re.sub(r"(?i)^probe[-_ ]?(?=.)", "probe-", path.name)
        try:
            missing = [file for file in BESIDE_LFP if not (path / file).is_file()]
            if missing:
                raise ValueError(f"It also needs {' and '.join(missing)} beside it")
            part = _part(path / "sessions.csv", ses)
            if part is None:
                continue
            if name in names:
                raise ValueError(f"Another recording of {name} also has session {ses}")
            probe, contacts = read_probe(path / "probe.json", name)
            lfp = _cut(path, part, contacts)
        except Exception as exc:  # a damaged file can fail in any way
            problems[place] = _reason(exc)
        else:
            names.add(name)
            yield name, probe, contacts, lfp


def _part(path, ses):
    """Where a session lies in a joined recording, or None if it is not in it."""
    table = pd.read_csv(path, dtype={"ses": str})
    missing = [name for name in ("ses", "start", "stop", "rate", "offset") if name not in table]
    if missing:
        raise ValueError(f"sessions.csv has no column {' or '.join(missing)}")
    rows = table[[_same(ses, value) for value in table["ses"]]]
    if len(rows) > 1:
        raise ValueError(f"sessions.csv has {len(rows)} rows for session {ses}")
    return rows.iloc[0] if len(rows) else None


def _cut(path, part, contacts):
    """One session of a joined LFP on the clock of that session. The samples stay on disk.

    `nap.load_binary_file` would first give a time to each sample of all sessions.
    """
    samples = np.memmap(path / "eeg.dat", "int16", "r")
    count, rest = divmod(samples.size, len(contacts))
    if rest:
        raise ValueError(f"It does not divide into the {len(contacts)} channels of probe.json")
    start, stop = int(part["start"]), int(part["stop"])
    if not 0 <= start < stop <= count:
        raise ValueError(f"sessions.csv says samples {start} to {stop}, but it has {count}")
    # Few sessions need it, and it takes a quarter of the time to import viz.
    from scipy.interpolate import make_interp_spline

    # Beyond the first and last pulse the clocks go on at the rate between the nearest two.
    to_adc = make_interp_spline(*np.load(path / "sync_map.npy").T, k=1)
    times = to_adc(np.arange(start, stop) / part["rate"]) + part["offset"]
    if not (np.isfinite(times).all() and (np.diff(times) > 0).all()):
        raise ValueError("sessions.csv and sync_map.npy do not give it increasing times")
    return nap.TsdFrame(
        t=times,
        d=samples.reshape(count, -1)[start:stop],
        metadata={"contact_id": contacts},
        load_array=False,
    )


def read_probe(path, name):
    """A probe as ProbeInterface writes it, and the contact behind each recorded channel."""
    probes = json.loads(path.read_text()).get("probes", ())
    if len(probes) != 1:
        raise ValueError(f"{path.name} holds {len(probes)} probes instead of one")
    probe = probes[0]
    if probe.get("si_units", "um") != "um":
        raise ValueError(f"{path.name} gives positions in {probe['si_units']} instead of um")
    count = len(probe["contact_positions"])
    channels = probe.get("device_channel_indices") or range(count)
    if sorted(channels) != list(range(count)):
        raise ValueError(f"{path.name} needs one recorded channel per contact")
    ids = probe.get("contact_ids") or ()
    if len(set(ids)) != count:  # ProbeInterface may leave them blank
        ids = [str(channel) for channel in channels]
    shanks = probe.get("shank_ids") or ()
    if not shanks or not all(map(str, shanks)):
        shanks = [0] * count
    contacts = [ids[i] for i in np.argsort(channels)]
    # The file follows the channels. Here one shank follows another, each from its top down,
    # which is also how rows sorted by their contact lie in a plot.
    xy, names = probe["contact_positions"], sorted(set(shanks), key=_number_first)
    order = sorted(range(count), key=lambda i: (names.index(shanks[i]), -xy[i][1], xy[i][0]))
    return Probe(name, *([part[i] for i in order] for part in (ids, xy, shanks))), contacts


def _number_first(value):
    """Sort shank 2 before shank 10, whether they are text or numbers."""
    return (0, int(value), "") if str(value).isdecimal() else (1, 0, str(value))


def _link_units(found, probes, problems):
    """Put units on the probe in their name, or on the only one, by the channel of each unit."""
    for name, units in found.items():
        if not isinstance(units, nap.TsGroup):
            continue
        pairs = name.rpartition("/")[2].split("_")
        own = [pair for pair in pairs if pair.startswith("probe-")] or list(probes)
        fields = {"peak_contact", "nearest_channel", "x_um", "y_um"} & set(units.metadata)
        if len(own) != 1 or own[0] not in probes or not fields:
            continue
        probe, contacts = probes[own[0]]
        try:
            if "nearest_channel" in fields and "peak_contact" not in fields:
                channels = units.metadata["nearest_channel"]
                if not channels.isin(range(len(contacts))).all():
                    raise ValueError("nearest_channel has channels that the probe lacks")
                units.set_info(peak_contact=[contacts[int(i)] for i in channels])
            # Often numbers, but always text in probe.json. The exact text comes first, as a
            # probe can have both 1 and 1.0.
            for field, ids in ("peak_contact", probe.contact_ids), ("shank", probe.shanks):
                if field in units.metadata:
                    known = {str(q): q for q in ids}
                    values = units.metadata[field]
                    values = [
                        known.get(str(q), known.get(str(q).removesuffix(".0"), q))
                        for q in values
                    ]
                    units.set_info(**{field: values})
            track = Track(name, units)
            ProbeSelection(probe).bind(track)
        except (TypeError, ValueError) as exc:
            problems[f"the link from {name} to {own[0]}"] = _reason(exc)
        else:
            by = "peak_contact" if "peak_contact" in track.fields else "y_um"
            shank = "shank" if len(set(probe.shank_ids)) > 1 else None
            found[name] = Raster(units, probe=probe, sort_by=by, color_by=shank)
