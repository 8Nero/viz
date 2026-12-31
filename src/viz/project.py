"""The tree of a subject that the `viz` command prints."""

import re
from collections import defaultdict
from pathlib import Path

from .data.blueprint import BESIDE_LFP, MOVIES, _beside, _name, _names, _pick, level, trees

MANY = 10  # files that viz does not read, in one folder of a printed tree


def tree(project, sub):
    """The folders of a subject as text, with what `load_session` makes of each file.

    It goes as deep as viz reads and opens no file, so it is quick on remote storage as well.
    """
    project = Path(project).expanduser().absolute()
    return "\n".join(_lines(project, _pick(trees(project), "sub", sub)))


def _lines(project, subject):
    notes = _recording_notes(subject)
    probes = {_probe_name(path) for path, note in notes.items() if note.startswith("→")}
    for same in level(subject, "ses").values():
        if len({path.parent for path in same}) < len(same):
            notes |= dict.fromkeys(same, "(one of several folders for this session)")
        else:
            notes |= _session_notes(same, probes)
    yield str(project)
    for i, folder in enumerate(subject, 1):
        last = i == len(subject)
        yield f"{'└── ' if last else '├── '}{folder.relative_to(project)}/"
        yield from _branches(folder, notes, "    " if last else "│   ", depth=2)


def _branches(folder, notes, indent, depth):
    """The lines for what lies in a folder, down to `depth` folders below it."""
    paths = sorted(path for path in folder.iterdir() if not path.name.startswith("."))
    folders = {path for path in paths if path.is_dir()}
    others = [path for path in paths if path not in folders and path not in notes]
    folded = set(others) if len(others) > MANY else set()
    rows = [path for path in paths if path not in folded]
    count = len(rows) + bool(folded)
    for i, path in enumerate(rows, 1):
        last = i == count
        name = f"{path.name}/" if path in folders else path.name
        note = f"  {notes[path]}" if path in notes else ""
        yield f"{indent}{'└── ' if last else '├── '}{name}{note}"
        if path in folders and depth:
            below = indent + ("    " if last else "│   ")
            yield from _branches(path, notes, below, depth - 1)
    if folded:
        yield f"{indent}└── ({len(folded)} other files)"


def _session_notes(session, probes):
    """What viz calls each file of a session, or why it does not open it."""
    notes, files, places = {}, {}, defaultdict(list)
    readable = MOVIES | {".npz", ".nwb"}
    for folder in session:
        known = {pair for path in (folder.parent, folder) for pair in path.name.split("_")}
        for path in folder.glob("*"):
            if path.suffix.lower() in readable and not path.is_dir():
                notes[path] = "(not read: it is in no folder of the session, such as behav)"
        for path in folder.glob("*/*"):
            hidden = any(part.startswith(".") for part in path.relative_to(folder).parts)
            if hidden or path.is_dir() or path.suffix.lower() not in readable:
                continue
            if not path.exists():
                notes[path] = "(a link to a file that is not here)"
            elif path.suffix.lower() == ".nwb":
                notes[path] = "→ its objects, by their own names"
            else:
                key = path.parent.name, _name(path, known)
                places[key].append(path)
                files[key] = path  # that of derivatives comes last
    names = _names(files, probes)
    says = {key: f"→ {name}" for key, name in names.items()}
    movies = [key for key, path in files.items() if path.suffix.lower() in MOVIES]
    for folder, name in movies:
        alone = sum(key[1] == name for key in movies) == 1
        beside = {
            what: _beside(files, folder, name, what, alone) for what in ("times", "poses")
        }
        for what, key in beside.items():
            if key in files:
                says[key] = f"→ {what} of {names[folder, name]}"
        # An NWB file can hold them too, which only opening it would tell.
        if not files.keys() & set(beside.values()) and "→ its objects" not in str(notes):
            stem = files[folder, name].stem
            says[folder, name] = f"(needs its frame times in {stem}_data-times.npz)"
    for key, paths in places.items():
        for path in paths:
            replaced = path.is_relative_to(session[0]) and not files[key].is_relative_to(
                session[0]
            )
            notes[path] = "(replaced by the one in derivatives)" if replaced else says[key]
    return notes


def _recording_notes(subject):
    """What viz calls the LFP in each folder of a joined recording, or what it lacks."""
    notes = {}
    for folder in subject:
        for file in folder.glob("*/*/eeg.dat"):
            path = file.parent
            if not path.parent.name.startswith(("ses-", ".")):
                missing = [name for name in BESIDE_LFP if not (path / name).is_file()]
                name = f"→ {_probe_name(path)}_lfp in the sessions of sessions.csv"
                notes[path] = f"(needs {' and '.join(missing)})" if missing else name
    return notes


def _probe_name(path):
    """The name of a probe by its folder: probe-A for ProbeA."""
    return re.sub(r"(?i)^probe[-_ ]?(?=.)", "probe-", path.name)
