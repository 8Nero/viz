"""Changes to intervals: what each makes of them, how to take it back and where they are saved.

Nothing here draws. The viewer shows the new intervals and hands over two calls for it.
"""

import os
from collections import deque
from pathlib import Path
from uuid import uuid4

from .data import edits

UNDOS = 100  # changes by hand that can be taken back


class IntervalEdits:
    """The changes to the intervals of all views of one figure, and the files that have them.

    `exchange` puts other intervals into a view and refuses wrong ones. `finish` selects the
    one at a position, or none.
    """

    def __init__(self, clock, exchange, finish, notice):
        self._clock, self._exchange = clock, exchange
        self._finish, self._notice = finish, notice
        self.count = 0  # of changes since the figure opened
        self.undone, self.done = [], deque(maxlen=UNDOS)  # views and their former intervals
        self._saved = {}  # views with edits and their intervals as they were last in a file
        self._files = {}  # where the intervals of a view were saved last

    def add(self, view, start, stop, label):
        start, stop = self._clock.checked((start, stop), "new interval")
        self.put(view, *edits.added(view.track, start, stop, _field(view), label))

    def paint(self, view, start, stop, label):
        start, stop = self._clock.checked((start, stop), "painted time")
        self.put(view, *edits.painted(view.track, start, stop, _field(view), label))

    def clear(self, view, start, stop):
        start, stop = self._clock.checked((start, stop), "cleared time")
        self.put(view, *edits.painted(view.track, start, stop, clear=True))

    def remove(self, view, position):
        self.put(view, edits.removed(view.track, _checked(view, position)))

    def move(self, view, position, start, stop):
        """None leaves an end where it is."""
        i = _checked(view, position)
        ends = zip(view.track.support[i], (start, stop))
        start, stop = (float(old if new is None else new) for old, new in ends)
        self.put(view, edits.moved(view.track, i, start, stop), i)

    def label(self, view, position, label):
        i = _checked(view, position)
        self.put(view, edits.labeled(view.track, i, _field(view), label), i)

    def put(self, view, source, index=None):
        """Show changed intervals, select one of them and remember those from before."""
        before = view.track.source
        if source is before:
            return
        self._exchange(view, source, keep=True)
        self.remember(view, before)
        self._finish(view, index)

    def remember(self, view, before):
        """Count a change that is on show already, such as a drag, and keep what it replaced."""
        self._saved.setdefault(view, before)
        self.done.append((view, before))
        self.undone.clear()
        self._tell()

    def undo(self):
        self._go(self.done, self.undone)

    def redo(self):
        self._go(self.undone, self.done)

    def _go(self, past, future):
        if past:
            view, source = past[-1]
            now = view.track.source
            self._exchange(view, source, keep=True)  # it can refuse, and then nothing is lost
            future.append((view, now))
            past.pop()
            self._tell()

    def start_over(self, view):
        """Begin anew with intervals that came from outside. Nothing leads back beyond them."""
        self.done = deque((q for q in self.done if q[0] is not view), maxlen=UNDOS)
        self.undone = [q for q in self.undone if q[0] is not view]
        self._saved.pop(view, None)
        self._tell()

    def _tell(self):
        self.count += 1
        self._notice()

    def save(self, view, path=None):
        source = view.track.source
        path = self.file(view) if path is None else _npz(path)
        _write(source, path)
        self._saved[view], self._files[view] = source, path
        return path

    def file(self, view):
        """Where `save` writes without a path."""
        if view in self._files:
            return self._files[view]
        stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in view.name)
        tries = (Path(f"{stem}{f'-{i}' if i else ''}.npz") for i in range(10_000))
        return next(path for path in tries if not path.exists()).absolute()

    @property
    def unsaved(self):
        """The names of the views whose intervals no file has as they are now."""
        return [view.name for view, q in self._saved.items() if view.track.source is not q]


def _checked(view, position):
    if not 0 <= position < view.count:
        raise ValueError(f"{view.name} has {view.count} intervals and none at {position}")
    return int(position)


def _field(view):
    """The field that a new label belongs to."""
    return view.track.groups.name if view.track.groups else "label"


def _npz(path):
    """The path with .npz at its end. Any other dot, as in rat.01.05, belongs to the name."""
    path = Path(path).absolute()
    return path if path.suffix == ".npz" else path.with_name(f"{path.name}.npz")


def _write(source, path):
    """Save intervals to a file beside the old one, which goes only once the new one is whole."""
    target = path.resolve()  # a link stays one
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(f"{path} is write-protected")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"There is no folder {target.parent}")
    part = target.with_name(f".{uuid4().hex}.npz")
    try:
        source.save(str(part))
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
