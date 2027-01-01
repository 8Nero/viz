"""Read one window at a time and retain what still holds for its consumers."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_for
from dataclasses import dataclass, replace
from threading import Event
from time import perf_counter
from traceback import format_exc

from .adapters import ReadKey
from .reductions import Abandoned, Window
from .video import Decoder

logger = logging.getLogger(__name__)
REST = 1.0, 10.0  # playback skips a failed source for 1 s, or 10 times its read if longer


@dataclass(frozen=True)
class WindowResult:
    """A completed read always travels with the origin of its vertices."""

    window: Window
    data: dict
    frames: dict
    failures: dict


@dataclass(frozen=True)
class EventLookup:
    name: str
    key: ReadKey
    row: int
    start: tuple  # the time it began at and whether it goes forward
    future: Future


def _read(requests, decoders, indices, window, cancelled, playing, previous):
    """Start all cameras before slicing signals. Only this worker waits for I/O.

    Playback waits for its frames. A newer seek stops that but keeps everything already done:
    the signals and any frame that has arrived are still drawn at their true times.
    Otherwise a slow frame holds up nothing and arrives with a later read.
    A source that fails is reported by itself, so everything else still arrives.
    What is in `previous` goes to the reader of its key, which can take over parts of it.
    """
    failures = {}  # message, seconds that the attempt took, and traceback

    def attempt(source, call, *args):
        start = perf_counter()
        try:
            return call(*args)
        except Abandoned:
            raise  # nobody waits for this window any more
        except Exception as exc:  # noqa: BLE001 (the view tells about it)
            failures[source] = describe_error(exc), perf_counter() - start, format_exc()
            exc.with_traceback(None)  # its frames hold the samples of this window

    for name, index in indices.items():
        attempt(name, decoders[name].want, index)
    data = {
        key: attempt(key, read, window, *([previous[key]] if key in previous else []))
        for key, read in requests.items()
    }
    if not playing and not requests:
        # Most frames take only a moment, so those of all cameras still arrive together.
        futures = [decoders[name].inflight[1] for name in indices if decoders[name].inflight]
        wait_for(futures, timeout=0.03)
    frames = {name: attempt(name, decoders[name].take, cancelled, playing) for name in indices}
    data = {key: result for key, result in data.items() if key not in failures}
    frames = {name: taken for name, taken in frames.items() if taken is not None}
    return WindowResult(window, data, frames, failures)


def describe_error(exc):
    return f"{type(exc).__name__} · {exc}"


class WindowLoader:
    """One worker owns all disk access and the lifetime of the decoders.

    The render thread schedules work, consumes completed windows and decides
    when to retry a failed read. Worker calls receive snapshots of the inputs.
    """

    def __init__(self, videos):
        self.decoders = {name: Decoder(video) for name, video in videos.items()}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viz")
        self.loaded = None
        self.results = {}
        self.pending = self.target = None  # the read under way and its window
        self.requested = 0.0
        self.cancelled = Event()
        self.outdated = False  # whether what is on display is from before a reload
        self.reading = set()
        self._lookup = None
        # The message of each source that failed and the time of its next try, or 0 for now.
        # They stay visible until a try succeeds.
        self.failures = {}
        self._logged = set()

    def close(self):
        self.cancel()
        if self.pending is not None:
            self.target.abandoned.set()
        for decoder in self.decoders.values():
            self.worker.submit(decoder.close)
        self.worker.shutdown(wait=False)

    def cancel(self, span=None):
        """Stop waiting for video. Let pans finish but abandon costly zoomed-out reads."""
        self.cancelled.set()
        if self.pending is not None and span is not None and self.target.span > 2 * span:
            self.target.abandoned.set()
        if self._lookup is not None:
            self._lookup.future.cancel()
            self._lookup = None

    def find_event(self, track, key, time, forward, row):
        """Read the selected unit on the same worker as the window slices.

        A held key asks again before a slow lookup is done, which then goes on.
        """
        asked, last = (track.name, key, row, (time, forward)), self._lookup
        if last is not None and (last.name, last.key, last.row, last.start) == asked:
            return
        self.cancel()
        future = self.worker.submit(track.neighbor, time, forward, row)
        self._lookup = EventLookup(*asked, future)

    def poll_event(self):
        """Hand a completed lookup to the viewer once, unless a seek superseded it."""
        lookup = self._lookup
        if lookup is not None and lookup.future.done():
            self._lookup = None
            return lookup
        return None

    def retry(self):
        self.failures = {key: (text, 0) for key, (text, _) in self.failures.items()}

    def invalidate(self):
        """A partially presented window cannot be reused on a later seek."""
        self.loaded = None
        self.results.clear()

    def reload(self):
        """Read everything again. The last window stays on display until then.

        A read under way could still bring values from before, so nobody waits for it.
        """
        self.results.clear()
        self.outdated = True
        if self.pending is not None:
            self.target.abandoned.set()
            self.pending = None

    def retain(self, configured):
        """Discard late completions for readers that are no longer configured."""
        for key in self.results.keys() - configured:
            del self.results[key]
        for key in self.failures.keys() - configured - self.decoders.keys():
            del self.failures[key]

    @property
    def busy(self):
        return self.pending is not None or self._lookup is not None

    @property
    def waiting(self):
        return perf_counter() - self.requested if self.pending is not None else 0.0

    def _settle(self, window, data):
        """Keep what still holds for the window that is on display from now on."""
        kept = {k: v for k, v in self.results.items() if k.holds(self.loaded, window)}
        self.results = kept | data
        self.loaded = window
        self.outdated = False

    def schedule(self, target, requests, cameras, clock):
        """Fill missing layers first. Only advance playback after a complete window.

        Return the window if it can be shown without another read.
        """
        done = self.results.keys() | self.failures.keys()
        if clock.playing and target == self.loaded and requests.keys() <= done:
            time, center = clock.sample()
            target = Window(center, target.span, target.pixels, time=time)
        # A failed source waits for the next seek. Playback tries it again after a rest.
        now = perf_counter()
        resting = {
            source
            for source, (_, until) in self.failures.items()
            if until and (now < until or not clock.playing)
        }
        requests = {
            key: read
            for key, read in requests.items()
            if key not in resting
            and (key not in self.results or not key.holds(self.loaded, target))
        }
        changed = {}
        for name, camera in cameras.items():
            index = camera.video.index_at(target.time)
            if camera.visible and name not in resting and index not in (None, camera.index):
                changed[name] = index
        if self.loaded is None and requests:
            changed = {}  # opening a movie takes a while, so show the signals first
        if not changed and not requests:
            if target == self.loaded and not clock.playing:
                return None  # playback goes on, if only to find that it is over
            self._settle(target, {})
            return target
        reading = requests.keys() | changed.keys()
        if (reading, target) != (self.reading, self.target):  # else a frame is still missing
            self.requested = perf_counter()
        self.reading = reading
        self.target = target = replace(target, abandoned=Event())
        self.cancelled = Event()
        # Nothing changes a result, so the worker can read one that is still on display.
        previous = {k: self.results[k] for k in requests if k.continues and k in self.results}
        self.pending = self.worker.submit(
            _read,
            requests,
            self.decoders,
            changed,
            target,
            self.cancelled,
            clock.playing,
            previous,
        )
        # They keep their data alive until the result is in. A key has only its identity, which
        # a new object could get once the old one is gone.
        self.pending.requests = requests
        return None

    def poll(self, source_name):
        """Merge reads belonging to this window with those that still hold for it."""
        if self.pending is None or not self.pending.done():
            return None
        completed, self.pending = self.pending, None
        try:
            result = completed.result()
        except Abandoned:
            return None
        self._settle(result.window, result.data)
        self.reading -= result.data.keys() | result.frames.keys() | result.failures.keys()
        for source in result.data.keys() | result.frames.keys():
            self.failures.pop(source, None)
        for source, (text, took, traceback) in result.failures.items():
            name = source_name(source)
            if name not in self._logged:  # once, until all its reads work
                self._logged.add(name)
                logger.error("Could not read %s\n%s", name, traceback)
            shortest, factor = REST
            until = perf_counter() + max(shortest, factor * took)
            if self.cancelled.is_set():
                until = 0  # a seek or a pause during the read asks for another try
            self.failures[source] = text, until
        self._logged &= set(map(source_name, self.failures))
        return result
