"""What the loader reads again, gives up and tries once more, without a figure."""

from threading import Event
from types import SimpleNamespace

import pytest

from viz.data.adapters import ReadKey
from viz.data.loader import WindowLoader
from viz.data.reductions import Window

KEYS = {
    "window": ReadKey(1, "window"),
    "cursor": ReadKey(1, "cursor", window=False, cursor=True),
    "both": ReadKey(1, "both", cursor=True),
    "reference": ReadKey(1, "reference", window=False),
    "samples": ReadKey(1, "samples", pixels=False),
}
FIRST = Window(10, 4, 100, time=10)


class Loader(WindowLoader):
    """Reads stand-ins and notes which of them ran."""

    def __init__(self):
        super().__init__({})
        self.clock = SimpleNamespace(playing=False)
        self.reads, self.broken = [], set()

    def start(self, window):
        """Schedule all sources for a window. Return the one that needs no read."""

        def read(name, window):
            self.reads.append(name)
            if name in self.broken:
                raise OSError("away")
            return name, window

        requests = {
            key: lambda window, name=name: read(name, window) for name, key in KEYS.items()
        }
        self.reads.clear()
        return self.schedule(window, requests, {}, self.clock)

    def finish(self):
        self.pending.exception(timeout=5)
        return self.poll(lambda key: key.kind)

    def load(self, window):
        """The sources that were read for this window."""
        self.start(window)
        if self.pending is not None:
            self.finish()
        return set(self.reads)


@pytest.fixture
def loader():
    loader = Loader()
    yield loader
    loader.close()
    loader.worker.shutdown(wait=True)


@pytest.fixture
def now(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("viz.data.loader.perf_counter", lambda: now[0])
    return now


@pytest.mark.parametrize(
    "window, read",
    [
        (Window(10, 4, 100, time=11), {"cursor", "both"}),
        (Window(11, 4, 100, time=10), {"window", "both", "samples"}),
        (Window(10, 5, 100, time=10), {"window", "both", "samples"}),
        (Window(10, 4, 200, time=10), {"window", "both"}),
        (Window(11, 4, 100, time=11), {"window", "cursor", "both", "samples"}),
        (FIRST, set()),
    ],
    ids=["cursor", "center", "span", "pixels", "center and cursor", "nothing"],
)
def test_only_what_depends_on_the_change_is_read_again(loader, window, read):
    assert loader.load(FIRST) == KEYS.keys()
    assert loader.load(window) == read
    assert loader.loaded == window
    for name, key in KEYS.items():
        assert loader.results[key] == (name, window if name in read else FIRST)


def test_a_source_that_is_gone_from_the_views_is_read_again_when_it_returns(loader):
    loader.load(FIRST)
    loader.retain(set(KEYS.values()) - {KEYS["reference"]})
    assert loader.load(FIRST) == {"reference"}


def test_a_window_that_was_shown_in_part_is_read_again_in_full(loader):
    loader.load(FIRST)
    loader.invalidate()
    assert loader.load(FIRST) == KEYS.keys()


@pytest.mark.parametrize("span, abandoned", [(8, False), (4, False), (3.99, True)])
def test_a_seek_gives_up_only_a_read_of_more_than_twice_its_span(loader, span, abandoned):
    entered, release = Event(), Event()

    def read(window):
        entered.set()
        assert release.wait(5)
        window.check()
        return "data"

    key = KEYS["window"]
    loader.schedule(Window(10, 8, 100), {key: read}, {}, loader.clock)
    assert entered.wait(5)
    loader.cancel(span)
    release.set()
    assert (loader.finish() is None) == abandoned
    assert loader.results == ({} if abandoned else {key: "data"})


def test_a_late_frame_has_been_missing_since_its_first_read(loader, now):
    frames = [None, None, (10, "pixels", None), None]
    loader.decoders["camera"] = SimpleNamespace(
        inflight=None,
        want=lambda index: None,
        take=lambda *_: frames.pop(0),
        close=lambda: None,
    )
    camera = SimpleNamespace(video=SimpleNamespace(index_at=int), index=None, visible=True)
    loader.load(FIRST)
    waits = []
    while frames:
        loader.schedule(FIRST, {}, {"camera": camera}, loader.clock)
        waits.append(loader.waiting)
        loader.finish()
        now[0] += 1
    assert waits == [0, 1, 2, 0]  # the last one asks for a frame after the third brought one


def test_a_failed_source_waits_for_a_seek_and_the_others_go_on(loader, now, caplog):
    loader.broken = {"window"}
    assert loader.load(FIRST) == KEYS.keys()
    assert loader.results.keys() == set(KEYS.values()) - {KEYS["window"]}
    now[0] += 1000
    assert loader.load(FIRST) == set()  # at rest no time is long enough
    loader.retry()
    assert loader.load(FIRST) == {"window"}
    loader.broken.clear()
    loader.retry()
    assert loader.load(FIRST) == {"window"} and not loader.failures
    assert len(caplog.records) == 1  # until it works again


def test_playback_tries_a_failed_source_again_after_a_rest(loader, now, caplog):
    loader.broken, loader.clock = {"cursor"}, SimpleNamespace(playing=True)
    loader.clock.sample = lambda: (10, 10)
    loader.load(FIRST)
    now[0] += 0.99
    assert loader.start(FIRST) == FIRST and not loader.reads
    now[0] += 0.02
    assert loader.load(FIRST) == {"cursor"}


def test_an_image_continues_the_last_one_until_a_reload(loader):
    key, given = ReadKey(1, "heatmap"), []

    def read(window, previous=None):
        given.append(previous)
        return window

    def load(window):
        loader.schedule(window, {key: read}, {}, loader.clock)
        loader.pending.exception(timeout=5)
        loader.poll(lambda key: key.kind)

    windows = [Window(center, 4, 100) for center in (10, 11, 12)]
    for window in windows[:2]:
        load(window)
    loader.reload()
    assert loader.outdated and loader.loaded == windows[1]  # it is still on display
    load(windows[1])
    load(windows[2])
    assert given == [None, windows[0], None, windows[1]] and not loader.outdated


def test_a_reload_drops_the_read_under_way(loader):
    release, key = Event(), KEYS["window"]

    def before(window):
        assert release.wait(5)
        return "before"

    loader.schedule(FIRST, {key: before}, {}, loader.clock)
    loader.reload()
    release.set()
    loader.schedule(FIRST, {key: lambda window: "after"}, {}, loader.clock)
    loader.finish()
    assert loader.results == {key: "after"}
