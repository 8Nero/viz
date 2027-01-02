"""Take the pictures and the animations of the docs again, from the examples.

`uv run --locked python -m tests.pictures` takes all of them, and the names of some take just
those, such as `viewer-dark guides`. An animation has the name of its example and plays its
`steps` with their code below. Examples with a recording download it first. Look at what
changed before you commit it, because each GPU draws its edges a little differently.
"""

import os
import sys
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

os.environ["RENDERCANVAS_FORCE_OFFSCREEN"] = "1"  # before fastplotlib loads

import av
import freetype
import numpy as np
import pytest

from tests._offscreen import (
    click,
    closing_viewer,
    draw,
    hold,
    hover,
    inspect,
    menu,
    place,
    point,
    record_widgets,
    release,
    send,
    strike,
    sweep,
)

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
FONT = ROOT / "src" / "viz" / "fonts" / "Archivo-Regular.ttf"
ANIMATIONS = {  # the height of the plots
    "traces": 420,
    "units": 440,
    "looks": 460,
    "paths": 420,
    "layout": 480,
    "playback": 340,
    "intervals": 380,
    "thresholds": 340,
    "editing": 380,
    "probe": 480,
    "video": 400,
    "embed": 300,
}
WIDTH = 900
HOLD = 2.5  # seconds for each step
RATE = 10  # frames per second while the clock runs
PICTURES = {}  # the name of each file: the example, the size and what to do before


def picture(name, example, size=(1120, 700)):
    """Use a function that gets the viewer and its widgets to set the scene of a picture."""

    def add(scene):
        PICTURES[name] = example, size, scene
        return scene

    return add


def as_it_opens(viewer, widgets):
    """Most examples need nothing else."""


for name, example, size in (
    ("viewer-dark", "quickstart", (1200, 800)),
    ("example-head-direction", "head_direction", (1120, 700)),
    ("example-ring", "ring", (1120, 700)),
    ("example-calcium", "calcium", (1120, 700)),
    ("example-running", "running", (1120, 800)),
    ("example-reaching", "reaching", (1120, 700)),
    ("example-theta", "theta", (1120, 700)),
    ("example-decision-task", "decision_task", (1120, 700)),
    ("example-neuropixels", "neuropixels", (1120, 700)),
    ("example-pose-video", "pose_video", (1120, 700)),
):
    picture(name, example, size)(as_it_opens)


def leave(viewer):
    """Take the pointer out of the window, so that no plot tells what is below it."""
    send(viewer, "pointer_leave", x=-5, y=0, button=0, buttons=())


def pick(viewer, name, t, row=0):
    """Click an event or an interval, which also moves the cursor there."""
    at = place(viewer, name, t, viewer.views[name].row_center(row))
    click(viewer, (at, at))
    leave(viewer)


def spike(viewer, unit, after, name="units"):
    """Click the first spike of a unit after a time."""
    panel = viewer.views[name]
    times = panel.track.source[unit].t
    row = [panel.track.labels[i] for i in panel.order].index(unit)
    pick(viewer, name, times[np.searchsorted(times, after)], row)
    assert viewer.selection == (name, unit)


@picture("viewer-light", "quickstart", (1200, 800))
def light(viewer, widgets):
    viewer.theme = "light"


@picture("guides", "quickstart", (1120, 800))
def guides(viewer, widgets):
    viewer.guides = True
    draw(viewer)
    point(viewer, *place(viewer, "speed", 21.885))


@picture("inspector", "quickstart", (1200, 800))
def inspector(viewer, widgets):
    inspect(viewer, widgets, "units")
    menu(viewer, widgets, "color")
    hover(viewer, widgets["romao"])


@picture("session", "quickstart", (1200, 720))
def session(viewer, widgets):
    strike(viewer, "d", "d")
    draw(viewer)
    timeline = viewer.controls.timeline
    row = list(viewer.views).index("sides")
    point(viewer, timeline._x(66.33), timeline.top + 6 + 24 * (row + 0.5))


@picture("layer-drop", "quickstart", (1200, 800))
def layer_drop(viewer, widgets):
    hold(viewer, viewer.views["speed"], place(viewer, "units", 20, 0.5))


@picture("probabilities", "quickstart", (1120, 560))
def probabilities(viewer, widgets):
    viewer.set_layout(["decoded", "states"])


@picture("layers", "layout", (1120, 560))
def layers(viewer, widgets):
    steps = import_module("layout").steps(viewer)
    next(steps), next(steps)
    viewer.add_layer("units", source="runs")
    viewer.maximize()
    viewer.hide("position")


@picture("linked-probe", "probe", (1280, 800))
def linked_probe(viewer, widgets):
    spike(viewer, 52, 2.39)
    view = viewer.views["Probe A"]
    contact = view.link.probe.contact_ids.index(60)
    point(viewer, view.places.x[contact], view.places.y[contact])


@picture("probe-on-its-side", "probe", (1120, 640))
def on_its_side(viewer, widgets):
    viewer.set_layout(["Probe A", "LFP", "units"])


@picture("path-3d", "quickstart", (1120, 640))
def path_3d(viewer, widgets):
    viewer.set_layout([("position", ["speed", "units"])])
    spike(viewer, 9, 18)
    viewer.seek(20)
    draw(viewer)
    panel = viewer.views["position"]
    sample = panel.track.source.get_slice(17.5, 17.5).start
    point(viewer, *panel.state.on_screen(panel.track.source.d[[sample]])[0])


@picture("example-grid-cells", "grid_cells")
def grid_cells(viewer, widgets):
    spike(viewer, 3, 4)


@picture("example-ripples", "ripples")
def ripples(viewer, widgets):
    found = viewer.data("ripples")
    first = np.searchsorted(found.start, 17918.6)
    pick(viewer, "ripples", (found.start[first] + found.end[first]) / 2)


@picture("example-sleep-scoring", "sleep_scoring", (1280, 800))
def sleep_scoring(viewer, widgets):
    viewer.seek(17740, span=120)
    draw(viewer)
    pick(viewer, "states", 17740)


@picture("column-head", "head_direction", (1200, 760))
def column_head(viewer, widgets):
    viewer.show_fields("units", "rate", "preferred_direction")
    viewer.filter_rows("units", "rate", low=4)
    inspect(viewer, widgets, "units")
    menu(viewer, widgets, "head1")


@picture("gallery-dlc-pose", "pose_video", (1120, 520))
def pose(viewer, widgets):
    viewer.seek(1235 / 30)
    viewer.maximize("video")
    inspect(viewer, widgets, "video")
    left, top, width, height = viewer.views["video"].subplot.viewport.rect
    x, y = left + 0.45 * width, top + 0.78 * height  # the middle of the mouse
    for _ in range(2):
        send(viewer, "wheel", x=x, y=y, dx=0, dy=-600)
    sweep(viewer, (x, y), (x, top + 0.45 * height))
    release(viewer, x, top + 0.45 * height)
    leave(viewer)


def save(path, pixels):
    """Write a PNG without the alpha of the canvas."""
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels[..., :3]), format="rgb24")
    codec = av.CodecContext.create("png", "w")
    codec.width, codec.height, codec.pix_fmt = frame.width, frame.height, "rgb24"
    codec.time_base = frame.time_base = 1
    codec.options = {"compression_level": "9", "pred": "mixed"}
    path.write_bytes(b"".join(map(bytes, [*codec.encode(frame), *codec.encode(None)])))


def take(name):
    example, size, scene = PICTURES[name]
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        closing_viewer(import_module(example).demo()) as viewer,
    ):
        widgets = record_widgets(monkeypatch)
        viewer.figure.canvas.set_logical_size(*size)
        draw(viewer)
        scene(viewer, widgets)
        draw(viewer)
        save(IMAGES / f"{name}.png", np.asarray(viewer.figure.canvas.draw()))


def write(pixels, text, x, y, size=14, color=225):
    """Write a line of text over the pixels, with its baseline at y."""
    face = freetype.Face(str(FONT))
    face.set_pixel_sizes(0, size)
    for character in text:
        face.load_char(character)
        glyph = face.glyph
        rows, columns = glyph.bitmap.rows, glyph.bitmap.width
        if rows:
            ink = np.array(glyph.bitmap.buffer, float).reshape(rows, glyph.bitmap.pitch)
            top, left = y - glyph.bitmap_top, x + glyph.bitmap_left
            part = pixels[top : top + rows, left : left + columns]
            share = ink[: len(part), : part.shape[1], None] / 255
            part[:] = np.rint(part + share * (color - part))
        x += glyph.advance.x >> 6


def record(viewer, steps):
    """Yield the seconds that each frame stays, its picture and the code of its step."""
    import fastplotlib as fpl

    wall = [1000.0]
    with patch("viz.clock.perf_counter", lambda: wall[0]):
        draw(viewer)
        yield 1.5, np.array(viewer.figure.canvas.draw()), ""
        while (code := import_module("tour").take(steps)) is not None:
            fpl.loop._process_tasks()  # what follows a change, such as `on_change`
            frames = int(HOLD * RATE) if viewer.playing else 1
            for _ in range(frames):
                wall[0] += 1 / RATE if viewer.playing else 0
                draw(viewer)
                yield HOLD / frames, np.array(viewer.figure.canvas.draw()), code


def animate(name):
    """Save the steps of an example as an animated WebP, which GitHub shows too."""
    module = import_module(name)
    with closing_viewer(module.demo()) as viewer:
        viewer.figure.canvas.set_logical_size(WIDTH, ANIMATIONS[name])
        draw(viewer)
        frames = list(record(viewer, module.steps(viewer)))
    lines = max(len(code.splitlines()) for _, _, code in frames)
    height = ANIMATIONS[name] + 14 + 20 * lines
    height += height % 2
    with av.open(IMAGES / f"{name}.webp", "w", options={"loop": "0"}) as movie:
        stream = movie.add_stream("libwebp_anim", rate=RATE)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = WIDTH, height, "bgra"
        codec.options = {"lossless": "1", "compression_level": "6", "quality": "90"}
        stream.time_base = codec.time_base = Fraction(1, 1000)
        at = 0
        for seconds, pixels, code in [*frames, frames[-1]]:  # the last one ends the one before
            page = np.full((height, WIDTH, 4), (32, 32, 32, 255), np.uint8)
            page[: len(pixels)] = pixels[..., :4]
            for i, line in enumerate(code.splitlines()):
                write(page[..., :3], line, 12, ANIMATIONS[name] + 22 + 20 * i)
            page[..., 3] = 255
            frame = av.VideoFrame.from_ndarray(page, format="rgba").reformat(format="bgra")
            frame.pts, frame.time_base = at, stream.time_base
            movie.mux(stream.encode(frame))
            at += round(1000 * seconds)
        movie.mux(stream.encode(None))


def main(names):
    known = [*PICTURES, *ANIMATIONS]
    unknown = set(names) - set(known)
    if unknown:
        sys.exit(f"No picture {', '.join(unknown)}. There are {', '.join(known)}")
    sys.path[:0] = [str(ROOT / "examples" / folder) for folder in ("basics", "recordings")]
    for name in names or known:
        print(name, flush=True)
        animate(name) if name in ANIMATIONS else take(name)


if __name__ == "__main__":
    main(sys.argv[1:])
