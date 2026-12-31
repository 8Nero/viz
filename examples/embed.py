"""Put a small figure without controls into a web page that brings its own.

Run it with `uv run --with nicegui examples/embed.py`. The page looks for bursts in a synthetic
LFP. Its slider sets the threshold, its table and its buttons move the figure, and a click in the
figure selects the row.
"""

import os

if __name__ == "__main__":  # draw for a web page instead of a window, chosen before viz loads
    os.environ["RENDERCANVAS_BACKEND"] = "http"

import numpy as np
import pynapple as nap
from scipy.ndimage import gaussian_filter1d

import viz

PORT = 8080
viewer = None  # the one figure of this process, which also outlives a reload of the page
# The page of rendercanvas around one figure, without its border.
FIGURE = """<!doctype html>
<link rel="stylesheet" href="renderview.css">
<style>body { margin: 0; overflow: hidden } #canvas { border: 0 !important }</style>
<div id="canvas" class="renderview-wrapper" style="width: 100vw; height: 100vh"></div>
<div id="status" hidden></div>
<script type="module" src="renderview.js"></script>
<script type="module" src="renderview-client.js"></script>"""


def signals():
    """A synthetic LFP and how far the envelope of its 150 Hz band is above the usual."""
    rng = np.random.default_rng(3)
    t = np.arange(0, 60, 0.001)
    lfp = np.cumsum(rng.normal(0, 4, len(t)))
    lfp -= gaussian_filter1d(lfp, 200)
    for start, size in zip(np.sort(rng.uniform(1, 59, 24)), rng.uniform(15, 90, 24)):
        lfp += size * np.exp(-(((t - start) / 0.025) ** 2)) * np.sin(2 * np.pi * 150 * t)
    band = nap.apply_bandpass_filter(nap.Tsd(t=t, d=lfp), (100, 200), fs=1000)
    envelope = gaussian_filter1d(np.abs(band.d), 10)
    score = nap.Tsd(t=t, d=(envelope - np.median(envelope)) / envelope.std())
    return nap.Tsd(t=t, d=lfp), score


def detect(score, threshold=3.0):
    """The step of a pipeline that the slider repeats: find where the score is high."""
    return score.threshold(threshold).time_support.drop_short_intervals(0.015)


def session(threshold=3.0):
    lfp, score = signals()
    return {
        "lfp": viz.Traces(lfp, unit="µV"),
        "score": viz.Traces(score, unit="SD"),
        "bursts": detect(score, threshold),
    }


def demo(threshold=3.0, **options):
    options = {"center": 5, "span": 10} | options
    return viz.show(session(threshold), controls=False, **options)


def page():
    """The app around the figure. Everything here is NiceGUI except for the calls of `viewer`."""
    from nicegui import run, ui

    score = None  # what the slider looks through, once the figure is there

    async def start():
        """Open a figure for this page in place of the last one. It stays until a reload."""
        global viewer
        nonlocal score
        found = await run.io_bound(session, threshold.value)
        view = {"center": 5, "span": 10}
        if viewer is not None:
            view = {"center": viewer.center, "span": viewer.span}
            viewer.close()
        viewer = viz.show(found, controls=False, **view)
        viewer.on_change(changed)
        frame.props(f'src="/viz/?{id(viewer)}"')
        fill(found["bursts"])
        score = found["score"].data

    def look():
        """Find the bursts again while the slider moves. This takes a few milliseconds."""
        if score is None:
            return
        bursts = detect(score, threshold.value)
        viewer.replace("bursts", bursts)
        fill(bursts)

    def fill(bursts):
        table.rows = [
            {"id": i, "start": f"{start:.3f}", "length": f"{1000 * (end - start):.0f}"}
            for i, (start, end) in enumerate(bursts.values)
        ]
        tick(viewer.selection)
        count.text = f"{len(bursts)} bursts"

    def tick(selection):
        """Select the row of what is selected in the figure."""
        name, item = selection or (None, None)
        table.selected = [row for row in table.rows if name == "bursts" and row["id"] == item]

    def changed(change):
        """Follow the figure, whoever moved it: the pointer, playback or this page."""
        if "time" in change:
            clock.text = f"{change['time']:.2f} s"
        if "playing" in change:
            play.icon = "pause" if change["playing"] else "play_arrow"
        if change.get("selection"):
            tick(change["selection"])

    def go(row):
        """Show the burst of a row, with a tenth of a second on each side."""
        start = float(row["start"])
        viewer.jump(start, span=float(row["length"]) / 1000 + 0.2)
        table.selected = [row]

    def toggle():
        viewer.pause() if viewer.playing else viewer.play()

    with ui.row().classes("items-center"):
        threshold = ui.slider(min=1, max=8, step=0.5, value=3).classes("w-48")
        threshold.on("update:model-value", look, throttle=0.1)
        ui.label().bind_text_from(threshold, "value", "Threshold {} SD".format)
        count = ui.label()
    with ui.row().classes("items-start"):
        with ui.column():
            frame = ui.element("iframe").style("width: 640px; height: 280px; border: 0")
            with ui.row().classes("items-center"):
                play = ui.button(icon="play_arrow", on_click=toggle).props("round dense")
                ui.button("All", on_click=lambda: viewer.frame(viewer.start, viewer.stop))
                clock = ui.label()
        columns = [
            {"name": "start", "label": "Start (s)", "field": "start"},
            {"name": "length", "label": "Length (ms)", "field": "length"},
        ]
        table = ui.table(rows=[], columns=columns, row_key="id", selection="single")
        table.on_select(lambda event: event.selection and go(event.selection[0]))
        table.on("rowClick", lambda event: go(event.args[1])).style("height: 330px").props("virtual-scroll hide-bottom")
        table.props(':rows-per-page-options="[0]"')
    ui.timer(0, start, once=True)


def main():
    from nicegui import app, ui
    from rendercanvas.http import asgi, resources

    resources["index.html"] = "text/html", FIGURE
    app.mount("/viz", asgi)
    # One process has one figure, so this page is for one person at this computer.
    ui.run(page, host="127.0.0.1", port=PORT, reload=False, title="Bursts")


if __name__ == "__main__":
    main()
