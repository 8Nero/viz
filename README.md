# viz

Explore Pynapple signals, events, intervals and timestamped videos together in one fastplotlib Figure. All time plots follow one cursor in seconds.

## Run locally

```sh
uv sync --locked
uv run --locked examples/lorenz.py
```

The sync installs [viz](src/viz) in editable mode. The [example walkthroughs](examples/README.md) use synthetic data and include screenshots.

| Run with `uv run --locked` | Explore |
|---|---|
| [examples/lorenz.py](examples/lorenz.py) | Two projections of one trajectory, independent trace scales and interval loops |
| [examples/seismic_array.py](examples/seismic_array.py) | Wave arrivals and missing samples in a heatmap and selected traces |
| [examples/spectrogram.py](examples/spectrogram.py) | Crossing tones in a waveform and a time-aligned spectrogram |
| [examples/detectors.py](examples/detectors.py) | Event rasters sorted by angle and measured versus expected photon rates |
| [examples/linked_probe.py](examples/linked_probe.py) | Select LFP channels and sorted units on the same four-shank probe |
| [examples/sleep_behavior.py](examples/sleep_behavior.py) | Ten minutes of sleep stages and behavior intervals on a shared clock |

For real data, [prepare a gallery session](tests/data/README.md#restore-the-data) and run `uv run --locked proto.py ibl`. Substitute `dlc` for [pose overlays](docs/viewer.md#video-pose-overlays), `head_direction` for video with spikes and a trajectory, or `lfp` for electrode traces.

## Open a viewer from Python

```python
import pynapple as nap
import viz

if __name__ == "__main__":
    viewer = viz.show(
        {
            "events": nap.Ts(t=[0.2, 0.9, 1.1, 2.6, 3.4]),
            "trials": nap.IntervalSet(start=[0, 2], end=[1.5, 4]),
        },
        center=2,
        span=4,
    )
    viz.run()
```

## Explore a recording

Press **Space** to play, drag to pan, scroll to zoom and hold **Shift** to inspect. **R** restores the opening time window and refits the views. Press **?** for shortcuts or see the [viewer guide](docs/viewer.md).

| Task | Control |
|---|---|
| [Arrange panels](docs/viewer.md#panel-layout) | Drag the six-dot grip to an amber edge to reorder. Drag dividers to resize. Use **×** to hide and **+** to restore. |
| [Compare channels](docs/viewer.md#image) | Choose **View → Image** for a time-by-channel grid or **Traces** for individual signals. |
| [Link channels and units](docs/viewer.md#shared-probes) | Choose **Probe…** in a linked panel to pick contacts, toggle shanks and thin trace rows. |
| [Follow a path](docs/viewer.md#trajectory) | Choose **View → Trajectory** and select the X and Y columns. |
| [Read values](docs/viewer.md#reading-scales) | Press **S** for scale bars or **A** for boxed axes. Hold **Shift** to highlight a channel and read its sample. |
| [Adjust scales and colors](docs/viewer.md#scale-row-order-and-color) | Use **Scale** for shared or per-row fits and **Color by** for colormaps. |
| [Overlay data](docs/viewer.md#layers-on-a-shared-timeline) | Drag the grip to a teal panel center to add a layer, or use **Layers**. |
| [Inspect intervals](docs/viewer.md#interval-categories) | Choose **Category** to label bands. Shift-hover a band to shade its time span across plots. Right-click to fit it. |

## Movies

[asyncvideo](https://pypi.org/project/asyncvideo/) reads each movie in its own process. Version 0.1.2 decodes most movies on one core and has no setting to change that, so viz turns on decoder threads itself, in `_threaded` in [video.py](src/viz/video.py). Large movies then follow a drag closely. In exchange, each open movie takes about 60 to 170 MB more memory, and several hundred MB more in 4K.

## Test

Run `uv run --locked pytest -q -rs` for all checks. The [test guide](docs/viewer.md#testing) lists CPU-only tests and offscreen GUI checks.
