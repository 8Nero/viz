# viz

Explore Pynapple signals, events, intervals and timestamped videos in one fastplotlib Figure. All time plots follow one cursor in seconds.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/viewer-light.png">
  <img src="docs/images/viewer-dark.png" alt="A speed trace, five stacked channels, spikes and trial bands with one amber cursor">
</picture>

## Run locally

From the repository root, use Python 3.12+ and uv to install viz in editable mode and open a synthetic Lorenz trajectory.

```sh
uv sync --locked
uv run --locked examples/lorenz.py
```

Press **Space** to play, drag to pan, scroll to zoom and hold **Shift** to inspect. Press **?** for shortcuts or **R** to reset.

Try the [linked probe example](examples/README.md) or [prepare a gallery recording](tests/data/README.md) to explore synchronized video and neural data.

## Open a viewer from Python

```python
import pynapple as nap
import viz

if __name__ == "__main__":
    session = {
        "events": nap.Ts(t=[0.2, 0.9, 1.1, 2.6, 3.4]),
        "trials": nap.IntervalSet(start=[0, 2], end=[1.5, 4]),
    }
    viewer = viz.show(session)
    viz.run()
```

The [viewer guide](docs/viewer.md) covers [controls](docs/viewer.md#controls), the [Python API](docs/viewer.md#python-api), [video playback](docs/viewer.md#playback-and-seeking) and [testing](docs/viewer.md#testing).
