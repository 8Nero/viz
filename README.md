# viz

Explore Pynapple signals, events, intervals and timestamped videos in one fastplotlib Figure. All time plots follow one cursor in seconds.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/viewer-light.png">
  <img src="docs/images/viewer-dark.png" alt="A figure-eight path above a speed trace with colored bands, six stacked signals, spikes of twelve units and single events, all at one amber cursor">
</picture>

## Install

viz needs Python 3.12 or later.

```sh
uv add git+https://github.com/8Nero/viz        # in a uv project
pip install git+https://github.com/8Nero/viz   # in any other environment
```

To get JupyterLab with it, install `"viz[notebook] @ git+https://github.com/8Nero/viz"` instead.

## Run locally

Clone the repository and open a synthetic session.

```sh
git clone https://github.com/8Nero/viz
cd viz
uv run examples/quickstart.py
```

- **Space** plays. Drag to move the window, scroll to zoom and click to move the cursor.
- Click the name of a plot to change how it looks, or drag the name to move the plot.
- **D** shows the whole session. **/** finds anything and lists all keys.

There are more [examples](examples/README.md), and [recordings](tests/data/README.md) with video and neural data.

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

The [viewer guide](docs/viewer.md) explains the [controls](docs/viewer.md#controls), [settings beside the data](docs/viewer.md#settings-beside-the-data), [layouts](docs/viewer.md#arrange-the-views), [colors](docs/viewer.md#colors) and the [Python API](docs/viewer.md#python-api).
