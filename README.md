# viz

Explore [Pynapple](https://pynapple.org) signals, events, intervals and timestamped videos in one [fastplotlib](https://www.fastplotlib.org) Figure. All time plots follow one cursor in seconds.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/images/viewer-light.png">
  <img src="docs/images/viewer-dark.png" alt="A figure-eight path above a speed trace with colored bands, six stacked signals, spikes of twelve units and single events, all at one cursor">
</picture>

## Install

viz needs Python 3.12 or later.

```sh
uv add git+https://github.com/8Nero/viz        # in a uv project
pip install git+https://github.com/8Nero/viz   # in any other environment
```

On Linux without a GPU, install a software renderer too, such as `mesa-vulkan-drivers` on Debian and Ubuntu.

## Run locally

Clone the repository and open a synthetic session.

```sh
git clone https://github.com/8Nero/viz
cd viz
uv run examples/quickstart.py
```

- **Space** plays. Drag to move the window, scroll to zoom and click to move the cursor.
- Click the name of a plot to change how it looks, or drag the name to move the plot.
- **D** shows the whole session. **/** finds anything and **?** lists all keys.

There are more [examples](docs/examples.md), with published recordings of head-direction cells, grid cells, ripples, theta and a tracked mouse.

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

The [viewer guide](docs/viewer.md) explains the [controls](docs/viewer.md#controls), [settings beside the data](docs/viewer.md#settings-beside-the-data), [layouts](docs/viewer.md#arrange-the-views) and [colors](docs/viewer.md#colors). The [API reference](https://8nero.github.io/viz/reference/viewer.html) lists every call.

## License

viz is under the [MIT license](LICENSE). The bundled Archivo font is under the [SIL Open Font License](src/viz/fonts/OFL.txt).
