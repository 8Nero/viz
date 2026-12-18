# viz

Explore Pynapple signals, events, intervals and timestamped videos together in one fastplotlib Figure. All time plots follow one cursor in seconds.

## Run locally

```sh
uv sync --locked
uv run --locked proto04.py ibl
```

The sync installs [src/viz](src/viz) in editable mode. [Prepare the gallery data](tests/data/README.md) first if the recordings are missing. Other session choices are `head_direction`, `dlc` and `lfp`.

For a small example without downloads, run this Python script in the synced environment.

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

Use Space to play, drag to pan, scroll to zoom and hold Shift to inspect. Press ? to list every key. See the [viewer guide](docs/viewer.md) for the controls, video input and synchronization.

Run `uv run --locked pytest -q` for numerical and offscreen rendering checks. Gallery tests skip sessions whose local files are absent.
