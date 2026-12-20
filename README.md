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

Use Space to play, drag to pan, scroll to zoom and hold Shift to inspect. Point at a view and click **×** to hide it, and use the **+** menu in the bar to bring it back. Press **S** for scale bars, **T** for the [light](docs/images/viewer-light.png) or [dark](docs/images/viewer-dark.png) theme and **?** for all shortcuts. The gallery opens with scales visible. See the [viewer guide](docs/viewer.md) for the controls, video input and synchronization.

Open a panel's corner settings to add another trace, shade several plots with the same trials, fit rows independently or sort and color them by metadata. The [layers example](docs/viewer.md#layers-on-a-shared-timeline) runs without gallery files.

To follow two columns of a `TsdFrame` as a trajectory, choose **Representation → 2D state space** in its corner settings. The [state-space example](docs/viewer.md#2d-state-space) shows two projections and their traces on one clock. Try `uv run --locked proto04.py head_direction` to see the trajectory alongside video and spikes.

Run `uv run --locked pytest -q` for all checks. The [test guide](docs/viewer.md#testing) explains how to run the numerical tests without a GPU and how to check the GUI without gallery files.
