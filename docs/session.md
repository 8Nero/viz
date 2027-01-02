# Open a session

Give `viz.show` a dictionary of names and [Pynapple](https://pynapple.org) objects. All times are in seconds on one clock.

```python
import viz

if __name__ == "__main__":
    session = {
        "lfp": lfp,        # Tsd or TsdFrame
        "units": units,    # Ts or TsGroup
        "trials": trials,  # IntervalSet
        "camera": viz.Video("camera.mp4", t=frame_times),
    }
    viewer = viz.show(session, center=20, span=10, units={"lfp": "µV"})
    viz.run()
```

Any subset works, including a single `IntervalSet` or several cameras. [quickstart.py](basics.md#every-data-type) shows every type at once, and a [NeuroBlueprint project](project.md) opens by the numbers of its subject and session.

- **An array** needs its timestamps: `nap.Tsd(t=times, d=values)`, or `nap.TsdFrame` for several channels. Samples must be real numbers. Pass `np.abs(...)` of a complex wavelet or Hilbert transform to see its magnitude.
- **An NWB file** works directly with `viz.show(nap.load_file(path))` if viz can draw every object in it.
- **Videos** need [one timestamp per frame](video.md#frame-times).
- **Window.** `center` is the middle of the window, where the cursor opens, and `span` is its length. The default window covers the first 10 s, or the whole recording if that is shorter.
- **Units of measure.** `units` names the units of the stored values and converts nothing. Without it, the metadata field `unit` or `units` of a frame counts if all columns have the same one. Without a known unit, only the number is shown.
- **Theme.** The default is `"dark"`. Pass `theme="light"`, or assign `viewer.theme` to change it live.
- **Scripts and notebooks.** In a script, use a main guard, because videos start worker processes, and call `viz.run()` once. In a notebook, end the cell with the viewer and omit `viz.run()`. Click a plot before scrolling or pressing keys.

## Settings beside the data

An input can bring its settings along. Any other object is drawn as viz chooses. The `probe` of this example is a [`viz.Probe`](probes.md) with the contacts of the recording.

```python
session = {
    "position": viz.Path(position, "x", "y", unit="cm", trail=4, color_by="speed"),
    "speed": viz.Traces(speed, unit="cm/s"),
    "lfp": viz.Traces(
        lfp, unit="µV", probe=probe, sort_by="y_um", descending=True, color_by="shank"
    ),
    "units": viz.Raster(units, probe=probe, color_by="region", cmap="tol:bright"),
    "trials": viz.Intervals(trials, label_by="choice"),
    "licks": licks,
}
viewer = viz.show(session)
```

| Input | Data | Options besides `cmap` and `limits` | The same as |
|---|---|---|---|
| `viz.Traces` | `Tsd`, `TsdFrame` | `color`, `color_by`, `unit`, `probe`, `sort_by`, `descending`, `scale`, `threshold`, `threshold_method` | `set_traces`, `sort_by`, `set_scale`, `set_threshold` |
| `viz.Image` | `TsdFrame` | `unit`, `probe`, `statistic`, `scale`, `sort_by`, `descending` | [`set_heatmap`](images.md#images), `sort_by` |
| `viz.Areas` | `TsdFrame` | `color`, `color_by`, `unit` | [`set_areas`](images.md#probabilities) |
| `viz.Path` | `TsdFrame` | `x`, `y`, `z`, `color`, `color_by`, `unit`, `trail`, `reference`, `equal_aspect`, `follow`, `angle` | [`set_state_space`](paths.md) |
| `viz.Raster` | `Ts`, `TsGroup` | `color`, `color_by`, `probe`, `sort_by`, `descending`, `scale` | [`sort_by`](traces.md#range) |
| `viz.Intervals` | `IntervalSet` | `color`, `color_by`, `label_by`, `separate`, `named`, `labels` | [`group_intervals`](intervals.md) |

- The options do what the calls of the viewer do, once, when the figure opens. `color`, `color_by`, `cmap` and `limits` are those of [`set_color`](colors.md), where `color_by` is called `by`. Everything can be changed later, and **Auto** goes back to what viz chooses. Settings without an option here, such as [sizes](colors.md#sizes-and-shapes), have a call.
- `units`, `probes` and `layout` of `viz.show` win over what an input brings.
- An input can take the place of another, as in `viz.Image(session["lfp"])`. It keeps the unit and the probe, and no other setting.
- To see one frame in two ways, give it two names: `{"path": viz.Path(xy, "x", "y"), "traces": xy}`. Views that draw a frame in the same way read it once. A path and traces each read their own part.
- In a file, replace only what needs settings: `viz.show({**data, "units": viz.Raster(data["units"], color_by="region")})`.
- A wrong option raises an error, and no window stays open.
