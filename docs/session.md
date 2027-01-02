# Open a session

Pass a dictionary of unique names and [Pynapple](https://pynapple.org) objects on the same session clock. Give an array its timestamps to make it one: `nap.Tsd(t=times, d=values)`, or `nap.TsdFrame` for several channels. All times are in seconds. This example assumes that `lfp`, `units`, `epochs` and `frame_times` come from one session.

```python
import viz

if __name__ == "__main__":
    session = {
        "camera": viz.Video("camera.mp4", t=frame_times),
        "LFP": lfp,        # Tsd or TsdFrame
        "units": units,    # Ts or TsGroup
        "epochs": epochs,  # IntervalSet
    }
    viewer = viz.show(session, center=600.5, span=1, units={"LFP": "counts"})
    viz.run()
```

- **Inputs.** Any subset works, including a single `IntervalSet` or several cameras. An NWB file works directly with `viz.show(nap.load_file(path))` if viz can draw every object in it. Samples must be real numbers. Pass `np.abs(...)` of a complex wavelet or Hilbert transform to see its magnitude.
- **Window.** `center` is the middle of the window, where the cursor opens, and `span` is its length. The default window covers the first 10 s, or the whole recording if that is shorter.
- **Videos.** Pair each local movie with one finite timestamp per frame, sorted in presentation order. An array works, and so does a `Ts` or `Tsd` with these timestamps. Keep the original recording clock for both video and Pynapple data.
- **Units of measure.** `units` names the units of the stored values and converts nothing. Without it, the metadata field `unit` or `units` of a frame counts if all columns have the same one. Without a known unit, only the number is shown.
- **Theme.** The default is `"dark"`. Pass `theme="light"`, or assign `viewer.theme` to change it live.
- **Scripts and notebooks.** In a script, use a main guard, because videos start worker processes, and call `viz.run()` once. In a notebook, end the cell with the viewer and omit `viz.run()`. Click a plot before scrolling or pressing keys.

## Settings beside the data

An input can bring its settings along. Any other object is drawn as viz chooses. The `probe` of this example is a [`viz.Probe`](probes.md) with the contacts of the recording.

```python
session = {
    "position": viz.Path(position, "x", "y", unit="cm", trail=4, color_by="speed"),
    "speed": viz.Traces(speed, unit="cm/s"),
    "LFP": viz.Traces(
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
| `viz.Image` | `TsdFrame` | `unit`, `probe`, `statistic`, `scale`, `sort_by`, `descending` | [`set_heatmap`](views.md#images), `sort_by` |
| `viz.Areas` | `TsdFrame` | `color`, `color_by`, `unit` | [`set_areas`](views.md#probabilities) |
| `viz.Path` | `TsdFrame` | `x`, `y`, `z`, `color`, `color_by`, `unit`, `trail`, `reference`, `equal_aspect`, `follow`, `angle` | [`set_state_space`](views.md#paths) |
| `viz.Raster` | `Ts`, `TsGroup` | `color`, `color_by`, `probe`, `sort_by`, `descending`, `scale` | [`sort_by`](views.md#scale-and-row-order) |
| `viz.Intervals` | `IntervalSet` | `color`, `color_by`, `label_by`, `separate`, `named`, `labels` | [`group_intervals`](intervals.md#interval-labels-and-lengths) |

- The options do what the calls of the viewer do, once, when the figure opens. `color`, `color_by`, `cmap` and `limits` are those of [`set_color`](views.md#colors), where `color_by` is called `by`. Everything can be changed later, and **Auto** goes back to what viz chooses. Settings without an option here, such as [sizes](views.md#sizes-and-shapes), have a call.
- `units`, `probes` and `layout` of `viz.show` win over what an input brings.
- An input can take the place of another, as in `viz.Image(session["LFP"])`. It keeps the unit and the probe, and no other setting.
- To see one frame in two ways, give it two names: `{"path": viz.Path(xy, "x", "y"), "traces": xy}`. Views that draw a frame in the same way read it once. A path and traces each read their own part.
- In a file, replace only what needs settings: `viz.show({**data, "units": viz.Raster(data["units"], color_by="region")})`.
- A wrong option raises an error, and no window stays open.

## Load a NeuroBlueprint session

`viz.load_session` reads one session of a [NeuroBlueprint](https://neuroblueprint.neuroinformatics.dev/latest/specification.html) project into a dictionary for `viz.show`.

```python
session = viz.load_session("~/data/my_project", 23, 2)  # sub-023, ses-02
list(session)            # ["camera-top", "probe-A_units"]
session["probe-A_units"] = viz.Raster(session["probe-A_units"], color_by="region")
viewer = viz.show(session)

subject = viz.load_subject("~/data/my_project", 23)
list(subject)            # ["01", "02"]
viz.show(subject["02"])  # read now, then kept
```

The `viz` command does the same from any folder of a project. It comes with viz, in the environment where you installed it. In a copy of the repository, `uv run --locked viz` runs it and `uv tool install --editable .` puts it on your path.

```sh
viz                          # list the subjects
viz 23                       # print the folders and files of sub-023
viz 23 2                     # open session 2
viz 23 2 --window 280 300    # open on 280–300 s
viz 23 2 --list              # print the inputs with their types and times
viz 23 2 --only "*units"     # show just these, by name or pattern
viz 23 2 --without speed     # show all but these
viz 23 2 --web               # open in a browser, for when there is no window
viz 23 2 --project ~/data/my_project
```

Outside of a project, `viz` takes the one in the environment variable `VIZ_PROJECT`, unless `--project` tells another.

The tree tells what viz calls each file, after an arrow, or in brackets why it does not open it. It goes by the names alone, so it is quick, and only opening a session tells whether a file is damaged. Folders with many files of other kinds show their count.

```text
~/data/my_project
└── derivatives/sub-023/
    └── ses-02_date-20261015/
        ├── behav/
        │   ├── sub-023_ses-02_camera-top.mp4  → camera-top
        │   ├── sub-023_ses-02_camera-top_data-times.npz  → times of camera-top
        │   └── sub-023_ses-02_camera-side.mp4  (needs its frame times in sub-023_ses-02_camera-side_data-times.npz)
        └── notes.npz  (not read: it is in no folder of the session, such as behav)
```

Files are read from each folder directly inside of the session, in `rawdata` and in `derivatives`. If both have a file of the same name in the same folder, such as `behav`, that of `derivatives` counts. All times of a session are in seconds on one clock.

```text
my_project/
├── rawdata/sub-023/ses-02_date-20261015/behav/
│   └── sub-023_ses-02_camera-top.mp4
└── derivatives/sub-023/
    ├── ses-01_date-20261014/                                 with files like those of ses-02
    ├── ses-02_date-20261015/
    │   ├── behav/sub-023_ses-02_camera-top_data-times.npz    frame times, a Ts or Tsd
    │   ├── behav/sub-023_ses-02_camera-top_data-poses.npz    optional pose, a TsdFrame
    │   └── ephys/sub-023_ses-02_probe-A_data-units.npz       any saved Pynapple object
    └── joined/ProbeA/                                        optional LFP of joined sessions
        ├── eeg.dat
        ├── probe.json
        ├── sessions.csv
        └── sync_map.npy
```

- **Names.** A file is called what its name says beyond the subject, the session and `data-`. These are `camera-top` and `probe-A_units`. Objects in an NWB file keep their own names. If files in two folders have the same name, in one tree or across both, each gets its folder in front, such as `ephys/events`.
- **Videos.** A movie needs `_data-times`, `_data-poses` or both beside its own name, in either tree. [Poses](intervals.md#video-pose-overlays) are in image pixels with one row per frame.
- **What is left out.** One warning lists files that cannot be read or drawn, with the reason. Files of other kinds are passed over. Pynapple before 0.12 saved text in a way that can run code when it is read. viz does not read such files. If you trust one, save it again with `nap.load_file(path, allow_pickle=True).save(path)`. Pynapple before 0.12 may then no longer read it.
- **Units.** The probes come with the LFP of joined sessions below. A unit finds its contact by the metadata field `nearest_channel`, the number of its channel in `eeg.dat` counted from 0, or by the fields of a [shared probe](probes.md). Such units are linked to the probe in their name, or to the only one. They come as a `viz.Raster`, and `session["probe-A_units"].data` is the `TsGroup`.

**LFP of joined sessions.** A recording that joins several sessions stays in one place, such as `joined/ProbeA`. This is a folder with the name of the probe, in any folder of the subject that is not a session. viz takes out the part of the session without reading the rest, and calls it `probe-A_lfp`. It opens as an image in raw counts. `viz.Traces(session["probe-A_lfp"])` draws lines instead and keeps the probe.

| File | Holds |
|---|---|
| `eeg.dat` | Samples by channels as `int16`, without a header |
| `probe.json` | One probe as [ProbeInterface](https://probeinterface.readthedocs.io/) writes it. SpikeInterface saves it with a recording. Since 0.105 it calls the file `probegroup.json`, so copy that one to `probe.json`. |
| `sync_map.npy` | Two columns with the same moments in seconds, on the clock of the probe since the first sample and on the clock of the ADC |
| `sessions.csv` | A row per session, with the columns below |

| Column | Meaning |
|---|---|
| `ses` | The session, such as `02` |
| `start`, `stop` | Its first sample in `eeg.dat` and the one after its last |
| `rate` | Samples per second of `eeg.dat` |
| `offset` | Seconds from the ADC clock in `sync_map.npy` to the clock of the session |

A sample `i` of `eeg.dat` is at `sync(i / rate) + offset` in the session, where `sync` goes in straight lines between the rows of `sync_map.npy` and on beyond them.
