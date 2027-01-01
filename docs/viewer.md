# Viewer guide

Start with [local setup](https://github.com/8Nero/viz/blob/main/README.md#run-locally) and try one of the [examples](examples.md).

## Show a session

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

### Settings beside the data

An input can bring its settings along. Any other object is drawn as viz chooses. The `probe` of this example is a [`viz.Probe`](#shared-probes) with the contacts of the recording.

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
| `viz.Image` | `TsdFrame` | `unit`, `probe`, `statistic`, `scale`, `sort_by`, `descending` | [`set_heatmap`](#images), `sort_by` |
| `viz.Areas` | `TsdFrame` | `color`, `color_by`, `unit` | [`set_areas`](#probabilities) |
| `viz.Path` | `TsdFrame` | `x`, `y`, `z`, `color`, `color_by`, `unit`, `trail`, `reference`, `equal_aspect`, `follow`, `angle` | [`set_state_space`](#paths) |
| `viz.Raster` | `Ts`, `TsGroup` | `color`, `color_by`, `probe`, `sort_by`, `descending`, `scale` | [`sort_by`](#scale-and-row-order) |
| `viz.Intervals` | `IntervalSet` | `color`, `color_by`, `label_by`, `separate`, `named`, `labels` | [`group_intervals`](#interval-labels-and-lengths) |

- The options do what the calls of the viewer do, once, when the figure opens. `color`, `color_by`, `cmap` and `limits` are those of [`set_color`](#colors), where `color_by` is called `by`. Everything can be changed later, and **Auto** goes back to what viz chooses. Settings without an option here, such as [sizes](#sizes-and-shapes), have a call.
- `units`, `probes` and `layout` of `viz.show` win over what an input brings.
- An input can take the place of another, as in `viz.Image(session["LFP"])`. It keeps the unit and the probe, and no other setting.
- To see one frame in two ways, give it two names: `{"path": viz.Path(xy, "x", "y"), "traces": xy}`. Views that draw a frame in the same way read it once. A path and traces each read their own part.
- In a file, replace only what needs settings: `viz.show({**data, "units": viz.Raster(data["units"], color_by="region")})`.
- A wrong option raises an error, and no window stays open.

### Load a NeuroBlueprint session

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
- **Videos.** A movie needs `_data-times`, `_data-poses` or both beside its own name, in either tree. [Poses](#video-pose-overlays) are in image pixels with one row per frame.
- **What is left out.** One warning lists files that cannot be read or drawn, with the reason. Files of other kinds are passed over. Pynapple before 0.12 saved text in a way that can run code when it is read. viz does not read such files. If you trust one, save it again with `nap.load_file(path, allow_pickle=True).save(path)`. Pynapple before 0.12 may then no longer read it.
- **Units.** The probes come with the LFP of joined sessions below. A unit finds its contact by the metadata field `nearest_channel`, the number of its channel in `eeg.dat` counted from 0, or by the fields of a [shared probe](#shared-probes). Such units are linked to the probe in their name, or to the only one. They come as a `viz.Raster`, and `session["probe-A_units"].data` is the `TsGroup`.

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

## Controls

Each input has a view with its name at the top left. The strong line through the time plots is the cursor. A ruler below each column of time plots tells its time in yellow, and the bar at the bottom shows where the window lies in the session.

### Pointer

| Gesture | Effect |
|---|---|
| Point | Read a value. The line beside the name tells the row under the pointer, its value and its unit, and the ruler tells the time and how far it is from the cursor. The other time plots tell their values at the same time, also while you point at the ruler. Without the pointer no value is shown. Gaps and missing values leave it blank. |
| Click | Move the cursor there and select what is under the pointer: a channel, unit, area, event, interval, contact or body part. The other rows step back. A click on nothing lets go. |
| Drag | Move the window. The cursor stays at its time, even out of view. Over a video or a path this moves the picture, and a [path in 3D](#a-path-in-3d) turns. |
| Scroll | Zoom around the pointer. Scroll sideways to move the window. |
| Shift + drag | Measure a time. The ruler tells its length, **L** loops it and `viewer.range` holds its start and end. Double-click it to fit the window to it, and drag either end to adjust it, from any time plot. It stays until **Esc** or the next selection. In a zoomed path in 3D this moves what its box holds. |
| Alt + scroll | Change the amplitude of traces, the range of image colors or the height of ticks. With Shift it is the width of lines or ticks. |
| Double-click | Fit the window to a measured time, or to an interval in its own row. Elsewhere it fits the view: the range of traces or colors to what is in view, which then [holds](#scale-and-row-order), the height of ticks, or the zoom of a video or a path. A path in 3D also turns back to its usual angle. A probe brings all contacts back. Limits and a gain that you set go as well. The time stays, as all plots share it. |
| Click a name | Open or close the [inspector](#the-inspector), which has every setting of that view. |
| Click the name of an axis | Look along it in a [path in 3D](#a-path-in-3d). Click it again to turn back. |
| Drag a name | [Move the view](#arrange-the-views), or put a trace on top of another view. |
| Right-click | A name offers **Inspect**, **Fit to the data**, **Fill the window**, **Hide** and [**Copy as Python**](#copy-as-python). An interval offers **Fit interval** and **Copy as Python**. |
| Drag a dashed line | Move the [threshold](#thresholds), as far as the row of its trace goes. |
| Drag a border | Resize the views on both sides. |
| Corner tools | Fill the window with the view under the pointer, or close it with **×**. A narrow view has only the **×**. |

Within 6 pixels, a click takes the cursor exactly to an event, to a spike of the unit under the pointer, or to the start or end of the interval under the pointer. On a [path](#paths) it goes to the time of the nearest sample.

**Samples.** Zoom in until the samples of a trace are 22 pixels apart, and each gets a dot. The line between them steps back, because it only tells their order. It stays as it is for `"steps"` and for a trace colored by its value. The cursor then goes from dot to dot: a click takes it to the nearest sample of the trace under the pointer, and **←**, **→** and a drag on the ruler to those of the view clicked last. After **Esc** the arrows and the ruler move freely again. Playback always does. Zooming in ends at ten samples of the fastest trace, or at 10 ms if that is longer and there are events, intervals or videos.

**Ruler.** Drag it to move the cursor in a window that holds still. Click the yellow time to type an exact one, then press Enter. If the cursor is out of view, its time waits at that edge with an arrow, and a click goes there.

**Bar.** From left to right it has play, buttons for **←** and **→** around what they step through, such as `unit 5`, where a click goes to the next view like **Tab**, the [session](#the-session), the length of the window, the playback speed, an arrow for the session rows and [Find](#find).

- **Session.** The box is the window. Drag it to move the window together with the cursor. A click goes to that time, or to the event or interval under the pointer. Cmd or Ctrl with scroll [zooms](#the-session) the session.
- **Window length.** Drag it, or click and type one, such as `2`, `250 ms` or `5 min`. The cursor keeps its place, as with **−** and **+**, and the [same limit](#pointer) holds. A double-click brings back the length that the figure opened with. A narrow window leaves it out.
- **Speed.** Drag it, or click and type one. A double-click plays in real time.
- **Loop.** While a loop is on, its icon turns it off.

### Keys

| Key | Action |
|---|---|
| Space | Play or pause |
| ← → | Previous or next spike, event, interval, frame or sample |
| Shift ← → | Step a whole window |
| Cmd ← → | Previous or next start or end in the view that Tab or a click chose last: of its intervals, or of the epochs in its `time_support` |
| Tab, Shift Tab | Go to the next view or the one before. The keys, an open inspector and a view that fills the window follow, and the bar shows its row |
| ↑ ↓ | Select another row of the view clicked last |
| − + | Zoom time out or in |
| [ ] | Slower or faster playback, from 0.25× to 4× |
| Home End | Start or end of the data |
| L | Loop the measured time or the selected interval, else the interval at the cursor, else the window. Again to stop |
| I | Open or close the [inspector](#the-inspector) of the view that Tab or a click chose last |
| D | Show or fold the rows of the [session](#the-session) |
| F | Fill the window with the view clicked last, and back |
| G | Keep the [guides](#guides) of the view clicked last on screen, or leave them to the pointer |
| Shift G | The same for all views |
| E | Begin or end to [edit the intervals](#edit-intervals) clicked last |
| 1 … 9 | While you edit, label the measured time or the selected interval |
| 0 | While you edit, clear the measured time or the selected interval |
| A | While you edit, add the measured time as an interval |
| Delete or Backspace | While you edit, delete the selected interval |
| Cmd Z, Shift Cmd Z | Take back the last edit, or make it again |
| Cmd S | [Save](#edit-intervals) the intervals under edit, or those clicked last |
| R | Reset the window and all views. The cursor stays at its time. The window is the one that the figure opened with, or as long a one around the cursor if that lies elsewhere. The loop ends, traces and images take the range of the whole session again, and videos and paths do what they do on a double-click. The contacts of a probe stay. The timeline shows the whole session again. The same as `viewer.reset()` |
| Backspace | Go back to the view before the last jump. After **R** this brings back the window and the loop, but not the ranges |
| Cmd C | [Copy the selection as Python](#copy-as-python) |
| / or Cmd K | [Find](#find) anything |
| ? | See all keys and what the pointer does |
| Esc | Close or let go, one thing at a time: a list or menu, a drag, the selection or the measured time, the edit of intervals, a view that fills the window, the inspector, the view that the arrows step through and the session rows. Letting go of a selection also gives the arrows back to time |

Ctrl works like Cmd. Letters and signs follow what your keyboard types, whatever its layout. Hold an arrow, `+` or `-` to repeat it. In an open menu or list the arrows and Enter move and choose.

**← and →** step through the view of the selection, else through the one clicked last. Before the first click that is the first time plot. They go to the spikes of a selected unit, to events, to the starts of intervals, to video frames or to the [samples](#pointer) of a trace that is close enough to show them, if the next one is within a quarter window. For anything else, such as a trace from further away, a path, a measured time or a raster without a selected unit, they move the cursor and the window by a quarter window. **Tab** goes around all views as they lie on screen, and then to events and intervals that are hidden but still drawn over other views or in the bar. A group begins with the unit that was selected there last, else with its top one. The name of the view is bright until **Esc**, and its timestamps take the bar. **Esc** gives the arrows back to time, until the next click or Tab. The selection goes along, and so does a loop around a selected interval.

**Backspace** pauses and brings back the cursor, the window and the loop from before the last jump, up to 50 times in a row. Ranges and gains stay as they are. Jumps are Home, End, Cmd ← →, a reset, a typed time, a framed interval or measured time, a move in the session, and a time, event or interval chosen in [Find](#find) or the inspector. Steps with the arrows and clicks in a plot are not.

### Playback

- **Window.** The window holds still until the cursor gets to its usual place. This is where you last put it, kept between 20 and 80% of the width. Then the window moves along until the end of the data.
- **Loop.** At the end of the loop, playback goes back to its start. The window holds still if all of the loop is in view, and else goes back with the cursor. **←** and **→** take a loop around the selected interval along.
- **Past the loop.** If you go past its end in any other way, the loop stays set, and playback runs on to the end of the data. From there **Space** starts over at the loop, or at the start of the data without one.
- **Videos.** Each shows the last frame at or before the cursor. Before its first and after its last timestamp it says **Outside recording**. Playback skips frames that take too long to decode. While you drag, the previous frame stays until the next one is ready.
- **Errors.** If an input cannot be read, its own view tells why. Where it lies on top of another view, that one tells only the name of the input and the kind of error. If its own view is hidden, bring it back from the [session rows](#the-session) to read the reason. Everything else goes on, including playback.
- **Reading again.** The next seek or pause tries the input again, and so does playback after a second or more. The message stays until a read works. A movie that is damaged or has the wrong number of frames is not opened again, so correct it and open a new viewer.
- **Errors while drawing** appear at the top of the window until the next seek, and can pause playback.

### The session

Press **D** or click the arrow in the bar. Each input has a row with its own timestamps from start to end: samples, frames and events one by one, and intervals in their colors. Where events crowd, height is how many. Where samples or frames crowd, height is their rate on a log scale from 1 Hz to 10 kHz, so a slow signal has a thinner bar than a fast one. The time between epochs stays empty, and a thin line joins the single marks of one. A [probe](#shared-probes) has no times, so its row stays empty. The rows take at most half of the window, and the rest scrolls.

![The session open below the plots, with one row for each of six inputs. The pointer reads an interval.](images/session.png)

- **Highlight.** The bright row is that of the view that the keys act on.
- **Point** at a row to read how much the input holds, such as **12 units**, and the nearest event or interval, the firing rate of a group or the sampling rate of a signal, beside the time below the rows. A click goes there and selects it, so **←** and **→** carry on from it, even without a view. In an open row without one there, it lets go of what is selected in another input. A drag moves the cursor.
- **Zoom.** Hold Cmd or Ctrl and scroll over the rows or the bar to see a part of the session around the pointer, and scroll sideways to move along. The window of the plots stays as it is. A thin line at the upper edge tells which part of the session is on show. You can zoom in until single timestamps stand apart, also far into the window. When the window leaves that part, the timeline brings it back into the middle. A part shorter than two windows follows the cursor instead. It holds still while you drag or if you look elsewhere during playback. Double-click or press **R** for the whole session.
- **Eye.** Hide a view or bring it back. A click on the name of a hidden one shows it, too.
- **Drag a name** to give the view a [place](#arrange-the-views).
- **Folded.** The bar shows the timestamps of one input: that of the view that Tab or a click chose last, also a click in the open rows. At first this is the first `IntervalSet`, else the first events, else the first samples. **L** prefers an interval of the set in the bar to one of the others.

The spike times of a group in a file are read once in the background, after the first window. If that fails, the row tells why. Click it to try again.

### The inspector

The inspector at the right edge tells what a view is, how it looks and what its rows hold. The plots make room for it. Drag its left border for more room or double-click the border for the usual width. While it is open, a click on another plot or name takes it there. Close it with **×** or **I**.

![The inspector of twelve units next to the plots, with a list of color maps that previews in the raster](images/inspector.png)

The ruler icon at the top keeps the [guides](#guides) of the view on screen. Below it every inspector has the same order, with a line between two parts:

1. **What is shown:** the way to draw it, the range and thresholds of traces, the labels of intervals.
2. **How it looks:** colors, the range of an image and the **Style** of the marks.
3. **Other views:** what lies on top, the probe and where else intervals show.
4. **Rows:** a table of all rows, then the fields of the selected one.

The line below the name counts the rows, such as **3 of 12 units** when some are hidden. Rest the pointer on it for the type of the data and the time that it covers. Every setting starts automatic. Sizes then show no number, and most others show what viz chose. Sizes and the range of traces go on fitting the plot until you change them.

| Control | Use |
|---|---|
| A field with an arrow | Opens a list. Rest the pointer on a color or map to see it in the plots, and click to keep it. Lists of more than 12 entries have a search field. **Auto** below a list goes back to what viz chooses. |
| A number | Drag it sideways, or click to type it and press Enter. For automatic leave it empty or double-click. |
| Two handles | The ends of a **Range** in a histogram of the values, or of the filter in a column head. Double-click for automatic. |
| **Style** | Opens the shape, width, height and opacity of what is drawn, the **Names** on intervals or the **Equal axes** of a path. A number beside it, as in **Style 2**, counts what you changed, and resting the pointer on it tells what. **Auto** takes all of that back. |
| An arrow in the head of a table | Filters the rows by this column and colors them by it. Units can also lie on its scale, and intervals can have its values as [labels](#interval-labels-and-lengths). |
| A small square | The color of a row, label, layer or body part. Click to change it. The square of an interval changes its whole label. If all rows have the same color, point at a row to see its square. |
| An eye | Hides a row, label or layer. Alt-click shows only this row or label, and a second Alt-click brings all back. Shift-click on the eye of a channel or unit does the same to all rows since the last eye that you clicked. |
| The eye in the head of the table | Hides all rows, to pick a few of many channels. It is crossed as long as any row is hidden, and a click then brings all back. |

**On top** lists the [layers](#layers) over a plot, and **Add** offers the other inputs that fit there.

**Rows and fields.** The table has a row for each channel, unit, contact or interval and a column for each field. Columns beyond the edge come in view with a sideways scroll, **Shift + scroll** or a drag of the bar below the heads, while the names and the eyes stay in place. Rest the pointer on a column head for the range of all rows. Point at a row and it stands out in the plots, while the others step back. Click it to keep that, and to see below the table what it has no room for. Rest the pointer on a value for its whole text or all of its digits.

- Until you choose, viz shows up to six fields, always with those that sort and color the rows. Click the **+** at the right of the search bar to search and tick others. A new one becomes the last column. Fields that hold an array, such as a waveform, are drawn for the selected row.
- **now** is the value at the cursor. For stacked areas, **in view** is the mean of all samples in the window. For intervals and events viz adds their times and lengths.
- Click a column head, or a field of the selected row, to sort by it. A second click turns the order around, and a third brings back the original one. Channels and units in the plot follow. A head with a line of colors below its name gives the rows their colors.
- **Filters.** The arrow beside the name of a column keeps the rows with some labels, such as `CA1`, or with a number between two handles, such as a rate above 1 Hz. Alt-click a label to keep only that one. Several columns count together. A funnel then takes the place of the arrow, and the line below the name of the view tells how many are left, such as **8 of 12 units**. Rows without a value do not pass a range. The eyes still hide single rows, and the eye of one that a filter leaves out brings it back and ends that filter. In a view that follows a probe the filters choose among the rows of the kept contacts.
- Hidden rows stay at the end of the table in gray. Intervals have no eyes of their own, and a filter hides them in every plot.
- The search bar above the table finds a row by its name, or by a text in one of the fields on show, such as `CA1` or `layer 5`. The eye beside it hides all other rows in the plot, and a second click brings them back.
- Click a row to select it. An interval or event also moves the cursor to its start.

![The list behind the arrow of the column rate, in the inspector of 20 head direction units. Its filter keeps the 12 units above 4 Hz, and the others are gray at the end of the table.](images/column-head.png)

```python
viewer.inspect("units")  # without a name it closes
viewer.show_fields("units", "depth", "region", "waveform")
viewer.set_columns("units", [0, 3, 7])  # only these units, like the eyes in the table
viewer.set_columns("units", [])  # none of them. Without a list all are back
viewer.filter_rows("units", "rate", low=1)                      # at least 1 Hz
viewer.filter_rows("units", "region", labels=["CA1", "CA3"])    # and in one of these
viewer.filter_rows("units")                                     # no filter any more
viewer.filter_rows("lfp", "depth", high=400)                    # channels have the same
```

### Find

**/** opens one list over the plots. With nothing typed it begins with what you can do with the interval and the view clicked last, then has every input. The last line, or **?** in the plots, leads to all keys and what the pointer does. Type to search, then take a line with Enter or a click. **Esc** or a click beside the list closes it.

- **A name** finds a view, also a hidden one, and opens it with its inspector.
- **A label** finds units, columns, contacts, body parts and intervals, such as `units 12`, `ca1` or `laps left`. Taking one selects it, shows it again if it was left out and goes to the start of an interval. Intervals that a label or a length hides are not searched, so bring those back in the inspector first. The list has 40 rows at most and tells how many more there are.
- **A number** goes to that time in seconds. It also finds rows by their name, but no label such as `CA1`. After a word it finds a label with both, such as `layer 5`.
- **An action** without a key: the [dark](images/viewer-dark.png) and [light](images/viewer-light.png) themes, the kept contacts and the orientation of a probe, and the resets of the layout and of sizes, ranges and colors.

### Copy as Python

**Cmd C** copies the selected data, such as `session["units"][12]`, `session["lfp"].loc[40]`, `session["laps"][3]` or `nap.IntervalSet(3.2, 4.1)` for a measured time. With nothing selected it is the `viewer.seek` that goes to the cursor. **Copy as Python** in the menu of a name copies what is selected there, or else the whole input.

**Copy the layout and look as Python** in [Find](#find) writes one call for each thing that differs from what `viz.show(session)` does by itself. Run it on a viewer of the same session, units and probes to get the same picture. `viewer.code()` returns this text, and `viewer.code(selection=True)` returns what **Cmd C** copies.

[Settings beside the data](#settings-beside-the-data) belong to the session, so the code has only what was changed since, and the data of such an input is `session["units"].data`.

The code leaves out the time, the pan and zoom of pictures and the settings of looks that are not on show. It keeps the angle of a path in 3D. A comment stands for what no call can say, such as which of two columns with the same label is hidden. The clipboard works in a desktop window. A notebook cannot reach it, so print `viewer.code()` there.

## Arrange the views

One or two pictures, which are videos and paths, begin at the left of the time plots, and three or more above them. Events and interval sets have thin rows. A probe stands directly left of the time plots, and the other views share what is left. Put above or below other views it [lies on its side](#shared-probes).

Drag a view by its name. An outline and a few words tell where it would go. **Esc** cancels the drag.

- **A side of another view** splits that space.
- **An edge of the window** puts the view along the whole edge.
- **The middle of another view** puts a single trace [on top](#layers) if it fits there, and closes its own view. Any other two views swap places.

![The speed trace held over the raster. The outline and the words tell that it will lie on top of the units.](images/layer-drop.png)

Time plots side by side can have different widths. They always show the same window. **Reset the layout** in [Find](#find) returns to the layout that the window opened with, closed views included.

In Python, a layout is a list of names from top to bottom. A tuple puts names side by side. Either one can hold the other:

```python
viewer = viz.show(session, layout=(["camera", "position:path"], 2, ["trials", "units + speed"]))
viewer.set_layout(["trials:60", "LFP:image", "units"])
viewer.set_layout()  # all views in the default arrangement
```

| Part of a layout | Meaning |
|---|---|
| `"position:path"` | How to draw a frame: `traces`, `image`, `areas` or `path` |
| `"units + speed"` | Speed on top of units |
| `2, [...]` | A share of the space for what comes next. The others have 1 |
| `"trials:60"` | The pixels of a thin row, from 20 to 400 |

Views that a layout leaves out are hidden. A layout with a mistake raises an error and changes nothing. `viewer.hide(name)` and `viewer.show(name)` close a view and bring it back to its place. `viewer.maximize(name)` fills the window with a visible view and `viewer.maximize()` brings the others back.

By default, [three cameras lie above licks and trials](images/gallery-ibl-layout.png).

### Guides

The view under the pointer shows what its height means. Guides keep that on screen, with the same marks and without changing the size of the plots.

- **Values.** A single trace, areas and rows on a scale have lines across the plot with their values at the right edge. The lines pass behind traces and spikes, and over areas and images. A path has ticks at the left and the lower edge that follow its zoom.
- **Names.** A stack, a raster and an image have the names of their rows at the left edge. The scale bar of a stack moves to the row under the pointer.
- **A path in 3D** needs room for its values. Under the pointer it shows the names of its axes, and with guides also their values, each at a line of a grid on the walls.

**G** switches the guides of the view clicked last and **Shift G** those of all views. The ruler icon in the [inspector](#the-inspector) does it for the view it tells about. Intervals and single events have none. At first only the pointer shows them, except for the scale: traces always have a scale bar in the corner, which the values of a single trace replace, and images the values at the ends of their colors beside the name. Rows that are fitted one by one have no scale in common, so their bar comes with the pointer. One value of each axis has the unit.

```python
viewer = viz.show(session, guides=True)  # in all views
viewer.show_guides("lfp", False)         # but not in this one
viewer.guides = False                    # in none
```

![A path with ticks along two edges beside time plots with values at the right edge and row names at the left, with one speed sample read under the pointer](images/guides.png)

Traces and rasters start below the name of their view, so that the first row is as readable as the others. A view lower than 100 px has no room for that and uses its whole height. Images, areas and intervals in one row always do. Several rows of intervals start below the name too.

### Layers

Each input starts with its own view. A layer places it in another view as well. Drag the name of a single trace onto a plot, or use **On top → Add** in the inspector, which lists all inputs that fit. In Python:

```python
viewer.add_layer("raw", source="filtered")
viewer.hide("filtered")
viewer.add_layer("raw", source="trials")
viewer.add_layer("licks", source="trials")
viewer.group_intervals("trials", "choice")
```

![Raw and filtered traces above lick ticks, with aligned teal and orange trial bands and one cursor](images/layers.png)

The two lines keep their own sample times and share one value scale. The gap comes from their time support. In the inspector of **raw**, the eye beside **trials** hides the bands there and keeps them on **licks**. Click the name **trials** to go on to its own inspector, where the eye beside a label [filters those trials](#interval-labels-and-lengths) everywhere.

| Plot | What can lie on top |
|---|---|
| A single trace | Other single traces. Known units must agree. Unknown units join the shared scale. |
| Traces and events | Interval sets, as bands behind the data. |
| A raster of units | A single trace, with its own color and a scale of its own over the whole height. |
| An image on a scale | A single trace in the same or an unknown unit, such as the true heading over a decoded one. |
| Any image and areas | Interval sets, as strips at the bottom edge. |
| An interval set | Other interval sets, each in a narrow lane. |

| Call | Effect |
|---|---|
| `viewer.set_layer_visible("raw", "filtered", False)` | Hide just this line. Pass `True` to restore it. The view's own line can be toggled too. |
| `viewer.remove_layer("raw", "filtered")` | Remove this placement. The source stays available. |
| `viewer.select_interval("raw", "trials")` | Choose the interval set that **L** loops over this view. |

The first interval set also shades the other time plots faintly behind their data, as long as its own view has a place. **Shown on** in the inspector of a set lists where else it is: **All others** is this shade, and each plot below it can have the stronger bands of a [layer](#layers). **Auto** goes back to what viz chooses. In Python, `viewer.shade(name, False)` switches the shade for any set. A selected interval of any set shades every other time plot in its own color, fainter than its band. Over an image only its two edges show.

## Shared probes

Use one `viz.Probe` for all views on the same physical probe. Give each recorded contact an ID, a position in µm and the ID of its shank. Each row of `xy_um` is an (x, y) pair. Higher y appears toward the top. Omit `shank_ids` for a single shank. If some shanks have no contacts, pass the IDs of all of them in their order, such as `shanks=range(4)`, to see those as well.

```python
probe = viz.Probe("Probe A", contact_ids=ids, positions=xy_um, shank_ids=shanks)
lfp.set_info(contact_id=contacts_in_lfp_column_order)
units.set_info(peak_contact=contacts_in_unit_index_order)
viewer = viz.show(
    {"LFP": lfp, "Units": units},
    probes={"LFP": probe, "Units": probe}, units={"LFP": "µV"},
)
viewer.set_color("LFP", by="shank")
viewer.set_color("Units", by="shank")
```

| Input | How rows match contacts |
|---|---|
| `TsdFrame` | Give each original column a distinct `contact_id`. Without this field the original column labels must be contact IDs. A subset or a reordered frame works. |
| `TsGroup` | Give each unit a `peak_contact`. Multiple units may share a contact. Alternatively supply `x_um`, `y_um` and, for multiple shanks, `shank`. The nearest contact on that shank wins, breaking ties in probe order. |

Use unique integer or string contact IDs across the whole probe. Match the ID types exactly. Supplied shanks must agree with the contacts. Both views get the fields **shank**, **x_um** and **y_um** for sorting and coloring, and **shank** has the same colors in all of them.

![A probe with four shanks beside the LFP traces and the raster, each shank in its own shade of blue. The contact of the selected unit is white.](images/linked-probe.png)

Each probe is a view with the name you gave it, so `hide`, `show`, `maximize`, `inspect` and layouts take that name. It must differ from the names of the inputs. In the [four-shank example](https://github.com/8Nero/viz/blob/main/examples/linked_probe.py), 384 channels are stored in shuffled order. Both views use shank colors and depth order to show the same traveling burst.

- **Drag a box** to keep its contacts in every view that follows. **Esc** cancels the box. An empty one or a double-click brings all contacts back.
- **Click the number at the tip of a shank** to keep only that shank. Shift-click adds or drops it. A second click brings all back.
- **Click a contact** to select it and its row in the other views, or the first of several units on it. Selecting a channel or a unit marks its contact in turn. Hovering highlights the contact and all of its rows without a click, and the name line tells them. The selection is dropped once its contact or row is left out.
- **The table of contacts.** Click the name of the probe for a list of all contacts with their shank, position and rows. Its heads, eyes and search work as [for channels](#the-inspector), but for every view that follows: filter **y_um** to keep a range of depths, or hide a broken contact with its eye. A box or a shank picked on the probe replaces that choice, and ends a filter that it does not fit.
- **On its side.** By itself the depth goes along the longer side of the view. Drag the name of the probe to the top or bottom edge of the window, or pass a layout such as `["Probe A", "LFP", "Units"]`, and the probe lies in a [low row](images/probe-on-its-side.png) with its tips at the left. **Stand Probe A upright** and **Lay Probe A on its side** in [Find](#find), or `viewer.set_orientation("Probe A", "upright")`, keep it **upright** or **sideways** wherever it is.
- **LFP or units.** The probe shows one input at a time, with its name beside that of the probe. A bright contact has a row on show there. A faint one is left out or skipped by **Every**. A dim one has no row in this input, such as a contact without a unit. Click the name of the input to choose another, or use **Shows** in the inspector or `viewer.set_probe("Probe A", shows="Units")`. Until you do, it is the first view that follows, and an image only without any other.
- **Density of units.** While the probe shows units, bars beside each shank tell how many lie at each depth. Every unit on show is one piece in its own color, so a bar also tells which labels meet there.
- **Colors.** The rows of the first probe are blue, those of the second one ochre, then teal and purple. Colored by **shank** they have shades of that color, from the first shank to the last. A contact has the color of its row in the input on show, or gray without one. Of several units the first one on show gives the color. **Color** or `viewer.set_color("Probe A", by="y_um")` follows a position instead and changes nothing else. A probe that shows no input has the colors of the depth.
- **Every … depths** in the inspector shows every nth depth row from the lowest selected row on each shank. The contacts in between turn faint as long as the probe shows a frame. The raster keeps all units in the selection. The head of the inspector tells how many contacts are kept.
- **Follow the probe.** The switch **Follows** in the inspector of a view tells whether its rows follow the probe named beside it. Turn it off to keep the current rows. Hiding a channel by hand turns it off too, while the units go on following. A [filter](#the-inspector) does not: both count together. Click the name to open the probe.
- A view without any rows left stays in place and stops its data reads. Paths keep their X and Y columns.

In Python, `viewer.select_contacts("Probe A", ids, step=4)` sets the selection and the step, and `viewer.filter_rows("Probe A", "y_um", low=200, high=400)` keeps the contacts at these depths. The probe is its name or the object. Pass `targets=["LFP"]` to leave other views unchanged. `viewer.selected_contacts(probe)` returns the kept contact IDs in probe order, before the step. `viewer.select_contacts(probe)` restores all rows and targets.

**Open Ephys and Kilosort4.** Use the geometry for the recorded stream. For example, [ProbeInterface's Open Ephys reader](https://probeinterface.readthedocs.io/en/main/neuropixels_readers.html) reads the experiment's `settings.xml`. Its [probe attributes](https://probeinterface.readthedocs.io/en/main/api.html) include `contact_ids`, `contact_positions`, `shank_ids` and `device_channel_indices`. Use the device mapping and your preprocessing column order to match the LFP. For sorted units, follow the [Kilosort channel map](https://kilosort.readthedocs.io/en/latest/export_files.html) back to the sorter input and then to contact IDs. Keep the same coordinate origin for contact and unit positions.

## Colors

One call colors an input wherever it is drawn, with any color or map that [cmap](https://cmap-docs.readthedocs.io) knows. The inspector has the same choices under **Color**.

```python
viewer.set_color("speed", "tomato")                        # one color
viewer.set_color("speed", cmap="crameri:batlow", limits=(0, 40))  # its values from 0 to 40
viewer.set_color("units", by="region", cmap="tol:bright")  # a metadata field
viewer.set_color("units", {12: "gold"})                    # only this unit
viewer.set_color("units")                                  # viz decides again
```

| Input | Automatic | What `by` can follow |
|---|---|---|
| `Tsd` | One color | `"value"` |
| Traces of a `TsdFrame` | One color, `"each"` for states | `"each"` or a metadata field |
| Image | `"value"` | |
| Areas | `"each"` | A metadata field |
| Path | One color | `"time"` along the trail or the name of a `Tsd` input |
| `TsGroup` | One color | `"each"` or a metadata field |
| `Ts` | One color | |
| `IntervalSet` | Its label, else one color | `"length"` or a metadata field |
| Pose of a video | `"each"` | |
| Probe | The `"rows"` of the input that it [shows](#shared-probes), else `"y_um"` | `"rows"`, `"shank"`, `"x_um"` or `"y_um"` |

- Without `cmap`, the values decide: separate colors for labels, coolwarm for values around zero, inferno for probabilities, viridis for other numbers and a cyclic map for angles. An input with the unit `rad` or `deg` is an angle. So is a metadata field whose name says so, such as `preferred_direction` or `phase_deg`. The colors of an angle span one turn unless you pass `limits`.
- `cmap` takes a name such as `"viridis"`, `"viridis_r"` or `"colorbrewer:set2"`, a list of colors or a `cmap.Colormap`. `"viz"` holds the label colors of the theme, and `"probe1"` to `"probe4"` the shades for the shanks of a [probe](#shared-probes).
- `limits` are the values at the ends of the map. Values beyond them take the color at the end, and a cyclic map starts over there. Without limits a field spans all of its values, or for lengths all but the longest 3%. An image spans what was [in view](#images) so far. A line colored by its values spans the first window that has any.
- Fields with the same labels give them the same colors in every input, until you choose others for one of them. A field whose labels are all [states](#probabilities) has the colors of these states.
- A dict colors only what it names, whatever the others follow. Its keys are columns, units, body parts or the labels of intervals. With `by="region"` they are the labels of that field. `None` takes a color back.
- Missing values are grey. Lines, ticks and bands leave out the part of a map that would vanish against the background.
- An image, the traces and the path of one frame keep separate choices.

## Sizes and shapes

`viewer.set_marks` sets factors on the automatic sizes, so that the marks still follow the plot when it changes. What you leave out is automatic.

```python
viewer.set_marks("units", height=0.6, width=2)
viewer.set_marks("signals", shape="steps", width=1.5, opacity=0.7)
viewer.set_marks("camera", brightness=1.4)
```

`shape` draws traces as a `"line"`, as `"steps"` that hold each value, or as `"dots"` alone. A window with more than two samples per pixel always shows the line. Videos take `brightness` and `contrast`, intervals only `opacity`.

## Kinds of views

### Scale and row order

- **Range** is that of the whole session, so a window looks the same whichever way you got there. It leaves out rare values far beyond the middle 99%, such as artifacts. A bright mark along the upper or the lower edge tells where a line leaves the plot. Of long recordings viz looks at pieces spread over the session. Double-click the plot to fit the range to what is in view. It then holds wherever you go, with bright numbers in the inspector and a bright scale bar, or bright values where guides or the pointer show those. Double-click the range or press **R** for that of the session.
- **A range of your own.** The inspector has a histogram of the values, of a recording on disk from the same pieces. Its handles are the range. Rare values such as ripples can lie beyond them, so drag a handle out to take them in, or type the number below. The histogram of a stack is about all rows on show, or about the selected one, and its handles move together.
- **Shared** compares amplitudes across the channels of a stack. The middle of each row is zero. Channels that lie far from zero for how much they change, such as 1000 ± 1, would be flat lines, so each one has its own middle. They still share one range. **Each row** fits each channel separately, and the handles and the number below them are a common gain. The range of a stack follows the channels on show, so type one to keep it while you hide some.
- **Crowded rasters.** Where the ticks of a unit would run together, each pixel has one tick, and the more events it stands for the stronger it is. The strongest stands for three times the rate of the fastest unit on show, so the same strength means the same rate at every such zoom and anywhere in the session. Zoom in for single ticks at full strength.
- **Alt + scroll** over the plot changes the amplitude of either kind and of a single trace. At a high gain a peak can extend into a neighboring row.
- **Sorting.** Click a head of the table in the inspector. A second click turns the order around and a third restores the given one. A click on the first head turns the given order around. To sort by a field without a column, tick it in the list of fields or click it below the table for a selected row. Equal keys keep their source order, and missing entries come last. Each row keeps its color when it moves.
- **On a scale.** Click the arrow in the head of a number and turn on **Place rows on its scale**. Each unit of a raster then lies at its value, such as a depth or a preferred direction. Another click on that head turns the scale around. Units without a value stay below the scale. An image with numbers as columns has the line **Rows → On a scale** instead.

```python
viewer.set_scale("skeleton", "independent")  # each row for itself
viewer.set_scale("lfp", locked=True)         # keep the present range
viewer.set_scale("lfp", limits=(-500, 500))  # fixed limits in source units
viewer.set_scale("lfp", gain=2)              # twice as high as the fit
viewer.refit("lfp")                          # fit what is in view and hold that
viewer.sort_by("lfp", "group")
viewer.set_color("lfp", by="group")
viewer.sort_by("units", "preferred_direction", scale=True)
viewer.set_color("units", by="preferred_direction")
```

For descending order, pass `descending=True`. On a scale the highest value is on top anyway. There pass `descending=False` to have the lowest one on top, such as for a depth below the surface. Pass `None` as the field to restore source order.

### Thresholds

A threshold is a dashed line across a trace, or across the row of a column. Click the histogram in the inspector, between the handles of the range or beyond them, to put one on a single trace or on the selected row. Drag the line there or in the plot, or drag or type its number. Double-click it in the inspector to take it away.

The plot is shaded where Pynapple's `Tsd.threshold` finds something, and follows the line while you drag it. The button beside the number tells how much of the recording that is, such as **12 % above**. Click it for what lies below the line instead. Of a long recording this is an estimate from the same samples as the histogram. The icon beside it copies the Python for a notebook, such as `session["speed"].threshold(5.0, "above").time_support`.

```python
viewer = viz.show({"speed": viz.Traces(speed, threshold=5), "runs": nap.IntervalSet([], [])})
viewer.set_threshold("speed", 2, "below")
rests = viewer.threshold_intervals("speed")  # of the whole recording
```

To correct what is found, [edit](#edit-intervals) a set of intervals and choose the threshold under **Replace with**. The set can be empty at first, as `runs` is here. It is a copy, so moving the line later never touches your edits. A set with labels does not take these intervals, because they have none, and a trace on disk is not in the list. For that call `viewer.take_intervals("runs", "speed")`, which reads all of it.

The columns of a `TsdFrame` have their own: `viewer.set_threshold("metrics", {"theta": 0.5})`, then `viewer.threshold_intervals("metrics", "theta")`. `viewer.thresholds` and `viewer.threshold_methods` give all of them.

A detector of your own can follow the line too:

```python
def changed(change):
    if "thresholds" in change or "threshold_methods" in change:
        found = viewer.threshold_intervals("speed")
        viewer.replace("runs", found.merge_close_intervals(0.2).drop_short_intervals(0.5))


viewer.on_change(changed)
```

This replaces all of `runs`, so do not edit them by hand as well. The function runs on the thread that draws and has the whole recording to go through. If it takes longer than a few milliseconds, the drag stutters.

### The looks of a TsdFrame

The first line of the inspector has every way to draw a `TsdFrame`, always in the same order. The columns decide which of them it opens as:

| Columns | Opens as | Also |
|---|---|---|
| Most frames | **Traces** | **Image**, **Path** |
| Up to 12 names that [add up to one](#probabilities) | **Areas** | **Traces**, **Image**, **Path** |
| Others that add up to one: more names, or even steps of a number | **Image** | **Traces**, **Areas**, **Path** |

**Areas** needs floats that add up to one, because only those fill the plot, and **Path** needs two columns with different names. Every look keeps its own settings. [frames.py](examples.md#every-kind-of-tsdframe) shows them all.

### Images

Choose **Image** in the inspector of a `TsdFrame`, or call `viewer.set_heatmap(name)`. **Traces** or `viewer.set_traces(name)` switches back. The time window, the columns, the row order and the intervals stay in place. To compare an image of all channels with traces of the first five, pass the same frame twice.

```python
viewer = viz.show({"Image": frame, "Traces": frame})
viewer.set_heatmap("Image")
viewer.set_columns("Traces", frame.columns[:5])
```

- **Columns.** If the rows get too small, hide columns with the eyes in the table. In Python, pass original labels to `viewer.set_columns(name, columns)`. The first label goes at the top. Restore all columns with `viewer.set_columns(name)`. The table tells duplicate labels apart by position. Python selections require unambiguous labels.
- **Cells.** On a regular clock each sample has a cell around its time. Neighbors meet halfway. A cell stops at the end of the time support, and a step longer than usual leaves a gap.
- **Bins.** If samples are closer together than pixels, or their clock is irregular, the image has bins as wide as a pixel, at fixed places in session time. The first and last bins use only samples inside the window. Samples with the same timestamp all count.
- **A regular clock** has more than half of its steps in and around the window within half a step of their median. Repeated timestamps do not count.
- **Missing values.** An empty bin shows the background, and so does a channel without a finite value in it. Zero has a color.
- **Mean** averages finite samples per channel in each bin. Choose **RMS** or pass `statistic="rms"` for the root mean square when opposite signs would cancel. A single sample then shows its magnitude.
- **Range.** One range for all rows spans the values of the whole session, in cells as long as a pixel of the first window. The values at its ends stand beside the colors. Rare values far beyond the middle 99%, such as an artifact, are left out and get the color of the end. Probabilities keep their highest value. A change of the map keeps the range. A double-click, **Fit to the data** in the menu of the name and `viewer.refit(name)` fit what is in view and hold that, with bright values. A reset returns to the session. For a fixed range, drag the handles of the histogram, type the numbers below it, or pass `limits` to [`viewer.set_color`](#colors). Mean and RMS keep separate ranges.

### Probabilities

A `TsdFrame` whose columns add up to one at every time, such as the output of a decoder, opens in the form that suits it. viz looks at a few parts of it and allows for rounding. It takes only floats for probabilities, so for whole numbers, such as a one for the present state, build the frame from `values.astype(float)`.

![The probability of a heading as an image with the true heading over it, above the stacked probabilities of three states](images/probabilities.png)

- **Few states** (up to 12 columns) are stacked areas. The name line names the states in their colors, with the probability of each at the time under the pointer.
- **Steps along a scale**, such as the position bins of `nap.decode_bayes`, are an image with the highest value on top and ticks in the unit of the columns. The name line tells the value under the pointer. While you point at another time plot, it tells the most likely one at that time.
- **More states** are an image with one row each.

```python
viewer = viz.show(
    {"posterior": posterior, "heading": heading, "states": states},
    units={"posterior": "deg", "heading": "deg"},
)
viewer.add_layer("posterior", source="heading")
viewer.set_color("states", {"Continuous": "tomato"})
```

`viewer.set_areas`, `viewer.set_heatmap` and `viewer.set_traces` switch between the forms, like the first line of the inspector. Pass `scale=False` to `viewer.set_heatmap` for plain rows, or `scale=True` to put other evenly spaced columns, such as the frequencies of a spectrogram, on their scale.

### Paths

Choose **Path** in the inspector of a `TsdFrame` with several columns, then **X** and **Y**. Choosing the column of another axis swaps the two. **Z** adds [a third one](#a-path-in-3d). **Traces** restores the trace settings and layers, and **Path** brings back the axes, the trail and what lies behind it.

For a frame with columns `x`, `y` and `z`, these calls add a single projection alongside the traces and color it by the speed at each point.

```python
viewer = viz.show({"Path": data, "Coordinates": data, "speed": speed})
viewer.set_state_space("Path", "x", "z", reference=data.time_support, trail=3)
viewer.set_color("Path", by="speed")
```

- **Columns** are drawn with y increasing upwards. For a path that looks like the movie, whose y increases downwards, pass the picture's height minus y. Integer labels work too, such as `x=0, y=1` for default columns.
- **Trail** uses the visible window by default. Set `trail` to a positive duration in seconds for a trailing path, or to zero for just the point. The path joins original sample pairs in time order and breaks at support gaps or nonfinite coordinates.
- **Current point** uses the last finite pair at or before the cursor in the same support interval. It can precede the displayed path. If there is no such pair, the dot disappears.
- **Spikes.** Select a unit in a raster, and its spikes in the window lie on every path, in the color of the unit.
- **Behind** adds a faint cloud from **All** of the recording, from what is in view now or from an interval set. In Python pass any `IntervalSet` as `reference`. Use a shorter epoch for a large recording. The default skips the cloud.
- **Equal axes** under **Style** gives all axes of a path the same scale, which suits positions. Turn it off or pass `equal_aspect=False` for columns in different units.
- **Follow**, or `follow=True`, moves a closer view along with it, in 2D and in 3D. The picture stands still while the point is around its middle and stops at the end of the path. You can still drag it elsewhere, and it comes back when the time goes on.
- **Zoom.** Otherwise the picture holds its place during playback and seeks. A double-click, **Fit to the data** or `viewer.refit(name)` fits the path and its reference at the current time. Without a reference it fits the path of the whole visible window, however short the trail is.

#### A path in 3D

With a column under **Z** the path lies in a box that turns. **None** makes it flat again.

```python
viewer.set_state_space("Path", "x", "y", "z", trail=3, angle=(-60, 25))
```

![A flight in a box, colored by its speed, with a gray shadow on the floor and the spikes of the selected unit on the path. The pointed sample has a line to the floor, and its x, y and z stand beside the name.](images/path-3d.png)

- **Turn** the box with a drag. Click the name of an axis to look along it, and again to turn back. A double-click or **R** brings back the usual angle with the whole path. **Fit to the data** keeps yours.
- **Zoom and move.** The box is the frame of this path. Scroll for a closer look at the sample closest to the pointer, and Shift + drag to see what lies beside it. The box stays where it is, and its walls cut the rest. Outside, a thin gray line shows where the path goes on, and the current point is a small dot. Seen along an axis, a zoom keeps what lies in front and behind, as on a flat path. **Follow** moves what the box holds along with it. Scroll back to see the whole path again, or double-click.
- **Angle.** In Python `angle` is the azimuth and the elevation of the viewer in degrees. From (-90, 90) the path looks like the flat one of x and y, and from (-90, 0) like the one of x and z.
- **Depth.** The shadow of the path lies on the floor, right below it, and a line joins the current point to it. Where the path crosses itself, the part in front covers the other one. The current point and the spikes are never covered. There is no perspective, so a length along an axis looks the same anywhere in the box. From below there is no shadow.
- **Box.** It holds what the last fit saw, and makes room for a path that leaves it. A side that a zoom has cut waits with this until you scroll back. Only the edges behind the path are drawn. Point at the view to see the names of its axes. [Guides](#guides) keep them on screen and add values and a grid.

### Interval labels and lengths

An interval set opens with the labels of its `label` or `category` [metadata](https://pynapple.org/generated/pynapple.IntervalSet.set_info.html), or else of its first text field with 2 to 12 different values. They name and color the bands.

The arrow in the head of a column has all that its values can do for the intervals:

- **Label by it** writes the values on the intervals and lists them in the inspector. A few directions, such as the orientation of each trial, can be labels too. Turn it off for none.
- **A row for each** gives each visible label its own row.
- A list of the labels or a histogram of the numbers filters the intervals. In the column **length** drag the handles to leave out shorter or longer ones.

Above the table:

- **Color** can follow another field than the labels, such as the place of each action, or the length of the intervals.
- **Names** under **Style** writes the label where the full text fits, or the number of an interval without one.
- Point at a label and its intervals stand out in every plot, while the others step back.
- The eye beside a label hides its intervals. A filter counts for every view, the arrows and loops, also when other labels take over. The original interval IDs stay. **Missing (null)** distinguishes missing values from the text `Missing` when both occur.

To label and filter behavior bouts by action while coloring them by location, use separate fields.

```python
import pynapple as nap
import viz

bouts = nap.IntervalSet(
    start=[0, 4, 8], end=[3, 7, 10],
    metadata={"action": ["Rest", "Explore", "Rest"], "location": ["Nest", "Arena", "Arena"]},
)
viewer = viz.show({"Behavior": bouts})
viewer.group_intervals("Behavior", "action", separate=True)
viewer.set_color("Behavior", by="location")
```

| Call | Effect |
|---|---|
| `viewer.group_intervals("Behavior", "action")` | Label the bouts in one row. Pass `separate=True` for one row per action, `named=False` for no text on the intervals, `labels=[...]` for [all that can occur](#edit-intervals) in their order or `None` as the field for no labels. |
| `viewer.set_category_visible("Behavior", "Rest", False)` | Hide resting bouts. `None` stands for those without a label. Call `viewer.show_categories("Behavior")` to restore all actions. |
| `viewer.filter_rows("Behavior", "location", labels=["Arena"])` | Show only bouts in the arena, whatever labels them. |
| `viewer.show_lengths("Behavior", shortest=0.5, longest=10)` | Show only bouts of 0.5 to 10 s. Leave out a bound to have none. |
| `viewer.replace("Behavior", found)` | Show another `IntervalSet` under this name, such as what a detector finds with a new threshold. Time, layout, labels, colors and filters stay. It has to lie within the session. |

### Video pose overlays

Pass a `TsdFrame` as `pose` with one row per video frame and matching timestamps in seconds. Name each pair `<part>_x` and `<part>_y`, in any column order. Use image pixels with the origin at the top left and y increasing downwards.

```python
video = viz.Video(
    "mouse.mp4",
    t=frame_times,
    pose=pose,
    connections=[
        ("snout", "leftear"), ("snout", "rightear"),
        ("leftear", "tailbase"), ("rightear", "tailbase"),
    ],
)
viewer = viz.show({"camera": video}, center=frame_times[0], span=10)
```

![A DLC video with four points on the mouse and lines connecting the snout, ears and tail base. The inspector lists each point with its position.](images/gallery-dlc-pose.png)

Omit `connections` for points alone. The viewer ignores extra columns such as likelihoods. Keep a row for every frame and use `NaN` for missing coordinates. A missing or out-of-image point hides just that point and its attached lines. While seeking, the overlay follows the displayed frame, even when decoding trails the cursor.

Open the inspector of the video to switch **Points** and **Links** independently, as `viewer.show_pose` does, or to color a body part. Click the video, then press **←** and **→** to step through its frames. The picture is from an [example](examples.md#a-tracked-mouse), which also leaves out unlikely points.

### Edit intervals

Click a set of intervals and press **E**, or turn on **Edit** in its inspector. Its name then says **editing**, and until **E**, **Esc** or **Done** the pointer can change it. Without this nothing changes your data.

Meanwhile a strip above the bar has the labels with their numbers, and a button for each action below. Those that would do nothing now are gray. In a narrow window the buttons are icons, and a click on **+3** opens the inspector for the labels without room.

- **Paint a label.** Measure a time with Shift + drag in any time plot, then click a label in the strip or press its number. It replaces whatever was there: intervals that go beyond are cut, and a neighbor with the same label joins in. A border within 3 pixels is met exactly, so zoom in to end close to one. Without a measured time the number labels the selected interval, and **0** clears instead.
- **Move an end.** Drag it, in the row of the intervals or in any plot that shows them as a layer or a tint. It stops at its neighbors and snaps to the cursor, such as at a frame of a video. The ends of two intervals that touch move together, unless you hold Alt.
- **Add** without replacing anything. Measure a time, then press **A**. Neighbors cut off what they cover, so a rough drag fills a gap exactly. The new interval gets the label that you gave last.
- **Label.** Select an interval and choose its label under **Selected** in the inspector, or type a new one.
- **Begin again** from other intervals of the session, such as the result of a detector, or from a [threshold](#thresholds), with **Replace with** in the inspector. This replaces all that are there. It is one edit, so Cmd Z brings them back.
- **Delete** takes out the selected interval.
- **Undo** with Cmd Z, up to 100 edits in a row.
- **Save** with Cmd S. This writes an `.npz` file for `pynapple.load_file`, first a new one in the current folder and then the same one again. It never touches the file that the data came from. One call of `viewer.save("Behavior", path)` chooses another file for the key. A window with unsaved edits asks before it closes. `viewer.close()` does not.

To choose the labels and their numbers, also those that no interval has yet, give them in order. This works without any intervals to begin with, such as `nap.IntervalSet([], [])`. The [sleep scoring example](examples.md#sleep-scoring) corrects states this way.

```python
viz.Intervals(states, label_by="state", labels=["Wake", "NREM", "REM"])
```

| Call | Effect |
|---|---|
| `viewer.editing = "Behavior"` | Begin to edit. `None` ends it. |
| `viewer.add_interval("Behavior", 10.5, 12, "Rest")` | Add an interval. |
| `viewer.paint_interval("Behavior", 10.5, 12, "Rest")` | Give that time one label, whatever was there. |
| `viewer.clear_intervals("Behavior", 10.5, 12)` | Leave nothing there. |
| `viewer.take_intervals("Behavior", "Detected")` | Replace all of them by a copy of others, or of what the threshold of a trace finds. |
| `viewer.move_interval("Behavior", 0, stop=2.5)` | Give the first one another end. |
| `viewer.label_interval("Behavior", 0, "Groom")` | Label it. |
| `viewer.remove_interval("Behavior", 0)` | Take it out. |
| `viewer.undo()`, `viewer.redo()` | Take back an edit, or make it again. |
| `viewer.data("Behavior")` | The `IntervalSet` as it is now. |
| `viewer.save("Behavior", "bouts.npz")` | Save it. |
| `viewer.unsaved` | The names of the intervals with edits that no file has. |

## Embed a figure

A figure can be a small part of an app of your own, which brings the buttons and sliders itself.

```python
viewer = viz.show(session, controls=False)


def changed(change):
    if "time" in change:
        print(f"{change['time']:.2f} s")
    if change.get("selection"):
        name, item = change["selection"]
        print(f"{item} of {name}")


viewer.on_change(changed)
```

- **Without controls** the plots take the whole figure. The bar, the rulers, the inspector, the menus, the corner tools and all keys are gone, and so are drags of names and borders. Pointing, clicks, double-clicks, Shift + drag, scrolling and drags of the plots work as [always](#pointer), except for Alt + scroll.
- **Your controls** call the viewer, such as `viewer.play()`, `viewer.seek(t)` or `viewer.span = 2`. The time of the cursor has no ruler to stand on, so show it yourself if it matters.
- **Changes** by hand, by playback and from Python all come to `on_change`, with or without controls. It gets the new values of `time`, `center`, `span`, `playing`, `range`, `selection`, `editing`, `edits`, `thresholds` and `threshold_methods` that differ from the last call. Setting a value that the viewer already has tells nothing, so a slider and the viewer can follow each other.
- **New results** of your own computation go in with `viewer.replace("bursts", found)`, so far for intervals only. The figure stays open and keeps its place.
- **Long work** belongs in another thread or process, because the function runs on the thread that draws. `on_change` returns a function that ends the calls.
- **Rest.** While nothing moves the figure draws once a second. Input and every call of the viewer wake it. After a change that you make to `viewer.figure` itself, call `viewer.figure.canvas.request_draw()` to see it at once.
- **In a web page** the figure is drawn in Python and sent as pictures. The [example](examples.md#inside-a-web-page) shows it in NiceGUI. One Python process can show one figure there, and only the first page that opens it can move it.
- **Size.** In a notebook, `viewer.figure.canvas.set_logical_size(400, 200)` makes the figure small. `viewer.figure.canvas` is also the widget to put in a layout of `ipywidgets`.

## Python API

This script starts playback at the first trial and loops it at half speed. Here `trials` is the `IntervalSet` that the session shows.

```python
viewer = viz.show(session, center=19, span=14)
viewer.loop = trials.start[0], trials.end[0]
viewer.seek(trials.start[0])
viewer.play(speed=0.5)
```

The [API reference](reference/viewer.md) lists every call by topic. It is built from the docstrings, so it always matches the code.
