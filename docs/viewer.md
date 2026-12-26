# Viewer guide

Start with [local setup](../README.md#run-locally), try a [synthetic example](../examples/README.md) or [open a gallery recording](../tests/data/README.md).

## Show a session

Pass a mapping of unique names to objects on the same session clock. All times are in seconds. This example assumes that `lfp`, `units`, `epochs` and `frame_times` come from one session.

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
- **Units.** Labels describe the stored values without converting them. `units` takes precedence over an unambiguous `unit` or `units` field on a frame. Unknown units are `a.u.`
- **Theme.** The default is `"dark"`. Pass `theme="light"`, or assign `viewer.theme` to change it live.
- **Scripts and notebooks.** In a script, use a main guard, because videos start worker processes, and call `viz.run()` once. In a notebook, end the cell with the viewer and omit `viz.run()`. Click a plot before scrolling or pressing keys.

### Settings beside the data

An input can bring its settings along. Any other object is drawn as viz chooses.

```python
session = {
    "position": viz.Path(position, "x", "y", unit="cm", trail=4, color_by="speed"),
    "speed": viz.Traces(speed, unit="cm/s"),
    "LFP": viz.Traces(lfp, unit="µV", probe=probe, sort_by="depth", color_by="shank"),
    "units": viz.Raster(units, probe=probe, color_by="region", cmap="tol:bright"),
    "trials": viz.Intervals(trials, label_by="choice"),
    "licks": licks,
}
viewer = viz.show(session)
```

| Input | Data | Options besides `cmap` and `limits` | The same as |
|---|---|---|---|
| `viz.Traces` | `Tsd`, `TsdFrame` | `color`, `color_by`, `unit`, `probe`, `sort_by`, `descending`, `scale` | `set_traces`, `sort_by`, `set_scale` |
| `viz.Image` | `TsdFrame` | `unit`, `probe`, `statistic`, `scale`, `sort_by`, `descending` | [`set_heatmap`](#images), `sort_by` |
| `viz.Areas` | `TsdFrame` | `color`, `color_by`, `unit` | [`set_areas`](#probabilities) |
| `viz.Path` | `TsdFrame` | `x`, `y`, `color`, `color_by`, `unit`, `trail`, `reference`, `equal_aspect` | [`set_state_space`](#paths) |
| `viz.Raster` | `Ts`, `TsGroup` | `color`, `color_by`, `probe`, `sort_by`, `descending`, `scale` | [`sort_by`](#scale-and-row-order) |
| `viz.Intervals` | `IntervalSet` | `color`, `color_by`, `label_by`, `separate`, `named` | [`group_intervals`](#interval-labels-and-lengths) |

- The options do what the calls of the viewer do, once, when the figure opens. `color`, `color_by`, `cmap` and `limits` are those of [`set_color`](#colors), where `color_by` is called `by`. Everything can be changed later, and **Auto** goes back to what viz chooses. Settings without an option here, such as [sizes](#sizes-and-shapes), have a call.
- `units`, `probes` and `layout` of `viz.show` win over what an input brings.
- An input can take the place of another, as in `viz.Image(session["LFP"])`. It keeps the unit and the probe, and no other setting.
- To see one frame in two ways, give it two names: `{"path": viz.Path(xy, "x", "y"), "traces": xy}`. They share their reads.
- In a file, replace only what needs settings: `viz.show({**data, "units": viz.Raster(data["units"], color_by="region")})`.
- A wrong option raises an error, and no window stays open.

### Load a NeuroBlueprint session

`viz.load_session` reads one session of a [NeuroBlueprint](https://neuroblueprint.neuroinformatics.dev/latest/specification.html) project into a dictionary for `viz.show`.

```python
session = viz.load_session("~/data/my_project", 23, 2)  # sub-023, ses-02
session["units"] = viz.Raster(session["units"], color_by="region")
viewer = viz.show(session)

subject = viz.load_subject("~/data/my_project", 23)
list(subject)            # ["01", "02"]
viz.show(subject["02"])  # read now, then kept
```

The `viz` command does the same from any folder of a project. `uv tool install --editable .` in this repository puts it on your path, and `uv run --locked viz` runs it from here.

```sh
viz                          # list the subjects
viz 23                       # list the sessions of sub-023
viz 23 2                     # open session 2
viz 23 2 --window 280 300    # open on 280–300 s
viz 23 2 --only units speed --project ~/data/my_project
```

Files are read from each folder directly inside of the session, in `rawdata` and in `derivatives`. If both have a file of the same name in the same folder, such as `behav`, that of `derivatives` counts. All times of a session are in seconds on one clock.

```text
my_project/
├── rawdata/sub-023/ses-02_date-20261015/behav/
│   └── sub-023_ses-02_camera-top.mp4
└── derivatives/sub-023/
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
- **What is left out.** One warning lists files that cannot be read or drawn, with the reason. Files of other kinds are passed over. Pynapple before 0.12 saved text in a way that can run code when it is read. Pass `allow_pickle=True` or `--allow-pickle` for such files if you trust them.
- **Units.** Those with `nearest_channel`, a column of the recording, or with the fields of a [shared probe](#shared-probes) are linked to the probe in their name, or to the only one. They come as a `viz.Raster`, and `session["probe-A_units"].data` is the `TsGroup`.

**LFP of joined sessions.** A recording that joins several sessions stays in one place, in any folder of the subject that is not a session. viz takes out the part of the session without reading the rest, and calls it `probe-A_lfp`. It opens as an image in raw counts. `viz.Traces(session["probe-A_lfp"])` draws lines instead and keeps the probe.

| File | Holds |
|---|---|
| `eeg.dat` | Samples by channels as `int16`, without a header |
| `probe.json` | One probe as [ProbeInterface](https://probeinterface.readthedocs.io/) writes it. SpikeInterface saves it with a recording as `probe.json`, or `probegroup.json` since 0.105. |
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
| Point | Read a value. The line beside the name tells the row under the pointer, its value and its unit, and the ruler tells the time and how far it is from the cursor. Without the pointer, the line tells the value at the cursor. Gaps and missing values leave it blank. |
| Click | Move the cursor there and select what is under the pointer: a channel, unit, area, event, interval, contact or body part. The other rows step back. A click on nothing lets go. |
| Drag | Move the window. The cursor stays at its time, even out of view. Over a video or a path this moves the picture. |
| Scroll | Zoom around the pointer. Scroll sideways to move the window. |
| Shift + drag | Measure a time. The ruler tells its length, **L** loops it and `viewer.range` holds its start and end. It stays until **Esc** or the next selection. |
| Alt + scroll | Change the amplitude of traces, the range of image colors or the height of ticks. With Shift it is the width of lines or ticks. |
| Double-click | Frame an interval in its own row, or fit a trace, a video or a path. |
| Click a name | Open or close the [inspector](#the-inspector), which has every setting of that view. |
| Drag a name | [Move the view](#arrange-the-views), or put a trace on top of another view. |
| Right-click | A name offers **Inspect**, **Fit to the data**, **Fill the window**, **Hide** and [**Copy as Python**](#copy-as-python). An interval offers **Fit interval** and **Copy as Python**. |
| Drag a border | Resize the views on both sides. |
| Corner tools | Fill the window with the view under the pointer, or close it with **×**. A narrow view has only the **×**. |

Within 6 pixels, a click takes the cursor exactly to an event, a spike of the pointed unit or the end of an interval. On a [path](#paths) it goes to the time of the nearest sample. The spikes of a selected unit in view also lie on every path.

**Ruler.** Drag it to move the cursor in a window that holds still. Click the yellow time to type an exact one, then press Enter. If the cursor is out of view, its time waits at that edge with an arrow, and a click goes there.

**Bar.** From left to right it has play, the previous and the next step with what **←** and **→** step through, the [session](#the-session), the playback speed, the session rows and [Find](#find). A click on the session goes to that time. The box is the window. Drag it to move the window together with the cursor. Each click on the speed takes the next one of 0.25×, 0.5×, 1×, 2× and 4×. While a loop is on, its icon turns it off.

### Keys

| Key | Action |
|---|---|
| Space | Play or pause |
| ← → | Previous or next spike, event, interval or frame |
| Shift ← → | Step a whole window |
| ↑ ↓ | Select another row of the view clicked last |
| − + | Zoom time out or in |
| [ ] | Slower or faster playback, from 0.25× to 4× |
| Home End | Start or end of the data |
| L | Loop the measured time or the selected interval, else the interval at the cursor, else the window. Again to stop |
| I | Open or close the [inspector](#the-inspector) |
| D | Show or fold the rows of the [session](#the-session) |
| F | Fill the window with the view clicked last, and back |
| Backspace | Go back to the view before the last jump |
| Cmd C | [Copy the selection as Python](#copy-as-python) |
| / or Cmd K | [Find](#find) anything, or see all keys. **?** works too |
| Esc | Close or let go, one thing at a time: a list or menu, a drag, the selection or the measured time, a view that fills the window, the inspector and the session rows |

Ctrl works like Cmd. Letters and signs follow what your keyboard types, whatever its layout. Hold an arrow, `+` or `-` to repeat it. In an open menu or list the arrows and Enter move and choose.

**← and →** step through the view of the selection, else through the one clicked last. Before the first click that is the first time plot. They go to the spikes of a selected unit, to events, to the starts of intervals or to video frames. For a trace, an image, a path or a measured time they move the cursor and the window by a quarter window. The selection goes along, and so does a loop around a selected interval.

**Backspace** undoes Home, End, a reset, a typed time, a framed interval, a move in the session and a click on an event or interval in the inspector. It pauses and brings back the cursor, the window and the loop, up to 50 times in a row. Traces then fit that window again and keep their gain. A locked range stays as it is.

### The session

Press **D** or click the arrow in the bar. Each input has a row with its own timestamps from start to end: samples and frames as bars with their gaps, intervals in their colors and events one by one. Where events crowd, height is how many. A [probe](#shared-probes) has no times, so its row stays empty. The rows take at most half of the window, and the rest scrolls.

![The session open below the plots, with one row for each of six inputs. The pointer reads an interval, and two rows are pinned.](images/session.png)

- **Point** at a row to read the nearest event or interval, or the rate of a group. A click goes there and selects it, so **←** and **→** carry on from it, even without a view. A drag moves the cursor.
- **Eye.** Hide a view or bring it back. A click on the name of a hidden one shows it, too.
- **Drag a name** to give the view a [place](#arrange-the-views).
- **Pin.** Up to three rows stay in the bar when the session is folded. A fourth takes the place of the oldest. At first this is the first `IntervalSet`, else the first events, else the first samples. `viewer.pin("laps", "licks")` does the same, and `viewer.pin()` empties the bar. **L** prefers an interval of a pinned set to one of the others.

The spike times of a group in a file are read once in the background, after the first window. If that fails, the row tells why. Click it to try again.

### The inspector

The inspector at the right edge tells what a view is, how it looks and what its rows hold. The plots make room for it. Drag its left border for more room or double-click the border for the usual width. While it is open, a click on another plot or name takes it there. Close it with **×** or **I**.

![The inspector of twelve units next to the plots, with a list of color maps that previews in the raster](images/inspector.png)

Every setting starts automatic. Sizes and the range of traces go on fitting the plot until you change them.

| Control | Use |
|---|---|
| A field with an arrow | Opens a list. Rest the pointer on a color or map to see it in the plots, and click to keep it. Lists of more than 12 entries have a search field. **Auto** below a list goes back to what viz chooses. |
| A number | Drag it sideways, Cmd-click (Ctrl-click elsewhere) to type it, or double-click for automatic. |
| Two handles | The ends of a color map under **Range**, or the shortest and longest interval under **Length**. Double-click for automatic. |
| A small square | The color of a row, label, layer or body part. Click to change it. The square of an interval changes its whole label. |
| An eye | Hides a row, label or layer. Alt-click shows only this row or label, and a second Alt-click brings all back. |

**On top** lists the [layers](#layers) over a plot, and **Add** offers the other inputs that fit there.

**Fields and rows.** The lower part shows a few metadata fields: the values of the selected row, or else the range of all rows. The table below has every row with as many of these fields as there is room for.

- Until you choose, viz shows up to six fields, always with those that sort and color the rows. Click the count, such as **6 of 41**, to search and tick others. Fields that hold an array, such as a waveform, are drawn for the selected row.
- **now** is the value at the cursor. For intervals and events viz adds their times and lengths.
- Click a field or a column head to sort by it, again to turn the order around and once more for the original order. The rows of the plot follow.
- Tables of more than 12 columns, units or body parts have a search field. It finds a row by its name, or by a text in one of the fields on show, such as `CA1`. The eye beside it leaves only the rows that were found in the plot.
- Click a row to select it. An interval or event also moves the cursor to its start.

```python
viewer.inspect("units")  # without a name it closes
viewer.show_fields("units", "depth", "region", "waveform")
viewer.set_columns("units", [0, 3, 7])  # only these units, like the eyes in the table
```

### Find

**/** opens one list over the plots. With nothing typed it has all keys, the actions without a key and what the pointer does. Type to search, then take a line with Enter or a click. **Esc** or a click beside the list closes it.

- **A name** finds a view, also a hidden one, and opens it with its inspector.
- **A label** finds units, columns, contacts, body parts and intervals, such as `units 12`, `ca1` or `laps left`. Digits stand for the number of a row. Taking one selects it, shows it again if it was left out and goes to the start of an interval. The list has 40 rows at most and tells how many more there are.
- **A number** goes to that time in seconds.
- **An action** without a key: the [dark](images/viewer-dark.png) and [light](images/viewer-light.png) themes, [guides](#guides), the kept contacts of a probe, a pin for each input, and the resets of time, of the layout, and of sizes, ranges and colors.

### Copy as Python

**Cmd C** copies the selected data, such as `session["units"][12]`, `session["lfp"].loc[40]`, `session["laps"][3]` or `nap.IntervalSet(3.2, 4.1)` for a measured time. With nothing selected it is the `viewer.seek` that goes to the cursor. **Copy as Python** in the menu of a name copies what is selected there, or else the whole input.

**Copy the layout and look as Python** in [Find](#find) writes one call for each thing that differs from what `viz.show(session)` does by itself. Run it on a viewer of the same session, units and probes to get the same picture. `viewer.code()` returns this text and `viewer.code(selection=True)` the other one.

[Settings beside the data](#settings-beside-the-data) belong to the session, so the code has only what was changed since, and the data of such an input is `session["units"].data`.

The code leaves out the time, the pan and zoom of pictures and the settings of looks that are not on show. A comment stands for what no call can say, such as which of two columns with the same label is hidden. The clipboard works in a desktop window. A notebook cannot reach it, so print `viewer.code()` there.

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

`uv run --locked proto.py ibl` opens [three cameras above licks and trials](images/gallery-ibl-layout.png).

### Guides

The view under the pointer always shows its row names and scale. Guides keep them on screen in every view, without changing the size of the plots.

- **None** is the Python default.
- **Scale bars** give traces with a shared range an amplitude bar, and rows on a scale their ticks. The examples and the gallery start in this mode.
- **Boxed axes** frame each time plot and path. A single trace has numeric ticks, a stack has the ID of each channel, and the ticks of a path follow its zoom.

Pass `guides="axes"` to `viz.show` or set `viewer.guides` to `"none"`, `"bars"` or `"axes"`.

![A boxed path beside time plots with aligned ticks, with one speed sample read under the pointer](images/guides.png)

Traces and rasters start below the name of their view, so that the first row is as readable as the others. A view lower than 100 px has no room for that and uses its whole height. Images, areas and intervals always do.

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

The first interval set also shades the other time plots faintly behind their data, as long as its own view has a place. **Shade the other views** in the inspector of a set, or `viewer.shade(name, False)`, switches this for any set.

## Shared probes

Use one `viz.Probe` for all views on the same physical probe. Supply recorded contact IDs, their positions in µm and the ID of each shank. Each row of `xy_um` is an (x, y) pair. Higher y appears toward the top. Omit `shank_ids` for a single shank. If some shanks have no contacts, pass the IDs of all of them in their order, such as `shanks=range(4)`, to see those as well.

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

Each probe is a view with the name you gave it, so `hide`, `show`, `maximize`, `inspect` and layouts take that name. It must differ from the names of the inputs. In the [four-shank example](../examples/linked_probe.py), 384 channels are stored in shuffled order. Both views use shank colors and depth order to show the same traveling burst.

- **Drag a box** to keep its contacts in every view that follows. **Esc** cancels the box. An empty one or a double-click brings all contacts back.
- **Click the number at the tip of a shank** to keep only that shank. Shift-click adds or drops it. A second click brings all back.
- **Click a contact** to select it and its row in the other views, or the first of several units on it. Selecting a channel or a unit marks its contact in turn. Hovering highlights the contact and all of its rows without a click. The selection is dropped once its contact or row is left out.
- **On its side.** The depth goes along the longer side of the view. Drag the name of the probe to the top or bottom edge of the window, or pass a layout such as `["Probe A", "LFP", "Units"]`, and the probe lies in a [low row](images/probe-on-its-side.png) with its tips at the left.
- **Colors.** The rows of the first probe are blue, those of the second one ochre, then teal and purple. Colored by **shank** they have shades of that color, from the first shank to the last. A contact has the color of its row in the first view that follows, or of its depth if none does. Bright contacts have rows on show. Faint ones are left out, or skipped by **Every**. **Color** in the inspector, or `viewer.set_color("Probe A", by="y_um")`, chooses something else.
- **Every** in the inspector shows every nth depth row from the lowest selected row on each shank. The contacts in between turn faint as long as a frame follows the probe. The raster keeps all units in the selection. The head of the inspector tells how many contacts are kept.
- **Views that follow it** lists the linked views. Turn one off to keep its current rows. Hiding a channel by hand turns it off too, while the units go on following.
- A view without any rows left stays in place and stops its data reads. Paths keep their X and Y columns.

In Python, `viewer.select_contacts("Probe A", ids, step=4)` sets the selection and the step. The probe is its name or the object. Pass `targets=["LFP"]` to leave other views unchanged. `viewer.selected_contacts(probe)` returns the kept contact IDs in probe order, before the step. `viewer.select_contacts(probe)` restores all rows and targets.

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
| Probe | The colors of its rows, else `"y_um"` | `"shank"`, `"x_um"` or `"y_um"` |

- Without `cmap`, the values decide: separate colors for labels, coolwarm for values around zero, inferno for probabilities, viridis for other numbers and a cyclic map for angles. An input is an angle if its unit is `rad` or `deg`, and a metadata field if its name says so, such as `preferred_direction` or `phase_deg`. The colors of an angle span one turn unless you pass `limits`.
- `cmap` takes a name such as `"viridis"`, `"viridis_r"` or `"colorbrewer:set2"`, a list of colors or a `cmap.Colormap`. `"viz"` holds the label colors of the theme, and `"probe1"` to `"probe4"` the shades for the shanks of a [probe](#shared-probes).
- `limits` are the values at the ends of the map. Values beyond them take the color at the end, and a cyclic map starts over there. Without limits a field spans all of its values, or for lengths all but the longest 3%. An image or a line colored by its values spans the first window that has any.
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

- **Range** fits the traces and expands with them. Drag or type a fixed one, or close the **lock** to keep the present one, so that a larger peak elsewhere does not rescale the plot. Open the lock, double-click the range or the plot to follow the data again.
- **Shared** compares amplitudes across the channels of a stack. **Per row** fits each channel separately and offers a common **Gain**. With a lock, a column you add later fits once and then holds too.
- **Alt + scroll** over the plot changes the amplitude of either kind and of a single trace. At a high gain a peak can extend into a neighboring row.
- **Sort** keeps equal keys in source order and puts missing entries last. Each row keeps its color when it moves.
- The ruler beside **Sort** places the units of a raster at the value of the field that sorts them, such as a preferred direction or a depth. The arrow turns the scale around. Units without a value stay below the scale. An image with numbers as columns has **Rows** instead, **In order** or **On a scale**.

```python
viewer.set_scale("skeleton", "independent")  # each row for itself
viewer.set_scale("lfp", locked=True)         # keep the shared fit
viewer.set_scale("lfp", limits=(-500, 500))  # fixed limits in source units
viewer.set_scale("lfp", gain=2)              # twice as high as the fit
viewer.refit("lfp")                          # clear the lock and gain
viewer.sort_by("lfp", "group")
viewer.set_color("lfp", by="group")
viewer.sort_by("units", "preferred_direction", scale=True)
viewer.set_color("units", by="preferred_direction")
```

For descending order, pass `descending=True`. On a scale the highest value is on top anyway. There pass `descending=False` to have the lowest one on top, such as for a depth below the surface. Pass `None` as the field to restore source order.

### Images

Choose **Image** in the inspector of a `TsdFrame`, or call `viewer.set_heatmap(name)`. **Traces** or `viewer.set_traces(name)` switches back. The time window, the columns, the row order and the intervals stay in place. To compare an image of all channels with traces of the first five, pass the same frame twice.

```python
viewer = viz.show({"Image": frame, "Traces": frame})
viewer.set_heatmap("Image")
viewer.set_columns("Traces", frame.columns[:5])
```

- **Columns.** The eyes in the table hide columns when the rows get too small. In Python, pass original labels to `viewer.set_columns(name, columns)`. The first label goes at the top. Restore all columns with `viewer.set_columns(name)`. The table tells duplicate labels apart by position. Python selections require unambiguous labels.
- **Cells** center on regular timestamps, meet halfway between neighbors and stop at support boundaries. A clock counts as regular when more than half of the time steps in and around the window are within half a step of their median, not counting repeated timestamps, and a longer step leaves a gap. When samples are closer than a pixel or timestamps are irregular, each pixel-width bin covers a fixed interval of session time. The first and last bins use only samples inside the window. Duplicate timestamps contribute separately. Empty bins and channels with no finite values in a bin reveal the background. Zero has a color.
- **Mean** averages finite samples per channel in each bin. Choose **RMS** or pass `statistic="rms"` for the root mean square when opposite signs would cancel. A single sample then shows its magnitude.
- **Range.** The first finite window sets one range for all rows. It holds during playback, seeks and changes of the map. Drag the handles of the histogram, type **From** and **To** in the list of maps, or pass `limits` to [`viewer.set_color`](#colors) for a fixed one. Mean and RMS keep separate ranges. `viewer.refit(name)` and a reset fit the visible values again.

### Probabilities

A `TsdFrame` whose columns add up to one at every time, such as the output of a decoder, opens in the form that suits it.

![The probability of a heading as an image with the true heading over it, above the stacked probabilities of three states](images/probabilities.png)

- **Few states** (up to 12 columns) are stacked areas. The name line tells the probability of each state at the cursor or under the pointer.
- **Steps along a scale**, such as the position bins of `nap.decode_bayes`, are an image with the highest value on top and ticks in the unit of the columns. The name line tells the most likely value at the cursor.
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

Choose **Path** in the inspector of a `TsdFrame` with several columns, then **X** and **Y**. Choosing the column of the other axis swaps the pair. **Traces** restores the trace settings and layers, and **Path** brings back the axes, the trail and what lies behind it.

For a frame with columns `x`, `y` and `z`, these calls add a single projection alongside the traces and color it by the speed at each point.

```python
viewer = viz.show({"Path": data, "Coordinates": data, "speed": speed})
viewer.set_state_space("Path", "x", "z", reference=data.time_support, trail=3)
viewer.set_color("Path", by="speed")
```

- **Columns** are drawn with y increasing upwards. For a path that looks like the movie, whose y increases downwards, pass the picture's height minus y. Integer labels work too, such as `x=0, y=1` for default columns.
- **Trail** uses the visible window by default. Set `trail` to a positive duration in seconds for a trailing path, or to zero for just the point. The path joins original sample pairs in time order and breaks at support gaps or nonfinite coordinates.
- **Current point** uses the last finite pair at or before the cursor in the same support interval. It can precede the displayed path. If there is no such pair, the dot disappears.
- **Behind** adds a faint cloud from the whole recording, from what is in view now or from an interval set. In Python pass any `IntervalSet` as `reference`. Use a shorter epoch for a large recording. The default skips the cloud.
- **Equal scale on both axes** suits positions. Turn it off or pass `equal_aspect=False` for columns in different units.
- **Zoom.** The picture holds its place during playback and seeks. A double-click, **Fit to the data** or `viewer.refit(name)` fits the path and its reference at the current time. Without a reference it fits the path of the whole visible window, however short the trail is.

### Interval labels and lengths

An interval set opens with the labels of its `label` or `category` [metadata](https://pynapple.org/generated/pynapple.IntervalSet.set_info.html), or else of its first text field with 2 to 12 different values. They name and color the bands. In the inspector:

- **Labels** chooses another field or **None**. A few directions, such as the orientation of each trial, can be labels too. **Rows** shows all intervals together or gives each visible label its own row.
- **Color** can follow another field than the labels, such as the place of each action, or the length of the intervals.
- **Names on the intervals** writes the label where the full text fits, or the number of an interval without one.
- **Length** shows how long the intervals take. Drag its handles to leave out shorter or longer ones.
- The eye beside a label hides its intervals. Labels and lengths filter every view, the arrows and loops. The original interval IDs stay. **Missing (null)** distinguishes missing values from the text `Missing` when both occur.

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
| `viewer.group_intervals("Behavior", "action")` | Label the bouts in one row. Pass `separate=True` for one row per action, `named=False` for no text on the intervals or `None` as the field for no labels. |
| `viewer.set_category_visible("Behavior", "Rest", False)` | Hide resting bouts. `None` stands for those without a label. Call `viewer.show_categories("Behavior")` to restore all actions. |
| `viewer.show_lengths("Behavior", shortest=0.5, longest=10)` | Show only bouts of 0.5 to 10 s. Leave out a bound to have none. |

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

Open the inspector of the video to switch **Points** and **Links** independently, as `viewer.show_pose` does, or to color a body part. Click the video, then press **←** and **→** to step through its frames. `uv run --locked proto.py dlc` opens the [DLC recording](../tests/data/README.md#restore-the-data) of the picture.

## Python API

This script starts playback at the first trial and loops it at half speed.

```python
viewer = viz.show(session, center=19, span=14)
trials = session["trials"]
viewer.loop = trials.start[0], trials.end[0]
viewer.seek(trials.start[0])
viewer.play(speed=0.5)
```

| Viewer API | Effect |
|---|---|
| `time`, `speed` | Read or assign the cursor time and the playback speed. |
| `center`, `span` | Read or assign the middle of the window and the visible seconds. A new `center` takes the cursor along. A new `span` keeps the cursor in place, or the middle if the cursor is out of view. |
| `seek(time, span=None)` | Move the cursor. Without a `span` the window stays while the cursor is inside of it. Else it comes along. |
| `jump(time, span=None)`, `back()` | Seek and remember the present view, then return to it like **Backspace**. |
| `frame(start, stop)` | Show a range with 15% of room on each side and remember the present view. A cursor outside of the range moves to its start. |
| `play(speed=1.0)`, `pause()`, `playing` | Play, pause, or read whether it plays. |
| `loop` | Read or assign the start and end of the loop. `None` clears it. |
| `range` | Start and end of the measured time, or `None`. Setting it takes the place of a selection. |
| `reset()`, `reset_style()` | Pause, clear the loop, restore the opening window and refit all views. Leave all colors, sizes and ranges to viz again. |
| `show(name)`, `hide(name)`, `maximize(name=None)` | Show, hide or fill the window with a view. |
| `set_layout(layout=None)`, `reset_layout()` | [Arrange the views](#arrange-the-views), or return to the opening layout. |
| `pin(*names)` | Keep up to three inputs [in the bar](#the-session). |
| `inspect(name=None)`, `show_fields(name, *fields)` | Open the [inspector](#the-inspector) and choose what it tells. |
| `code(selection=False)` | The look of the figure or the selected data [as Python](#copy-as-python). |
| `add_layer`, `remove_layer`, `set_layer_visible`, `select_interval`, `shade` | Place inputs [on top of others](#layers) and shade the views at the times of an interval set. |
| `set_color`, `set_marks` | Choose [colors](#colors) and [sizes](#sizes-and-shapes). |
| `set_traces`, `set_heatmap`, `set_areas`, `set_state_space` | Draw a frame as traces, an [image](#images), [areas](#probabilities) or a [path](#paths). |
| `set_columns`, `sort_by`, `set_scale` | Choose, [order and scale](#scale-and-row-order) the rows. |
| `refit(name)` | Fit a video or path, the amplitude of traces or the colors of an image to what is visible. |
| `group_intervals`, `set_category_visible`, `show_categories`, `show_lengths` | [Label and filter](#interval-labels-and-lengths) intervals. |
| `select_contacts`, `selected_contacts` | Choose the contacts of a [probe](#shared-probes). |
| `show_pose(name, points=True, links=True)` | Show or hide the body parts of a video and the links between them. |
| `theme`, `guides` | Read or assign the theme and the [guides](#guides). |
| `frame_indices` | Read zero-based frame indices by camera. Pending or unavailable frames have value `None`. |
| `figure`, `error` | Access the fastplotlib figure, or read why drawing or a visible source failed. `error` is `None` while nothing has failed, and after a seek or pause until the next read is done. On macOS, import viz before fastplotlib. |
| `close()`, `quit()` | Close immediately or after the current frame. Use `quit()` inside draw callbacks. |

## How views share time

A time plot asks for an interval. A path asks for two columns in that interval or along its trail, and for the current pair. A video asks for the frame at the cursor. All read the same clock, even when their sampling rates and recording boundaries differ.

The viewer keeps the original float64 timestamps in seconds. Rounding a frame time to integer nanoseconds can move it just before the frame boundary and select the previous frame. For drawing, the viewer subtracts the loaded window's center before converting time coordinates to float32. This keeps nearby samples distinct even several hours into a recording.

```mermaid
flowchart TB
    commands["Python API · ImGui · keyboard"] --> clock["Clock<br/>cursor, window, playback speed"]
    clock --> loader["WindowLoader<br/>one worker per viewer"]
    layout["Layout<br/>visible views and pixel width"] --> loader
    loader -->|"visible interval + pixel width"| signals["Pynapple adapters<br/>slice samples, events and epochs"]
    loader -->|"window or trail + cursor"| pairs["TsdFrame adapter<br/>select paired columns"]
    loader -->|"cursor"| frames["Video adapter<br/>select frame by timestamp"]
    frames <-->|"frame index / decoded planes"| reader["asyncvideo<br/>one reader per video"]
    subgraph figure["fastplotlib.Figure"]
        plots["Time views<br/>one camera and scale per view"]
        layers["Layers<br/>lines, areas, images, ticks and bands"]
        images["Video views<br/>one per camera"]
        spatial["Paths<br/>reference, path and current point"]
    end
    signals -->|"one result per source and view settings"| layers
    layers --> plots
    frames -->|"decoded frame and optional pose row"| images
    pairs --> spatial
    plots -.->|"horizontal pan or zoom"| clock
```

### Window reads and reuse

The geometry of a shared probe is immutable. Each viewer owns its own selection for each probe. It resolves contacts to original column positions and unit indices before the worker reads the next window. The worker keeps the original unit positions when filtering the merged event slice. Sorting maps those positions to displayed rows, so coloring, event navigation and inspection keep using the original IDs. [rows.py](../src/viz/views/rows.py) holds these mappings, with an example.

The [viewer](../src/viz/viewer.py) snapshots the readers for visible layers. The [loader](../src/viz/data/loader.py) sends them to a single worker. Each result carries the window used to calculate its coordinates. The render thread applies results only to placements that still match the request. If an upload fails partway through, the viewer clears the partial plots, hides a video that has only part of its frame, and reads both again on the next seek.

Placements with the same source and view settings share one result and keep separate graphics. Each read depends on the window, on the cursor or on both, and a result stays until what it depends on changes. So a cursor that moves in a still window reads only the frames, the current point and trail of a path, and the values of an image at the cursor. Reordering, resizing or recoloring loaded layers reuses the current window, and so does the inspector. Only a path reads again when its colors start or stop following another trace. Pointing uses the loaded samples. **←** and **→** search the loaded spikes of a unit first. If the next one lies beyond the window, the worker queries the original unit. A newer seek cancels the step.

| View | Data read and retained |
|---|---|
| Traces | Visible samples and selected columns, plus one sample on each side so that the line reaches the plot edges. The trace scale subtracts the fitted midpoint before packing float64 values into float32 vertices. |
| Image and areas | Selected columns in source order. The worker reduces dense windows in blocks and keeps bin values and validity for inspection. Each placement updates one RGBA image, or one mesh of areas with a line between neighbors. |
| Path | Two original columns, and the trace behind its colors. The current point can require a search back within the same support interval. A reference cloud stays fixed across seeks and trail changes. |
| Events | Each visible train or the merged `TsGroup` slice, with original IDs and duplicate timestamps. When far more events are in view than fit side by side, only the first one of each unit in every quarter of a pixel gets a tick. Readings, jumps and counts use all events. |
| Intervals | Overlapping epochs, including those that start before the window. Drawing merges subpixel coverage per label. A band shorter than a pixel is drawn a pixel wide, over the neighbors that it touches, and answers there. Any band answers up to 1.5 pixels beside it. Readings and navigation use the original bounds. |
| Video | The last displayed frame and its optional pose. Each camera skips unchanged frames and leaves buffering to the decoder. |

## Playback and seeking

Each camera opens one [asyncvideo](https://pypi.org/project/asyncvideo/) reader process on first use. The reader checks the frame count against the supplied timestamps. Within coverage, `t.searchsorted(time, side="right") - 1` selects the last frame at or before the cursor. Outside the first and last recorded timestamps the image is hidden.

Version 0.1.2 has no decoder thread setting, so [video.py](../src/viz/data/video.py) enables multithreaded decoding when opening a movie. This helps large movies follow a drag and costs about 60 to 170 MB of extra memory per open movie, or several hundred MB for 4K.

- **Play.** The worker requests changed frames together, then slices the time plots. If a previous frame is still decoding, the worker waits for the requested frame before advancing playback. The render thread presents each complete group and samples the wall clock again. Slow decodes can skip display times without accumulating a queue. The window holds still until the cursor gets to its usual place, between 20 and 80% of the width, and then moves along until the end of the data.
- **Scrub.** The plots move immediately, keeping loaded samples at their true times. A newer seek stops the worker from waiting for frames, and from reducing a window more than twice as long as the new one. Completed results still appear as you drag. Outside playback the signals of a seek never wait for a frame, and the first window appears before the movies open.
- **Pending frames.** Each camera keeps one decode in flight, then requests the latest cursor position. While waiting within coverage, the previous frame stays visible and `frame_indices` reports `None`.
- **Errors.** A source that cannot be read shows the reason in its own view, and its name in any other view that it overlays. If its own view is hidden, bring it back from the [session rows](#the-session) to read the reason. Everything else goes on, including playback. The message stays until the source works again. The next seek or pause tries it once more. Playback does so after a second, or after ten times as long as the failed attempt took if that is longer. A movie that is damaged or has the wrong number of frames is not opened again, so correct it and open a new viewer. viz logs the first failure of a source and stays quiet until it works, while asyncvideo prints each frame that fails. An unexpected error while drawing appears at the top of the window until the next seek, and may pause playback.
- **Loop.** Playback that reaches the end of the loop returns to its start. The window holds still around a loop that is all in view and else goes back with the cursor. **←** and **→** move a loop around the selected interval along. Any other seek past that end leaves the loop set, and playback from there runs on to the end of the data. Playing from the end of the data starts over at the loop, or at the start without one.
- **Rest.** fastplotlib redraws an ImGui figure on every tick. After one second with no input, playback or pending read, the figure drops from 60 to 20 frames per second. Any input restores the full rate, so the first frame after a rest can be up to 50 ms late. While the window is covered or the display sleeps, playback goes on without drawing.
- **Close.** The worker releases every reader after any in-flight work exits. No decode or process join runs on the render thread.

Videos with a limited range, such as those of IBL and DLC, use native YUV planes. The full-range head-direction video uses RGB conversion on the worker because fastplotlib 0.7 assumes limited range for YUV. See [recording preparation and timing](../tests/data/README.md#timing-and-provenance) for the video conversions and frame clocks.

## Testing

Run `uv run --locked pytest -q -rs` for the full suite and skip reasons. To run a subset, append the test paths to that command.

| Tests | Requirements |
|---|---|
| `tests/test_adapters.py tests/test_areas.py tests/test_clock.py tests/test_colormaps.py tests/test_fields.py tests/test_layout.py tests/test_loader.py tests/test_row_order.py tests/test_scales.py tests/test_timestamps.py tests/test_video.py` | CPU only. These check window reads, reductions, scales, the clock, the loader, the order of rows, the layout, color maps, metadata, timestamps and decoding. |
| `tests/test_gallery.py` | Offscreen WGPU adapter and [local recordings](../tests/data/README.md). Missing sessions skip individually. |
| All other tests | Offscreen WGPU adapter and synthetic inputs. |

The [offscreen fixture](../tests/conftest.py) selects the backend before fastplotlib loads and fails on logged drawing or input errors. Use [`open_viewer` and `draw`](../tests/_offscreen.py) to close figures reliably and wait for the requested window. `viewer.figure.canvas.draw()` includes ImGui overlays. `viewer.figure.export_numpy()` captures the graphics alone.

For a desktop check, run `uv run --locked examples/quickstart.py`. Click the name **units** and rest the pointer on a few color maps. Drag a number and the border of the inspector. Drag **crossings** by its name above the raster and **speed** onto the raster. Open the session with **D**, click in its rows and drag the ruler. Check that pointing at a row shows its name and scale, that a sideways swipe moves the window with your fingers, and that the time under the pointer stays fixed during zoom. Hide a view with **×** and bring it back from its row in the session. Copy a selected unit with **Cmd C** and paste it into an editor. With IBL data, run `uv run --locked proto.py ibl`, scrub across trials and check the three frames. The offscreen suite cannot check native window focus, trackpad feel or display scaling.
