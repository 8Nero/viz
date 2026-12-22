# Viewer guide

From the project root, install the editable [viz package](../src/viz) and open two projections of a Lorenz trajectory with their linked time traces. All [scientific examples](../examples/README.md) generate their own data.

```sh
uv sync --locked
uv run --locked examples/lorenz.py
```

To explore a recording, [prepare a gallery session](../tests/data/README.md#restore-the-data) and run its command with [proto.py](../proto.py).

```sh
uv run --locked proto.py ibl             # three cameras, licks and trials
uv run --locked proto.py head_direction  # video, a 2D trajectory and unit rasters
uv run --locked proto.py dlc             # a skeleton overlay and eight coordinate traces
uv run --locked proto.py lfp             # 16 channels at 1,250 Hz
```

## Controls

Each panel shows its name at the top left. The bottom bar holds the **+** menu, playback controls, cursor time and scrub strip.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="images/viewer-light.png">
  <img src="images/viewer-dark.png" alt="A speed trace over trial bands, five stacked channels, spike trains colored by unit and a row of trials, with scale bars in the corners and one amber cursor">
</picture>

Press **T** to switch between the [dark](images/viewer-dark.png) and [light](images/viewer-light.png) themes.

- **Time.** The amber line at the center of the plots is the cursor. The bar shows its time in seconds. Drag the time to scrub. Double-click it to type an exact value, then press Enter. The digits shown follow the zoom. The grey text beside it is the visible time.
- **Strip.** The rail spans the whole recording and breaks where nothing was recorded. The amber tick is the cursor. The grey thumb is the visible window, but at least 14 pixels wide. Drag the thumb, or press beside it to move there.
- **Plots.** Drag a time plot to pan, scroll to zoom around the pointer and double-click to recenter. Dragging or scrolling over video or a [trajectory](#trajectory) moves only that spatial camera.
- **Corner tools.** Click the panel name or hover and click the sliders to open settings. With multiple panels you can [drag the grip](#panel-layout) or maximize a panel. Videos offer **Fit camera** and optional [pose controls](#video-pose-overlays).
- **Probe.** Open **Probe…** in the sliders of a [linked panel](#shared-probes) or choose **+ → Probes**. The floating window stays open while you explore the timeline.
- **Layers.** Drag a grip to the middle of another time plot or choose **Layers → Add layer**. Click an overlay name in the legend to edit it directly. Use **Layers** for hidden layers or names that don't fit. **×** beside a layer removes that placement. **×** in the panel corner hides the whole panel.
- **+ menu.** Click a name to hide or restore a panel. Shown views have a check mark, and hidden ones are dimmed. Hover for the Python type. The same menu controls playback speed, looping, [guides](#reading-scales), theme and reset.
- **Search.** Lists of more than 12 columns, axis choices or interval categories have a search field. Type any part of a label, in either case. Searching only narrows the list. Checkboxes still act on the original items, and **Show all** restores the full selection even during a search.

A speed other than 1× and an active loop appear in the bar in amber. Click either one to clear it. Press **?**, or click it at the right end of the bar, to see the available shortcuts. Frame stepping appears with visible cameras, gain with visible traces, and jumps with an event or interval target.

| Key | Action |
|---|---|
| Space | Play or pause |
| ← → | Step a quarter window |
| Shift ← → | Step a whole window |
| ↑ ↓ | Zoom time in or out |
| N P | Next or previous interval or event |
| . , | Next or previous video frame |
| ] [ | Faster or slower playback, from 0.125× to 8× |
| Home End | Start or end of the data |
| Backspace | Pause and go back to the view before the last jump |
| L | Loop the interval at the cursor, else the visible window |
| − + | Halve or double the amplitude of the trace panel under the pointer, or the only trace panel |
| S | Show or hide the scale bars |
| A | Show or hide boxed axes |
| T | Switch between dark and light |
| R | Pause, clear the loop, restore the opening window and refit the views |
| ? | Show or hide the key list |
| Esc | Close a menu, then the key list, then restore the layout of a maximized panel |

Letters and signs follow what your keyboard types, whatever its layout. They also work while you hold Shift to read values. Hold an arrow, `.` or `,` to repeat it. In an open menu the arrows and Enter move and choose, and shortcuts wait until it closes.

N and P follow the pointed event row, then the selected interval layer. Anywhere else they follow the interval set used last, or else the top one. With several sets on a panel, use **Layers → Jump and loop** to choose which set N, P and L follow. A loop around one interval moves along with N and P. Ctrl with ← and → also steps where macOS has not taken those keys for Mission Control. Over a camera, `.` and `,` step that camera's frames. Anywhere else they stop at each frame of every visible camera.

**Backspace** undoes a jump: N, P, Home, End, R, a double-click, a typed time, **Fit interval** or a move on the strip. It brings back the time, the zoom and the loop, up to 50 times in a row. Traces then fit that window again and keep their gain. A locked range stays as it is. The gain and the lock that **R** cleared do not come back.

Hold **Shift** to align a vertical guide across time plots. In a stack, the pointed row gets a thicker line. With overlaid lines, the closest line on screen is highlighted and its reading comes first. The amber dot marks the nearest original sample, which can be slightly to the side of the guide. A lone sample or event answers from up to 6 pixels away. The readout gives the original channel, sample time, value and metadata. Gaps and nonfinite samples leave that reading blank. Release Shift to clear the highlight.

Hold **Shift** over a band to shade that epoch across all time plots, including the panel under the pointer. In a dedicated interval panel, the band also gets a bright outline. Over a camera, Shift shows the displayed frame number and timestamp.

A lone interval set initially overlays the first available trace, event or image panel. Show its own panel from **+** to see the individual bands. The automatic overlay shrinks to a strip while that panel is open. With several interval sets, each starts in its own panel.

A view is marked only after it has trailed the cursor for 0.4 s, so quick reads never flash a message. A time plot then shows **Loading…** and a camera gets an amber border while it still shows an earlier frame.

### Panel layout

Hover over a panel and drag the **six-dot grip** beside its sliders. The drop preview shows what will happen on release.

- **Amber line** — Drop near the top or bottom of another time plot to move the whole panel. Panel sizes and settings follow the panels.
- **Teal outline** — Drop over the middle half of a compatible time plot to [add a layer](#layers-on-a-shared-timeline). The source stays visible. A grey message explains an unavailable drop and releasing there leaves the layout unchanged.

Drag cameras and trajectories left or right within their shared row. Drag a camera or trajectory across the time plots to move the whole spatial row above or below them.

Drag an amber divider to resize its two neighbors. **Esc** cancels either drag. Time plots keep the same width so one screen position means the same time across plots.

- In the sliders, open **Layout** to move a time plot up or down, move a spatial view left or right, or place the spatial row above or below the time plots.
- **Maximize** fills the plot area with one panel, as in [Rerun’s viewer](https://rerun.com/docs/visualize/inspect-recordings#change-the-layout). Seek or play as usual. **Restore layout** brings back the previous arrangement at the current time. Showing or hiding a panel also exits maximized mode.
- **Layout → Reset layout** restores the original order and proportions. Hidden panels stay hidden. The time, zoom, fits and colors stay as they were. Layout edits last for the current viewer.

In Python, call `viewer.maximize(name)` on a visible view, `viewer.maximize()` to restore or `viewer.reset_layout()` to reset. Try the [IBL camera layout](images/gallery-ibl-layout.png) with `uv run --locked proto.py ibl`. The three cameras, licks and trials share time. Each panel keeps its own selection.

### Reading scales

Choose **+ → Guides** or switch directly with the keyboard. Guides draw inside the panels. Switching modes preserves the plot size, time alignment, fitted ranges and interval positions.

- **None** is the Python default. Shift still brings up a temporary amplitude bar for stacked traces.
- **Scale bars** (**S**) show a duration such as 500 ms on the lowest data plot. A trace panel with a shared range has an amplitude bar in the lower right. Hold Shift over a stack to see the bar for one channel. The gallery starts in this mode.
- **Boxed axes** (**A**) frame each time plot or trajectory. Time ticks line up across panels, with session seconds on the bottom plot. A single trace has numeric Y ticks that follow its fit and gain. A stack has one tick per channel labeled with its original ID, skipping ticks when space is tight. Trajectory ticks follow the spatial camera. Video stays clear.

Press the active shortcut again to hide the guides. In Python, pass `guides="axes"` to `viz.show` or set `viewer.guides` to `"none"`, `"bars"` or `"axes"`. The older `scales=True` and `viewer.scales = True` select bars. An explicit `guides` argument takes precedence.

![Boxed Lorenz projections above independently scaled x, y and z traces with the y sample highlighted](images/guides.png)

| Data | Reference |
|---|---|
| One trace | A vertical amplitude bar or numeric Y ticks. Values use the stored numbers and default to `a.u.` for unknown units. |
| Stacked traces | With **Shared**, one corner bar applies to every channel. With **Per row**, hold Shift in bar mode to see the scale of one channel. In either mode, Shift shows the sample value. Alt-click a column in **Columns** to see its own numeric axis in boxed mode. |
| Image | A gradient beside the panel name shows the shared color scale. Shift outlines a valid cell and highlights its row. |
| Events | An event exactly at the cursor is drawn over the line. Hold Shift to highlight the original unit's row and enlarge its nearest visible event. Silent rows keep their IDs. |
| Intervals | An amber outline marks the band at the cursor. Shift-hover a band to read its ID, bounds, duration and metadata. |
| Trajectory | An amber dot marks the current sample. Hold Shift to enlarge it and see its time, column labels and values. |
| Video | Each camera keeps its own spatial pan and zoom. |

Trace ranges expand to include larger peaks and stay expanded as you pan back. **−** and **+** adjust the display gain from the samples already on screen. At high gain a peak can extend into a neighboring row. **R** restores the opening fit. When a window holds more than two samples per pixel, each bin draws its minimum and maximum in time order. Bin edges stay fixed to session time.

## Python API

Pass a mapping of unique names to objects on the same session clock. An NWB file works as it is, `viz.show(nap.load_file(path))`, if viz can draw every object in it. Both `center` (cursor time) and `span` (visible duration) are in seconds. Without them the window opens on the first 10 s, or on the whole recording if that is shorter. Use a main guard for video worker processes and call `viz.run()` once. This example uses [IBL](../tests/data/README.md#restore-the-data). You can also [use your own data](#using-your-own-data).

```python
import viz
from tests.data.gallery import ibl

if __name__ == "__main__":
    session = ibl()
    viewer = viz.show(session, center=19, span=14)
    viz.run()
```

In a notebook, end the cell with the viewer and leave out `viz.run()`. Click the plot before you scroll or press keys, because the page has both until then.

The opening window spans 12–26 s. To loop the first trial at half speed, add these calls before `viz.run()`.

```python
trials = session["trials"]
viewer.loop = trials.start[0], trials.end[0]
viewer.seek(trials.start[0])
viewer.play(speed=0.5)
```

| Viewer API | Effect |
|---|---|
| `seek(center, span=None)` | Move the cursor. Omit `span` to keep the current zoom. |
| `jump(center, span=None)`, `back()` | Seek and remember the present view, then return to it like **Backspace**. |
| `pause()`, `play(speed=1.0)`, `loop = None` | Pause, play or clear the loop. |
| `center`, `span`, `speed` | Read or assign the cursor time, the visible seconds and the playback speed. **Space** plays at `speed`. |
| `reset()` | Pause, clear the loop, restore the opening window and refit views, like **R**. |
| `show(name)`, `hide(name)` | Change panel visibility. |
| `refit(name)` | Fit a video or trajectory camera, trace amplitudes or image colors to what is visible. |
| `frame_time(forward, camera=None)` | Find the next or previous frame time across visible cameras, or on a named camera even if hidden. Returns `None` at the end in that direction. |
| `frame_indices` | Read zero-based frame indices by camera. Pending or unavailable frames have value `None`. |
| `figure`, `error` | Access the fastplotlib figure, or read why drawing or a visible source failed. `error` is `None` while nothing has failed, and after a seek or pause until the next read is done. On macOS, import viz before fastplotlib. |
| `close()`, `quit()` | Close immediately or after the current frame. Use `quit()` inside draw callbacks. |

### Layers on a shared timeline

Drag the **six-dot grip** from a single trace or interval panel to the center of a compatible plot. Release when **+ Add trace** or **+ Add bands** appears in teal. The grip adds the named source only. Dropping an existing hidden layer shows it again, and dropping automatic bands on their current plot pins them there.

**Layers → Add layer** lists compatible sources, including hidden panels. The menu appears only when there is a source to add. To see why a drop is unavailable, drag the grip over the target.

[Preview a layer drop](images/layer-drop.png)

Each input starts with its own panel. Add a layer to place that source in another panel. The two synthetic lines below keep their different sample times and share one value scale. The gap comes from their time support. Trial colors encode the same choices behind both the signals and the licks.

![Raw and filtered traces above lick ticks, with aligned green and orange trial bands and one cursor](images/layers.png)

For a runnable example, see [Photon detectors](../examples/detectors.py). To layer existing signals and trials, use their panel names.

```python
viewer.add_layer("raw", source="filtered", kind="trace")
viewer.hide("filtered")
viewer.add_layer("raw", source="trials", kind="bands")
viewer.add_layer("licks", source="trials", kind="bands")
viewer.group_intervals("trials", "choice")
```

Click **trials** in the **raw** legend. Uncheck **Show on raw** to hide the bands there while keeping them on **licks**. Under **Filter across panels**, uncheck a choice to hide those trials everywhere, including during navigation. **Show all** restores the categories and leaves each panel's visibility setting alone.

The first explicit placement of a lone interval set replaces automatic placement. Click **Pin here** beside the automatic layer to keep it on this plot before adding it elsewhere. Toggling or recoloring those bands also pins them. From then on, hiding a panel leaves other placements alone. Show the interval set's own panel from **+** to inspect its intervals in a dedicated row. Adding an existing placement a second time has no effect.

| Call | Effect |
|---|---|
| `viewer.hide("filtered")` or `viewer.show("filtered")` | Hide or show the standalone panel. |
| `viewer.set_layer_visible("raw", "filtered", False)` | Hide just this line. Pass `True` to restore it. The panel's own line can be toggled too. |
| `viewer.set_layer_color("raw", "filtered", "#56ddbf")` | Set a line or ungrouped band color. Pass `None` to follow the theme. |
| `viewer.remove_layer("raw", "filtered")` | Remove this placement. The source stays available. |
| `viewer.select_interval("raw", "trials")` | Choose the interval set for jumps and loops over this panel. |

`kind` can be omitted. A single trace accepts other single traces. The shared fit uses the union of finite ranges. Known units must agree. Adding a trace with unknown units opts into the shared scale.

Explicit interval layers shade trace and event panels and appear as strips in Image view. Adding one interval set to another gives each a narrow lane so overlapping sets remain visible. If the last time plot switches to Trajectory, an automatically placed interval set gets its own row.

### Image

Choose **View → Image** in a `TsdFrame` panel's corner menu, or call `viewer.set_heatmap(name)`. Choose **Traces** or call `viewer.set_traces(name)` to switch back. The time window, column selection, row order and interval placements stay in place. Intervals appear as thin strips at the bottom of the image. Comparison lines on a one-column frame return with the traces.

This example places the same frame in two panels. The gap from 4.4 to 5 seconds is outside the frame's time support.

![A heatmap of 24 channels above five selected traces, with the same gap and cursor in both panels](images/heatmap.png)

For a `TsdFrame` named `data` with integer column labels, use the following setup. The [seismic array example](../examples/seismic_array.py) shows this arrangement with generated data.

```python
viewer = viz.show({"All channels": data, "Selected traces": data}, center=6, span=12)
viewer.set_heatmap("All channels")
viewer.set_columns("Selected traces", [0, 5, 10, 15, 20])
```

- **Columns** lets you select a subset when the rows get too small. Alt-click a column to isolate it. In Python, pass original labels to `viewer.set_columns(name, columns)` or `viewer.set_heatmap(name, columns=columns)`. The first label goes at the top. **Sort by** applies a metadata order to the selection. Restore all columns with `viewer.set_columns(name)`. The menu distinguishes duplicate labels by position. Python selections require unambiguous labels.
- **Cells** center on regular timestamps, meet halfway between neighbors and stop at support boundaries. A clock counts as regular when at least half of the time steps in and around the window are within half a step of their median, and a longer step leaves a gap. When samples are closer than a pixel or timestamps are irregular, each pixel-width bin covers a fixed interval of session time. The first and last bins use only samples inside the window. Duplicate timestamps contribute separately. Empty bins and channels with no finite values in a bin reveal the background. Zero has a color.
- **Mean** averages finite samples per channel in each bin. Choose **RMS** for the root mean square when opposite signs would cancel. A single sample then shows its magnitude. Hold Shift to inspect the original label, metadata, statistic, value and sample time or bin bounds.
- **Values** and **Colormap** sit together in panel settings. Click the gradient for direct access. Expand **Manual limits** to enter exact bounds. Automatic colors use a zero-centered Coolwarm scale when the values cross zero, and Viridis over their own range otherwise. **Fit visible values**, `viewer.refit(name)` or **R** clears manual limits and refits the range.

Returning to **Image** through **View** restores that panel's statistic, palette and manual limits. With automatic limits, the first finite window after returning sets one range for all rows. It holds during playback, seeks and palette changes. Calling `viewer.set_heatmap(name)` directly uses the Python defaults for any omitted display settings.

For example, these calls choose RMS with automatic limits, then a fixed range with a different palette. The available palette names are `"auto"`, `"viridis"`, `"inferno"` and `"coolwarm"`.

```python
viewer.set_heatmap("All channels", statistic="rms")
viewer.set_heatmap("All channels", statistic="rms", limits=(0, 1), palette="inferno")
```

### Trajectory

In a `TsdFrame` panel, choose **View → Trajectory**. Click **X** or **Y** to choose a column. The first visit uses the first two unambiguous labels in source order. Choosing the other axis’s column swaps the pair. **View → Traces** or `viewer.set_traces(name)` restores the trace settings and layers. Returning through **View → Trajectory** restores this panel's axes, trail, reference and aspect setting.

This example shows two projections of one frame above its three traces. The left path covers the four-second window. The right path shows the last two seconds. Both dots mark the same sample.

![Two projections with faint reference points, highlighted trajectories and amber markers aligned in time with the three traces below](images/state-space.png)

For a `TsdFrame` named `data` with columns `u`, `v` and `w`, use the following setup. See the [Lorenz example](../examples/lorenz.py) for a complete script.

```python
views = {"u × v": data, "u × w": data, "coordinates": data}
viewer = viz.show(views, center=20, span=4)
viewer.set_state_space("u × v", "u", "v", reference=data.time_support)
viewer.set_state_space("u × w", "u", "w", reference=data.time_support, trail=2)
```

- **Trail** uses the shared window by default. Set `trail` to a positive duration in seconds for a trailing path, or to zero for just the point. The path joins original sample pairs in time order and breaks at support gaps or nonfinite coordinates.
- **Current point** uses the last finite pair at or before the cursor in the same support interval. It can precede the displayed path. If there is no such pair, the dot disappears. Shift shows the actual sample time.
- **Reference** adds a faint cloud from an optional `IntervalSet`. Pick an interval set from the session or pin the visible window. **Full support** reads both columns for the entire recording, as in the small example above. Use a shorter epoch for a large recording. The default skips the cloud.
- **Equal aspect** keeps the same scale on both axes. Turn it off or pass `equal_aspect=False` for columns in different units.

Drag or scroll over the trajectory to pan or zoom its camera. The camera holds its position during playback and seeks. Choose **Fit camera** or call `viewer.refit(name)` to fit just this trajectory and its reference at the current time. Press **R** to restore the opening time window and refit all views.

Integer labels work too. For a frame with default columns, use `viewer.set_state_space("path", x=0, y=1)`. Sorting the trace rows leaves these labels unchanged.

### Scale, row order and color

Supply data in the units you want to read. Labels come from [the source or frame metadata](#using-your-own-data) and default to `a.u.` for unknown units. For example, use `units={"position": "px"}` in `viz.show` for coordinates already in pixels.

Adjust **Gain** with **−** and **+**. The number shows the multiplier. **Fit** resets it to 1×, unlocks the range and fits visible samples while keeping the chosen scale.

- **Scale** lets you set **Manual limits** for a single trace or a shared range. In a stack, choose **Shared** to compare amplitudes across channels or **Per row** to fit each channel separately.
- **Lock range** freezes the current fit in either mode. Use it to compare amplitudes across time without a larger peak rescaling the plot. Gain still works. Leave it off for automatic expansion. With **Per row**, a column you add later fits once and then holds too. **Fit** or **R** clears the lock.
- **Sort by** keeps equal keys in source order and puts missing entries last. Each row keeps its color when it moves.
- **Color by** opens from the sliders or a click on the color key beside the panel name. Select a **Field**, then a **Colormap**. Text fields offer discrete colors. Numeric fields also offer gradients and cyclic maps. The menu remembers each field's palette, linear limits and cycle separately. Choose **Default** in the field list to clear row coloring.

| Choose a colormap | Effect | Range controls |
| --- | --- | --- |
| Categories, such as `viz` or `Set2` | Each distinct value gets a color. Missing entries use the muted theme color. | None |
| A gradient, such as `viridis` or `Blues` | Values outside the range take the nearest endpoint color. | **Use data range** or **Manual limits** |
| A cyclic map, such as `phase` or `twilight` | Values one turn apart have the same color. | **Cycle** defaults to 0–2π. Select 0–360 for degrees or enter custom bounds. |

In the first ten seconds of DLC, `snout_y` occupies about 4% of its row with **Shared** and 91% with **Per row**. Try **Shared** on LFP to compare amplitudes across electrodes. [Preview the colormap menu](images/gallery-color.png) or try the settings below in the corresponding gallery session.

```python
viewer.set_scale("skeleton", "independent")  # DLC coordinates
viewer.set_scale("lfp", locked=True)         # keep the shared fit
viewer.set_scale("lfp", limits=(-500, 500))  # fixed limits in source units
viewer.refit("lfp")                          # clear the lock and gain
viewer.sort_by("lfp", "group")
viewer.color_by("lfp", "group", palette="Set2")
viewer.color_by("lfp", "channel", palette="viridis")
viewer.sort_by("units", "order")
viewer.color_by("units", "peak", palette="twilight", limits=(0, 2 * np.pi))
```

For descending order, pass `descending=True`. Pass `None` as the field to restore source order or default colors. Without a palette or mode, `viewer.color_by` uses categorical colors. Existing calls with `mode="linear"` or `mode="cyclic"` alone still use the finite data range. When choosing a cyclic palette directly, pass `limits` for any period other than 0–2π.

### Interval categories

In the [sleep and behavior example](../examples/README.md#sleep-and-behavior), click **Behavior** or its sliders to open the interval controls. For an overlay, click its name in the legend. The **categories** or **colors** item under **Layers** opens the same popup even when the bands are hidden.

- Give each epoch one label in an `IntervalSet` [metadata field](https://pynapple.org/generated/pynapple.IntervalSet.set_info.html), for example `nap.IntervalSet([0, 4], [3, 6], metadata={"label": ["Wake", "REM"]})`. Viz selects `label` or `category` automatically when exactly one of those fields is present. Use **Category** to choose a different field for labels, colors and filtering. **None** clears the labels and preserves the metadata.
- **View → Single row** shows all epochs together. **Rows by category** gives each visible category its own row in the same panel. Switching views keeps the current filters, colors and panel sizes.
- **Shift-hover** a band or strip to shade its time span with its displayed color. The tint covers every visible time plot and clears when you release Shift or leave the band. Where bands overlap, **Layers → Jump and loop** gives the selected set priority.
- **Category labels** shows the label where the full text fits. On a short or narrow panel the legend collapses to the panel name.
- **Color by → Field** changes color independently. Try **location** to see where each action took place, or **Duration** to compare bout lengths. Pick a **Colormap** from the previews. Choose **Category** to restore the action colors.
- **Filter** hides categories across all placements, including inspection, jumps and loops. The legend shows them in grey with a hollow dot. **Show all** restores them. Filtering keeps the original interval IDs. **Missing (null)** distinguishes missing values from the text `Missing` when both occur.
- Right-click a band or image strip and choose **Fit interval** to frame its original bounds, even if part of it is offscreen. Press **Backspace** to go back.

The [IBL preset](../proto.py) shows plain trial bands. **N** and **P** move between trial starts over **trials** and individual events over **licks**.

To label and filter the [behavior bouts](../examples/sleep_behavior.py) by action while coloring them by location, use separate fields.

```python
from examples.sleep_behavior import session

viewer = viz.show(session(), center=300, span=600)
viewer.group_intervals("Sleep", "stage")
viewer.group_intervals("Behavior", "action", separate=True)
viewer.color_intervals("Behavior", "location", palette="Set2")
```

| Call | Effect |
| --- | --- |
| `viewer.group_intervals("Behavior", "action")` | Show all actions in one row. Pass `separate=True` for one row per action or `None` as the field to clear the category. |
| `viewer.color_intervals("Behavior", duration=True, palette="viridis")` | Color by length in seconds. Call `viewer.color_intervals("Behavior")` to return to category colors. |
| `viewer.set_category_visible("Behavior", "Rest", False)` | Hide resting bouts. Call `viewer.show_categories("Behavior")` to restore all actions. |

### Shared probes

Use one `viz.Probe` instance for all panels on the same physical probe. The [four-shank example](../examples/linked_probe.py) runs with `uv run --locked examples/linked_probe.py`. For your own session, supply recorded contact IDs, their positions in µm and the ID of each shank. Each row of `xy_um` is an (x, y) pair. Higher y appears toward the top. Omit `shank_ids` for a single shank.

```python
probe = viz.Probe("Probe A", contact_ids=ids, positions=xy_um, shank_ids=shanks)
lfp.set_info(contact_id=contacts_in_lfp_column_order)
units.set_info(peak_contact=contacts_in_unit_index_order)
viewer = viz.show(
    {"LFP": lfp, "Units": units}, center=600, span=5,
    probes={"LFP": probe, "Units": probe}, units={"LFP": "µV"},
)
viewer.color_by("LFP", "shank", palette="Set2")
viewer.color_by("Units", "shank", palette="Set2")
viewer.show_probe(probe)
viz.run()
```

| Input | How rows match contacts |
|---|---|
| `TsdFrame` | Give each original column a distinct `contact_id`. Without this field the original column labels must be contact IDs. A subset or a reordered frame works. |
| `TsGroup` | Give each unit a `peak_contact`. Multiple units may share a contact. Alternatively supply `x_um`, `y_um` and, for multiple shanks, `shank`. The nearest contact on that shank wins, breaking ties in probe order. |

Use unique integer or string contact IDs across the whole probe. Match the ID types exactly. Supplied shanks must agree with the contacts. The viewer fills missing geometry fields locally for inspection, sorting and coloring. With a categorical palette, **shank** uses the same colors across linked panels even when file orders differ.

**Open Ephys and Kilosort4.** Use the geometry for the recorded stream. For example, [ProbeInterface's Open Ephys reader](https://probeinterface.readthedocs.io/en/main/neuropixels_readers.html) reads the experiment's `settings.xml`. Its [probe attributes](https://probeinterface.readthedocs.io/en/main/api.html) include `contact_ids`, `contact_positions`, `shank_ids` and `device_channel_indices`. Use the device mapping and your preprocessing column order to match the LFP. For sorted units, follow the [Kilosort channel map](https://kilosort.readthedocs.io/en/latest/export_files.html) back to the sorter input and then to contact IDs. Keep the same coordinate origin for contact and unit positions. Acquisition file loading stays outside the viewer.

**Selecting and inspecting**

- Click a contact or shank header to toggle it. Alt-click to isolate it. Drag a rectangle to replace the selection, Shift-drag to add, or Cmd-drag on macOS and Ctrl-drag elsewhere to remove. Esc cancels a drag.
- Scroll over the map to zoom in depth. Right-drag to pan. **Fit** restores the depth range. **All** selects all contacts and **Invert** switches selected and unselected contacts.
- **Row step** samples every nth depth row from the lowest selected row on each shank. All selected contacts on that row contribute channels. Dim amber marks selected contacts skipped for traces and images. The raster keeps all units in the selection.
- Uncheck a panel in the selector to keep its current rows. In a linked frame, **Columns → Follow Probe A** controls the same checkbox, using your probe's name. Changing the LFP column subset clears its check while Units keeps following. Recheck it in either place to apply the current contacts and row step.
- An empty selection keeps the panel available and stops its data reads. Trajectories keep their chosen X and Y columns.
- Hover a contact to highlight corresponding displayed rows. Hover a linked row to find its contact and matching rows elsewhere. With the selector closed, hold Shift for cross-panel highlighting.

In Python, `viewer.select_contacts(probe, ids, step=4)` sets the selection and the row step. Pass `targets=["LFP"]` to leave other panels unchanged. Omit `targets` to include all attached panels. `viewer.selected_contacts(probe)` returns contact IDs in probe order before thinning. `viewer.select_contacts(probe)` restores all rows and targets. `viewer.show_probe(probe, False)` closes the selector and keeps the selection.

### Video pose overlays

Run `uv run --locked proto.py dlc` with the [DLC recording](../tests/data/README.md#restore-the-data). Open the video panel’s sliders to switch **Pose points** and **Connections** independently. Zoom or pan the image to inspect tracking. Press **.** and **,** to step through frames.

![A zoomed DLC video with four points on the mouse and lines connecting the snout, ears and tail base. The camera menu shows both toggles.](images/gallery-dlc-pose.png)

Pass a `TsdFrame` as `pose` with one row per video frame and matching timestamps in seconds. Name each pair `<part>_x` and `<part>_y`, in any column order. Use image pixels with the origin at the top left and y increasing downwards. The [DLC loader](../tests/data/gallery.py) converts the y-up traces back to this convention for the overlay.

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

Omit `connections` for points alone. The viewer ignores extra columns such as likelihoods. Keep a row for every frame and use `NaN` for missing coordinates. A missing or out-of-image point hides just that point and its attached lines. While seeking, the overlay follows the displayed frame, even when decoding trails the cursor.

### Using your own data

Pair each local movie with one finite timestamp per frame, sorted in presentation order. Keep the original recording clock for both video and Pynapple data. This example assumes `lfp`, `units`, `epochs` and `frame_times` all come from one session.

```python
import viz

if __name__ == "__main__":
    inputs = {
        "camera": viz.Video("camera.mp4", t=frame_times),
        "LFP": lfp,             # Tsd or TsdFrame
        "units": units,         # Ts or TsGroup
        "epochs": epochs,       # IntervalSet
    }
    viewer = viz.show(
        inputs, center=600.5, span=1,
        theme="light", scales=True, units={"LFP": "counts"},
    )
    viz.run()
```

Any subset works, including a single `IntervalSet` or several cameras. Explicit `units` for trace names take precedence over an unambiguous `unit` or `units` field on a frame. Labels describe the stored values without converting them. The gallery uses raw counts for LFP and pixels for pose. Samples must be real numbers. Pass `np.abs(...)` of a complex wavelet or Hilbert transform to see its magnitude.

Each figure starts with `theme="dark"` and no guides unless specified. Assign `viewer.theme` or `viewer.guides` to change them live. Switching themes preserves the current graphics, video textures and clock.

## How views share time

A time plot asks for an interval. A spatial panel asks for a trajectory and the current coordinate pair. A video asks for the frame at the center of the interval. All read the same clock, even when their sampling rates and recording boundaries differ.

The viewer keeps the original float64 timestamps in seconds. Rounding a frame time to integer nanoseconds can move it just before the frame boundary and select the previous frame. For drawing, the viewer subtracts the loaded window's center before converting time coordinates to float32. This keeps nearby samples distinct even several hours into a recording.

```mermaid
flowchart TB
    commands["Python API · ImGui · keyboard"] --> clock["Clock<br/>center, span, playback speed"]
    clock --> loader["WindowLoader<br/>one worker per viewer"]
    layout["Layout<br/>visible panels and pixel width"] --> loader
    loader -->|"visible interval + pixel width"| signals["Pynapple adapters<br/>slice samples, events and epochs"]
    loader -->|"window or trail + cursor"| pairs["TsdFrame adapter<br/>select paired columns"]
    loader -->|"center time"| frames["Video adapter<br/>select frame by timestamp"]
    frames <-->|"frame index / decoded planes"| reader["asyncvideo<br/>one reader per video"]
    subgraph figure["fastplotlib.Figure"]
        plots["Time panels<br/>one camera and scale per panel"]
        layers["Layers<br/>lines, images, ticks and bands"]
        images["Video panels<br/>one per camera"]
        spatial["Trajectories<br/>reference, path and current point"]
    end
    signals -->|"one result per source and view settings"| layers
    layers --> plots
    frames -->|"decoded frame and optional pose row"| images
    pairs --> spatial
    plots -.->|"horizontal pan or zoom"| clock
```

### Window reads and reuse

The geometry of a shared probe is immutable. Each viewer owns its own selection for each probe. It resolves contacts to original column positions and unit indices before the worker reads the next window. The worker keeps the original unit positions when filtering the merged event slice. Sorting maps those positions to displayed rows, so coloring, event navigation and inspection keep using the original IDs.

The [viewer](../src/viz/viewer.py) snapshots the readers for visible layers. The [loader](../src/viz/loader.py) sends them to a single worker. Each result carries the window used to calculate its coordinates. The render thread applies results only to placements that still match the request. If an upload fails partway through, the viewer clears the partial plots and reads the window again on the next seek.

Placements with the same source and view settings share one result and keep separate graphics. Reordering or recoloring loaded layers reuses the current window. Shift inspection uses the loaded samples. For a raster, **N** and **P** search the loaded row first. If the event lies beyond the window, the worker queries the original unit. A newer seek cancels the jump.

| View | Data read and retained |
|---|---|
| Traces | Visible samples and selected columns, plus one sample on each side so that the line reaches the plot edges. Dense bins keep extrema in time order. The trace scale subtracts the fitted midpoint before packing float64 values into float32 vertices. |
| Image | Selected columns in source order. The worker reduces dense windows in blocks and keeps bin values and validity for inspection. Each placement updates one RGBA image. |
| Trajectory | Two original columns. The current point can require a search back within the same support interval. A reference cloud stays fixed across seeks and trail changes. |
| Events | Each visible train or the merged `TsGroup` slice, with original IDs and duplicate timestamps. |
| Intervals | Overlapping epochs, including those that start before the window. Drawing merges subpixel coverage per category. A band shorter than a pixel is drawn a pixel wide, over the neighbors that it touches, and answers there. Any band answers up to 1.5 pixels beside it. Readings and navigation use the original bounds. |
| Video | The last displayed frame and its optional pose. Each camera skips unchanged frames and leaves buffering to the decoder. |

## Playback and seeking

Each camera opens one [asyncvideo](https://pypi.org/project/asyncvideo/) reader on first use. viz turns on its [decoder threads](../README.md#movies), so most formats decode on several cores. The reader checks the frame count against the supplied timestamps. Within coverage, `t.searchsorted(center, side="right") - 1` selects the last frame at or before the cursor. Outside the first and last recorded timestamps the image is hidden.

- **Play.** The worker requests changed frames together, then slices the time plots. If a previous frame is still decoding, the worker waits for the requested frame before advancing playback. The render thread presents each complete group and samples the wall clock again. Slow decodes can skip display times without accumulating a queue.
- **Scrub.** The plots move immediately, keeping loaded samples at their true times. A newer seek stops the worker from waiting for frames, and from reducing a window more than twice as long as the new one. Completed results still appear as you drag. Outside playback the signals of a seek never wait for a frame, and the first window appears before the movies open.
- **Pending frames.** Each camera keeps one decode in flight, then requests the latest cursor position. While waiting within coverage, the previous frame stays visible and `frame_indices` reports `None`. An amber border appears after 0.4 s.
- **Errors.** A source that cannot be read shows the reason in its own view, and its name in any other view that it overlays. If its own view is hidden, bring it back from the **+** menu to read the reason. Everything else goes on, including playback. The message stays until the source works again. The next seek or pause tries it once more. Playback does so after a second, or after ten times as long as the failed attempt took if that is longer. A movie that is damaged or has the wrong number of frames is not opened again, so correct it and open a new viewer. viz logs the first failure of a source and stays quiet until it works, while asyncvideo prints each frame that fails. An unexpected error while drawing appears at the top of the window until the next seek, and may pause playback.
- **Loop.** Playback that reaches the end of the loop returns to its start. N and P move a loop around one interval along. Any other seek past that end leaves the loop set, and playback from there runs on to the end of the data. Playing from the end of the data starts over at the loop, or at the start without one.
- **Rest.** fastplotlib redraws an ImGui figure on every tick. After one second with no input, playback or pending read, the figure drops from 60 to 20 frames per second. Any input restores the full rate, so the first frame after a rest can be up to 50 ms late.
- **Close.** The worker releases every reader after any in-flight work exits. No decode or process join runs on the render thread.

The IBL and DLC videos use native YUV planes. The full-range head-direction video uses RGB conversion on the worker because fastplotlib 0.7 assumes limited range for YUV. The [data preparation script](../tests/data/prepare.py) builds lossless, seekable copies for head direction and DLC. Head-direction timing assumes 25 Hz from zero because the NWB lacks recorded frame times.

## Testing

Run `uv run --locked pytest -q -rs` for the full suite and the reasons for any skips. The groups also run independently.

| Command after `uv run --locked pytest -q` | Coverage | Needs |
|---|---|---|
| `tests/test_adapters.py tests/test_scales.py tests/test_video.py` | Window selection, gaps, extrema, round scale-bar distances, duration labels, gain, frame selection, pose validation, decode scheduling, decoder threads and movies that fail | CPU only, synthetic inputs |
| `tests/test_controls.py` | [Menu behavior](#controls), drag and drop, literal labels, panel layout, gain, colormaps and ranges, context-sensitive shortcuts, search and narrow windows | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_guides.py` | Boxed axes, shared and local amplitude bars, unit labels, Shift highlights, sorted IDs, sample times and gaps | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_probes.py` | Shared geometry, channel and unit identity, stale reads, map gestures, reconnecting from Columns, hover and row sampling | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_sleep_behavior.py` | [Sleep and behavior](../examples/README.md#sleep-and-behavior) intervals, gaps, panel-specific navigation, filtering, labels and compact legends | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_viewer.py tests/test_layers.py tests/test_state_space.py tests/test_heatmap.py` | Clock, input, view settings, heatmap alignment and transparency, spatial cameras, paired trajectories, local visibility and shared filters, overlay placement and export, shared reads, row identity, scale bars, theme isolation, resizing, failed reads and their retries, coalescing and shutdown | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_gallery.py -rs` | Real readers, camera alignment, trial bounds, DLC overlays, texture reuse, event counts and dense LFP | Offscreen WGPU adapter and [local recordings](../tests/data/README.md). Missing sessions skip individually. |

The [offscreen fixture](../tests/conftest.py) selects the backend before fastplotlib loads and fails on errors that rendercanvas or viz catches and logs. The [draw helper](../tests/_offscreen.py) waits for the requested center, span and pixel width. Use `viewer.figure.canvas.draw()` to inspect ImGui overlays. `viewer.figure.export_numpy()` captures the graphics alone.

For a desktop check, run `uv run --locked examples/seismic_array.py`. Drag the traces above the image using the grip, then try **S**, **A**, **T** and **+**. Check that Shift brings the bar to the selected row, that gain updates its size, and that the time under the pointer stays fixed during zoom. Hide a view with **×** and bring it back from the **+** menu. With IBL data, run `uv run --locked proto.py ibl`, scrub across trials and check the three frames with Shift. The offscreen suite cannot check native window focus, trackpad feel or display scaling.
