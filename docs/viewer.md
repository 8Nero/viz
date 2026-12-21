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

- **Time.** The amber line at the center of the plots is the cursor. The bar shows its time in seconds. Drag the time to scrub. Double-click it to type an exact value, then press Enter. The digits shown follow the zoom.
- **Strip.** The rail spans the whole recording and breaks where nothing was recorded. The grey thumb is the visible window and the amber tick is the cursor. Click or drag to move there.
- **Plots.** Drag a time plot to pan, scroll to zoom around the pointer and double-click to recenter. Dragging or scrolling over video or a [trajectory](#trajectory) moves only that spatial camera.
- **Corner tools.** Hover over a panel to reveal its settings, maximize and hide buttons. Click the sliders for the available views and controls. Videos offer **Fit camera** and optional [pose controls](#video-pose-overlays).
- **Layers.** Choose **Layers → Add layer**, toggle individual contributors or click a swatch to change color. **×** in the list removes an overlay. **×** in the panel corner hides the whole panel.
- **+ menu.** Click a name to hide or restore a panel. Hidden views are dimmed. Hover for the Python type. The same menu controls playback speed, looping, scales, theme and reset.
- **Search.** Lists of more than 12 columns, axis choices or interval categories have a search field. Type any part of a label, in either case. Searching only narrows the list. Checkboxes still act on the original items, and **Show all** restores the full selection even during a search.

A speed other than 1× and an active loop appear in the bar in amber. Click either one to clear it. Press **?** to see the available shortcuts. Frame stepping appears with visible cameras, gain with visible traces, and jumps with an event or interval target.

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
| L | Loop the interval at the cursor, else the visible window |
| − + | Halve or double the amplitude of the trace panel under the pointer, or the only trace panel |
| S | Show or hide the scale bars |
| T | Switch between dark and light |
| R | Pause, clear the loop, restore the opening window and refit the views |
| ? | Show or hide the key list |

N and P follow the pointed event row, then the selected interval layer, then the session's only interval set. With several sets on a panel, use **Layers → Jump and loop** to choose which set N, P and L follow. Ctrl with ← and → also steps where macOS has not taken those keys for Mission Control. Over a camera, `.` and `,` step that camera's frames. Anywhere else they stop at each frame of every visible camera.

Hold Shift over a plot to align a vertical guide and read the time, original row ID and metadata. Each visible trace reports its nearest sample in the loaded window within the same support interval. A gap or nonfinite sample leaves that reading blank. The separate `y` value gives the pointer's vertical coordinate. On traces, events and images, Shift includes every matching visible interval. In an interval panel, it inspects the band under the pointer. Over a camera it shows the displayed frame number and timestamp.

A lone interval set initially overlays the first available trace, event or image panel. Show its own panel from **+** to see the individual bands. The automatic overlay shrinks to a strip while that panel is open. With several interval sets, each starts in its own panel.

A view is marked only after it has trailed the cursor for 0.4 s, so quick reads never flash a message. A time plot then shows **Loading…** and a camera gets an amber border while it still shows an earlier frame.

### Panel layout

Drag an amber divider to resize its two neighbors. Press **Esc** during the drag to cancel. Time plots keep the same width so one screen position means the same time across plots. Video and trajectory views share a row with adjustable widths.

- In the sliders, open **Layout** to move a time plot up or down, move a spatial view left or right, or place the spatial row above or below the time plots.
- **Maximize** fills the plot area with one panel, as in [Rerun’s viewer](https://rerun.com/docs/visualize/inspect-recordings#change-the-layout). Seek or play as usual. **Restore layout** brings back the previous arrangement at the current time. Showing or hiding a panel also exits maximized mode.
- **Layout → Reset layout** restores the original order and proportions. Hidden panels stay hidden. The time, zoom, fits and colors stay as they were. Layout edits last for the current viewer.

In Python, call `viewer.maximize(name)` on a visible view, `viewer.maximize()` to restore or `viewer.reset_layout()` to reset. Try the [IBL camera layout](images/gallery-ibl-layout.png) with `uv run --locked proto.py ibl`. The three cameras, licks and trials share time. Each panel keeps its own selection.

### Reading scales

The gallery starts with scales visible. The Python API keeps them off by default. Press **S** to switch at any time. A bar in the bottom-right corner of the lowest plot of data spans a round duration such as 500 ms and follows the zoom. The bar at the bottom gives the cursor in absolute session seconds.

| Data | Reference |
|---|---|
| One trace | A vertical bar of a round amplitude, with the unit label if you gave one. The initial range fits the signal, including any nonzero baseline. |
| Stacked traces | By default all rows share one scale centered on zero. With **Per row** the bar follows the pointed row and names its source ID. |
| Image | A gradient beside the panel name shows the shared color scale. Hover it for the endpoints and unit. |
| Events | One color per row, repeating after 18 rows. Hold Shift for the row name or original unit ID. |
| Intervals | An amber outline marks the band at the cursor. Hold Shift for the original ID, bounds, duration and metadata. |
| Trajectory | An amber dot marks the current sample. Hold Shift for its time, column labels and values. |
| Video | Each camera keeps its own spatial pan and zoom. |

Trace ranges expand to include larger peaks and stay expanded as you pan back. **−** and **+** adjust the display gain from the samples already on screen. At high gain a peak can extend into a neighboring row. **R** restores the opening fit. When a window holds more than two samples per pixel, each bin draws its minimum and maximum in time order. Bin edges stay fixed to session time.

## Python API

Pass a mapping of unique names to objects on the same session clock. Both `center` (cursor time) and `span` (visible duration) are in seconds. Use a main guard for video worker processes and call `viz.run()` once. This example uses [IBL](../tests/data/README.md#restore-the-data). You can also [use your own data](#using-your-own-data).

```python
import viz
from tests.data.gallery import ibl

if __name__ == "__main__":
    session = ibl()
    viewer = viz.show(session, center=19, span=14)
    viz.run()
```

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
| `pause()`, `play(speed=1.0)`, `loop = None` | Pause, play or clear the loop. |
| `reset()` | Pause, clear the loop, restore the opening window and refit views, like **R**. |
| `show(name)`, `hide(name)` | Change panel visibility. |
| `frame_time(forward, camera=None)` | Find the next or previous frame time across visible cameras, or on a named camera even if hidden. Returns `None` at the end in that direction. |
| `frame_indices` | Read zero-based frame indices by camera. Pending or unavailable frames have value `None`. |
| `figure`, `error` | Access the fastplotlib figure or check for a read error. |
| `close()`, `quit()` | Close immediately or after the current frame. Use `quit()` inside draw callbacks. |

### Layers on a shared timeline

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
- **Cells** center on regular timestamps and stop at support boundaries. When samples are closer than a pixel or timestamps are irregular, each pixel-width bin covers a fixed interval of session time. The first and last bins use only samples inside the window. Duplicate timestamps contribute separately. Empty bins and channels with no finite values in a bin reveal the background. Zero has a color.
- **Mean** averages finite samples per channel in each bin. Choose **RMS** for the root mean square when opposite signs would cancel. A single sample then shows its magnitude. Hold Shift to inspect the original label, metadata, statistic, value and sample time or bin bounds.
- **Image colors** opens from the sliders or by clicking the gradient. Choose **Values** for Mean or RMS, **Colormap** for a preview list, and **Manual limits** for exact bounds. The first finite window sets one range for all rows. It holds during playback and seeks. Automatic colors use Viridis for nonnegative values and a zero-centered Coolwarm scale for signed values. **Fit visible values**, `viewer.refit(name)` or **R** refits the range.

For example, these calls choose RMS with automatic limits, then a fixed range with a different palette. The available palette names are `"auto"`, `"viridis"`, `"inferno"` and `"coolwarm"`.

```python
viewer.set_heatmap("All channels", statistic="rms")
viewer.set_heatmap("All channels", statistic="rms", limits=(0, 1), palette="inferno")
```

### Trajectory

In a `TsdFrame` panel, choose **View → Trajectory**. **X** and **Y** start with the first two unambiguous column labels in source order. Selecting the other axis’s column swaps the pair. **View → Traces** or `viewer.set_traces(name)` restores the trace settings and layers.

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

Drag or scroll over the trajectory to pan or zoom its camera. The camera holds its position during playback and seeks. Press **R** to restore the opening time window and refit all views. In Python, `viewer.refit(name)` fits just that trajectory and its reference at the current time.

Integer labels work too. For a frame with default columns, use `viewer.set_state_space("path", x=0, y=1)`. Sorting the trace rows leaves these labels unchanged.

### Scale, row order and color

Adjust **Gain** with **−** and **+**. The number shows the multiplier. **Fit** resets it to 1×, unlocks the range and fits visible samples while keeping the chosen scale.

- **Scale → Shared** gives all channels the same range. Expand **Manual limits** to enter a low and high value in the signal's units. **Per row** fits each channel separately. Either mode can **Lock range** to keep its fit while you pan.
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

In the [sleep and behavior example](../examples/README.md#sleep-and-behavior), click **Behavior** or its sliders to open the interval controls. For an overlay, open **Layers** and choose the layer’s **categories** submenu.

- **Category** selects one metadata field for labels, rows and filtering. An `IntervalSet` can have [several fields per epoch](https://pynapple.org/generated/pynapple.IntervalSet.set_info.html). Choosing **None** leaves the bands unlabeled and preserves the metadata.
- **View** switches between **Single row** and **Rows by category** within the same panel height. **Category labels** shows only the category and only where the full text fits. On a short or narrow panel the legend collapses to the panel name.
- **Color by → Field** changes color independently. Try **location** to see where each action took place, or **Duration** to compare bout lengths. Pick a **Colormap** from the previews. Choose **Category** to restore the action colors.
- **Filter** hides categories across all placements, including inspection, jumps and loops. **Show all** restores them. Filtering keeps the original interval IDs. **Missing (null)** distinguishes missing values from the text `Missing` when both occur.
- Right-click a band and choose **Fit interval** to frame its original bounds, even if part of it is offscreen. Press **R** to restore the opening window.

The [IBL preset](../proto.py) shows plain trial bands. **N** and **P** move between trial starts over **trials** and individual events over **licks**.

To group the [behavior bouts](../examples/sleep_behavior.py) by action and color them by location, use separate fields.

```python
from examples.sleep_behavior import session

viewer = viz.show(session(), center=300, span=600)
viewer.group_intervals("Sleep", "stage", separate=True)
viewer.group_intervals("Behavior", "action", separate=True)
viewer.color_intervals("Behavior", "location", palette="Set2")
```

| Call | Effect |
| --- | --- |
| `viewer.group_intervals("Behavior", "action")` | Combine actions on one row. Pass `None` as the field to remove grouping. |
| `viewer.color_intervals("Behavior", duration=True, palette="viridis")` | Color by length in seconds. Call `viewer.color_intervals("Behavior")` to return to category colors. |
| `viewer.set_category_visible("Behavior", "Rest", False)` | Hide resting bouts. Call `viewer.show_categories("Behavior")` to restore all actions. |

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

Any subset works, including a single `IntervalSet` or several cameras. Explicit `units` for trace names take precedence over an unambiguous `unit` or `units` field on a frame. Labels describe the stored values without converting them. The gallery uses raw counts for LFP and pixels for pose.

Each figure starts with `theme="dark"` and `scales=False` unless specified. Assign `viewer.theme` or `viewer.scales` to change them live. Switching themes preserves the current graphics, video textures and clock.

## How views share time

A time plot asks for an interval. A spatial panel asks for a trajectory and the current coordinate pair. A video asks for the frame at the center of the interval. All read the same clock, even when their sampling rates and recording boundaries differ.

The viewer keeps the original float64 timestamps in seconds. Rounding a frame time to integer nanoseconds can move it just before the frame boundary and select the previous frame. For drawing, the viewer subtracts the loaded window's center before converting time coordinates to float32. This keeps nearby samples distinct even several hours into a recording.

```mermaid
flowchart TB
    commands["Python API · ImGui · keyboard"] --> clock["Viewer clock<br/>center, span, playback speed"]
    clock -->|"visible interval + pixel width"| signals["Pynapple adapters<br/>slice samples, events and epochs"]
    clock -->|"window or trail + cursor"| pairs["TsdFrame adapter<br/>select paired columns"]
    clock -->|"center time"| frames["Video adapter<br/>select frame by timestamp"]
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

The worker reads only sources with visible consumers. Placements with the same source and view settings share one result and keep separate graphics. Reordering or recoloring loaded layers reuses the current window. The render thread applies results only to placements that still match the request.

| View | Data read and retained |
|---|---|
| Traces | Visible samples and selected columns. Dense bins keep extrema in time order. |
| Image | Selected columns in source order. The worker reduces dense windows in blocks and keeps bin values and validity for inspection. Each placement updates one RGBA image. |
| Trajectory | Two original columns. The current point can require a search back within the same support interval. A reference cloud stays fixed across seeks and trail changes. |
| Events | Each visible train or the merged `TsGroup` slice, with original IDs and duplicate timestamps. |
| Intervals | Overlapping epochs, including those that start before the window. Drawing merges subpixel coverage per category. Inspection and navigation use the original bounds. |
| Video | The last displayed frame and its optional pose. Each camera skips unchanged frames and leaves buffering to the decoder. |

## Playback and seeking

Each camera opens one [asyncvideo](https://pypi.org/project/asyncvideo/) reader on first use. The reader checks the frame count against the supplied timestamps. Within coverage, `t.searchsorted(center, side="right") - 1` selects the last frame at or before the cursor. Outside the first and last recorded timestamps the image is hidden.

- **Play.** The worker requests changed frames together, then slices the time plots. The render thread presents each complete group and samples the wall clock again. Slow decodes can skip display times without accumulating a queue.
- **Scrub.** The plots move immediately, keeping loaded samples at their true times. A newer seek stops the worker from waiting for frames. Completed results still appear as you drag. Outside playback the signals never wait for video.
- **Pending frames.** Each camera keeps one decode in flight, then requests the latest cursor position. While waiting within coverage, the previous frame stays visible and `frame_indices` reports `None`. An amber border appears after 0.4 s. A failed read pauses playback and displays the error. Seek again to retry.
- **Loop.** Playback that reaches the end of the loop returns to its start. A seek past that end leaves the loop set, and playback from there runs on to the end of the data.
- **Rest.** fastplotlib redraws an ImGui figure on every tick. After one second with no input, playback or pending read, the figure drops from 60 to 20 frames per second. Any input restores the full rate, so the first frame after a rest can be up to 50 ms late.
- **Close.** The worker releases every reader after any in-flight work exits. No decode or process join runs on the render thread.

The IBL and DLC videos use native YUV planes. The full-range head-direction video uses RGB conversion on the worker because fastplotlib 0.7 assumes limited range for YUV. The [data preparation script](../tests/data/prepare.py) builds lossless, seekable copies for head direction and DLC. Head-direction timing assumes 25 Hz from zero because the NWB lacks recorded frame times.

## Testing

Run `uv run --locked pytest -q -rs` for the full suite and the reasons for any skips. The groups also run independently.

| Command after `uv run --locked pytest -q` | Coverage | Needs |
|---|---|---|
| `tests/test_adapters.py tests/test_scales.py tests/test_video.py` | Window selection, gaps, extrema, round scale-bar distances, duration labels, gain, frame selection, pose validation and decode scheduling | CPU only, synthetic inputs |
| `tests/test_controls.py` | [Menu behavior](#controls), literal labels, panel layout, gain, colormaps and ranges, context-sensitive shortcuts, search and narrow windows | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_sleep_behavior.py` | [Sleep and behavior](../examples/README.md#sleep-and-behavior) intervals, gaps, panel-specific navigation, filtering, labels and compact legends | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_viewer.py tests/test_layers.py tests/test_state_space.py tests/test_heatmap.py` | Clock, input, heatmap alignment and transparency, spatial cameras, paired trajectories, overlay placement and export, shared reads, row identity, scale bars, theme isolation, resizing, coalescing and shutdown | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_gallery.py -rs` | Real readers, camera alignment, trial bounds, DLC overlays, texture reuse, event counts and dense LFP | Offscreen WGPU adapter and [local recordings](../tests/data/README.md). Missing sessions skip individually. |

The [offscreen fixture](../tests/conftest.py) selects the backend before fastplotlib loads and fails on errors that rendercanvas catches and logs. The [draw helper](../tests/_offscreen.py) waits for the requested center, span and pixel width. Use `viewer.figure.canvas.draw()` to inspect ImGui overlays. `viewer.figure.export_numpy()` captures the graphics alone.

For a desktop check, run `uv run --locked examples/seismic_array.py`, zoom at the pointer and alternate **S**, **T** and **+** over the traces. Check that the amplitude bar follows the gain and the time under the pointer stays fixed during zoom. Hide a view with **×** and bring it back from the **+** menu. With IBL data, run `uv run --locked proto.py ibl`, scrub across trials and check the three frames with Shift. The offscreen suite cannot check native window focus, trackpad feel or display scaling.
