# Viewer guide

[proto04.py](../proto04.py) opens one [gallery recording](../tests/data/README.md) using the editable [viz package](../src/viz). Run these commands from the project root.

```sh
uv sync --locked
uv run --locked proto04.py ibl             # three cameras, licks and trials
uv run --locked proto04.py head_direction  # one camera, units and Isomap coordinates
uv run --locked proto04.py dlc             # one camera and eight pose coordinates
uv run --locked proto04.py lfp             # 16 channels at 1,250 Hz
```

## Controls

The plots fill the window. Each view shows its name in its top-left corner. The bar at the bottom holds a **+** menu, play, the time of the cursor and a scrub strip.

<picture>
  <source media="(prefers-color-scheme: light)" srcset="images/viewer-light.png">
  <img src="images/viewer-dark.png" alt="A speed trace over trial bands, five stacked channels, spike trains colored by unit and a row of trials, with scale bars in the corners and one amber cursor">
</picture>

The same synthetic data in the [dark](images/viewer-dark.png) and [light](images/viewer-light.png) themes.

- **Time.** The amber line at the center of the plots is the cursor. The bar shows its time in seconds. Drag the time to scrub. Double-click it to type an exact value, then press Enter. The digits shown follow the zoom.
- **Strip.** The rail spans the whole recording and breaks where nothing was recorded. The grey thumb is the visible window and the amber tick is the cursor. Click or drag to move there.
- **Plots.** Drag a time plot to pan, scroll to zoom around the pointer and double-click to recenter. Cameras pan and zoom independently.
- **Corner tools.** Point at a view to light up its name and show its tools in the top-right corner. The sliders halve, double or refit the amplitude of a trace plot. **×** hides the view and the others share its space.
- **+ menu.** The menu lists every view with its type. Click a name to show or hide it. Hidden views are dimmed. Below them are the speed, loop, scales, theme and reset, then the shortcuts and Quit.

A speed other than 1× and an active loop appear in the bar in amber. Click either one to clear it.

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
| R | Pause, clear the loop, restore the opening window and refit the traces |
| ? | Show or hide the key list |

N and P follow the row under the pointer: one unit's spikes, an event train or the starts of an interval set. Anywhere else they follow the session's only interval set. Ctrl with ← and → does the same where macOS has not taken those keys for Mission Control. Over a camera, `.` and `,` step that camera's frames. Anywhere else they stop at each frame of every visible camera.

Hold Shift over a plot to align a vertical guide across tracks and read the time and row ID. On traces, `y` gives the vertical coordinate of the pointer in the row's units. You can measure between samples or across a gap without fetching or interpolating a sample. Over an interval, or over the bands of a hidden interval set, Shift shows its original bounds and metadata. Over a camera it shows the frame number and timestamp.

When the session has one interval set and other plots, its intervals are solid bands behind the top time plot. Its own row starts hidden. Show it from the **+** menu to see the interval numbers and a brighter band for the interval under the cursor. Several interval sets each get a row.

A view is marked only after it has trailed the cursor for 0.4 s, so quick reads never flash a message. A time plot then shows **Loading…** and a camera gets an amber border while it still shows an earlier frame.

### Reading scales

The gallery starts with scales visible. The Python API keeps them off by default. Press **S** to switch at any time. A bar in the bottom-right corner of the lowest plot of data spans a round duration such as 500 ms and follows the zoom. The bar at the bottom gives the cursor in absolute session seconds.

| Data | Reference |
|---|---|
| One trace | A vertical bar of a round amplitude, with the unit label if you gave one. The initial range fits the signal, including any nonzero baseline. |
| Stacked traces | The same bar, measured against one row. All rows share one scale and each row is centered on zero. |
| Events | One color per row, repeating after 18 rows. Hold Shift for the row name or original unit ID. |
| Intervals | The row shows the original indices. Hold Shift for the bounds and metadata. |
| Video | Each camera keeps its own spatial pan and zoom. |

The plots have no axes or row labels. Hold Shift to read an absolute time, value or row.

Trace ranges expand to include larger peaks and stay expanded as you pan back. **−** and **+** adjust the display gain from the samples already on screen. At high gain a peak can extend into a neighboring row. **R** restores the opening fit. When a window holds more than two samples per pixel, each bin draws its minimum and maximum in time order. Bin edges stay fixed to session time.

## Python API

Pass a mapping of names to objects on the same session clock. `center` sets the time of the cursor and `span` sets the visible duration, both in seconds. Run the desktop event loop once. Use a main guard in scripts because video decoding starts worker processes.

```python
import viz
from tests.data.gallery import ibl

if __name__ == "__main__":
    session = ibl()
    viewer = viz.show(session, center=19, span=14)
    viz.run()
```

The opening window spans 12–26 s and includes 177 licks and four trials. To start at the first go cue and play at half speed, add the following before `viz.run()`.

```python
cue = session["trials"].metadata["goCue_times"].iloc[0]
viewer.seek(cue)
viewer.play(speed=0.5)
```

To repeat the first trial, set the loop to its bounds. Set it to `None` to stop looping.

```python
viewer.loop = session["trials"].start[0], session["trials"].end[0]
```

The viewer also exposes `pause()`, `seek(center, span=None)`, `hide(name)`, `show(name)`, `frame_time(forward, camera=None)`, `close()`, `quit()`, `figure`, `frame_indices` and `error`. `hide` and `show` take the name of a view from the mapping. Names must differ as text. `quit` closes the window after the current frame and is safe to call from a draw callback. `frame_time` returns the time of the next or previous video frame, or `None` past the last one. A named camera counts even while hidden. Without a name, only visible cameras count. Showing a plot again reads only that plot. Reads are asynchronous. Once the first cue at 13.649192 s has loaded, the zero-based frame indices are **499** on the left, **247** on the body camera and **1,249** on the right. A pending or unavailable frame has index `None`.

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

Any subset works, including a single `IntervalSet` or several cameras. Supply `units` only for traces in the mapping. Labels describe the stored values without converting them. The gallery uses raw counts for LFP and pixels for pose. Omit the label when the units are unknown.

Each figure starts with `theme="dark"` and `scales=False` unless specified. Assign `viewer.theme` or `viewer.scales` to change them live. Switching themes preserves the current graphics, video textures and clock.

## How views share time

A time plot asks for an interval. A video asks for the frame at the center of that interval. Both read the same clock, even when their sampling rates and recording boundaries differ.

```mermaid
flowchart TB
    commands["Python API · ImGui · keyboard"] --> clock["Viewer clock<br/>center, span, playback speed"]
    clock -->|"visible interval + pixel width"| signals["Pynapple adapters<br/>slice samples, events and epochs"]
    clock -->|"center time"| frames["Video adapter<br/>select frame by timestamp"]
    frames <-->|"frame index / decoded planes"| reader["asyncvideo<br/>one reader per video"]
    subgraph figure["fastplotlib.Figure"]
        plots["Time panels<br/>traces, raster, intervals"]
        images["Image panels<br/>one per camera"]
    end
    signals --> plots
    frames --> images
    plots -.->|"horizontal pan or zoom"| clock
```

## What needs a cache?

Keep the current graphics and source references. Introduce a cache only when reusing a result saves meaningful work during pan or playback.

| Input | Default display | What to retain |
|---|---|---|
| `Tsd`, `TsdFrame` | Line or stacked traces | Slice with `sl = obj.get_slice(lo, hi)` and read `obj.d[sl]`. Start without a second raw buffer for arrays and local memory maps. |
| `Ts`, `TsGroup` | One tick row per train | Pynapple 0.12 slices merged timestamps with `group.get(lo, hi)`. Convert only that window to rows and retain `group.index` for unit IDs. |
| `IntervalSet` | A single set becomes bands behind the top plot, with its labeled row in the menu. Several sets get a row each | Find overlapping intervals, including ones that start before the window. Reuse the source boundaries. |
| Video | Image at the current time | Let the decoder cache frames. Track the displayed and pending indices. Skip unchanged frames. |
| `TsdTensor` | Deferred | A tensor could contain images or other measurements. If needed, add an explicit image-sequence view that reads one frame at a time. |

A 10-second window of 16-channel int16 LFP at 1,250 Hz is about 400 KB. Memory-mapped files already benefit from the operating system's page cache. If profiling shows slow NWB reads or repeated min/max reductions, try one padded block per view. Reuse it while it covers the window with the requested channels and sufficient resolution. Limit its memory use and reduce large reads in chunks.

## Playback and seeking

Each camera opens one [asyncvideo](https://pypi.org/project/asyncvideo/) reader on first use. The reader checks the frame count against the supplied timestamps. Within coverage, `t.searchsorted(center, side="right") - 1` selects the last frame at or before the cursor. Outside the first and last recorded timestamps the image is hidden.

- **Play.** The worker requests changed frames together, then slices the time plots. The render thread presents each complete group and samples the wall clock again. Slow decodes can skip display times without accumulating a queue.
- **Scrub.** The plots move immediately using the previous vertices at their true times. A newer seek stops the worker from waiting for frames but keeps the work that has finished, so a drag that seeks on every frame still refreshes the plots on every frame. Outside playback the signals never wait for video. Each camera keeps one decode in flight and moves on to the latest cursor position as soon as it finishes. Until the frame at the cursor arrives, the previous frame stays visible with an amber border and `frame_indices` reports `None`. A failed read pauses playback and displays the error. Seek again to retry.
- **Loop.** Playback that reaches the end of the loop returns to its start. A seek past that end leaves the loop set, and playback from there runs on to the end of the data.
- **Rest.** fastplotlib redraws an ImGui figure on every tick. After one second with no input, playback or pending read, the figure drops from 60 to 20 frames per second. Any input restores the full rate, so the first frame after a rest can be up to 50 ms late.
- **Close.** The worker releases every reader after any in-flight work exits. No decode or process join runs on the render thread.

The IBL and DLC videos use native YUV planes. The full-range head-direction video uses RGB conversion on the worker because fastplotlib 0.7 assumes limited range for YUV. The [data preparation script](../tests/data/prepare.py) builds lossless, seekable copies for head direction and DLC. Head-direction timing assumes 25 Hz from zero because the NWB lacks recorded frame times.

## Testing

Run `uv run --locked pytest -q -rs` for the full suite and the reasons for any skips. The groups also run independently.

| Command after `uv run --locked pytest -q` | Coverage | Needs |
|---|---|---|
| `tests/test_adapters.py tests/test_scales.py tests/test_video.py` | Window selection, gaps, extrema, round scale-bar distances, duration labels, gain, frame selection and decode scheduling | CPU only, synthetic inputs |
| `tests/test_viewer.py` | Clock, keyboard and pointer input, hiding and showing views, theme isolation, rendered scale bars, resizing, coalescing and shutdown | Offscreen WGPU adapter, synthetic inputs |
| `tests/test_gallery.py -rs` | Real readers, camera alignment, texture reuse, event counts and dense LFP | Offscreen WGPU adapter and [local recordings](../tests/data/README.md). Missing sessions skip individually. |

The worker returns visible points and finite trace limits from `adapters.py`. The scale calculations in `scales.py` have no rendering dependencies. The viewer owns the clock, layout and overview. `views.py` updates persistent graphics and draws the names and scale bars. `controls.py` routes input and draws the bar, the menu and the corner tools. Both use the figure's palette from `theme.py`.

The [offscreen fixture](../tests/conftest.py) selects the backend before fastplotlib loads and fails on errors that rendercanvas catches and logs. The [draw helper](../tests/_offscreen.py) waits for the requested center, span and pixel width. Use `viewer.figure.canvas.draw()` to inspect ImGui overlays. `viewer.figure.export_numpy()` captures the graphics alone.

For a desktop check, open `proto04.py lfp`, zoom at the pointer and alternate **S**, **T** and **+**. Check that the amplitude bar follows the gain and the time under the pointer stays fixed during zoom. Hide a view with **×** and bring it back from the **+** menu. In `proto04.py ibl`, scrub across trials and check the three frames with Shift. The offscreen suite cannot check native window focus, trackpad feel or display scaling.
