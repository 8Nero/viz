# Viewer guide

[proto04.py](../proto04.py) opens one [gallery recording](../tests/data/README.md) using the editable [viz package](../src/viz). Run these commands from the project root.

```sh
uv sync --locked
uv run --locked proto04.py ibl             # three cameras, licks and trials
uv run --locked proto04.py head_direction  # one camera, units and Isomap coordinates
uv run --locked proto04.py dlc             # one camera and eight pose coordinates
uv run --locked proto04.py lfp             # 16 channels at 1,250 Hz
```

Drag a time plot to pan, scroll to zoom around the pointer and double-click to recenter. Ctrl-click **Time** or **Window** to enter seconds. Space toggles playback. Left and Right step by a quarter window, Up and Down zoom, and R restores the opening view. Video cameras can be panned and zoomed independently.

Hold Shift over a plot to read the time and row ID, over an interval to inspect its original bounds and metadata, or over a camera to read the frame number and timestamp. A brighter band marks the interval under the center cursor. When the session has one interval set, a matching tint extends across the other time plots.

Each trace panel uses one scale for all its channels. The range expands when a larger peak would cross into another row and stays at that range as you pan back. The raster keeps the original unit IDs, including rows with no spikes in the current window.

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

The viewer also exposes `pause()`, `seek(center, span=None)`, `close()`, `figure`, `frame_indices` and `error`. Reads are asynchronous. Once the first cue at 13.649192 s has loaded, the zero-based frame indices are **499** on the left, **247** on the body camera and **1,249** on the right. A pending or unavailable frame has index `None`.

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
    viewer = viz.show(inputs, center=600.5, span=1)
    viz.run()
```

Any subset works, including a single `IntervalSet` or several cameras. The gallery's LFP and head-direction recordings are from different sessions and have separate examples.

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
| `IntervalSet` | One labeled track. A single set also shades the other time plots | Find overlapping intervals, including ones that start before the window. Reuse the source boundaries. |
| Video | Image at the current time | Let the decoder cache frames. Track the displayed and pending indices. Skip unchanged frames. |
| `TsdTensor` | Deferred | A tensor could contain images or other measurements. If needed, add an explicit image-sequence view that reads one frame at a time. |

A 10-second window of 16-channel int16 LFP at 1,250 Hz is about 400 KB. Memory-mapped files already benefit from the operating system's page cache. If profiling shows slow NWB reads or repeated min/max reductions, try one padded block per view. Reuse it while it covers the window with the requested channels and sufficient resolution. Limit its memory use and reduce large reads in chunks.

## Playback and seeking

Each camera opens one [asyncvideo](https://pypi.org/project/asyncvideo/) reader on first use. The reader checks the frame count against the supplied timestamps. Within coverage, `t.searchsorted(center, side="right") - 1` selects the last frame at or before the cursor. Outside the first and last recorded timestamps the image is hidden.

- **Play.** The worker requests changed frames together, then slices the time plots. The render thread presents each complete group and samples the wall clock again. Slow decodes can skip display times without accumulating a queue.
- **Scrub.** A seek supersedes the current request. The plots move immediately using the previous vertices at their true times. Incompatible images stay hidden while the new group loads. A failed read pauses playback and displays the error. Seek again to retry.
- **Close.** The worker releases every reader after any in-flight work exits. No decode or process join runs on the render thread.

The IBL and DLC videos use native YUV planes. The full-range head-direction video uses RGB conversion on the worker because fastplotlib 0.7 assumes limited range for YUV. The [data preparation script](../tests/data/prepare.py) builds lossless, seekable copies for head direction and DLC. Head-direction timing assumes 25 Hz from zero because the NWB lacks recorded frame times.
