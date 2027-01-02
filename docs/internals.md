# How viz works

This page is for changing viz. The [guide](viewer.md) tells how to use it.

## Where a change belongs

[Viewer](https://github.com/8Nero/viz/blob/main/src/viz/viewer.py) connects the plots in `views` to the controls in `interface`. The controls may use the plots, but the plots know nothing of the controls. For example, the inspector asks a view which ways it can draw a frame. A layout such as `"position:path"` goes through the same check in [Panel.look_issue](https://github.com/8Nero/viz/blob/main/src/viz/views/panel.py).

| To change | Start in |
|---|---|
| How inputs become tracks, share a probe or set the session bounds | [data/session.py](https://github.com/8Nero/viz/blob/main/src/viz/data/session.py) |
| The tree of a subject that the `viz` command prints | [project.py](https://github.com/8Nero/viz/blob/main/src/viz/project.py) |
| What traces and images span over the whole session | [data/ranges.py](https://github.com/8Nero/viz/blob/main/src/viz/data/ranges.py) |
| How the cursor and window move during a seek or playback | [clock.py](https://github.com/8Nero/viz/blob/main/src/viz/clock.py) |
| What a change to intervals does, its undo and where it is saved | [intervals.py](https://github.com/8Nero/viz/blob/main/src/viz/intervals.py), which draws nothing. The cuts themselves are in [data/edits.py](https://github.com/8Nero/viz/blob/main/src/viz/data/edits.py) |
| How a layout divides the available pixels | [layout.py](https://github.com/8Nero/viz/blob/main/src/viz/layout.py), which works with names and shapes alone |
| Which plots open, what can lie on top of them and where their subplots go | [views/viewport.py](https://github.com/8Nero/viz/blob/main/src/viz/views/viewport.py) |
| How time plots draw data and how all plots reuse graphics | [views/layers.py](https://github.com/8Nero/viz/blob/main/src/viz/views/layers.py) and [views/buffers.py](https://github.com/8Nero/viz/blob/main/src/viz/views/buffers.py) |
| What the name in a corner shows and what a click does | [interface/legends.py](https://github.com/8Nero/viz/blob/main/src/viz/interface/legends.py) and [interface/controls.py](https://github.com/8Nero/viz/blob/main/src/viz/interface/controls.py) |
| Which rows a field leaves on show | [data/filters.py](https://github.com/8Nero/viz/blob/main/src/viz/data/filters.py) |
| The filter, colors and scale in the head of a column | [interface/heads.py](https://github.com/8Nero/viz/blob/main/src/viz/interface/heads.py) |
| Sizes, shapes and the list under **Style** | [interface/sizes.py](https://github.com/8Nero/viz/blob/main/src/viz/interface/sizes.py) |
| The range and the thresholds of traces in the inspector | [interface/ranges.py](https://github.com/8Nero/viz/blob/main/src/viz/interface/ranges.py) and [interface/thresholds.py](https://github.com/8Nero/viz/blob/main/src/viz/interface/thresholds.py) |
| Colors, scales, guides or widgets shared by several views | [style](https://github.com/8Nero/viz/tree/main/src/viz/style) |
| How a selection or the current settings become Python calls | [code.py](https://github.com/8Nero/viz/blob/main/src/viz/code.py) |

Run `head -n 1 src/viz/*.py src/viz/*/*.py` for a one-line description of each module. [test_structure.py](https://github.com/8Nero/viz/blob/main/tests/test_structure.py) lists and checks the allowed imports for every package and top-level module. Run `uv run --locked pytest -q tests/test_structure.py` after moving code.

## How views share time

A time plot asks for an interval. A path asks for two or three columns in that interval or along its trail, and for the current sample. A video asks for the frame at the cursor. All read the same clock, even when their sampling rates and recording boundaries differ.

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

## Window reads and reuse

The geometry of a shared probe is immutable. Each viewer owns its own selection for each probe. The selection resolves contacts to original column positions and unit indices before the worker reads the next window. The worker keeps the original unit positions when filtering the merged event slice. Sorting maps those positions to displayed rows, so coloring, event navigation and inspection keep using the original IDs. [rows.py](https://github.com/8Nero/viz/blob/main/src/viz/views/rows.py) holds these mappings, with an example.

The [viewer](https://github.com/8Nero/viz/blob/main/src/viz/viewer.py) snapshots the readers for visible layers. The [loader](https://github.com/8Nero/viz/blob/main/src/viz/data/loader.py) sends them to a single worker. Each result carries the window used to calculate its coordinates. The render thread applies results only to placements that still match the request. If an upload fails partway through, the viewer clears the partial plots, hides a video that has only part of its frame, and reads both again on the next seek.

Placements with the same source and view settings share one result and keep separate graphics. A read depends on the window or on the cursor, and its result stays until that changes.

- **Cursor.** When it moves in a still window, the worker reads only the frames, the current point and the trail of a path, and the values of an image at the cursor.
- **Window.** It includes the width of the widest time plot in pixels. So every time plot reads again when the inspector opens or closes. A path keeps all its samples and does not.
- **Pan.** An image takes over each pixel that still holds the same samples from the image on display, and reads only the others. Dense traces take over which samples are the lowest and the highest of a pixel, but still read the whole window for the pointer. This needs no cache, because the loader keeps the last result until the next one arrives. A zoom, a jump beyond the window and the mean of angles read everything, and so do traces of angles. The viewer cannot see that an array was edited in place, so `Viewer.reload` drops all results, the ranges included.
- **Zoom and other controls.** ImGui handles them after the plots of a draw. Their read starts at the end of that draw, so that the next one can show it. Playback waits for the next draw, which samples its clock.
- **Replace.** `Viewer.replace` puts new intervals into the same `Track`, because plots, layers and controls all refer to that. The slice for the loaded window is read at once on the render thread, so the bands do not blink. What the controls keep by the name of a view goes through `Controls.forget`.
- **Edit.** Each edit by hand makes a new `IntervalSet` in [data/edits.py](https://github.com/8Nero/viz/blob/main/src/viz/data/edits.py) and exchanges it as above, so an undo only needs the former one. [intervals.py](https://github.com/8Nero/viz/blob/main/src/viz/intervals.py) keeps those. A drag starts from the set at the press on every move and is remembered once. Painting cuts what lies in its way in the same step. Labels that no interval has any more keep their row and color until the figure closes.
- **Look.** Sorting, recoloring and resizing marks reuse the loaded window, and so does pointing. Only a path reads again when its colors start or stop following another trace, or when that trace turns to steps or back.
- **Changes.** What `Viewer.on_change` tells comes from one comparison of the public state after each draw or call, not from the widgets. ImGui handles a click in the middle of a draw, so the loop calls the listeners only once that is over.
- **Steps.** **←** and **→** search the loaded spikes of a unit first. If the next one lies beyond the window, the worker queries the original unit. A newer seek cancels the step.

| View | Data read and retained |
|---|---|
| Traces | Visible samples and selected columns, plus one sample on each side so that the line reaches the plot edges. The trace scale subtracts the fitted midpoint before packing float64 values into float32 vertices. |
| Image and areas | Selected columns in source order. The worker reduces dense windows in blocks and keeps bin values and validity for inspection. Each placement updates one RGBA image, or one mesh of areas with a line between neighbors. |
| Ranges | One read per trace, or per selection and statistic of an image, that depends on neither the window nor the cursor. It looks at all values of up to 16 million in memory, and else at pieces spread over the recording. A piece that cannot be read is left out, since the window that needs it tells the error. Until it arrives, and where it found no value, a range grows with what is in view. |
| Path | Two or three original columns, and the trace behind its colors. The current point can require a search back within the same support interval. A reference cloud stays fixed across seeks and trail changes. A path that is small for its distance from zero, such as a flight in map coordinates, is drawn relative to its lowest values, because float32 is too coarse there. |
| Events | Each visible train or the merged `TsGroup` slice, with original IDs and duplicate timestamps. Where the ticks of a unit would run together, only its first event in every pixel gets one, mixed with the background by how many it stands for. The count for full strength comes from the rates of the units in the whole session, not from the window. Readings, jumps and counts use all events. |
| Intervals | Overlapping epochs, including those that start before the window. Drawing merges subpixel coverage per label. A band shorter than a pixel is drawn a pixel wide, over the neighbors that it touches. The pointer finds it there, and any band up to 1.5 pixels beside it. Readings and navigation use the original bounds. |
| Video | The last displayed frame and its optional pose. Each camera skips unchanged frames and leaves buffering to the decoder. |

## A path in 3D

[state_space_3d.py](https://github.com/8Nero/viz/blob/main/src/viz/views/state_space_3d.py) gives the samples of a [path in 3D](paths.md#a-path-in-3d) to the graphics as they are. A turn, a zoom and a move change only transforms and planes, and upload no sample again.

- **Box.** The whole is what the last fit saw and what came since. Zoom and move choose a part of it, and a side that no zoom has cut grows with the whole. A transform brings this part to the walls, and six clipping planes cut what lies outside. They stand outside of the box by half the width of the line or the dots, which else would lose a half along a wall. The camera only turns, without perspective, and always sees the whole box.
- **Outside.** The vertices of the path are drawn once more as a thin line, with the planes turned around. Without it, a cut would look like a gap in the data.
- **Zoom.** One sample keeps its place, the current point if the pointer is on it or else the closest one. The place under the pointer itself is a line through the box, and beside the path a zoom would soon leave the box empty. In a view along an axis the place under the pointer stays and nothing in front or behind is cut, as in the frame of a flat path. After a turn such a box is a tower, and then a zoom shortens its long side first.
- **Follow.** This is one rule for flat paths and the box, in [state_space.py](https://github.com/8Nero/viz/blob/main/src/viz/views/state_space.py). Each move of the current point shifts what is on show just so far that the point is in the middle half of each axis, up to the end of the whole.
- **Shadow.** It draws the same vertices again, with another transform. This one keeps the height along the line of sight, where nothing moves on the canvas, so that planes can cut the shadow of what is above or below the box.

## Playback and seeking

Each camera opens one [asyncvideo](https://pypi.org/project/asyncvideo/) reader process on first use. The reader checks the frame count against the supplied timestamps. Within coverage, `t.searchsorted(time, side="right") - 1` selects the last frame at or before the cursor. Outside the first and last recorded timestamps the image is hidden.

asyncvideo 0.1.2 has no decoder thread setting, so [video.py](https://github.com/8Nero/viz/blob/main/src/viz/data/video.py) enables multithreaded decoding when opening a movie. This helps large movies follow a drag and costs about 60 to 170 MB of extra memory per open movie, or several hundred MB for 4K.

- **Play.** The worker requests changed frames together, then slices the time plots. If a previous frame is still decoding, the worker waits for the requested frame before advancing playback. The render thread presents each complete group and samples the wall clock again. Slow decodes can skip display times without accumulating a queue.
- **Scrub.** The plots move immediately, keeping loaded samples at their true times. A newer seek stops the worker from waiting for frames, and from reducing a window more than twice as long as the new one. Completed results still appear as you drag. Outside playback nothing waits for a slow frame. The next draw asks for it again, so other views, other cameras and a new look get their turn in between. The first window appears before the movies open.
- **Pending frames.** Each camera keeps one decode in flight, then requests the latest cursor position. While waiting within coverage, the previous frame stays visible and `frame_indices` reports `None`. A late frame that is further from the cursor than the one on display, as after a pause, is not shown.
- **Errors.** A failed source does not stop the others. A frame that has not come after 30 s counts as failed too. The next seek or pause tries it once more. Playback does so after a second, or after ten times as long as the failed attempt took if that is longer. A movie that is damaged or has the wrong number of frames is not opened again. viz logs the first failure of a source and stays quiet until it works, while asyncvideo prints each frame that fails.
- **Rest.** fastplotlib asks for the next frame after each one, even when nothing has changed. `Viewer._draw` asks only while something moves: during playback, a pending read and typing, and for a second after an input or a change. Then one frame per second is left. rendercanvas still looks for input 60 times per second, so the first frame after a rest comes at once. Whatever changes the picture calls `_wake`, and [test_rest.py](https://github.com/8Nero/viz/blob/main/tests/test_rest.py) has a line for each public call. A message or note that stays for longer passes its seconds. While the window is covered or the display sleeps, playback goes on without drawing.
- **Pointer.** The [renderer](https://github.com/8Nero/viz/blob/main/src/viz/views/renderer.py) skips hidden views. It asks the GPU which graphic is hit only for a press and a release, because the answer takes a millisecond or two and viz does without it. So a handler that you add to a graphic gets clicks, but no `pointer_move`, `pointer_enter`, `pointer_leave` or `wheel`.
- **Close.** The worker releases every reader after any in-flight work exits. No decode or process join runs on the render thread. fastplotlib keeps a list of all graphics, so the figure deletes its own once nothing refers to the closed viewer any more. Then the garbage collector can free both.

Videos with a limited range, such as those of IBL and DLC, use native YUV planes. The full-range head-direction video is converted to RGBA on the worker, because fastplotlib 0.7 assumes limited range for YUV and pygfx would have to pad RGB for the GPU. See [recording preparation and timing](https://github.com/8Nero/viz/blob/main/tests/data/README.md#timing-and-provenance) for the video conversions and frame clocks.

## Testing

Run `uv run --locked pytest -q -rs` for the full suite and skip reasons. To run a subset, append the test paths to that command.

| Tests | Requirements |
|---|---|
| `tests/test_adapters.py tests/test_areas.py tests/test_clock.py tests/test_colormaps.py tests/test_docs.py tests/test_fields.py tests/test_layout.py tests/test_loader.py tests/test_ranges.py tests/test_row_order.py tests/test_scales.py tests/test_structure.py tests/test_timestamps.py tests/test_video.py` | CPU only. These check window reads, reductions, scales, the clock, the loader, the order of rows, the layout, color maps, metadata, timestamps, decoding, the docs and the folders. |
| `tests/test_examples.py` | Offscreen WGPU adapter. A [use case](use-cases.md) with a recording skips until you have run it once. |
| `tests/test_gallery.py` | Offscreen WGPU adapter and [local recordings](https://github.com/8Nero/viz/blob/main/tests/data/README.md). Missing sessions skip individually. |
| All other tests | Offscreen WGPU adapter and synthetic inputs. |

On Linux without a GPU, `mesa-vulkan-drivers` brings an adapter that runs on the CPU. The [offscreen fixture](https://github.com/8Nero/viz/blob/main/tests/conftest.py) selects the backend before fastplotlib loads and fails on logged drawing or input errors. Use [`open_viewer` and `draw`](https://github.com/8Nero/viz/blob/main/tests/_offscreen.py) to close figures reliably and wait for the requested window. `viewer.figure.canvas.draw()` includes ImGui overlays. `viewer.figure.export_numpy()` captures the graphics alone.

After a change to the reads, compare `uv run --locked tests/benchmark_reads.py` with its times before. It reads a synthetic Neuropixels recording of 384 channels at 30 kHz, which takes about 1 GB of memory.

[tests.yml](https://github.com/8Nero/viz/blob/main/.github/workflows/tests.yml) runs the suite with this adapter on each pull request and each push to `main`: first the tests for the CPU only, then the others in four parts. It lists every test file, so add a new one there.

[pictures.py](https://github.com/8Nero/viz/blob/main/tests/pictures.py) takes the pictures and animations of the docs from the examples. Take those that a change of the interface or of an example concerns again, and look at them before you commit.

```sh
uv run --locked python -m tests.pictures                 # all of them
uv run --locked python -m tests.pictures guides session  # just these
```

The small examples in `basics` have a generator of `steps`, one `yield` after each. Their window plays them, and `pictures.py` turns them into an animation with the code below the plots, so the docs show what the script runs. The size of each is in `ANIMATIONS`. Only `gallery-ibl-layout` has to be taken by hand, because it needs 25 GB of recordings.

`uv run --locked --only-group docs zensical serve` shows these pages while you edit them and `src`. [docs.yml](https://github.com/8Nero/viz/blob/main/.github/workflows/docs.yml) publishes them after each push to `main`.

For a desktop check, run `uv run --locked examples/basics/quickstart.py`:

1. Click the name **units**. Open the color maps at the right of **Color** and rest the pointer on a few.
2. Drag a number and the border of the inspector.
3. Drag **crossings** by its name above the raster and **speed** onto the raster.
4. Open the session with **D**, click in its rows and drag the ruler.
5. Point at a row. It shows its name and scale.
6. Swipe sideways. The window moves with your fingers. Zoom, and the time under the pointer stays fixed.
7. Hide a view with **×** and bring it back from its row in the session.
8. Copy a selected unit with **Cmd C** and paste it into an editor.
9. In `examples/basics/paths.py`, after its last step, turn the path, zoom at a sample, turn again and click the name of an axis twice.

With IBL data, [open the session](https://github.com/8Nero/viz/blob/main/tests/data/README.md), scrub across trials and check the three frames. The offscreen suite cannot check native window focus, trackpad feel or display scaling.
