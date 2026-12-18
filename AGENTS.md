# AGENTS.md

`viz` shows Pynapple objects and video on one timeline. Build on `fastplotlib.Figure` with `fastplotlib[imgui]`. Design for **1.25 kHz LFP** first. Defer raw 30 kHz recordings.

## Principles

- **Minimal GUI.** Keep the data visible. Use one compact ImGui control bar inside the figure and keyboard shortcuts. One key table feeds the key handler, the tooltips and the `?` overlay. Axes, titles, subplot toolbars, fastplotlib's hover boxes and scale bars are off by default. Use neutral surfaces, one accent for state and color only on data. No Qt.
- **Modular architecture.** The viewer owns time and layout. Adapters select data by time. Views update fastplotlib graphics. Keep Pynapple, decoding and GUI code separate so each can be tested independently.
- **Interactivity.** Pan, zoom, scrub and play must stay responsive. Reuse graphics, read only what the view needs and keep slow I/O, decoding and expensive reductions off the render thread.

See the [viewer guide](docs/viewer.md) for the API, diagram and caching decisions.

## Implementation rules

- Keep one center and positive span in float64 seconds. Use one `fig.add_animations` callback and elapsed `time.perf_counter()` for playback. Reset the playback anchor on seeks and speed changes. Drag and type times as float64, because ImGui's drag and slider widgets hold float32.
- Link horizontal pan and zoom across time plots. Ignore camera updates caused by the clock itself. Keep y ranges and image cameras independent. Subtract a nearby origin before casting x to float32. Use the same origin for the cursor and overlays.
- Respect timestamps and `time_support`. Show gaps and empty windows. Preserve every event, duplicate time and unit ID. For dense traces, keep each pixel bin's extrema in time order, including the last partial bin. Fix the bins to session time so that panning never moves an edge.
- Start with direct slices. Add a bounded cache when profiling shows repeated reads or reductions are expensive. Let `asyncvideo` buffer video. Coalesce requests and keep one decode in flight per camera. Draw every finished result at its own times, even after a newer seek, so continuous input never starves the display. Mark a view as loading only after it has trailed the cursor for 0.4 s. Report errors and release readers on close. Only the render thread changes graphics. Lower the canvas rate when nothing moves.

## Status and next steps

The editable package lives in [src/viz](src/viz). Keep Pynapple reads in `adapters.py`, video I/O in `video.py`, the clock and layout in `viewer.py`, graphics in `views.py`, ImGui controls in `controls.py` and colors in `theme.py`. Import imgui-bundle before fastplotlib so macOS uses one GLFW library. Guard desktop entry points with `if __name__ == "__main__"` for spawned readers.

[proto04.py](proto04.py) opens one [gallery recording](tests/data/README.md) at a time. The viewer supports `Tsd`, `TsdFrame`, `Ts`, `TsGroup`, `IntervalSet` and `viz.Video`.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked proto04.py ibl             # 3 cameras, licks and trials
uv run --locked proto04.py head_direction  # video, units and Isomap
uv run --locked proto04.py dlc             # video and pose coordinates
uv run --locked proto04.py lfp             # 16 channels at 1,250 Hz
```

Gallery tests skip missing recordings. For offscreen rendering, set `RENDERCANVAS_FORCE_OFFSCREEN=1` before importing fastplotlib. Draw until the window loads. `fig.canvas.draw()` includes ImGui and `fig.export_numpy()` captures the graphics alone.

`proto03.py` still opens the original examples without video. Keep `proto01.py` for scale bars. Importing `proto02.py` runs a large benchmark. Defer `TsdTensor` until its display semantics are clear.

The [Rerun review](rerun_to_viz.md) gave the overview strip, the keys, the loop, the fixed bins and the theme. Still open from it: a light theme, a status slot for the achieved playback rate, `−` and `+` for trace amplitude, Backspace for the previous view, and its eviction and prefetch policy once a cache exists.

Keep this guide short and update it as milestones land.
