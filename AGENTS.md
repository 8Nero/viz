# Working on viz

`viz` displays Pynapple data and timestamped video on one timeline in a `fastplotlib.Figure` with `fastplotlib[imgui]`. Keep this file short. Document the public API, controls and [data flow](docs/viewer.md#how-views-share-time) in the [viewer guide](docs/viewer.md).

## Run and test

From the repository root, use Python 3.12+ and uv.

```sh
uv sync --locked
uv run --locked pytest -q -rs
uv run --locked examples/lorenz.py
```

Use synthetic data for [examples](examples/README.md) and regression tests. Gallery tests skip missing [recordings](tests/data/README.md) individually. Keep presets in [proto.py](proto.py) and loaders in [tests/data/gallery.py](tests/data/gallery.py). Run a prepared session with `uv run --locked proto.py ibl`.

For GUI tests, use the [offscreen fixture](tests/conftest.py) and [`draw(viewer)`](tests/_offscreen.py) to wait for the requested window. In standalone checks, set `RENDERCANVAS_FORCE_OFFSCREEN=1` before importing fastplotlib. `figure.canvas.draw()` includes ImGui. `figure.export_numpy()` captures scene graphics alone. See [testing](docs/viewer.md#testing) for CPU-only and desktop checks.

## Where changes belong

| Module in [src/viz](src/viz) | Responsibility |
| --- | --- |
| `viewer.py` | Public API, layer placement and presentation |
| `clock.py`, `layout.py` | Session time and history, panel geometry and order |
| `loader.py` | Worker scheduling, cancellation, retries and completed windows |
| `adapters.py`, `reductions.py` | Pynapple slices and metadata, trace and image reductions |
| `video.py` | Frame lookup, decoding and reader lifetime |
| `views.py`, `layers.py`, `overlays.py` | Panels and cameras, persistent graphics, guides and inspection |
| `scales.py` | Scale bars, trace fits and gain math |
| `controls.py`, `menus.py`, `transport.py` | Gestures and shortcuts, panel menus, playback bar |
| `probe.py`, `probe_window.py` | Shared contact selection and probe map |
| `theme.py` | Palettes and color conversion |

Import `imgui_bundle` before fastplotlib so macOS loads one GLFW library. Guard desktop entry points with `if __name__ == "__main__"` because video readers spawn processes.

## Time and data

- Keep timestamps, center and positive span in float64 seconds. Apply drags in Python and type times with `input_double`. Use one `figure.add_animations` callback and elapsed `perf_counter()` time. Reset the playback anchor on seeks and speed changes.
- Link horizontal pan and zoom across time plots. Ignore camera changes driven by the clock. Keep y ranges and spatial cameras independent. Subtract the loaded window center before casting time coordinates to float32. Align the cursor and overlays to the same origin.
- Respect `time_support`, gaps and empty windows. Preserve every event, duplicate timestamp, silent unit and original ID through sorting, coloring, filtering and navigation.
- Anchor pixel bins to session time and include partial bins. Keep dense trace extrema in time order. Share column selections between traces and heatmaps. Leave missing mean or RMS cells transparent.
- Pair original columns before any reduction for 2D state space. Defer `TsdTensor` support until its display semantics are defined.

## Reads and rendering

- Slice only what visible layers need. Share matching window results and reference epochs. Reuse graphics per placement. Profile before adding a bounded cache.
- Snapshot read settings for the worker. Keep I/O, decoding and expensive reductions there. Let `asyncvideo` buffer frames and keep one decode in flight per camera.
- Coalesce seeks but present each completed result at its own time so continuous scrubbing keeps updating the display. Apply results only to placements that still match.
- Update graphics only on the render thread. Wait 0.4 s before marking a view as loading. Throttle idle draws, surface read errors and release readers on close. Call `Viewer.quit()` from draw callbacks so the surface survives the frame.

## Interface

- Keep plots edge to edge with corner names, hover tools and one slim ImGui bar with a `+` menu. Hide a panel's scene and reflow the others. No Qt.
- Leave built-in axes, gutters, titles, toolbars and hover boxes off. Draw optional bars and boxed axes inside the plot without changing its geometry. Use neutral surfaces, amber for cursor and state, and `theme.u32` for ImGui colors.
- Derive actions from the active representation. Use `controls.KEYS` for dispatch, tooltips, menus and `?`. Give widgets stable IDs independent of user text. Search by label and act on the original column position or category code.
