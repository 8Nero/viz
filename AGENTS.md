# Working on viz

`viz` displays Pynapple data and timestamped video on one timeline in a `fastplotlib.Figure` with `fastplotlib[imgui]`. Keep this file short. Document controls in the [guide](docs/viewer.md), one page per topic that begins with a picture and the shortest code, which [a test](tests/test_guide.py) runs, and [data flow](docs/internals.md#how-views-share-time) in the internals. The API reference is built from docstrings: a new public call needs one, and a line in [docs/reference](docs/reference/viewer.md).

## Run and test

From the repository root, use Python 3.12+ and uv.

```sh
uv sync --locked
uv run --locked pytest -q -rs
uv run --locked examples/basics/quickstart.py
```

Use synthetic data for regression tests. An [example](examples/README.md) in `basics` shows one topic with data of its own, in `steps` that its window plays and the docs show as an animation. Together they use every public call and option. One in `recordings` answers a question with a small published recording from [download.py](examples/recordings/download.py). Its docstring credits the data and the tutorial it follows, and [the docs](docs/examples.md) show a picture, taken by [pictures.py](tests/pictures.py), and something to try. Tests never download. They skip each missing recording. Those of the [gallery](tests/data/README.md) have loaders in [tests/data/gallery.py](tests/data/gallery.py).

For GUI tests, use the [offscreen fixture](tests/conftest.py) and [`draw(viewer)`](tests/_offscreen.py) to wait for the requested window. In standalone checks, set `RENDERCANVAS_FORCE_OFFSCREEN=1` before importing fastplotlib. See [testing](docs/internals.md#testing) for image captures, CPU-only runs and desktop checks.

What deserves a test:

- Test behavior that could plausibly break, above all where a bug would mislead about the data. Leave out trivial shortcuts, details of looks and further cases that work the same way.
- A bug fix brings a test that fails without it.
- Look for a test to extend or parametrize before adding one. Keep one behavior per test.
- Act through the interface or a public call and check what the user gets, not internal state. Wait for a condition, never for a fixed time.

## Where changes belong

Each module's opening docstring states its responsibility. The [source guide](docs/internals.md#where-a-change-belongs) shows how `viewer.py` joins `views` and `interface`. It leaves time to `clock.py` and the changes to intervals to `intervals.py`. Both build on `style` and `data`. `interface` may use `views`, but `views` never imports `interface` or `viewer`, and annotations name classes above only under `TYPE_CHECKING`. Names without an underscore on `Viewer` are public.

Import `imgui_bundle` before fastplotlib so macOS loads one GLFW library. Guard desktop entry points with `if __name__ == "__main__"` because video readers spawn processes.

## Time and data

- Keep timestamps, center and positive span in float64 seconds. Apply drags in Python and type times with `input_double`. Use one `figure.add_animations` callback and elapsed `perf_counter()` time. Reset the playback anchor on seeks and speed changes.
- Link horizontal pan and zoom across time plots. Ignore camera changes driven by the clock. Keep y ranges and spatial cameras independent. Subtract the loaded window center before casting time coordinates to float32. Align the cursor and overlays to the same origin.
- Respect `time_support`, gaps and empty windows. Preserve every event, duplicate timestamp, silent unit and original ID through sorting, coloring, filtering and navigation.
- Take the ranges of traces, the limits of images and the strength of crowded ticks from the whole session, never from the windows visited so far. Only a fit that the user asks for follows a window, and then it holds and shows that it does.
- Anchor pixel bins to session time and include partial bins. Keep dense trace extrema in time order. Share column selections between traces and heatmaps. Leave missing mean or RMS cells transparent.
- Pair original columns before any reduction for a path in 2D or 3D. Defer `TsdTensor` support until its display semantics are defined.

## Reads and rendering

- Slice only what visible layers need. Share matching window results and reference epochs. Reuse graphics per placement. Profile before adding a bounded cache.
- Snapshot read settings for the worker. Keep I/O, decoding and expensive reductions there. Let `asyncvideo` buffer frames and keep one decode in flight per camera.
- Coalesce seeks but present each completed result at its own time so continuous scrubbing keeps updating the display. Apply results only to placements that still match.
- Update graphics only on the render thread. Wait 0.4 s before marking a view as loading. Draw only while something moves. Call `Viewer._wake` where the picture changes, and keep a lowest rate, or a covered window never draws again. Surface read errors and release readers on close. Call `Viewer.quit()` from draw callbacks so the surface survives the frame.

## Interface

- Keep plots edge to edge with names in the corner, hover tools, one slim ImGui bar with the session rows above it, a ruler below each column of time views and one inspector at the right edge. Hide a view's scene and reflow the others. No Qt.
- The layout is a tree of rows and columns in [layout.py](src/viz/layout.py). Names move views and borders resize them. Videos, paths and probes are views like the others.
- The cursor can sit anywhere, even out of view. Place marks with `Panel.x` and never at the middle of a plot. Rows of traces and rasters fill `Panel.lane`, which leaves room for the name.
- A scale bar or the end values of the colors are always in sight. Pointing tells values, row names and the other scales. Shift + drag measures a time. A new gesture also needs a line in `find.gestures`.
- With `controls=False` only the plots answer the pointer. Whatever else takes input checks `Controls.shown`. A change that another app should hear of needs a public property in `TOLD`.
- Give a new setting one line in the inspector of the views that have it, an automatic value and a public call that does the same. What few people change goes under **Style**, and what belongs to one column of a table into its head. Add it to [code.py](src/viz/code.py), whose text must run and bring the same picture back. Right-click menus hold no settings. They inspect, fit, fill the window, hide and copy. Lists of colors and maps show a choice in the plots before a click keeps it.
- The box of a path in 3D is its frame. Zoom and move choose which part of the whole it holds, and outside a thin line shows where the path goes on. The camera only turns. It has no perspective, so that a length looks the same at any depth and the view from above is the path in 2D. What a path does in 3D it does in 2D as well, such as following the current point. Depth shows in what covers what, in the gray shadow and in a turn, never in color, width or gaps.
- The inputs in [inputs.py](src/viz/data/inputs.py) keep no settings of their own. Each option stands for an argument of a public call, made once when the figure opens, and `code.py` tells what changed since.
- [blueprint.py](src/viz/data/blueprint.py) finds, names and joins what lies in a project, and leaves reading to Pynapple, except for the LFP of joined sessions. One bad file never stops a session. The [`viz` command](src/viz/cli.py) adds no loading of its own, and [project.py](src/viz/project.py) makes the tree that it prints. Data that does not follow NeuroBlueprint is changed to fit, not viz.
- Resolve every color through `ColorRule` and `Paint` in [coloring.py](src/viz/style/coloring.py), and every color or map name through [colormaps.py](src/viz/style/colormaps.py). Colors belong to source rows or labels, never to displayed rows.
- Leave built-in axes, gutters, titles, toolbars and hover boxes off. Draw guides inside the plot without changing its geometry. A view has either values or row names, the same ones for a pointer as when `View.guides` keeps them. Use gray surfaces and the bright ink for the cursor and for what is selected or pointed at. Yellow only tells the time of the cursor. Color tells which probe, label or value, and red is for errors. Every text earns its place: leave out what the picture, a tooltip or another line already tells. Use `theme.u32` for ImGui colors.
- Derive actions from the active representation. Use `controls.KEYS` for dispatch, tooltips, menus and Find, which also holds the actions without a key. Give widgets stable IDs independent of user text, with a role after `###` that tests click. Search by label and act on the original column position or category code.
