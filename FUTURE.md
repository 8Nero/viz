# Viewer performance

Keep Pynapple for loading, time support and unit metadata. Keep
`fastplotlib.Figure` for layout, graphics and ImGui. Use pygfx directly
where it can eliminate a GPU read, a draw or a copy.

## Architecture

**Start with overlapping windows.** The [loader](src/viz/data/loader.py)
shares identical reads across plots, but a 30 ms pan across 10 s recomputes
the whole window. About 99.5% of bins could be reused in these trials.

| Median seek time (ms) | Current | Reuse bins | Also reuse colors |
|---|---:|---:|---:|
| 384-channel mean image | 14.7 | 8.5 | 6.3 |
| 384-channel RMS image | 14.7 | 8.5 | 6.3 |
| 128-channel traces | 22.5 | 16.9 | — |

1. Let the worker reuse the previous [reduction](src/viz/data/reductions.py)
   for each active read key, with a memory cap. Start with image values and
   counts. Recompute partial and newly exposed bins. Use a full read after
   zooms, jumps without overlap or when source changes cannot be ruled out.
2. Reuse [RGBA columns](src/viz/style/coloring.py) on the render thread
   only while the corresponding bins, palette, limits and row order match.
3. For dense traces, retain the source indices of extrema. Match exact sample
   ranges and recenter in float64. Keep original samples for inspection.
4. Separate time bounds from pixel width in [ReadKey](src/viz/data/adapters.py).
   This avoided all 38 redundant reads of a 100,001-point path when toggling
   the inspector. Median time to redraw fell from 11.7 to 11.0 ms.
   Time plots still need their pixel width.

Keep one worker and one animation callback. Skipping idle scheduling and
view synchronization saved under 0.1 ms of CPU work across 16 time plots.
Batching setup barely changed median startup time.

Offscreen prototypes at `088c6de` on Apple M4 Pro used synthetic in-memory
data. All 46 seeks per workload matched the original data and pixels.
Before shipping, check cancellation, source edits, gaps and disk-backed reads.

## Dependency optimizations

| Change | Workload | Median (ms) |
|---|---|---:|
| Pass a custom `pygfx.WgpuRenderer` to the [figure](src/viz/viewer.py). Use viz hit testing for pointer moves and skip hidden plots. | Move and redraw, quickstart | 6.78 → 5.24 |
| Same renderer | Move and redraw, 1 of 16 plots visible | 6.27 → 3.42 |
| Request RGBA from [PyAV](src/viz/data/video.py) for full-range `yuvj420p` to avoid RGB padding. Keep limited-range YUV unchanged. | Advance one 1280 × 1024 frame | 9.30 → 6.29 |
| [Project](src/viz/style/scales.py) directly into the reusable [pygfx position buffer](src/viz/views/buffers.py) with NumPy. Center timestamps in float64 first. | Prepare 128 channels on CPU | 1.43 → 0.60 |
| Compile [trace extrema](src/viz/data/reductions.py) and direct buffer writes with Numba. Warm up outside the draw callback. | Seek a 10 s window, 128 channels | 21.63 → 17.30 |
| Store [source unit positions](src/viz/data/adapters.py) beside merged timestamps for in-memory spike groups. Preserve duplicates, IDs and lazy file reads. | Slice 102,920 spikes, 256 units | 1.09 → 0.087 |

For pointer latency, start with the renderer. Its prototype passed 1,596 tests. Verify desktop
drags, notebook input and external hover handlers that rely on picked objects.
The other prototypes had targeted checks.

## Where to stop

Bypassing fastplotlib with all 16 plots visible gave no gain (6.41 → 6.42 ms).
Raw wgpu writes saved just 0.01 ms over compiled writes through pygfx.
Reusing 16 static plots during cursor movement helped (6.38 → 3.09 ms),
but defer it until every scene change reliably triggers a redraw.

Dependency trials used offscreen Metal on Apple M4 Pro at `71b5b3a`.
Workloads overlap. Measure combined changes before estimating playback gains.
