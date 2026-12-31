# Viewer performance

Keep Pynapple for loading, time support and unit metadata. Keep
`fastplotlib.Figure` for layout, graphics and ImGui. Use pygfx directly
where it can eliminate a GPU read, a draw or a copy.

## Priorities

| Change | Workload | Median (ms) |
|---|---|---:|
| Pass a custom `pygfx.WgpuRenderer` to the [figure](src/viz/viewer.py). Use viz hit testing for pointer moves and skip hidden plots. | Move and redraw, quickstart | 6.78 → 5.24 |
| Same renderer | Move and redraw, 1 of 16 plots visible | 6.27 → 3.42 |
| Request RGBA from [PyAV](src/viz/data/video.py) for full-range `yuvj420p` to avoid RGB padding. Keep limited-range YUV unchanged. | Advance one 1280 × 1024 frame | 9.30 → 6.29 |
| [Project](src/viz/style/scales.py) directly into the reusable [pygfx position buffer](src/viz/views/layers.py) with NumPy. Center timestamps in float64 first. | Prepare 128 channels on CPU | 1.43 → 0.60 |
| Compile [trace extrema](src/viz/data/reductions.py) and direct buffer writes with Numba. Warm up outside the draw callback. | Seek a 10 s window, 128 channels | 21.63 → 17.30 |
| Store [source unit positions](src/viz/data/adapters.py) beside merged timestamps for in-memory spike groups. Preserve duplicates, IDs and lazy file reads. | Slice 102,920 spikes, 256 units | 1.09 → 0.087 |

Start with the renderer. Its prototype passed 1,596 tests. Verify desktop
drags, notebook input and external hover handlers that rely on picked objects.
The other prototypes had targeted checks.

## Where to stop

Bypassing fastplotlib with all 16 plots visible gave no gain (6.41 → 6.42 ms).
Raw wgpu writes saved just 0.01 ms over compiled writes through pygfx.
Reusing 16 static plots during cursor movement helped (6.38 → 3.09 ms),
but defer it until every scene change reliably triggers a redraw.

These are offscreen medians on Apple M4 Pro with Metal at `71b5b3a`.
Workloads overlap. Recheck on the current branch before estimating playback gains.
