# Rerun review: what viz can borrow

Dec 18, 2026 · @8Nero

## Bottom line

viz already follows Rerun where it counts: one float64 clock, playback from a wall-clock anchor, linked time axes with free y, per-pixel extrema, and video frames that skip rather than queue. What is left to borrow is small, and most of it is GUI.

- **Keep float64 seconds; skip int64.** Pynapple keeps seconds exactly as given. A round trip through integer nanoseconds moved 69% of 30 Hz frame times and sent a third of frame lookups one frame early. Converting every timestamp array avoids that but costs 36 MB per hour of 1.25 kHz data and 864 MB per hour at 30 kHz. Precision is lost only in float32: vertices, the camera and ImGui’s float widgets.
- **Add an overview strip to the control bar.** It shows the whole recording, its gaps, one IntervalSet, the visible window and the cursor, and a click jumps there.
- **Add keys people already know:** Shift+arrows for whole windows, Ctrl+arrows for the next interval or event, `,` and `.` for video frames, `[` and `]` for speed, Home and End, L to loop, and a `?` overlay built from the same key table.
- **Anchor min/max bins to the recording**, so panning never moves a bin edge. Rerun does this to keep envelopes from shimmering.
- **When a cache lands,** evict the blocks furthest from the cursor and prefetch in the play direction, as Rerun does.

## Where viz stands against Rerun

According to the new AGENTS.md and viewer guide, most of the first review’s recommendations are already in viz. This table keeps only the Rerun ideas that still matter.

| Rerun idea | viz now | Next |
| --- | --- | --- |
| One clock that every view reads | Done | — |
| Playback from a wall-clock anchor | Done | — |
| Linked time axes; free y and image cameras | Done | — |
| Subtract an offset before converting to float | Done: origin before float32 | Re-base after 256 spans (see the time section) |
| One min/max per pixel bucket | Done: extrema in time order | Anchor buckets to the recording so panning never moves an edge |
| Frames load in the background and never queue | Done: stale requests dropped, errors pause | Optional loading mark after 400 ms, Rerun’s grace period |
| Collapsed time bar with an overview | Partly: Time and Window fields | Overview strip |
| Keys for events, start and end, and speed | Partly: Space, arrows, R | See Ideal GUI |
| Help for every view | Not in the guide | `?` overlay |
| Interval lanes, labeled only when wide | Done: labeled track and tint | Keep sub-pixel intervals visible at 1 px |
| Redraw only when something changes | fastplotlib’s ImGui figure requests a draw after every frame, so an idle window draws up to 60 fps | Measure idle CPU; throttle if it matters |
| Cache that evicts furthest from the cursor and loads 30 s ahead | Deferred until profiling | Use this policy when it lands |

## Ideal GUI

The ideal viz window is nearly all data. Seven neuroscience tools (MNE’s raw browser, ephyviewer, NeuroScope2, pynaviz, phy, spikeinterface-gui, SLEAP), six players and editors (mpv, VLC, Blender, Shotcut, Audacity, PlotJuggler) and Rerun agree on enough to settle the bar, the keys and the look. viz already zooms and gives details on demand with Shift-hover; an overview completes Shneiderman’s “overview first, zoom and filter, then details on demand” (1996).

*Diagram: Cameras above, time plots below, one bar for time (Ideal viz window · cameras above, time plots below, one bar with an overview strip)*

- Time plots share one full-width time range and the same left and right edges. Cameras sit in a row above them, each at its own aspect ratio, the way video editors put the viewer above the timeline.
- Names and values appear on Shift-hover, not as titles.
- The bar always shows play state, speed, loop and loading, so no mode is hidden.

### Control bar

| Element | Shows | Interaction | Seen in |
| --- | --- | --- | --- |
| Play | play or pause | click, Space | mpv, VLC, Audacity, Blender, PlotJuggler |
| Speed | 1×, highlighted when not 1× | `[` `]`; click resets | mpv’s keys, ephyviewer’s speed box |
| Time | center, with decimals that follow the zoom | drag; Ctrl-click to type | viz today; Rerun’s decimals |
| Window | visible span | drag; Ctrl-click to type | viz today; ephyviewer |
| Overview | whole recording: gaps, one IntervalSet, visible window, cursor | click to jump; drag the window | MNE’s overview bar, SLEAP’s seek bar, Rerun’s time panel |
| Status | loading after 400 ms, actual rate when playback falls behind, errors | hover for the message | Rerun |
| ? | key overlay | click, `?` | MNE |

### Keys

Keep today’s keys. Left and Right step a quarter window exactly as MNE and NeuroScope2 do. No other tool we read uses Up and Down for time zoom, so the overlay should list them.

| Key | Action | Status | Seen in |
| --- | --- | --- | --- |
| Space | play or pause | now | mpv, VLC, Audacity, PlotJuggler, ephyviewer, pynaviz |
| ← → | step a quarter window | now | MNE, NeuroScope2 |
| Shift+← → | step a whole window | add | MNE, NeuroScope2 |
| ↑ ↓ | zoom time | now | viz only |
| Ctrl+← → | previous or next interval or event of the hovered track, else of the only IntervalSet | add | pynaviz (also n and p), Rerun |
| `,` `.` | previous or next video frame | add | mpv |
| `[` `]` | slower, faster | add | mpv |
| Home, End | start or end of the data | add | SLEAP, Audacity, mpv (Home) |
| L | loop the interval under the cursor, else the window | add | mpv, VLC, Audacity (L means loop) |
| `?` | key overlay; Esc closes it | add | MNE |
| R | restore the opening view | now | pynaviz |
| − + | amplitude of the hovered trace panel | later | MNE |
| Backspace | back to the previous view | later | NeuroScope2; mpv’s revert-seek |

Skip J/K/L shuttle: only Shotcut has it, and L means loop elsewhere. Keep display toggles to a few letters; MNE has about thirteen. NeuroScope2 uses `,` and `.` for events, but viz has video, so they step frames as in mpv.

### Mouse

Keep drag to pan, the wheel to zoom at the pointer, double-click to recenter and Shift-hover to read values. Add click and drag in the overview.

### Look

- Dark by default, with a light theme for figures. Rerun’s dark tokens are a good start: surfaces #0d0d0d, popups #171717, dividers #353434, text #cccccc, quiet text #555555 (2.6:1 contrast, so hints only) and accent #186add.
- One accent for state (playing, loop, hover). Color on data only where it means something.
- Cursor: a thin line in the text color with a small triangle on top, as in Rerun.
- Intervals: a faint tint (Rerun’s hover band uses alpha 30/255), brighter under the cursor as viz does now.
- Numbers in a monospace font so the time readout doesn’t jitter. Rerun pairs Inter at 12.5 px with JetBrains Mono at 92%.

### Building it in fastplotlib and ImGui

- Register keys with `figure.renderer.add_event_handler(on_key, "key_down")`. In the earlier offscreen test, Space and punctuation never reached ImGui.
- Call `imgui.set_current_context(fig.imgui_renderer.imgui_context)` before changing style or fonts.
- Draw the overview with the window’s draw list over an `invisible_button`, and recompute its bins only when the width or the data change.
- Keep times out of float32 widgets: `drag_float` returned 18000.0 for 18000.0004, while `input_double` kept it. Apply drags to the float64 center in Python.
- Generate the overlay and the tooltips from the key table, as MNE generates its help dialog.

## Float64 or int64 time

Keep float64 seconds. Rerun needs int64 because it stores nanoseconds since the Unix epoch, where float64 steps are 0.24 µs, and integer frame-number timelines. Pynapple data are seconds from the start of a session, where float64 steps are picoseconds.

| Time into the recording | float64 step | float32 step |
| --- | --- | --- |
| 1 hour (3,600 s) | 0.45 ps | 0.24 ms |
| 1 day (86,400 s) | 15 ps | 7.8 ms |
| 11.6 days (10⁶ s) | 0.12 ns | 62 ms |
| Unix epoch (1.7 × 10⁹ s) | 0.24 µs | 128 s |

Tests with Pynapple 0.12.0 and NumPy 2.5.5:

- **Pynapple keeps seconds exactly as given.** The rounding line in `format_timestamps` is commented out; only inputs in ms or µs are rounded to nine decimals. Its float64 values are the reference.
- **A round trip through int64 ns changes timestamps.** `rint(t × 1e9) / 1e9` moved 69% of 30 Hz frame times starting at 13.27 s, every jittered camera time and 11% of 1.25 kHz sample times, by up to 0.5 ns. The frame lookup `searchsorted(t, t′, "right") − 1` then landed one frame early 34%, 50% and 1.5% of the time.
- **Converting every array instead costs memory:** 28 ms and 36 MB per hour of 1.25 kHz timestamps, and 864 MB per hour at 30 kHz.
- **Drift is no reason.** The anchor clock is exact in float64. Even adding 1/60 s each frame for an hour at t = 10⁵ s drifts only 0.8 µs.
- **float32 is where precision goes.** Without an origin, a 1 s window at 10⁵ s is off by 15 px on a 3,840 px plot, and by 0.5 px one hour in. With an origin, the error grows with the distance from it in spans: up to 0.015 px at 64 spans, 0.06 px at 256 and 0.23 px at 1,024.
- **ImGui’s `drag_float` and `slider_float` are float32.** 18000.0004 s came back as 18000.0, a 0.4 ms error and half a sample at 1.25 kHz.

Rules for viz:

1. Keep the center, the span and every timestamp in float64 seconds as Pynapple gives them. Never round-trip them through integers.
2. Use integers where exactness matters: step frames and events by array index, and key bins and cache blocks by sample index.
3. Re-base the float32 origin when the center is more than 256 spans from it (zooming in counts), and use it for the camera, cursor and overlays.
4. Type times into `input_double`, never a float32 widget.

## What not to copy

- The chunk store, Arrow columns and on-demand chunks from RRD files. Pynapple and memory-mapped files already index by time.
- The blueprint store with undo. Layout is code in viz, and R restores the view.
- Side panels, the selection panel, menus and the command palette.
- Multiple timelines and int64 time.
- Gap collapsing outside the overview. Rerun collapses gaps only in its time panel, and viz must show them in the plots.

## Sources

- Rerun `main` at `803e54b` (17 December 2026). The architecture, time, GUI and design notes from the first review are in the folder below.
- Neuroscience tools, read from source: mne-qt-browser `53af1cd`, ephyviewer `94437b6`, NeuroScope2 in CellExplorer `4714874`, pynaviz `9dd5ef4`, phy `323be3e`, spikeinterface-gui `6941ae4` and SLEAP `52ad6a1`.
- Players and editors, read from source: mpv `af46702`, VLC `97a997b`, Blender `91c0add`, Shotcut `aeeb22a`, Audacity `6410328` and PlotJuggler `81fe454`. YouTube’s and Foxglove’s sites were unreachable, so nothing here rests on them.
- Pynapple 0.12.0 (`core/time_index.py`), imgui-bundle 1.92.801 and fastplotlib 0.7.0, as installed for the tests.
- B. Shneiderman, “The Eyes Have It: A Task by Data Type Taxonomy for Information Visualizations”, IEEE Symposium on Visual Languages, 1996.
- Notes and test scripts: `/home/user/research_notes/Rerun viewer lessons for viz/`, including `gui_prior_art_neuro.md`, `gui_prior_art_media.md` and `scripts/time_tests.py`. The tests ran offscreen in a cloud container; nothing was checked in a real window.
