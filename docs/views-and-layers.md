# Views, layers and heatmaps

Design proposal and implementation plan · December 2026

The [viewer guide](viewer.md#layers-on-a-shared-timeline) describes the working API. The viewer now supports trace and interval layers, independent row fits, metadata ordering and colors, combined or separate interval categories and [2D state space](viewer.md#2d-state-space). The text below records the original proposal. Heatmaps, pose overlays and 3D remain future work.

## Recommendation

**Let users overlay data by adding layers to a panel.** Each panel gets one fastplotlib subplot, one camera, one set of pointer gestures and one corner name. A layer owns the graphics for one representation of a source. This lets two traces share a scale, pose landmarks follow a movie, and one trial set shade several plots. Stacking entire subplots would leave two cameras, backgrounds and input handlers competing for the same space.

**Keep time universal.** A time plot puts time on the horizontal axis. A state-space plot uses time to select a point or trajectory. Video uses it to select a frame. All three can appear together, and the same source can appear more than once.

**Start with two overlaid `Tsd` signals and the existing trial bands.** This small change tests shared scales, different sampling rates, multi-layer inspection and independent visibility before adding another renderer. Reuse those controls for heatmaps and spatial views.

## What the existing viewer tells us

| Observation from the review | Design consequence |
| --- | --- |
| In the opening DLC window, `snout_y` spans 383–433 px and fills only 3.7% of its row. LFP channels fill 72–88% of theirs. | Keep a common zero-centered scale for LFP. Offer independent fits for offset coordinates. |
| In a deliberately dense selection of the head-direction manifold, only 5 of 20 reduced x and y vertices shared a timestamp. | Select spatial coordinates together from the original rows. Independent trace extrema can invent positions. |
| With 10,000 synthetic intervals over 1,280 logical pixels, median selection took 0.011 ms, pixel coverage took 0.08 ms and the ImGui band pass took 6.7 ms. At 30,000 intervals the band pass took 19.6 ms. | Keep the overlap search and mesh. Reduce repeated work in the per-frame label and highlight loop. These are CPU microbenchmarks, excluding GPU rendering. |
| The [visibility test](../tests/test_viewer.py#L186) now checks that moving bands to another plot reuses the loaded data. | Keep the current window's band result independently of its destinations. Moving bands should cost no signal I/O. |

The baseline was 45 passing tests, including the four [local gallery recordings](../tests/data/README.md). The checks below extend that coverage.

## A panel and its layers

| Concept | Owns | Example |
| --- | --- | --- |
| Source | Pynapple object or video, timestamps, support, original IDs and metadata | `skeleton` |
| Representation | Which values to read and what they mean visually | Eight traces, or four paired landmarks |
| Panel | Layout rectangle, coordinate system, camera, shared scales and input | DLC movie |
| Layer | Placement of one representation, visibility, style, drawing order and graphics | Landmarks above the movie |
| Color mapping | Field, palette, range or categories and legend | Color by body part |

The viewer owns the clock and layout. A source can feed several layers. Each destination needs its own graphics, while compatible layers can share a worker result. Keep the existing named-object mapping as the shortcut that constructs the current defaults.

### Which combinations work?

| Base panel | Additions | Alignment rule |
| --- | --- | --- |
| Single trace | Another trace, events, intervals | Each trace keeps its own timestamps. Both traces use the same value-to-pixel transform. |
| Stack, raster or time heatmap | Interval bands, time markers | Time is sufficient for full-height bands. Row-specific overlays also need matching source IDs. |
| Video | Pose points, skeleton edges, short trails | Transform paired coordinates into the displayed image's pixel space. |
| 2D or 3D state space | Other trajectories or reference points in the same space | Match axis meaning, units and coordinate frame. |
| Video or state space | Interval context | Show the active label or tint the active trajectory segment. A vertical band would imply a time axis. |

Offer compatible targets in **Add layer**. Keep the reason visible for unavailable targets, such as incompatible units. Start with a menu and Python configuration. Dragging panels onto each other can wait until the placement rules work.

### Trace over trace

Fit the union of finite visible values across both traces. Gain and manual limits affect the panel. Keep the lines distinct by color and preserve each source's gaps, duplicates and native sampling. A comparison of raw and filtered LFP should work even when the filtered signal has fewer timestamps.

If both unit labels are known and disagree, suggest separate panels. For unknown units, let the user explicitly choose a shared scale. Defer independent left/right scales because a plot without axes gives little indication of which scale applies. Shift inspection can list each source's sample time and value within support, separately from the pointer's y coordinate.

### Pose over video

Use the **displayed frame's index and timestamp**. During a seek, the cursor can advance while the previous image remains visible. Keep its matching pose until the next pair is ready. Hide unmatched landmarks and hide the pose outside video coverage. The [DLC loader](../tests/data/gallery.py) supplies identical pose and video times, so frame index is sufficient there. For other recordings, allow an explicit time tolerance and respect support gaps.

The [preparation script](../tests/data/prepare.py) stores `480 - y`, and [Camera](../src/viz/views.py#L850) already flips the image camera. Recover image coordinates once in the layer transform. Verify orientation and pixel centers against a known landmark after resize, pan and zoom. Start with the four named x/y pairs. Draw edges only when connectivity is supplied. The prepared file omits tracking likelihoods.

## Heatmaps

Two different questions lead to different heatmaps.

| Question | Horizontal | Vertical | Color |
| --- | --- | --- | --- |
| How does activity vary across channels over time? | Session time | Ordered `TsdFrame` columns | Measured or aggregated value |
| Which parts of a space does the trajectory visit? | State x | State y | Occupancy, dwell time or another statistic |

Build the **time-by-channel heatmap** first. It is another representation of the same frame as a trace stack. Switching between the two should preserve the window, channel selection, order and overlays. Try it on 16-channel LFP, then a synthetic frame with hundreds of columns. A frame of precomputed firing rates or spectral power should work without adding analysis code to the viewer.

### Time-by-channel rendering

1. Slice the visible rows of samples and selected columns on the worker. Display channels vertically with the first selected channel at the top. Reuse the metadata ordering used for traces.
2. At native resolution, place regularly sampled cells around their timestamps, clipped to support. At high zoom each sample remains a distinct cell. For irregular times, use actual time bins and leave unobserved bins empty. Never stretch a matrix uniformly from its first to last timestamp across a gap.
3. At low zoom, anchor bins to session time as in [the trace reducer](../src/viz/adapters.py#L36). Include partial edge bins. Start with the finite sample mean per channel and bin. Offer RMS for oscillatory LFP, where a mean can cancel activity. Label the statistic in the legend and tooltip. Keep min/max envelopes for line plots.
4. Carry a validity mask. Missing data, unsupported time and all-invalid bins should reveal the background. A real zero gets its own color. Preserve gaps that are visible at the current pixel resolution.
5. Update a persistent fastplotlib image with nearest-neighbor sampling. Position the cells using bin edges relative to the same time origin as the cursor. Verify pixel alignment and transparency offscreen. Use masked RGBA if a scalar texture cannot represent gaps reliably. Keep the time camera under viewer control.
6. Shift-hover reports the original column name, timestamp or bin bounds, value and aggregation. If several channels fall within one screen pixel, offer row zoom or a channel subset before attempting vertical aggregation.

Use a sequential palette for nonnegative magnitudes and a diverging palette centered on zero for signed signals. Fit color limits from the first finite window, hold them during playback, and offer refit and manual limits. Keep the range shared across channels so colors are comparable. Any later per-channel normalization should be explicit and visible in the legend.

For a future **spatial heatmap**, put occupancy behind the moving trajectory. With irregular sampling, distinguish sample counts from time spent in a cell. Compute dwell time from elapsed time within continuous support and exclude missing periods. Start with precomputed maps or a bounded reference epoch. Defer general `TsdTensor` support.

## State space

The [2D implementation](viewer.md#2d-state-space) is available through `viewer.set_state_space(panel, x, y, reference=None, trail=None, equal_aspect=True)` and the corner menu. Use `viewer.set_traces(panel)` to switch back.

For `TsdFrame`, offer **Traces**, **Heatmap**, **2D state space** and eventually **3D state space**. Let users select columns by their original labels. Keep traces as the default, since two columns alone do not imply spatial coordinates.

- **Reference** shows a faint point cloud over an optional epoch. The 11,952-point head-direction manifold is a good small example. Avoid scanning arbitrary recordings at startup.
- **Window** shows the trajectory within the shared visible time range. Alternatives are a trailing duration or a point alone. Break lines at gaps and invalid coordinate pairs.
- **Current state** marks the latest valid sample at or before the cursor within the same support interval. Show its timestamp on inspection. Leave the marker absent when no valid state exists.

Start with 2D, equal aspect for comparable axes, and a stable camera during playback. Drag and scroll control space. Space and the transport bar still control time. A later double-click can seek to a nearby displayed sample. At a self-intersection, prefer the candidate closest in time to the cursor. Add 3D rotation and picking after the paired-sample tests pass. A future spatial selection could return the intervals spent inside a region.

## Intervals and legends

Use [explicit destinations](../src/viz/viewer.py#L259) or keep [automatic placement](../src/viz/viewer.py#L207) for unconfigured inputs. A set can shade several time panels, appear in a dedicated row, or do both. Users can group several sets by name or split one set by categorical metadata such as IBL `choice`.

| Display | Behavior |
| --- | --- |
| Separate | One slim row per set or metadata category |
| Combined | Share one row. Use distinct colors for exclusive states and narrow subrows for concurrent categories. |
| Overlay | Draw subtle bands behind traces and ticks. On an opaque heatmap use a thin aligned strip or boundary marks to preserve the value colors. |

Keep exact source IDs and unclipped bounds for inspection, jumps and loops. Merge subpixel coverage only for painting, separately per category. Reuse [`runs()`](../src/viz/adapters.py#L382) on clipped spans and keep the existing mesh for resolved bands. Prepare label candidates when geometry changes. Find the active interval by binary search and draw only the highlight and labels with room. Shift lists all overlapping matches. N/P follow the pointed event row or selected interval layer. L loops that layer's interval at the cursor, falling back to the window. Retain the lone-set fallback.

### A legend that fits in the corner

Use the existing name area. Reserve no extra row, gutter or permanent color bar.

| Interaction | Combined intervals | Heatmap or continuous metadata |
| --- | --- | --- |
| At rest | `Sleep  ● REM` shows the current state. Show `+2` for further active states. | A short gradient beside the name |
| Hover name | Expand category names and swatches in a floating list. | Show endpoints, units, field and statistic. |
| Hover entry | Emphasize matching bands or lines. Show duration and count where useful. | Highlight the value under the pointer on the gradient. |
| Click | Toggle a category, with **Show all** available. | Open range and palette settings. |

Keep a stable category-to-color mapping through sorting, seeking and hiding. In narrow panels collapse the legend to a swatch and keep the name readable. Let users reach the same settings from the corner menu by click. Suppress plot gestures while the popup captures input.

## Scale and menu decisions

Keep the slim global `+` menu for panel visibility and session controls. Expand the corner sliders into settings for the pointed panel, organized by representation, layers, scale, sort and color. The Python API and menu should update the same settings. Keep shared shortcuts in [`KEYS`](../src/viz/controls.py#L21).

- **Y scale.** Fit finite visible values for a single trace. Retain shared zero-centered gain for stacks and offer independent row centers and spans, refit, lock and manual limits. In independent mode show the hovered row's scale bar and ID. Use explicit units first, then unambiguous metadata, otherwise a numeric bar. Assume ordinary measurement ranges and keep float32 graphics. Fix mixed finite/NaN dense bins without adding special machinery for extreme offsets.
- **Metadata.** Keep original IDs, display order and color assignment separate. Sort stably, put missing values last and preserve silent units. Hover and N/P must resolve back to the source ID. For head direction sort by `order` and color by `peak` with a cyclic range of 0–2π. For LFP group by `group` and retain `channel` on inspection.
- **Visibility.** The corner × hides a panel. The layer list toggles individual contributors. Removing a placement leaves the source available elsewhere. Hiding the last visible consumer stops its reads.

## Implementation plan

### Next turn — overlay traces and intervals

Aim for this small example. The spelling is illustrative. Keep existing `viz.show(objects, ...)` calls working.

```python
viewer = viz.show(
    {"raw": raw, "filtered": filtered, "licks": licks, "trials": trials},
    center=19, span=14,
)
viewer.add_layer("raw", source="filtered", kind="trace")
viewer.hide("filtered")  # hide its standalone panel
viewer.add_layer("raw", source="trials", kind="bands")
viewer.add_layer("licks", source="trials", kind="bands")
```

The result should have two visible panels and one cursor. The upper panel compares raw and filtered values. The lower panel shows lick events. Trial boundaries align across both. An explicit placement replaces automatic host selection for that set. Hiding either panel leaves the other's bands in place.

1. **Write tests first.** Use two different sample rates, a gap, one interval spanning the viewport and a second destination. Assert shared gain, correct time placement and independent visibility. Adding an existing placement should be idempotent, including automatic trial shading.
2. **Separate placement from reading in [viewer.py](../src/viz/viewer.py).** Keep one panel per existing subplot. Track active layer destinations and schedule the union of visible read requests. Share identical requests by source, representation inputs and window. Retain only the current results. Recoloring, moving a band and toggling a loaded layer should reuse them.
3. **Extract trace and band graphics in [views.py](../src/viz/views.py).** Keep a shared panel transform in [scales.py](../src/viz/scales.py). Draw bands behind the lines and one cursor above them. Keep graphics in the scene so exports include data. Add layer toggles and a compact legend in [controls.py](../src/viz/controls.py).
4. **Protect asynchronous behavior.** Snapshot read settings for the worker. Present completed results at their original times during seeks. A late result must never resurrect a removed layer or be interpreted as a different representation. Preserve one animation callback, the 0.4 s grace period, idle throttling and video shutdown.
5. **Verify the milestone.** Replace the host-reread expectation with read-count assertions. Check hide/show during an in-flight seek, original interval metadata, overlapping sets, theme changes, export and interaction. Update [the guide](viewer.md) with the actual API.

### Following milestones

| Order | Deliverable | Acceptance check |
| --- | --- | --- |
| 2 | Independent trace fits, metadata ordering and color mappings | DLC y movement is legible. Sorted spike inspection and jumps retain original IDs. Recoloring needs no read. |
| 3 | Combined intervals and compact categorical legends | IBL `choice` can switch between rows and combined mode. Overlaps remain inspectable. Repeat the dense interval benchmark. |
| 4 | Time heatmap | LFP switches between traces and a heatmap without moving time. Synthetic irregular times, zeros, NaNs, gaps and final partial bins render correctly. |
| 5 | [2D state space](viewer.md#2d-state-space) | Head-direction video, manifold and raster follow one clock. The spatial camera stays fixed and no trajectory crosses a gap. |
| 6 | Pose on video | DLC landmarks remain registered through pan, zoom, resize and a delayed decode. |
| 7 | 3D state space and optional spatial occupancy | Rotation leaves the clock alone. Dwell time excludes unsupported periods. |

After each milestone run `uv run --locked pytest -q -rs`. Use `figure.canvas.draw()` for ImGui checks and `figure.export_numpy()` for scene geometry. Compare reads, frame time and graphics reuse while scrubbing the relevant [gallery example](../proto04.py). Add a bounded cache only if profiling identifies repeated work worth retaining.
