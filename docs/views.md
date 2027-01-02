# Views and colors

Each kind of input has its own ways to be drawn. All of their settings are in the [inspector](controls.md#the-inspector) too.

## Scale and row order

- **Range** is that of the whole session, so a window looks the same whichever way you got there. It leaves out rare values far beyond the middle 99%, such as artifacts. A bright mark along the upper or the lower edge tells where a line leaves the plot. Of long recordings viz looks at pieces spread over the session. Double-click the plot to fit the range to what is in view. It then holds wherever you go, with bright numbers in the inspector and a bright scale bar, or bright values where guides or the pointer show those. Double-click the range or press **R** for that of the session.
- **A range of your own.** The inspector has a histogram of the values, of a recording on disk from the same pieces. Its handles are the range. Rare values such as ripples can lie beyond them, so drag a handle out to take them in, or type the number below. The histogram of a stack is about all rows on show, or about the selected one, and its handles move together.
- **Shared** compares amplitudes across the channels of a stack. The middle of each row is zero. Channels that lie far from zero for how much they change, such as 1000 ± 1, would be flat lines, so each one has its own middle. They still share one range. **Each row** fits each channel separately, and the handles and the number below them are a common gain. The range of a stack follows the channels on show, so type one to keep it while you hide some.
- **Crowded rasters.** Where the ticks of a unit would run together, each pixel has one tick, and the more events it stands for the stronger it is. The strongest stands for three times the rate of the fastest unit on show, so the same strength means the same rate at every such zoom and anywhere in the session. Zoom in for single ticks at full strength.
- **Alt + scroll** over the plot changes the amplitude of either kind and of a single trace. At a high gain a peak can extend into a neighboring row.
- **Sorting.** Click a head of the table in the inspector. A second click turns the order around and a third restores the given one. A click on the first head turns the given order around. To sort by a field without a column, tick it in the list of fields or click it below the table for a selected row. Equal keys keep their source order, and missing entries come last. Each row keeps its color when it moves.
- **On a scale.** Click the arrow in the head of a number and turn on **Place rows on its scale**. Each unit of a raster then lies at its value, such as a depth or a preferred direction. Another click on that head turns the scale around. Units without a value stay below the scale. An image with numbers as columns has the line **Rows → On a scale** instead.

```python
viewer.set_scale("skeleton", "independent")  # each row for itself
viewer.set_scale("lfp", locked=True)         # keep the present range
viewer.set_scale("lfp", limits=(-500, 500))  # fixed limits in source units
viewer.set_scale("lfp", gain=2)              # twice as high as the fit
viewer.refit("lfp")                          # fit what is in view and hold that
viewer.sort_by("lfp", "group")
viewer.set_color("lfp", by="group")
viewer.sort_by("units", "preferred_direction", scale=True)
viewer.set_color("units", by="preferred_direction")
```

For descending order, pass `descending=True`. On a scale the highest value is on top anyway. There pass `descending=False` to have the lowest one on top, such as for a depth below the surface. Pass `None` as the field to restore source order.

## Thresholds

A threshold is a dashed line across a trace, or across the row of a column. Click the histogram in the inspector, between the handles of the range or beyond them, to put one on a single trace or on the selected row. Drag the line there or in the plot, or drag or type its number. Double-click it in the inspector to take it away.

The plot is shaded where Pynapple's `Tsd.threshold` finds something, and follows the line while you drag it. The button beside the number tells how much of the recording that is, such as **12 % above**. Click it for what lies below the line instead. Of a long recording this is an estimate from the same samples as the histogram. The icon beside it copies the Python for a notebook, such as `session["speed"].threshold(5.0, "above").time_support`.

```python
viewer = viz.show({"speed": viz.Traces(speed, threshold=5), "runs": nap.IntervalSet([], [])})
viewer.set_threshold("speed", 2, "below")
rests = viewer.threshold_intervals("speed")  # of the whole recording
```

To correct what is found, [edit](intervals.md#edit-intervals) a set of intervals and choose the threshold under **Replace with**. The set can be empty at first, as `runs` is here. It is a copy, so moving the line later never touches your edits. A set with labels does not take these intervals, because they have none, and a trace on disk is not in the list. For that call `viewer.take_intervals("runs", "speed")`, which reads all of it.

The columns of a `TsdFrame` have their own: `viewer.set_threshold("metrics", {"theta": 0.5})`, then `viewer.threshold_intervals("metrics", "theta")`. `viewer.thresholds` and `viewer.threshold_methods` give all of them.

A detector of your own can follow the line too:

```python
def changed(change):
    if "thresholds" in change or "threshold_methods" in change:
        found = viewer.threshold_intervals("speed")
        viewer.replace("runs", found.merge_close_intervals(0.2).drop_short_intervals(0.5))


viewer.on_change(changed)
```

This replaces all of `runs`, so do not edit them by hand as well. The function runs on the thread that draws and has the whole recording to go through. If it takes longer than a few milliseconds, the drag stutters.

## The looks of a TsdFrame

The first line of the inspector has every way to draw a `TsdFrame`, always in the same order. The columns decide which of them it opens as:

| Columns | Opens as | Also |
|---|---|---|
| Most frames | **Traces** | **Image**, **Path** |
| Up to 12 names that [add up to one](#probabilities) | **Areas** | **Traces**, **Image**, **Path** |
| Others that add up to one: more names, or even steps of a number | **Image** | **Traces**, **Areas**, **Path** |

**Areas** needs floats that add up to one, because only those fill the plot, and **Path** needs two columns with different names. Every look keeps its own settings. [frames.py](basics.md#every-kind-of-tsdframe) shows them all.

## Images

Choose **Image** in the inspector of a `TsdFrame`, or call `viewer.set_heatmap(name)`. **Traces** or `viewer.set_traces(name)` switches back. The time window, the columns, the row order and the intervals stay in place. To compare an image of all channels with traces of the first five, pass the same frame twice.

```python
viewer = viz.show({"Image": frame, "Traces": frame})
viewer.set_heatmap("Image")
viewer.set_columns("Traces", frame.columns[:5])
```

- **Columns.** If the rows get too small, hide columns with the eyes in the table. In Python, pass original labels to `viewer.set_columns(name, columns)`. The first label goes at the top. Restore all columns with `viewer.set_columns(name)`. The table tells duplicate labels apart by position. Python selections require unambiguous labels.
- **Cells.** On a regular clock each sample has a cell around its time. Neighbors meet halfway. A cell stops at the end of the time support, and a step longer than usual leaves a gap.
- **Bins.** If samples are closer together than pixels, or their clock is irregular, the image has bins as wide as a pixel, at fixed places in session time. The first and last bins use only samples inside the window. Samples with the same timestamp all count.
- **A regular clock** has more than half of its steps in and around the window within half a step of their median. Repeated timestamps do not count.
- **Missing values.** An empty bin shows the background, and so does a channel without a finite value in it. Zero has a color.
- **Mean** averages finite samples per channel in each bin. Choose **RMS** or pass `statistic="rms"` for the root mean square when opposite signs would cancel. A single sample then shows its magnitude.
- **Range.** One range for all rows spans the values of the whole session, in cells as long as a pixel of the first window. The values at its ends stand beside the colors. Rare values far beyond the middle 99%, such as an artifact, are left out and get the color of the end. Probabilities keep their highest value. A change of the map keeps the range. A double-click, **Fit to the data** in the menu of the name and `viewer.refit(name)` fit what is in view and hold that, with bright values. A reset returns to the session. For a fixed range, drag the handles of the histogram, type the numbers below it, or pass `limits` to [`viewer.set_color`](#colors). Mean and RMS keep separate ranges.

## Probabilities

A `TsdFrame` whose columns add up to one at every time, such as the output of a decoder, opens in the form that suits it. viz looks at a few parts of it and allows for rounding. It takes only floats for probabilities, so for whole numbers, such as a one for the present state, build the frame from `values.astype(float)`.

![The probability of a heading as an image with the true heading over it, above the stacked probabilities of three states](images/probabilities.png)

- **Few states** (up to 12 columns) are stacked areas. The name line names the states in their colors, with the probability of each at the time under the pointer.
- **Steps along a scale**, such as the position bins of `nap.decode_bayes`, are an image with the highest value on top and ticks in the unit of the columns. The name line tells the value under the pointer. While you point at another time plot, it tells the most likely one at that time.
- **More states** are an image with one row each.

```python
viewer = viz.show(
    {"posterior": posterior, "heading": heading, "states": states},
    units={"posterior": "deg", "heading": "deg"},
)
viewer.add_layer("posterior", source="heading")
viewer.set_color("states", {"Continuous": "tomato"})
```

`viewer.set_areas`, `viewer.set_heatmap` and `viewer.set_traces` switch between the forms, like the first line of the inspector. Pass `scale=False` to `viewer.set_heatmap` for plain rows, or `scale=True` to put other evenly spaced columns, such as the frequencies of a spectrogram, on their scale.

## Paths

Choose **Path** in the inspector of a `TsdFrame` with several columns, then **X** and **Y**. Choosing the column of another axis swaps the two. **Z** adds [a third one](#a-path-in-3d). **Traces** restores the trace settings and layers, and **Path** brings back the axes, the trail and what lies behind it.

For a frame with columns `x`, `y` and `z`, these calls add a single projection alongside the traces and color it by the speed at each point.

```python
viewer = viz.show({"Path": data, "Coordinates": data, "speed": speed})
viewer.set_state_space("Path", "x", "z", reference=data.time_support, trail=3)
viewer.set_color("Path", by="speed")
```

- **Columns** are drawn with y increasing upwards. For a path that looks like the movie, whose y increases downwards, pass the picture's height minus y. Integer labels work too, such as `x=0, y=1` for default columns.
- **Trail** uses the visible window by default. Set `trail` to a positive duration in seconds for a trailing path, or to zero for just the point. The path joins original sample pairs in time order and breaks at support gaps or nonfinite coordinates.
- **Current point** uses the last finite pair at or before the cursor in the same support interval. It can precede the displayed path. If there is no such pair, the dot disappears.
- **Spikes.** Select a unit in a raster, and its spikes in the window lie on every path, in the color of the unit.
- **Behind** adds a faint cloud from **All** of the recording, from what is in view now or from an interval set. In Python pass any `IntervalSet` as `reference`. Use a shorter epoch for a large recording. The default skips the cloud.
- **Equal axes** under **Style** gives all axes of a path the same scale, which suits positions. Turn it off or pass `equal_aspect=False` for columns in different units.
- **Follow**, or `follow=True`, moves a closer view along with it, in 2D and in 3D. The picture stands still while the point is around its middle and stops at the end of the path. You can still drag it elsewhere, and it comes back when the time goes on.
- **Zoom.** Otherwise the picture holds its place during playback and seeks. A double-click, **Fit to the data** or `viewer.refit(name)` fits the path and its reference at the current time. Without a reference it fits the path of the whole visible window, however short the trail is.

### A path in 3D

With a column under **Z** the path lies in a box that turns. **None** makes it flat again. The [flight](basics.md#a-flight-in-3d) is an example to try.

```python
viewer.set_state_space("Path", "x", "y", "z", trail=3, angle=(-60, 25))
```

![A flight in a box, colored by its speed, with a gray shadow on the floor and the spikes of the selected unit on the path. The pointed sample has a line to the floor, and its x, y and z stand beside the name.](images/path-3d.png)

- **Turn** the box with a drag. Click the name of an axis to look along it, and again to turn back. A double-click or **R** brings back the usual angle with the whole path. **Fit to the data** keeps yours.
- **Zoom and move.** The box is the frame of this path. Scroll for a closer look at the sample closest to the pointer, and Shift + drag to see what lies beside it. The box stays where it is, and its walls cut the rest. Outside, a thin gray line shows where the path goes on, and the current point is a small dot. Seen along an axis, a zoom keeps what lies in front and behind, as on a flat path. **Follow** moves what the box holds along with it. Scroll back to see the whole path again, or double-click.
- **Angle.** In Python `angle` is the azimuth and the elevation of the viewer in degrees. From (-90, 90) the path looks like the flat one of x and y, and from (-90, 0) like the one of x and z.
- **Depth.** The shadow of the path lies on the floor, right below it, and a line joins the current point to it. Where the path crosses itself, the part in front covers the other one. The current point and the spikes are never covered. There is no perspective, so a length along an axis looks the same anywhere in the box. From below there is no shadow.
- **Box.** It holds what the last fit saw, and makes room for a path that leaves it. A side that a zoom has cut waits with this until you scroll back. Only the edges behind the path are drawn. Point at the view to see the names of its axes. [Guides](layout.md#guides) keep them on screen and add values and a grid.

## Colors

One call colors an input wherever it is drawn, with any color or map that [cmap](https://cmap-docs.readthedocs.io) knows. The inspector has the same choices under **Color**.

```python
viewer.set_color("speed", "tomato")                        # one color
viewer.set_color("speed", cmap="crameri:batlow", limits=(0, 40))  # its values from 0 to 40
viewer.set_color("units", by="region", cmap="tol:bright")  # a metadata field
viewer.set_color("units", {12: "gold"})                    # only this unit
viewer.set_color("units")                                  # viz decides again
```

| Input | Automatic | What `by` can follow |
|---|---|---|
| `Tsd` | One color | `"value"` |
| Traces of a `TsdFrame` | One color, `"each"` for states | `"each"` or a metadata field |
| Image | `"value"` | |
| Areas | `"each"` | A metadata field |
| Path | One color | `"time"` along the trail or the name of a `Tsd` input |
| `TsGroup` | One color | `"each"` or a metadata field |
| `Ts` | One color | |
| `IntervalSet` | Its label, else one color | `"length"` or a metadata field |
| Pose of a video | `"each"` | |
| Probe | The `"rows"` of the input that it [shows](probes.md), else `"y_um"` | `"rows"`, `"shank"`, `"x_um"` or `"y_um"` |

- Without `cmap`, the values decide: separate colors for labels, coolwarm for values around zero, inferno for probabilities, viridis for other numbers and a cyclic map for angles. An input with the unit `rad` or `deg` is an angle. So is a metadata field whose name says so, such as `preferred_direction` or `phase_deg`. The colors of an angle span one turn unless you pass `limits`.
- `cmap` takes a name such as `"viridis"`, `"viridis_r"` or `"colorbrewer:set2"`, a list of colors or a `cmap.Colormap`. `"viz"` holds the label colors of the theme, and `"probe1"` to `"probe4"` the shades for the shanks of a [probe](probes.md).
- `limits` are the values at the ends of the map. Values beyond them take the color at the end, and a cyclic map starts over there. Without limits a field spans all of its values, or for lengths all but the longest 3%. An image and a line colored by its values span [the whole session](#images).
- Fields with the same labels give them the same colors in every input, until you choose others for one of them. A field whose labels are all [states](#probabilities) has the colors of these states.
- A dict colors only what it names, whatever the others follow. Its keys are columns, units, body parts or the labels of intervals. With `by="region"` they are the labels of that field. `None` takes a color back.
- Missing values are grey. Lines, ticks and bands leave out the part of a map that would vanish against the background.
- An image, the traces and the path of one frame keep separate choices.

## Sizes and shapes

`viewer.set_marks` sets factors on the automatic sizes, so that the marks still follow the plot when it changes. What you leave out is automatic.

```python
viewer.set_marks("units", height=0.6, width=2)
viewer.set_marks("signals", shape="steps", width=1.5, opacity=0.7)
viewer.set_marks("camera", brightness=1.4)
```

`shape` draws traces as a `"line"`, as `"steps"` that hold each value, or as `"dots"` alone. A window with more than two samples per pixel always shows the line. Videos take `brightness` and `contrast`, intervals only `opacity`.
