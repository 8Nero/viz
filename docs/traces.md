# Traces and rasters

A `Tsd` or `TsdFrame` opens as traces, a `Ts` or `TsGroup` as a raster. Both have one row for each channel or unit, which you can sort, scale and filter.

![Eight channels of LFP that get sorted by depth, colored and scaled](images/traces.webp)

```python
viewer = viz.show({"lfp": lfp, "units": units}, units={"lfp": "µV"})
viewer.sort_by("lfp", "depth")
viewer.set_color("lfp", by="depth")
viewer.set_scale("lfp", gain=3)
```

With the mouse, click the name **lfp** to open its [inspector](inspector.md). Click the head **depth** to sort, the arrow beside it to color, and drag the handles of **Range** to scale. [traces.py](basics.md#traces) takes these steps, and [units.py](basics.md#units) does the same for a raster.

## Range

```python
viewer.set_scale("lfp", "independent")       # each row for itself
viewer.set_scale("lfp", "shared")            # one range for all rows
viewer.set_scale("lfp", limits=(-500, 500))  # fixed limits in source units
viewer.set_scale("lfp", gain=2)              # twice as high as the fit
viewer.refit("lfp")                          # fit what is in view and hold that
viewer.set_scale("lfp", locked=True)         # keep the present range
```

- **Automatic.** The range is that of the whole session, so a window looks the same whichever way you got there. It leaves out rare values far beyond the middle 99%, such as artifacts. A bright mark along the upper or the lower edge tells where a line leaves the plot. Of long recordings viz looks at pieces spread over the session.
- **Fit to what is in view.** Double-click the plot. The range then holds wherever you go, with bright numbers in the inspector and a bright scale bar, or bright values where guides or the pointer show those. Double-click the range or press **R** for that of the session.
- **A range of your own.** The inspector has a histogram of the values, of a recording on disk from the same pieces. Its handles are the range. Rare values such as ripples can lie beyond them, so drag a handle out to take them in, or type the number below. The histogram of a stack is about all rows on show, or about the selected one, and its handles move together.
- **Shared** compares amplitudes across the channels of a stack. The middle of each row is zero. Channels that lie far from zero for how much they change, such as 1000 ± 1, would be flat lines, so each one has its own middle. They still share one range. **Each row** fits each channel separately, and the handles and the number below them are a common gain. The range of a stack follows the channels on show, so type one to keep it while you hide some.
- **Alt + scroll** over the plot changes the amplitude of either kind and of a single trace. At a high gain a peak can extend into a neighboring row.

## Row order

```python
viewer.sort_by("units", "depth")  # the lowest value on top
viewer.sort_by("units", "depth", descending=True)
viewer.sort_by("units", "depth", scale=True)  # each unit at its depth
viewer.sort_by("units", None)  # the order of the source
```

- **Sorting.** Click a head of the table in the inspector. A second click turns the order around and a third restores the given one. A click on the first head turns the given order around. To sort by a field without a column, tick it in the list of fields or click it below the table for a selected row. Equal keys keep their source order, and missing entries come last. Each row keeps its color when it moves.
- **On a scale.** Click the arrow in the head of a number and turn on **Place rows on its scale**. Each unit of a raster then lies at its value, such as a depth or a preferred direction. Another click on that head turns the scale around. Units without a value stay below the scale. An image with numbers as columns has the line **Rows → On a scale** instead. The highest value is on top there. Pass `descending=False` to have the lowest one on top, such as for a depth below the surface.
- **Fewer rows.** [Filters and eyes](inspector.md#rows-and-fields) in the table choose which rows show.

## Crowded rasters

Where the ticks of a unit would run together, each pixel has one tick, and the more events it stands for the stronger it is. The strongest stands for three times the rate of the fastest unit on show, so the same strength means the same rate at every such zoom and anywhere in the session. Zoom in for single ticks at full strength.

## Thresholds

![A threshold that moves over a speed trace while the bouts below it change with it](images/thresholds.webp)

```python
session = {"speed": viz.Traces(speed, threshold=5), "runs": nap.IntervalSet([], [])}
viewer = viz.show(session)
viewer.set_threshold("speed", 2, "below")
rests = viewer.threshold_intervals("speed")  # of the whole recording
```

A threshold is a dashed line across a trace, or across the row of a column. Click the histogram in the inspector, between the handles of the range or beyond them, to put one on a single trace or on the selected row. Drag the line there or in the plot, or drag or type its number. Double-click it in the inspector to take it away.

The plot is shaded where Pynapple's `Tsd.threshold` finds something, and follows the line while you drag it. The button beside the number tells how much of the recording that is, such as **12 % above**. Click it for what lies below the line instead. Of a long recording this is an estimate from the same samples as the histogram. The icon beside it copies the Python for a notebook, such as `session["speed"].threshold(5.0, "above").time_support`.

To correct what is found, [edit](editing.md) a set of intervals and choose the threshold under **Replace with**. The set can be empty at first, as `runs` is here. It is a copy, so moving the line later never touches your edits. A set with labels does not take these intervals, because they have none, and a trace on disk is not in the list. For that call `viewer.take_intervals("runs", "speed")`, which reads all of it.

The columns of a `TsdFrame` have their own: `viewer.set_threshold("lfp", {3: 200})`, then `viewer.threshold_intervals("lfp", 3)`. `viewer.thresholds` and `viewer.threshold_methods` give all of them.

A detector of your own can follow the line too, as in [thresholds.py](basics.md#thresholds):

```python
def changed(change):
    if "thresholds" in change or "threshold_methods" in change:
        found = viewer.threshold_intervals("speed")
        viewer.replace("runs", found.merge_close_intervals(0.2).drop_short_intervals(0.5))


viewer.on_change(changed)
```

This replaces all of `runs`, so do not edit them by hand as well. The function runs on the thread that draws and has the whole recording to go through. If it takes longer than a few milliseconds, the drag stutters.
