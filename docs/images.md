# Images and areas

A `TsdFrame` can be drawn as traces, an image, areas or a [path](paths.md). viz starts with what suits the columns, and the first line of the [inspector](inspector.md) switches.

![One frame as areas, an image, traces and a path, and a noisy signal as an image of its mean and of its RMS](images/looks.webp)

```python
viewer = viz.show({"states": states, "lfp": lfp})
viewer.set_heatmap("lfp", statistic="rms")  # an image
viewer.set_traces("states")
viewer.set_areas("states")
```

[looks.py](basics.md#looks-of-a-frame) goes through all of them.

## The looks of a TsdFrame

| Columns | Opens as | Also |
|---|---|---|
| Most frames | **Traces** | **Image**, **Path** |
| Up to 12 names that [add up to one](#probabilities) | **Areas** | **Traces**, **Image**, **Path** |
| Others that add up to one: more names, or even steps of a number | **Image** | **Traces**, **Areas**, **Path** |

**Areas** needs floats that add up to one, because only those fill the plot, and **Path** needs two columns with different names. Every look keeps its own settings. The time window, the columns, the row order and the intervals stay in place.

To see one frame in two ways at once, pass it twice:

```python
viewer = viz.show({"Image": viz.Image(lfp), "Traces": lfp})
viewer.set_columns("Traces", lfp.columns[:5])
```

## Images

- **Range.** One range for all rows spans the values of the whole session, in cells as long as a pixel of the first window. The values at its ends stand beside the colors. Rare values far beyond the middle 99%, such as an artifact, are left out and get the color of the end. Probabilities keep their highest value. A change of the map keeps the range.
- **Another range.** A double-click, **Fit to the data** in the menu of the name and `viewer.refit(name)` fit what is in view and hold that, with bright values. A reset returns to the session. For a fixed range, drag the handles of the histogram, type the numbers below it, or pass `limits` to [`viewer.set_color`](colors.md). Mean and RMS keep separate ranges.
- **Mean** averages finite samples per channel in each bin. Choose **RMS** or pass `statistic="rms"` for the root mean square when opposite signs would cancel. A single sample then shows its magnitude.
- **On a scale.** Pass `scale=True` to `viewer.set_heatmap` to put evenly spaced columns, such as the frequencies of a spectrogram, on their scale, and `scale=False` for plain rows.
- **Columns.** If the rows get too small, hide columns with the eyes in the table. In Python, pass original labels to `viewer.set_columns(name, columns)`. The first label goes at the top. Restore all columns with `viewer.set_columns(name)`. The table tells duplicate labels apart by position. Python selections require unambiguous labels.
- **Missing values.** An empty bin shows the background, and so does a channel without a finite value in it. Zero has a color.

How time turns into pixels:

- **Cells.** On a regular clock each sample has a cell around its time. Neighbors meet halfway. A cell stops at the end of the time support, and a step longer than usual leaves a gap.
- **Bins.** If samples are closer together than pixels, or their clock is irregular, the image has bins as wide as a pixel, at fixed places in session time. The first and last bins use only samples inside the window. Samples with the same timestamp all count.
- **A regular clock** has more than half of its steps in and around the window within half a step of their median. Repeated timestamps do not count.

## Probabilities

![The decoded place as an image on a scale, above the stacked probabilities of three states](images/probabilities.png)

```python
viewer = viz.show(
    {"posterior": posterior, "heading": heading, "states": states},
    units={"posterior": "deg", "heading": "deg"},
)
viewer.add_layer("posterior", source="heading")  # the true one on top
viewer.set_color("states", {"run": "tomato"})
```

A `TsdFrame` whose columns add up to one at every time, such as the output of a decoder, opens in the form that suits it:

- **Few states** (up to 12 columns) are stacked areas. The name line names the states in their colors, with the probability of each at the time under the pointer.
- **Steps along a scale**, such as the position bins of `nap.decode_bayes`, are an image with the highest value on top and ticks in the unit of the columns. The name line tells the value under the pointer. While you point at another time plot, it tells the most likely one at that time.
- **More states** are an image with one row each.

viz looks at a few parts of the frame and allows for rounding. It takes only floats for probabilities, so for whole numbers, such as a one for the present state, build the frame from `values.astype(float)`.
