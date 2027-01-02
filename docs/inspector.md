# The inspector

Click the name of a view, or press **I**. The inspector at the right edge tells what the view is, how it looks and what its rows hold.

![The inspector of 16 units next to the plots, with a list of color maps that previews in the raster](images/inspector.png)

```python
viewer.inspect("units")  # without a name it closes
viewer.show_fields("units", "depth", "region")
viewer.filter_rows("units", "rate", low=1)  # at least 1 Hz
```

The plots make room for it. Drag its left border for more room or double-click the border for the usual width. While it is open, a click on another plot or name takes it there. Close it with **×** or **I**.

## Its parts

The ruler icon at the top keeps the [guides](layout.md#guides) of the view on screen. Below it every inspector has the same order, with a line between two parts:

1. **What is shown:** the way to draw it, the range and thresholds of traces, the labels of intervals.
2. **How it looks:** colors, the range of an image and the **Style** of the marks.
3. **Other views:** what lies on top, the probe and where else intervals show.
4. **Rows:** a table of all rows, then the fields of the selected one.

The line below the name counts the rows, such as **3 of 12 units** when some are hidden. Rest the pointer on it for the type of the data and the time that it covers. Every setting starts automatic. Sizes then show no number, and most others show what viz chose. Sizes and the range of traces go on fitting the plot until you change them.

## Its controls

| Control | Use |
|---|---|
| A field with an arrow | Opens a list. Rest the pointer on a color or map to see it in the plots, and click to keep it. Lists of more than 12 entries have a search field. **Auto** below a list goes back to what viz chooses. |
| A number | Drag it sideways, or click to type it and press Enter. For automatic leave it empty or double-click. |
| Two handles | The ends of a **Range** in a histogram of the values, or of the filter in a column head. Double-click for automatic. |
| **Style** | Opens the shape, width, height and opacity of what is drawn, the **Names** on intervals or the **Equal axes** of a path. A number beside it, as in **Style 2**, counts what you changed, and resting the pointer on it tells what. **Auto** takes all of that back. |
| An arrow in the head of a table | Filters the rows by this column and colors them by it. Units can also lie on its scale, and intervals can have its values as [labels](intervals.md). |
| A small square | The color of a row, label, layer or body part. Click to change it. The square of an interval changes its whole label. If all rows have the same color, point at a row to see its square. |
| An eye | Hides a row, label or layer. Alt-click shows only this row or label, and a second Alt-click brings all back. Shift-click on the eye of a channel or unit does the same to all rows since the last eye that you clicked. |
| The eye in the head of the table | Hides all rows, to pick a few of many channels. It is crossed as long as any row is hidden, and a click then brings all back. |

**On top** lists the [layers](layout.md#layers) over a plot, and **Add** offers the other inputs that fit there.

## Rows and fields

![The list behind the arrow of the column rate, in the inspector of 20 head direction units. Its filter keeps the 12 units above 4 Hz, and the others are gray at the end of the table.](images/column-head.png)

The table has a row for each channel, unit, contact or interval and a column for each field. Columns beyond the edge come in view with a sideways scroll, **Shift + scroll** or a drag of the bar below the heads, while the names and the eyes stay in place. Rest the pointer on a column head for the range of all rows. Point at a row and it stands out in the plots, while the others step back. Click it to keep that, and to see below the table what it has no room for. Rest the pointer on a value for its whole text or all of its digits.

- Until you choose, viz shows up to six fields, always with those that sort and color the rows. Click the **+** at the right of the search bar to search and tick others. A new one becomes the last column. Fields that hold an array, such as a waveform, are drawn for the selected row.
- **now** is the value at the cursor. For stacked areas, **in view** is the mean of all samples in the window. For intervals and events viz adds their times and lengths.
- Click a column head, or a field of the selected row, to sort by it. A second click turns the order around, and a third brings back the original one. Channels and units in the plot follow. A head with a line of colors below its name gives the rows their colors.
- **Filters.** The arrow beside the name of a column keeps the rows with some labels, such as `CA1`, or with a number between two handles, such as a rate above 1 Hz. Alt-click a label to keep only that one. Several columns count together. A funnel then takes the place of the arrow, and the line below the name of the view tells how many are left, such as **8 of 12 units**. Rows without a value do not pass a range. The eyes still hide single rows, and the eye of one that a filter leaves out brings it back and ends that filter. In a view that follows a probe the filters choose among the rows of the kept contacts.
- Hidden rows stay at the end of the table in gray. Intervals have no eyes of their own, and a filter hides them in every plot.
- The search bar above the table finds a row by its name, or by a text in one of the fields on show, such as `CA1` or `layer 5`. The eye beside it hides all other rows in the plot, and a second click brings them back.
- Click a row to select it. An interval or event also moves the cursor to its start.

```python
viewer.set_columns("units", [0, 3, 7])  # only these units, like the eyes in the table
viewer.set_columns("units", [])         # none of them
viewer.set_columns("units")             # all are back
viewer.filter_rows("units", "region", labels=["CA1", "CA3"])  # in one of these
viewer.filter_rows("units")                                   # no filter any more
viewer.filter_rows("lfp", "depth", high=400)                  # channels have the same
```
