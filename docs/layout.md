# Layout and layers

Drag a view by its name to move it, or write the layout down. One input can also lie on top of another.

![Views that get stacked, overlaid, put side by side, filled with guides, maximized and shown on a light background](images/layout.webp)

```python
viewer = viz.show(session, layout=["position", (2, "raw + filtered", "units"), "runs"])
viewer.maximize("raw")
viewer.maximize()    # all views again
viewer.hide("units")
```

[layout.py](basics.md#layout-and-layers) takes these steps and more.

## Move views by hand

![The speed trace held over the raster. The outline and the words tell that it will lie on top of the units.](images/layer-drop.png)

An outline and a few words tell where a dragged view would go. **Esc** cancels the drag.

- **A side of another view** splits that space.
- **An edge of the window** puts the view along the whole edge.
- **The middle of another view** puts a single trace [on top](#layers) if it fits there, and closes its own view. Any other two views swap places.

Time plots side by side can have different widths. They always show the same window. **Reset the layout** in [Find](controls.md#find) returns to the layout that the window opened with, closed views included.

## Write a layout

A layout is a list of names from top to bottom. A tuple puts names side by side. Either one can hold the other:

```python
viewer.set_layout((["position:path"], 2, ["runs", "raw + filtered", "units"]))
viewer.set_layout(["runs:60", "position:image", "units"])
viewer.set_layout()  # all views in the default arrangement
```

| Part of a layout | Meaning |
|---|---|
| `"position:path"` | How to draw a frame: `traces`, `image`, `areas` or `path` |
| `"units + speed"` | Speed on top of units |
| `2, [...]` | A share of the space for what comes next. The others have 1 |
| `"trials:60"` | The pixels of a thin row, from 20 to 400 |

Views that a layout leaves out are hidden. A layout with a mistake raises an error and changes nothing. `viewer.hide(name)` and `viewer.show(name)` close a view and bring it back to its place. `viewer.maximize(name)` fills the window with a visible view and `viewer.maximize()` brings the others back.

**By default** one or two pictures, which are videos and paths, begin at the left of the time plots, and three or more above them. [Three cameras](images/gallery-ibl-layout.png) lie above licks and trials, for example. Events and interval sets have thin rows. A probe stands directly left of the time plots, and the other views share what is left. Put above or below other views it [lies on its side](probes.md#the-probe-as-a-view).

## Layers

![Raw and filtered traces above spikes, with aligned teal and orange bands for the runs to either side and one cursor](images/layers.png)

```python
viewer.add_layer("raw", source="filtered")
viewer.hide("filtered")
viewer.add_layer("raw", source="runs")
viewer.add_layer("units", source="runs")
```

Each input starts with its own view. A layer places it in another view as well. By hand, drag the name of a single trace onto a plot, or use **On top → Add** in the inspector, which lists all inputs that fit.

The two lines keep their own sample times and share one value scale. In the inspector of **raw**, the eye beside **runs** hides the bands there and keeps them on **units**. Click the name **runs** to go on to its own inspector, where the eye beside a label [filters those runs](intervals.md) everywhere.

| Plot | What can lie on top |
|---|---|
| A single trace | Other single traces. Known units must agree. Unknown units join the shared scale. |
| Traces and events | Interval sets, as bands behind the data. |
| A raster of units | A single trace, with its own color and a scale of its own over the whole height. |
| An image on a scale | A single trace in the same or an unknown unit, such as the true heading over a decoded one. |
| Any image and areas | Interval sets, as strips at the bottom edge. |
| An interval set | Other interval sets, each in a narrow lane. |

| Call | Effect |
|---|---|
| `viewer.set_layer_visible("raw", "filtered", False)` | Hide just this line. Pass `True` to restore it. The view's own line can be toggled too. |
| `viewer.remove_layer("raw", "filtered")` | Remove this placement. The source stays available. |
| `viewer.select_interval("raw", "runs")` | Choose the interval set that **L** loops over this view. |

The first interval set also shades the other time plots faintly behind their data, as long as its own view has a place. **Shown on** in the inspector of a set lists where else it is: **All others** is this shade, and each plot below it can have the stronger bands of a [layer](#layers). **Auto** goes back to what viz chooses. In Python, `viewer.shade(name, False)` switches the shade for any set. A selected interval of any set shades every other time plot in its own color, fainter than its band. Over an image only its two edges show.

## Guides

![A path with ticks along its box beside time plots with values at the right edge and row names at the left, with one speed sample read under the pointer](images/guides.png)

```python
viewer = viz.show(session, guides=True)  # in all views
viewer.show_guides("raw", False)         # but not in this one
viewer.guides = False                    # in none
```

The view under the pointer shows what its height means. Guides keep that on screen, with the same marks and without changing the size of the plots.

- **Values.** A single trace, areas and rows on a scale have lines across the plot with their values at the right edge. The lines pass behind traces and spikes, and over areas and images. A path has ticks at the left and the lower edge that follow its zoom.
- **Names.** A stack, a raster and an image have the names of their rows at the left edge. The scale bar of a stack moves to the row under the pointer.
- **A path in 3D** needs room for its values. Under the pointer it shows the names of its axes, and with guides also their values, each at a line of a grid on the walls.

**G** switches the guides of the view clicked last and **Shift G** those of all views. The ruler icon in the [inspector](inspector.md) does it for the view it tells about. Intervals and single events have none. At first only the pointer shows them, except for the scale: traces always have a scale bar in the corner, which the values of a single trace replace, and images the values at the ends of their colors beside the name. Rows that are fitted one by one have no scale in common, so their bar comes with the pointer. One value of each axis has the unit.

Traces and rasters start below the name of their view, so that the first row is as readable as the others. A view lower than 100 px has no room for that and uses its whole height. Images, areas and intervals in one row always do. Several rows of intervals start below the name too.
