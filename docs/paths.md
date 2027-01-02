# Paths

Columns of a `TsdFrame` against each other are a path, such as the position of an animal or the activity of a population. It is flat, or lies in a box that turns.

![A figure eight from above that gets a trail, colors and a third dimension, then turns and plays](images/paths.webp)

```python
session = {"flight": viz.Path(position, "x", "y", unit="m", trail=4), "speed": speed}
viewer = viz.show(session)
viewer.set_color("flight", by="speed")
```

With the mouse, choose **Path** in the [inspector](inspector.md) of a frame with several columns, then **X** and **Y**. [paths.py](basics.md#paths) takes these steps and goes on to 3D.

## Path and trail

`viewer.set_state_space` has the same options as `viz.Path`, and what you leave out is automatic:

```python
whole = position.time_support
viewer.set_state_space("flight", "x", "y", trail=3, reference=whole, follow=True)
```

- **Trail** uses the visible window by default. Set `trail` to a positive duration in seconds for a trailing path, or to zero for just the point. The path joins original sample pairs in time order and breaks at support gaps or nonfinite coordinates.
- **Behind** adds a faint cloud from **All** of the recording, from what is in view now or from an interval set. In Python pass any `IntervalSet` as `reference`. Use a shorter epoch for a large recording. The default skips the cloud.
- **Current point** uses the last finite pair at or before the cursor in the same support interval. It can precede the displayed path. If there is no such pair, the dot disappears.
- **Spikes.** Select a unit in a raster, and its spikes in the window lie on every path, in the color of the unit.
- **Follow**, or `follow=True`, moves a closer view along with it, in 2D and in 3D. The picture stands still while the point is around its middle and stops at the end of the path. You can still drag it elsewhere, and it comes back when the time goes on.
- **Zoom.** Otherwise the picture holds its place during playback and seeks. A double-click, **Fit to the data** or `viewer.refit(name)` fits the path and its reference at the current time. Without a reference it fits the path of the whole visible window, however short the trail is.
- **Equal axes** under **Style** gives all axes of a path the same scale, which suits positions. Turn it off or pass `equal_aspect=False` for columns in different units.
- **Columns** are drawn with y increasing upwards. For a path that looks like the movie, whose y increases downwards, pass the picture's height minus y. Integer labels work too, such as `x=0, y=1` for default columns.
- **Axes.** Choosing the column of another axis swaps the two. **Traces** restores the trace settings and layers, and **Path** brings back the axes, the trail and what lies behind it.

## A path in 3D

![A flight in a box, colored by its speed, with a gray shadow on the floor and the spikes of the selected unit on the path. The pointed sample has a line to the floor, and its x, y and z stand beside the name.](images/path-3d.png)

```python
viewer.set_state_space("flight", "x", "y", "z", trail=3, angle=(-60, 25))
```

With a column under **Z** the path lies in a box that turns. **None** makes it flat again.

- **Turn** the box with a drag. Click the name of an axis to look along it, and again to turn back. A double-click or **R** brings back the usual angle with the whole path. **Fit to the data** keeps yours.
- **Zoom and move.** The box is the frame of this path. Scroll for a closer look at the sample closest to the pointer, and Shift + drag to see what lies beside it. The box stays where it is, and its walls cut the rest. Outside, a thin gray line shows where the path goes on, and the current point is a small dot. Seen along an axis, a zoom keeps what lies in front and behind, as on a flat path. **Follow** moves what the box holds along with it. Scroll back to see the whole path again, or double-click.
- **Angle.** In Python `angle` is the azimuth and the elevation of the viewer in degrees. From (-90, 90) the path looks like the flat one of x and y, and from (-90, 0) like the one of x and z.
- **Depth.** The shadow of the path lies on the floor, right below it, and a line joins the current point to it. Where the path crosses itself, the part in front covers the other one. The current point and the spikes are never covered. There is no perspective, so a length along an axis looks the same anywhere in the box. From below there is no shadow.
- **Box.** It holds what the last fit saw, and makes room for a path that leaves it. A side that a zoom has cut waits with this until you scroll back. Only the edges behind the path are drawn. Point at the view to see the names of its axes. [Guides](layout.md#guides) keep them on screen and add values and a grid.
