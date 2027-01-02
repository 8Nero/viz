# Intervals and video

## Interval labels and lengths

An interval set opens with the labels of its `label` or `category` [metadata](https://pynapple.org/generated/pynapple.IntervalSet.set_info.html), or else of its first text field with 2 to 12 different values. They name and color the bands.

The arrow in the head of a column has all that its values can do for the intervals:

- **Label by it** writes the values on the intervals and lists them in the inspector. A few directions, such as the orientation of each trial, can be labels too. Turn it off for none.
- **A row for each** gives each visible label its own row.
- A list of the labels or a histogram of the numbers filters the intervals. In the column **length** drag the handles to leave out shorter or longer ones.

Above the table:

- **Color** can follow another field than the labels, such as the place of each action, or the length of the intervals.
- **Names** under **Style** writes the label where the full text fits, or the number of an interval without one.
- Point at a label and its intervals stand out in every plot, while the others step back.
- The eye beside a label hides its intervals. A filter counts for every view, the arrows and loops, also when other labels take over. The original interval IDs stay. **Missing (null)** distinguishes missing values from the text `Missing` when both occur.

To label and filter behavior bouts by action while coloring them by location, use separate fields.

```python
import pynapple as nap
import viz

bouts = nap.IntervalSet(
    start=[0, 4, 8], end=[3, 7, 10],
    metadata={"action": ["Rest", "Explore", "Rest"], "location": ["Nest", "Arena", "Arena"]},
)
viewer = viz.show({"Behavior": bouts})
viewer.group_intervals("Behavior", "action", separate=True)
viewer.set_color("Behavior", by="location")
```

| Call | Effect |
|---|---|
| `viewer.group_intervals("Behavior", "action")` | Label the bouts in one row. Pass `separate=True` for one row per action, `named=False` for no text on the intervals, `labels=[...]` for [all that can occur](#edit-intervals) in their order or `None` as the field for no labels. |
| `viewer.set_category_visible("Behavior", "Rest", False)` | Hide resting bouts. `None` stands for those without a label. Call `viewer.show_categories("Behavior")` to restore all actions. |
| `viewer.filter_rows("Behavior", "location", labels=["Arena"])` | Show only bouts in the arena, whatever labels them. |
| `viewer.show_lengths("Behavior", shortest=0.5, longest=10)` | Show only bouts of 0.5 to 10 s. Leave out a bound to have none. |
| `viewer.replace("Behavior", found)` | Show another `IntervalSet` under this name, such as what a detector finds with a new threshold. Time, layout, labels, colors and filters stay. It has to lie within the session. |

## Edit intervals

Click a set of intervals and press **E**, or turn on **Edit** in its inspector. Its name then says **editing**, and until **E**, **Esc** or **Done** the pointer can change it. Without this nothing changes your data.

Meanwhile a strip above the bar has the labels with their numbers, and a button for each action below. Those that would do nothing now are gray. In a narrow window the buttons are icons, and a click on **+3** opens the inspector for the labels without room.

- **Paint a label.** Measure a time with Shift + drag in any time plot, then click a label in the strip or press its number. It replaces whatever was there: intervals that go beyond are cut, and a neighbor with the same label joins in. A border within 3 pixels is met exactly, so zoom in to end close to one. Without a measured time the number labels the selected interval, and **0** clears instead.
- **Move an end.** Drag it, in the row of the intervals or in any plot that shows them as a layer or a tint. It stops at its neighbors and snaps to the cursor, such as at a frame of a video. The ends of two intervals that touch move together, unless you hold Alt.
- **Add** without replacing anything. Measure a time, then press **A**. Neighbors cut off what they cover, so a rough drag fills a gap exactly. The new interval gets the label that you gave last.
- **Label.** Select an interval and choose its label under **Selected** in the inspector, or type a new one.
- **Begin again** from other intervals of the session, such as the result of a detector, or from a [threshold](views.md#thresholds), with **Replace with** in the inspector. This replaces all that are there. It is one edit, so Cmd Z brings them back.
- **Delete** takes out the selected interval.
- **Undo** with Cmd Z, up to 100 edits in a row.
- **Save** with Cmd S. This writes an `.npz` file for `pynapple.load_file`, first a new one in the current folder and then the same one again. It never touches the file that the data came from, and if it fails the last saved file stays as it was. One call of `viewer.save("Behavior", path)` chooses another file for the key. A window with unsaved edits asks before it closes. `viewer.close()` does not.

To choose the labels and their numbers, also those that no interval has yet, give them in order. This works without any intervals to begin with, such as `nap.IntervalSet([], [])`. The [sleep scoring example](use-cases.md#sleep-scoring) corrects states this way.

```python
viz.Intervals(states, label_by="state", labels=["Wake", "NREM", "REM"])
```

| Call | Effect |
|---|---|
| `viewer.editing = "Behavior"` | Begin to edit. `None` ends it. |
| `viewer.add_interval("Behavior", 10.5, 12, "Rest")` | Add an interval. |
| `viewer.paint_interval("Behavior", 10.5, 12, "Rest")` | Give that time one label, whatever was there. |
| `viewer.clear_intervals("Behavior", 10.5, 12)` | Leave nothing there. |
| `viewer.take_intervals("Behavior", "Detected")` | Replace all of them by a copy of others, or of what the threshold of a trace finds. |
| `viewer.move_interval("Behavior", 0, stop=2.5)` | Give the first one another end. |
| `viewer.label_interval("Behavior", 0, "Groom")` | Label it. |
| `viewer.remove_interval("Behavior", 0)` | Take it out. |
| `viewer.undo()`, `viewer.redo()` | Take back an edit, or make it again. |
| `viewer.data("Behavior")` | The `IntervalSet` as it is now. |
| `viewer.save("Behavior", "bouts.npz")` | Save it. |
| `viewer.unsaved` | The names of the intervals with edits that no file has. |

## Video pose overlays

Pass a `TsdFrame` as `pose` with one row per video frame and matching timestamps in seconds. Name each pair `<part>_x` and `<part>_y`, in any column order. Use image pixels with the origin at the top left and y increasing downwards.

```python
video = viz.Video(
    "mouse.mp4",
    t=frame_times,
    pose=pose,
    connections=[
        ("snout", "leftear"), ("snout", "rightear"),
        ("leftear", "tailbase"), ("rightear", "tailbase"),
    ],
)
viewer = viz.show({"camera": video}, center=frame_times[0], span=10)
```

![A DLC video with four points on the mouse and lines connecting the snout, ears and tail base. The inspector lists each point with its position.](images/gallery-dlc-pose.png)

Omit `connections` for points alone. The viewer ignores extra columns such as likelihoods. Keep a row for every frame and use `NaN` for missing coordinates. A missing or out-of-image point hides just that point and its attached lines. While seeking, the overlay follows the displayed frame, even when decoding trails the cursor.

Open the inspector of the video to switch **Points** and **Links** independently, as `viewer.show_pose` does, or to color a body part. Click the video, then press **←** and **→** to step through its frames. The picture is from an [example](use-cases.md#a-tracked-mouse), which also leaves out unlikely points.
