# Edit intervals

Correct labels and borders by hand or from code, and save them for Pynapple. Nothing changes your data until you begin to edit.

![Sleep states that get moved, painted, added, cleared and restored](images/editing.webp)

```python
states = viz.Intervals(sleep, label_by="state", labels=["Wake", "NREM", "REM"])
viewer = viz.show({"lfp": lfp, "states": states})
viewer.editing = "states"                          # as the key E does
viewer.paint_interval("states", 32, 40, "NREM")    # whatever was there
viewer.save("states", "states.npz")                # for nap.load_file
```

By hand, click a set of intervals and press **E**, or turn on **Edit** in its inspector. Its name then says **editing**, and until **E**, **Esc** or **Done** the pointer can change it. [editing.py](basics.md#editing) has all steps, and the [sleep scoring example](use-cases.md#sleep-scoring) corrects the states of a recording.

## By hand

A strip above the bar has the labels with their numbers, and a button for each action below. Those that would do nothing now are gray. In a narrow window the buttons are icons, and a click on **+3** opens the inspector for the labels without room.

- **Paint a label.** Measure a time with Shift + drag in any time plot, then click a label in the strip or press its number. It replaces whatever was there: intervals that go beyond are cut, and a neighbor with the same label joins in. A border within 3 pixels is met exactly, so zoom in to end close to one. Without a measured time the number labels the selected interval, and **0** clears instead.
- **Move an end.** Drag it, in the row of the intervals or in any plot that shows them as a layer or a tint. It stops at its neighbors and snaps to the cursor, such as at a frame of a video. The ends of two intervals that touch move together, unless you hold Alt.
- **Add** without replacing anything. Measure a time, then press **A**. Neighbors cut off what they cover, so a rough drag fills a gap exactly. The new interval gets the label that you gave last.
- **Label.** Select an interval and choose its label under **Selected** in the inspector, or type a new one.
- **Begin again** from other intervals of the session, such as the result of a detector, or from a [threshold](traces.md#thresholds), with **Replace with** in the inspector. This replaces all that are there. It is one edit, so Cmd Z brings them back.
- **Delete** takes out the selected interval.
- **Undo** with Cmd Z, up to 100 edits in a row.
- **Save** with Cmd S. This writes an `.npz` file for `pynapple.load_file`, first a new one in the current folder and then the same one again. It never touches the file that the data came from, and if it fails the last saved file stays as it was. One call of `viewer.save("states", path)` chooses another file for the key. A window with unsaved edits asks before it closes. `viewer.close()` does not.

## Choose the labels

```python
viz.Intervals(nap.IntervalSet([], []), labels=["Wake", "NREM", "REM"])
```

To choose the labels and their numbers, also those that no interval has yet, give them in order. This works without any intervals to begin with, as here.

## From Python

| Call | Effect |
|---|---|
| `viewer.editing = "states"` | Begin to edit. `None` ends it. |
| `viewer.add_interval("states", 10.5, 12, "Wake")` | Add an interval. |
| `viewer.paint_interval("states", 10.5, 12, "Wake")` | Give that time one label, whatever was there. |
| `viewer.clear_intervals("states", 10.5, 12)` | Leave nothing there. |
| `viewer.take_intervals("states", "found")` | Replace all of them by a copy of others, or of what the threshold of a trace finds. |
| `viewer.move_interval("states", 0, stop=2.5)` | Give the first one another end. |
| `viewer.label_interval("states", 0, "REM")` | Label it. |
| `viewer.remove_interval("states", 0)` | Take it out. |
| `viewer.undo()`, `viewer.redo()` | Take back an edit, or make it again. |
| `viewer.data("states")` | The `IntervalSet` as it is now. |
| `viewer.save("states", "states.npz")` | Save it. |
| `viewer.unsaved` | The names of the intervals with edits that no file has. |
