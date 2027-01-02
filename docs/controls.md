# Controls

Each input has a view with its name at the top left. The strong line through the time plots is the cursor. A ruler below each column of time plots tells its time in yellow, and the bar at the bottom shows where the window lies in the session.

![The cursor and the window jump to a burst, fit it, loop over it and measure it](images/playback.webp)

These few do most of it:

- **Drag** moves the window, **scroll** zooms and a **click** moves the cursor.
- **Space** plays, and **←** and **→** step from spike to spike or trial to trial.
- **L** loops the interval at the cursor, and **Shift + drag** measures a time.
- **/** finds anything, and **?** lists all keys.

From Python:

```python
viewer.seek(25)           # only the cursor
viewer.jump(70)           # the cursor and the window
viewer.frame(70, 72)      # fit the window to a time
viewer.back()             # to the window before
viewer.loop = 70, 72
viewer.play(speed=0.5)
```

[playback.py](basics.md#playback) takes these steps.

## Pointer

| Gesture | Effect |
|---|---|
| Point | Read a value. The line beside the name tells the row under the pointer, its value and its unit, and the ruler tells the time and how far it is from the cursor. The other time plots tell their values at the same time, also while you point at the ruler. Without the pointer no value is shown. Gaps and missing values leave it blank. |
| Click | Move the cursor there and select what is under the pointer: a channel, unit, area, event, interval, contact or body part. The other rows step back. A click on nothing lets go. |
| Drag | Move the window. The cursor stays at its time, even out of view. Over a video or a path this moves the picture, and a [path in 3D](paths.md#a-path-in-3d) turns. |
| Scroll | Zoom around the pointer. Scroll sideways to move the window. |
| Shift + drag | Measure a time. The ruler tells its length, **L** loops it and `viewer.range` holds its start and end. Double-click it to fit the window to it, and drag either end to adjust it, from any time plot. It stays until **Esc** or the next selection. In a zoomed path in 3D this moves what its box holds. |
| Alt + scroll | Change the amplitude of traces, the range of image colors or the height of ticks. With Shift it is the width of lines or ticks. |
| Double-click | Fit the window to a measured time, or to an interval in its own row. Elsewhere it fits the view: the range of traces or colors to what is in view, which then [holds](traces.md#range), the height of ticks, or the zoom of a video or a path. A path in 3D also turns back to its usual angle. A probe brings all contacts back. Limits and a gain that you set go as well. The time stays, as all plots share it. |
| Click a name | Open or close the [inspector](inspector.md), which has every setting of that view. |
| Click the name of an axis | Look along it in a [path in 3D](paths.md#a-path-in-3d). Click it again to turn back. |
| Drag a name | [Move the view](layout.md), or put a trace on top of another view. |
| Right-click | A name offers **Inspect**, **Fit to the data**, **Fill the window**, **Hide** and [**Copy as Python**](#copy-as-python). An interval offers **Fit interval** and **Copy as Python**. |
| Drag a dashed line | Move the [threshold](traces.md#thresholds), as far as the row of its trace goes. |
| Drag a border | Resize the views on both sides. |
| Corner tools | Fill the window with the view under the pointer, or close it with **×**. A narrow view has only the **×**. |

### Snapping and samples

Within 6 pixels, a click takes the cursor exactly to an event, to a spike of the unit under the pointer, or to the start or end of the interval under the pointer. On a [path](paths.md) it goes to the time of the nearest sample.

Zoom in until the samples of a trace are 22 pixels apart, and each gets a dot. The line between them steps back, because it only tells their order. It stays as it is for `"steps"` and for a trace colored by its value. The cursor then goes from dot to dot: a click takes it to the nearest sample of the trace under the pointer, and **←**, **→** and a drag on the ruler to those of the view clicked last. After **Esc** the arrows and the ruler move freely again. Playback always does. Zooming in ends at ten samples of the fastest trace, or at 10 ms if that is longer and there are events, intervals or videos.

## The ruler and the bar

**Ruler.** Drag it to move the cursor in a window that holds still. Click the yellow time to type an exact one, then press Enter. If the cursor is out of view, its time waits at that edge with an arrow, and a click goes there.

**Bar.** From left to right it has play, buttons for **←** and **→** around what they step through, such as `unit 5`, where a click goes to the next view like **Tab**, the [session](#the-session), the length of the window, the playback speed, an arrow for the session rows and [Find](#find).

- **Session.** The box is the window. Drag it to move the window together with the cursor. A click goes to that time, or to the event or interval under the pointer. Cmd or Ctrl with scroll [zooms](#the-session) the session.
- **Window length.** Drag it, or click and type one, such as `2`, `250 ms` or `5 min`. The cursor keeps its place, as with **−** and **+**, and the [same limit](#pointer) holds. A double-click brings back the length that the figure opened with. A narrow window leaves it out.
- **Speed.** Drag it, or click and type one. A double-click plays in real time.
- **Loop.** While a loop is on, its icon turns it off.

## Keys

| Key | Action |
|---|---|
| Space | Play or pause |
| ← → | [Previous or next](#step-with-the-arrows) spike, event, interval, frame or sample |
| Shift ← → | Step a whole window |
| Cmd ← → | Previous or next start or end in the view that Tab or a click chose last: of its intervals, or of the epochs in its `time_support` |
| Tab, Shift Tab | Go to the next view or the one before |
| ↑ ↓ | Select another row of the view clicked last |
| − + | Zoom time out or in |
| [ ] | Slower or faster playback, from 0.25× to 4× |
| Home End | Start or end of the data |
| L | Loop the measured time or the selected interval, else the interval at the cursor, else the window. Again to stop |
| I | Open or close the [inspector](inspector.md) of the view that Tab or a click chose last |
| D | Show or fold the rows of the [session](#the-session) |
| F | Fill the window with the view clicked last, and back |
| G | Keep the [guides](layout.md#guides) of the view clicked last on screen, or leave them to the pointer |
| Shift G | The same for all views |
| E | Begin or end to [edit the intervals](editing.md) clicked last |
| 1 … 9 | While you edit, label the measured time or the selected interval |
| 0 | While you edit, clear the measured time or the selected interval |
| A | While you edit, add the measured time as an interval |
| Delete or Backspace | While you edit, delete the selected interval |
| Cmd Z, Shift Cmd Z | Take back the last edit, or make it again |
| Cmd S | [Save](editing.md) the intervals under edit, or those clicked last |
| R | [Reset](#reset) the window and all views |
| Backspace | [Go back](#go-back) to the view before the last jump |
| Cmd C | [Copy the selection as Python](#copy-as-python) |
| / or Cmd K | [Find](#find) anything |
| ? | See all keys and what the pointer does |
| Esc | [Close or let go](#close-or-let-go), one thing at a time |

Ctrl works like Cmd. Letters and signs follow what your keyboard types, whatever its layout. Hold an arrow, `+` or `-` to repeat it. In an open menu or list the arrows and Enter move and choose.

### Step with the arrows

**←** and **→** step through the view of the selection, else through the one clicked last. Before the first click that is the first time plot.

- **Where they go.** To the spikes of a selected unit, to events, to the starts of intervals, to video frames or to the [samples](#pointer) of a trace that is close enough to show them, if the next one is within a quarter window.
- **Otherwise** they move the cursor and the window by a quarter window. This is so for a trace from further away, a path, a measured time or a raster without a selected unit.
- **The selection** goes along, and so does a loop around a selected interval.
- **Tab** goes around all views as they lie on screen, and then to events and intervals that are hidden but still drawn over other views or in the bar. The keys, an open inspector and a view that fills the window follow. A group begins with the unit that was selected there last, else with its top one. The name of the view is bright and its timestamps take the bar.
- **Esc** gives the arrows back to time, until the next click or Tab.

### Reset

**R** is the same as `viewer.reset()`.

- **Time.** The cursor stays. The window is the one that the figure opened with, or as long a one around the cursor if that lies elsewhere. The loop ends.
- **Views.** Traces and images take the range of the whole session again, and videos and paths do what they do on a double-click. The contacts of a probe stay.
- **Timeline.** It shows the whole session again.

**Backspace** then brings back the window and the loop, but not the ranges.

### Go back

**Backspace** pauses and brings back the cursor, the window and the loop from before the last jump, up to 50 times in a row. Ranges and gains stay as they are. Jumps are Home, End, Cmd ← →, a reset, a typed time, a framed interval or measured time, a move in the session, and a time, event or interval chosen in [Find](#find) or the inspector. Steps with the arrows and clicks in a plot are not.

### Close or let go

Each **Esc** ends the first of these that there is: a list or menu, a drag, the selection or the measured time, the edit of intervals, a view that fills the window, the inspector, the view that the arrows step through and the session rows. Letting go of a selection also gives the arrows back to time.

## Playback

- **Window.** The window holds still until the cursor gets to its usual place. This is where you last put it, kept between 20 and 80% of the width. Then the window moves along until the end of the data.
- **Loop.** At the end of the loop, playback goes back to its start. The window holds still if all of the loop is in view, and else goes back with the cursor. **←** and **→** take a loop around the selected interval along.
- **Past the loop.** If you go past its end in any other way, the loop stays set, and playback runs on to the end of the data. From there **Space** starts over at the loop, or at the start of the data without one.

## The session

Press **D** or click the arrow in the bar. Each input has a row with its own timestamps from start to end: samples, frames and events one by one, and intervals in their colors. Where events crowd, height is how many. Where samples or frames crowd, height is their rate on a log scale from 1 Hz to 10 kHz, so a slow signal has a thinner bar than a fast one. The time between epochs stays empty, and a thin line joins the single marks of one. A [probe](probes.md) has no times, so its row stays empty. The rows take at most half of the window, and the rest scrolls.

![The session open below the plots, with one row for each of six inputs. The pointer reads an interval.](images/session.png)

- **Highlight.** The bright row is that of the view that the keys act on.
- **Point** at a row to read how much the input holds, such as **12 units**, and the nearest event or interval, the firing rate of a group or the sampling rate of a signal, beside the time below the rows. A click goes there and selects it, so **←** and **→** carry on from it, even without a view. In an open row without one there, it lets go of what is selected in another input. A drag moves the cursor.
- **Zoom.** Hold Cmd or Ctrl and scroll over the rows or the bar to see a part of the session around the pointer, and scroll sideways to move along. The window of the plots stays as it is. A thin line at the upper edge tells which part of the session is on show. You can zoom in until single timestamps stand apart, also far into the window. When the window leaves that part, the timeline brings it back into the middle. A part shorter than two windows follows the cursor instead. It holds still while you drag or if you look elsewhere during playback. Double-click or press **R** for the whole session.
- **Eye.** Hide a view or bring it back. A click on the name of a hidden one shows it, too.
- **Drag a name** to give the view a [place](layout.md).
- **Folded.** The bar shows the timestamps of one input: that of the view that Tab or a click chose last, also a click in the open rows. At first this is the first `IntervalSet`, else the first events, else the first samples. **L** prefers an interval of the set in the bar to one of the others.

The spike times of a group in a file are read once in the background, after the first window. If that fails, the row tells why. Click it to try again.

## Find

**/** opens one list over the plots. With nothing typed it begins with what you can do with the interval and the view clicked last, then has every input. The last line, or **?** in the plots, leads to all keys and what the pointer does. Type to search, then take a line with Enter or a click. **Esc** or a click beside the list closes it.

- **A name** finds a view, also a hidden one, and opens it with its inspector.
- **A label** finds units, columns, contacts, body parts and intervals, such as `units 12`, `ca1` or `laps left`. Taking one selects it, shows it again if it was left out and goes to the start of an interval. Intervals that a label or a length hides are not searched, so bring those back in the inspector first. The list has 40 rows at most and tells how many more there are.
- **A number** goes to that time in seconds. It also finds rows by their name, but no label such as `CA1`. After a word it finds a label with both, such as `layer 5`.
- **An action** without a key: the [dark](images/viewer-dark.png) and [light](images/viewer-light.png) themes, the kept contacts and the orientation of a probe, and the resets of the layout and of sizes, ranges and colors.

## Copy as Python

**Cmd C** copies the selected data, such as `session["units"][12]`, `session["lfp"].loc[40]`, `session["laps"][3]` or `nap.IntervalSet(3.2, 4.1)` for a measured time. With nothing selected it is the `viewer.seek` that goes to the cursor. **Copy as Python** in the menu of a name copies what is selected there, or else the whole input.

**Copy the layout and look as Python** in [Find](#find) writes one call for each thing that differs from what `viz.show(session)` does by itself. Run it on a viewer of the same session, units and probes to get the same picture. `viewer.code()` returns this text, and `viewer.code(selection=True)` returns what **Cmd C** copies.

[Settings beside the data](session.md#settings-beside-the-data) belong to the session, so the code has only what was changed since, and the data of such an input is `session["units"].data`.

The code leaves out the time, the pan and zoom of pictures and the settings of looks that are not on show. It keeps the angle of a path in 3D. A comment stands for what no call can say, such as which of two columns with the same label is hidden. The clipboard works in a desktop window. A notebook cannot reach it, so print `viewer.code()` there.

## When something cannot be read

- **Errors.** If an input cannot be read, its own view tells why. Where it lies on top of another view, that one tells only the name of the input and the kind of error. If its own view is hidden, bring it back from the [session rows](#the-session) to read the reason. Everything else goes on, including playback.
- **Reading again.** The next seek or pause tries the input again, and so does playback after a second or more. The message stays until a read works. A movie that is damaged or has the wrong number of frames is not opened again, so correct it and open a new viewer.
- **Errors while drawing** appear at the top of the window until the next seek, and can pause playback.
