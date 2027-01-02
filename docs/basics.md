# Basics

Each of these scripts shows one part of viz with data that it makes itself, so it opens at once and needs no download. Run one from the root of a [local copy](start.md#try-an-example).

```sh
uv run examples/basics/quickstart.py
```

## Every data type

<picture>
  <source media="(prefers-color-scheme: light)" srcset="images/viewer-light.png">
  <img src="images/viewer-dark.png" alt="A flight in a box colored by its speed, the decoded place and areas of three states, beside a speed trace, six channels of LFP, a spectrogram, the spikes of 16 units, events and intervals, all at one cursor">
</picture>

[quickstart.py](https://github.com/8Nero/viz/blob/main/examples/basics/quickstart.py) follows a flight in figure eights. Traces, spikes, events, intervals, a spectrogram, a decoded place and three states all depend on it.

<details markdown>
<summary>quickstart.py</summary>

```python
--8<-- "examples/basics/quickstart.py"
```

</details>

**Try**

- Click one of the **sides**, press **L**, then **Space** to loop it. The units fire in turn as the dot moves, and the LFP grows with speed.
- Click a unit to see its spikes on the path, and drag the path to turn it.
- Click the name **states** and go through **Traces**, **Image**, **Areas** and **Path**.

**In the guide:** [Open a session](session.md) tells what else you can show, and [Controls](controls.md) has all keys and gestures.

## One idea each

The scripts below are short. Each opens its window and then takes one step after the other, with the code of each step in the terminal. After the last step the window is yours. Their animations show the same steps. A copy of one needs [tour.py](https://github.com/8Nero/viz/blob/main/examples/basics/tour.py) beside it.

### Traces

![Eight channels of LFP that get sorted by depth, colored and scaled](images/traces.webp)

[traces.py](https://github.com/8Nero/viz/blob/main/examples/basics/traces.py): scale, sort and color the channels of a signal.

<details markdown>
<summary>traces.py</summary>

```python
--8<-- "examples/basics/traces.py"
```

</details>

**Try:** Click the name **lfp** for the same settings in the inspector, and press **Shift G** to keep the values in sight.

**In the guide:** [Traces and rasters](traces.md)

### Units

![A raster that gets colored by region, sorted by depth, placed on a scale of depths and filtered by rate](images/units.webp)

[units.py](https://github.com/8Nero/viz/blob/main/examples/basics/units.py): color, sort and filter units by what you know about them.

<details markdown>
<summary>units.py</summary>

```python
--8<-- "examples/basics/units.py"
```

</details>

**Try:** Click a unit, then press the arrows beside the play button to go from spike to spike.

**In the guide:** [Colors and sizes](colors.md)

### Looks of a frame

![One frame as areas, an image, traces and a path, and a noisy signal as an image of its mean and of its RMS](images/looks.webp)

[looks.py](https://github.com/8Nero/viz/blob/main/examples/basics/looks.py): draw the same columns as areas, an image, traces or a path. viz starts with the look that [suits the columns](images.md#the-looks-of-a-tsdframe).

<details markdown>
<summary>looks.py</summary>

```python
--8<-- "examples/basics/looks.py"
```

</details>

**Try:** Point at the areas to see how likely each state is.

**In the guide:** [Images and areas](images.md)

### Paths

![A figure eight from above that gets a trail, colors and a third dimension, then turns and plays](images/paths.webp)

[paths.py](https://github.com/8Nero/viz/blob/main/examples/basics/paths.py): draw columns against each other, flat or in a box, and follow the current point.

<details markdown>
<summary>paths.py</summary>

```python
--8<-- "examples/basics/paths.py"
```

</details>

**Try:** Drag the box to turn it, scroll to zoom, and click **z** beside it to look from above.

**In the guide:** [Paths](paths.md)

### Layout and layers

![Views that get stacked, overlaid, put side by side, filled with guides, maximized and shown on a light background](images/layout.webp)

[layout.py](https://github.com/8Nero/viz/blob/main/examples/basics/layout.py): arrange views, lay one on top of another and keep their values in sight.

<details markdown>
<summary>layout.py</summary>

```python
--8<-- "examples/basics/layout.py"
```

</details>

**Try:** Drag the name of a view to the edge of another one, and the border between them to resize both.

**In the guide:** [Layout and layers](layout.md)

### Playback

![The cursor and the window jump to a burst, fit it, loop over it and measure it](images/playback.webp)

[playback.py](https://github.com/8Nero/viz/blob/main/examples/basics/playback.py): move through a session and play a part of it.

<details markdown>
<summary>playback.py</summary>

```python
--8<-- "examples/basics/playback.py"
```

</details>

**Try:** Click a burst, then press **L** and **Space** to loop it.

**In the guide:** [Controls](controls.md)

### Intervals

![Trials that get labels, a row for each choice, colors for the outcome, and filters](images/intervals.webp)

[intervals.py](https://github.com/8Nero/viz/blob/main/examples/basics/intervals.py): label trials, color them by something else and show only some.

<details markdown>
<summary>intervals.py</summary>

```python
--8<-- "examples/basics/intervals.py"
```

</details>

**Try:** Click the name **trials** and choose other fields for the labels and the colors.

**In the guide:** [Intervals](intervals.md)

### Thresholds

![A threshold that moves over a speed trace while the bouts below it change with it](images/thresholds.webp)

[thresholds.py](https://github.com/8Nero/viz/blob/main/examples/basics/thresholds.py): find the times above or below a line. A detector of your own follows it and shows what it makes of them.

<details markdown>
<summary>thresholds.py</summary>

```python
--8<-- "examples/basics/thresholds.py"
```

</details>

**Try:** Drag the dashed line. The bouts follow.

**In the guide:** [Thresholds](traces.md#thresholds)

### Editing

![Sleep states that get moved, painted, added, cleared and restored](images/editing.webp)

[editing.py](https://github.com/8Nero/viz/blob/main/examples/basics/editing.py): correct intervals by hand or from code, and save them for Pynapple.

<details markdown>
<summary>editing.py</summary>

```python
--8<-- "examples/basics/editing.py"
```

</details>

**Try:** Click **states**, press **E**, then drag the border of a state.

**In the guide:** [Edit intervals](editing.md)

### Probes

![A probe with four shanks whose chosen contacts decide which LFP traces and units show](images/probe.webp)

[probe.py](https://github.com/8Nero/viz/blob/main/examples/basics/probe.py): choose the contacts of a shared probe, and 384 channels and their units follow.

<details markdown>
<summary>probe.py</summary>

```python
--8<-- "examples/basics/probe.py"
```

</details>

**Try:** Drag a box on the probe to keep other contacts, and double-click to bring all back.

**In the guide:** [Shared probes](probes.md)

### Video and pose

![A movie of a blob with a line from nose to tail that plays beside its coordinates](images/video.webp)

[video.py](https://github.com/8Nero/viz/blob/main/examples/basics/video.py): show a movie with the points that were tracked on it, at the time of the cursor.

<details markdown>
<summary>video.py</summary>

```python
--8<-- "examples/basics/video.py"
```

</details>

**Try:** Click the name **camera** for the brightness and the colors of the points.

**In the guide:** [Video and pose](video.md)

### In your own app

![Plots without controls that play, pause, move and zoom by code](images/embed.webp)

[embed.py](https://github.com/8Nero/viz/blob/main/examples/basics/embed.py): use the plots alone. Your app moves them and hears what happens in them.

<details markdown>
<summary>embed.py</summary>

```python
--8<-- "examples/basics/embed.py"
```

</details>

**Try:** Click a beat and read what your app would get in the terminal.

**In the guide:** [Python and embedding](embed.md)

### A project on disk

[project.py](https://github.com/8Nero/viz/blob/main/examples/basics/project.py) saves a small NeuroBlueprint project and opens one of its sessions by number.

<details markdown>
<summary>project.py</summary>

```python
--8<-- "examples/basics/project.py"
```

</details>

```python
data = viz.load_session("my_project", 23, 2)
viz.show(data)
```

**Try:** run the command that it prints, which does the same without Python.

**In the guide:** [NeuroBlueprint projects](project.md)
