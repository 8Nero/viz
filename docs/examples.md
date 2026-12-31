# Examples

Each example is a script. Run it from the root of a [local copy](https://github.com/8Nero/viz/blob/main/README.md#run-locally).

```sh
uv run examples/quickstart.py
```

The first five make their own data. The others open published recordings, which arrive on the first run, are checked and stay in `examples/data`. Those from the [DANDI Archive](https://dandiarchive.org) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Every data type

<picture>
  <source media="(prefers-color-scheme: light)" srcset="images/viewer-light.png">
  <img src="images/viewer-dark.png" alt="A figure-eight path above a speed trace with colored bands, six stacked signals, spikes of twelve units and single events, all at one cursor">
</picture>

[quickstart.py](https://github.com/8Nero/viz/blob/main/examples/quickstart.py) follows a figure-eight path. The speed, six signals, twelve units, events and intervals all depend on it.

- Press **L**, then **Space** to loop one side of the path. The units fire in turn as the dot moves, and the signals grow with speed.
- Click a unit to see its spikes on the path, and the name **units** to change the colors.

## Every kind of TsdFrame

![Eight views of an animal that walks around a loop: LFP traces and the same channels as an image, a spectrogram on a scale, tracking with gaps, areas of three states, the decoded place on a scale, 16 sections in rows, and the path](images/example-frames.png)

[frames.py](https://github.com/8Nero/viz/blob/main/examples/frames.py) draws eight frames of one session. An animal walks around a loop, and the columns of each frame decide [how it opens](viewer.md#the-looks-of-a-tsdframe).

- Click the name **decoded** and go through **Traces**, **Image**, **Areas** and **Path**. The inspectors of **states** and **sections** offer the same four, because their columns add up to one as well.
- Click the name **tracking** and choose **Scale → Shared**. The likelihood becomes a flat line beside centimeters.
- Point at a view to see its names and values, and press **Shift G** to keep those of all views.

## A shared probe

![A probe with four shanks beside the LFP traces and the raster, each shank in its own shade of blue. The contact of the selected unit is white.](images/linked-probe.png)

[linked_probe.py](https://github.com/8Nero/viz/blob/main/examples/linked_probe.py) links the LFP of 384 channels and the units to the contacts of one [probe](viewer.md#shared-probes).

- Point at the left contact on shank 0 at 240 µm to light its trace and unit.
- Drag a box on the probe to keep other contacts, and double-click to bring all back.
- Click **LFP** beside the name of the probe and take **Units** to see which contacts have one.
- Click the name **Probe A** and choose **Every → 4** to double the traces while keeping all 64 units.

## A flight in 3D

![A flight in a box, colored by its speed, with a gray shadow on the floor and the spikes of the selected unit on the path, beside the speed and the raster of 16 units](images/path-3d.png)

[flight.py](https://github.com/8Nero/viz/blob/main/examples/flight.py) flies a figure eight through a room. Each of its 16 units fires around one place, and the [path](viewer.md#a-path-in-3d) has three columns.

- Drag the path to turn it, and scroll for a closer look at what is under the pointer.
- Click **z** beside the box to look from above, and again to turn back.
- Click a unit to see where in the room it fires, and turn again to tell how high.
- Click the name **flight** and choose **Z → None** for the flat path.

## Inside a web page

![A web page with a threshold slider, a small dark figure of an LFP, a score and the detected bursts, a play button and the time below it, and a table of bursts with the selected row ticked](images/example-embed.png)

[embed.py](https://github.com/8Nero/viz/blob/main/examples/embed.py) is a [NiceGUI](https://nicegui.io) page that looks for bursts of 150 Hz in an LFP. The figure in it has [no controls](viewer.md#embed-a-figure), because the page brings the slider, the buttons and the table.

```sh
uv run --with nicegui examples/embed.py
```

- Click a row to go to its burst, and **All** to see the whole minute again.
- Click a band in the figure. The table ticks its row.
- Drag the threshold. The bands and the table follow, and the figure keeps its place, even while it plays.
- Scroll and drag in the figure while it plays. The time below it follows.

## Head direction

![Spikes of 20 units, each at the height of the direction it prefers, above the decoded heading as an image with the measured heading as a line on top](images/example-head-direction.png)

[head_direction.py](https://github.com/8Nero/viz/blob/main/examples/head_direction.py) learns how 20 cells fire for each heading of a mouse that explores for 16 minutes. From their spikes alone it decodes the next 16 minutes, with a median error of 10°, and REM sleep.

- Press **/**, type `13320` and press **Enter** to go to REM sleep. The mouse lies still, but its cells go on as if it turned its head, and so does the decoded heading.

Data: Mouse32-140822 of [Peyrache et al. 2015](https://doi.org/10.1038/nn.3968) from [DANDI 000056](https://doi.org/10.48324/dandi.000056/0.261106.1949), 26 MB. After the tutorial [Analysing head-direction cells](https://pynapple.org/examples/tutorial_HD_dataset.html).

## A ring of activity

![A path around a closed ring in a box, in the colors of the heading, with a gray cloud of the whole exploration behind it and a gray shadow on the floor. Beside it the heading in the same colors, the spikes of 20 units sorted by the direction they prefer, and the sleep state.](images/example-ring.png)

[ring.py](https://github.com/8Nero/viz/blob/main/examples/ring.py) follows the rates of 49 units in the same mouse, 23 of them head-direction cells by the test of the lab, along their first three principal components, which hold 67 % of the variance. As the mouse turns, the [path](viewer.md#a-path-in-3d) goes around one closed ring. The components know nothing of the heading. Yet once the first half of the exploration tells which heading belongs to which place on the ring, the place tells the heading in the second half, with a median error of 9°.

- Click **PC3** beside the box to look along it. On PC1 and PC2 alone the ring crosses itself, so one spot stands for two headings 110° apart. Click it again to see them come apart.
- Click unit **7** to see the part of the ring where it fires.
- Press **/**, type `7475` and press **Enter** to go to REM sleep. The mouse lies still and the path keeps one color, but the activity goes on around the whole ring, and the unit fires at the same part of it. By the distance that holds 95 % of the exploration, 77 % of all REM sleep is on the ring and 68 % of the other time awake, against 40 % of REM sleep when each unit is shifted in time by itself.

Data: the same recording. After [Chaudhuri et al. 2019](https://doi.org/10.1038/s41593-019-0460-x).

## Grid cells

![The path of a rat in a square arena with the spikes of one unit on it in separate clusters, beside the raster of six units](images/example-grid-cells.png)

[grid_cells.py](https://github.com/8Nero/viz/blob/main/examples/grid_cells.py) ranks six units by how much a spike tells about the place. Few spikes in many squares look informative by chance alone, so only the bits above the mean of 100 shifted copies count.

- Click a unit to see where it fires. The fields of unit 3, at the top, lie clearly apart. Those of unit 0, at the bottom, run into each other.
- Scroll over the raster to zoom in. The path then has just the spikes of the shorter window.

Data: 10884-03080402 of [Sargolini et al. 2006](https://doi.org/10.1126/science.1125572) from [DANDI 000582](https://doi.org/10.48324/dandi.000582/0.251111.2151), 16 MB. After the tutorials [Streaming data from DANDI](https://pynapple.org/examples/tutorial_pynapple_dandi.html) and [Null distributions to test spatial firing](https://pynapple.org/examples/tutorial_null_distributions.html).

## Ripples

![Three ripples in the LFP and in its ripple band, whose envelope lies on top. Many units below fire during each of them. The first one is selected.](images/example-ripples.png)

[ripples.py](https://github.com/8Nero/viz/blob/main/examples/ripples.py) finds 72 ripples in the CA1 of a rat during six minutes of NREM sleep. The interneurons are above the pyramidal cells, which fire six times as much in ripples as between them.

- Click a ripple in its row. **→** goes to the next one.

Data: 14 minutes of Achilles_10252013 of [Grosmark & Buzsáki 2016](https://doi.org/10.1126/science.aad1935) from [DANDI 000044](https://doi.org/10.48324/dandi.000044/0.261106.0236), 75 MB of 9.75 GB. After the tutorial [Detecting sharp-wave ripples](https://pynapple.org/examples/tutorial_ripple_detection.html).

## Sleep scoring

![A spectrogram, the ratio of theta to slow waves and the LFP above a row of sleep states. A stretch of REM sleep is selected, and the inspector lists the states with the numbers 1 to 5.](images/example-sleep-scoring.png)

[sleep_scoring.py](https://github.com/8Nero/viz/blob/main/examples/sleep_scoring.py) opens the sleep states of the same rat for [correction by hand](viewer.md#edit-intervals), as after a scoring algorithm. The spectrogram shows each frequency relative to its median. Theta stands out in REM sleep and slow waves in NREM sleep.

- Hold Shift and drag over the rise of theta before the REM sleep at 17733 s, then press **5**. **Cmd Z** takes it back.
- Drag the border between two states.
- Press **Cmd S**. The new `states.npz` opens with `pynapple.load_file`.

Data: the same 14 minutes, with the states of the original file.

## Theta

![One run on a track. From top to bottom a spectrogram with a bright band near 9 Hz, the LFP with its theta rhythm on top, the phase of theta, the spikes of 17 interneurons in the colors of the phase, and the position.](images/example-theta.png)

[theta.py](https://github.com/8Nero/viz/blob/main/examples/theta.py) opens a run along a track, minutes after those ripples. The interneurons are sorted by the phase of theta at which they fire, in the colors of the phase above them.

- Click the lap and press **L**, then **Space** to loop the run. **[** slows it down.
- Click a unit to read the phase that it prefers. The peaks of theta are at 0 and its troughs at π.

Data: the same 14 minutes. After the tutorials [Wavelet transform](https://pynapple.org/examples/tutorial_wavelet_decomposition.html) and [Spikes-phase coupling](https://pynapple.org/examples/tutorial_phase_preferences.html).

## A tracked mouse

![A movie of a mouse with points on its snout, ears and tail base, above the path of the snout and beside the coordinates of all points](images/example-pose-video.png)

[pose_video.py](https://github.com/8Nero/viz/blob/main/examples/pose_video.py) puts the [body parts](viewer.md#video-pose-overlays) that DeepLabCut tracked on the movie, and leaves out points less likely than 0.6.

- Click the movie. **←** and **→** step through its frames.

Data: the open-field movie of [Mathis et al. 2018](https://doi.org/10.1038/s41593-018-0209-y) with its tracking, 2.4 MB. After the [pynaviz example](https://pynapple-org.github.io/pynaviz/examples.html).
