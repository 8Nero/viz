# Use cases

Each of these scripts asks a question of a published recording. Run one from the root of a [local copy](start.md#try-an-example).

```sh
uv run examples/recordings/head_direction.py
```

The recording arrives on the first run, is checked and stays in `examples/data`. Those from the [DANDI Archive](https://dandiarchive.org) and the [International Brain Laboratory](https://www.internationalbrainlab.com) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Head direction

*Where does a mouse face, asleep and awake?*

![Spikes of 20 units, each at the height of the direction it prefers, above the decoded heading as an image with the measured heading as a line on top](images/example-head-direction.png)

[head_direction.py](https://github.com/8Nero/viz/blob/main/examples/recordings/head_direction.py) learns how 20 cells fire for each heading of a mouse that explores for 16 minutes. From their spikes alone it decodes the next 16 minutes, with a median error of 10°, and REM sleep.

<details markdown>
<summary>head_direction.py</summary>

```python
--8<-- "examples/recordings/head_direction.py"
```

</details>

**Try**

- Press **/**, type `13320` and press **Enter** to go to REM sleep. The mouse lies still, so the measured line is flat. But its cells go on as if it turned its head, and so does the decoded heading.

**Data.** Mouse32-140822 of [Peyrache et al. 2015](https://doi.org/10.1038/nn.3968) from [DANDI 000056](https://doi.org/10.48324/dandi.000056/0.261106.1949), 26 MB. After the tutorial [Analysing head-direction cells](https://pynapple.org/examples/tutorial_HD_dataset.html).

## A ring of activity

*Do head-direction cells move along a ring?*

![A path around a closed ring in a box, in the colors of the heading, with a gray cloud of the whole exploration behind it and a gray shadow on the floor. Beside it the heading in the same colors, the spikes of 20 units sorted by the direction they prefer, and the sleep state.](images/example-ring.png)

[ring.py](https://github.com/8Nero/viz/blob/main/examples/recordings/ring.py) follows the rates of 49 units in the same mouse, 23 of them head-direction cells by the test of the lab, along their first three principal components, which hold 67 % of the variance. As the mouse turns, the [path](paths.md#a-path-in-3d) goes around one closed ring. The components know nothing of the heading. Yet once the first half of the exploration tells which heading belongs to which place on the ring, the place tells the heading in the second half, with a median error of 9°.

<details markdown>
<summary>ring.py</summary>

```python
--8<-- "examples/recordings/ring.py"
```

</details>

**Try**

- Click **PC3** beside the box to look along it. On PC1 and PC2 alone the ring crosses itself, so one spot stands for two headings 110° apart. Click it again to see them come apart.
- Click unit **7** to see the part of the ring where it fires.
- Press **/**, type `7475` and press **Enter** to go to REM sleep. The mouse lies still and the path keeps one color, but the activity goes on around the whole ring, and the unit fires at the same part of it. By the distance that holds 95 % of the exploration, 77 % of all REM sleep is on the ring and 68 % of the other time awake, against 40 % of REM sleep when each unit is shifted in time by itself.

**Data.** That of [Head direction](#head-direction). After [Chaudhuri et al. 2019](https://doi.org/10.1038/s41593-019-0460-x).

## Grid cells

*Where do grid cells fire?*

![The path of a rat in a square arena with the spikes of one unit on it in separate clusters, beside the raster of six units](images/example-grid-cells.png)

[grid_cells.py](https://github.com/8Nero/viz/blob/main/examples/recordings/grid_cells.py) ranks six units by how much a spike tells about the place. Few spikes in many squares look informative by chance alone, so only the bits above the mean of 100 shifted copies count.

<details markdown>
<summary>grid_cells.py</summary>

```python
--8<-- "examples/recordings/grid_cells.py"
```

</details>

**Try**

- Click a unit to see where it fires. The fields of unit 3, at the top, lie clearly apart. Those of unit 0, at the bottom, run into each other.
- Scroll over the raster to zoom in. The path then has just the spikes of the shorter window.

**Data.** 10884-03080402 of [Sargolini et al. 2006](https://doi.org/10.1126/science.1125572) from [DANDI 000582](https://doi.org/10.48324/dandi.000582/0.251111.2151), 16 MB. After the tutorials [Streaming data from DANDI](https://pynapple.org/examples/tutorial_pynapple_dandi.html) and [Null distributions to test spatial firing](https://pynapple.org/examples/tutorial_null_distributions.html).

## Ripples

*Which cells take part in ripples?*

![Three ripples in the LFP and in its ripple band, whose envelope lies on top. Many units below fire during each of them. The first one is selected.](images/example-ripples.png)

[ripples.py](https://github.com/8Nero/viz/blob/main/examples/recordings/ripples.py) finds 72 ripples in the CA1 of a rat during six minutes of NREM sleep. The interneurons are above the pyramidal cells, which fire six times as much in ripples as between them.

<details markdown>
<summary>ripples.py</summary>

```python
--8<-- "examples/recordings/ripples.py"
```

</details>

**Try**

- Click a ripple in its row. **→** goes to the next one.

**Data.** 14 minutes of Achilles_10252013 of [Grosmark & Buzsáki 2016](https://doi.org/10.1126/science.aad1935) from [DANDI 000044](https://doi.org/10.48324/dandi.000044/0.261106.0236), 75 MB of 9.75 GB. After the tutorial [Detecting sharp-wave ripples](https://pynapple.org/examples/tutorial_ripple_detection.html).

## Sleep scoring

*Are these sleep states right?*

![A spectrogram, the ratio of theta to slow waves and the LFP above a row of sleep states. A stretch of REM sleep is selected, and the inspector lists the states with the numbers 1 to 5.](images/example-sleep-scoring.png)

[sleep_scoring.py](https://github.com/8Nero/viz/blob/main/examples/recordings/sleep_scoring.py) opens the sleep states of the rat with the [ripples](#ripples), with the LFP from CA1 of its left hippocampus, for [correction by hand](editing.md), as after a scoring algorithm. The spectrogram shows each frequency relative to its median. Theta stands out in REM sleep and slow waves in NREM sleep.

<details markdown>
<summary>sleep_scoring.py</summary>

```python
--8<-- "examples/recordings/sleep_scoring.py"
```

</details>

**Try**

- Hold Shift and drag over the rise of theta before the REM sleep at 17733 s, then press **5**. **Cmd Z** takes it back.
- Drag the border between two states.
- Press **Cmd S**. The new `states.npz` opens with `pynapple.load_file`.

**Data.** The 14 minutes of [Ripples](#ripples), with the states of the original file.

## Theta

*At which phase of theta do interneurons fire?*

![One run on a track. From top to bottom a spectrogram with a bright band near 9 Hz, the LFP with its theta rhythm on top, the phase of theta, the spikes of 17 interneurons in the colors of the phase, and the position.](images/example-theta.png)

[theta.py](https://github.com/8Nero/viz/blob/main/examples/recordings/theta.py) opens a run along a track, minutes after those [ripples](#ripples), with the same channel in CA1. The interneurons are sorted by the phase of theta at which they fire, in the colors of the phase above them.

<details markdown>
<summary>theta.py</summary>

```python
--8<-- "examples/recordings/theta.py"
```

</details>

**Try**

- Click the lap and press **L**, then **Space** to loop the run. **[** slows it down.
- Click a unit to read the phase that it prefers. The peaks of theta are at 0 and its troughs at π.

**Data.** The 14 minutes of [Ripples](#ripples). After the tutorials [Wavelet transform](https://pynapple.org/examples/tutorial_wavelet_decomposition.html) and [Spikes-phase coupling](https://pynapple.org/examples/tutorial_phase_preferences.html).

## A tracked mouse

*Did the tracking find the mouse?*

![A movie of a mouse with points on its snout, ears and tail base, above the path of the snout and beside the coordinates of all points](images/example-pose-video.png)

[pose_video.py](https://github.com/8Nero/viz/blob/main/examples/recordings/pose_video.py) puts the [body parts](video.md#body-parts) that DeepLabCut tracked on the movie, and leaves out points less likely than 0.6.

<details markdown>
<summary>pose_video.py</summary>

```python
--8<-- "examples/recordings/pose_video.py"
```

</details>

**Try**

- Click the movie. **←** and **→** step through its frames.

**Data.** The open-field movie of [Mathis et al. 2018](https://doi.org/10.1038/s41593-018-0209-y) with its tracking, 2.4 MB. The movie is from the [DeepLabCut repository](https://github.com/DeepLabCut/DeepLabCut) (LGPL 3.0) and the tracking from that of [pynaviz](https://github.com/pynapple-org/pynaviz) (GPL 3.0). After the [pynaviz example](https://pynapple-org.github.io/pynaviz/examples.html).

## A decision task

*Can spikes tell what a mouse is doing?*

![The left side of a mouse with both paws on a wheel. Beside it the speed of the wheel and the licking, each with the same read from spikes on top, and 24 units. After two correct trials the mouse licks, and after an error between them it does not.](images/example-decision-task.png)

[decision_task.py](https://github.com/8Nero/viz/blob/main/examples/recordings/decision_task.py) follows a mouse that turns a wheel to move a stimulus to the middle of a screen, and gets a drop of water when it is right. A weighted sum of the spikes of all units learns both the turning and the licking in five and a half minutes. In the two minutes after those it still follows the licking with r = 0.88 and the speed of the wheel with r = 0.82. Which way the wheel turns shows less, with r = 0.48.

The units are the 12 that follow each of the two most. Of those for licking, 10 are in one nucleus of the thalamus, PO.

<details markdown>
<summary>decision_task.py</summary>

```python
--8<-- "examples/recordings/decision_task.py"
```

</details>

**Try**

- Click the trial **error**, press **L**, then **Space**. The mouse turns the wheel but hardly licks. **[** slows it down.
- Click the name **units**, then the head **region** to sort the units by where they are.
- The movie lasts from 355 to 376 s. Press **D** to see the whole excerpt.

**Data.** Session 001 of MFD_09 on 2023-10-19 from the [brain-wide map](https://doi.org/10.1038/s41586-025-09235-0), 130 MB of 110 GB, of which 52 MB stay on disk. After the tutorial [Trial-aligned decoding](https://pynapple.org/examples/tutorial_ibl_choice_decoding.html), which decodes the choice.

## A Neuropixels probe

*Where along the probe is the hippocampus?*

![A probe whose contacts light up around 2400 µm, beside the LFP of 16 of them, an image of theta that is strong at the same depth, and the spikes of 253 units at their depths in the colors of their areas](images/example-neuropixels.png)

[neuropixels.py](https://github.com/8Nero/viz/blob/main/examples/recordings/neuropixels.py) finds it by its theta rhythm, in one minute of the mouse from the [decision task](#a-decision-task). Each contact has the color of the strength of theta, and more than half of the maximum lies between 2180 and 2680 µm above the tip. The track of the probe in slices of the brain agrees: these contacts are in CA1 and the dentate gyrus. Cortex is above them, and the thalamus with most of the units below.

<details markdown>
<summary>neuropixels.py</summary>

```python
--8<-- "examples/recordings/neuropixels.py"
```

</details>

**Try**

- Drag a box over the bright contacts of the [probe](probes.md). The LFP and the units keep only those depths. A double-click brings the others back.
- Click **LFP** below the name of the probe and choose **units** to see how many lie at each depth.
- Click a unit to read its area and to find its contact on the probe.

**Data.** 60 s of the session in [A decision task](#a-decision-task), 50 MB of 110 GB.

## Calcium imaging

*Can you see the compass in the brain of a fly turn?*

![A microscope image of the brain of a fly with two bright patches, above the signals of 29 parts of its bridge as an image with two bright bands, and an image of how well each heading fits them with the measured heading as a line along its red band](images/example-calcium.png)

[calcium.py](https://github.com/8Nero/viz/blob/main/examples/recordings/calcium.py) plays one minute of a fly that steers what it sees, as the two-photon microscope filmed its compass neurons. They lie along the protocerebral bridge, which crosses the image from left to right. Each half of it holds all headings, so two patches are bright, and they slide along together as the fly turns. The rows of **bridge** are its parts, from the left at the top. From their signals the script learns the pattern of each heading in the two minutes around the movie. In the movie the best match has a median error of 13°, against 90° by chance.

<details markdown>
<summary>calcium.py</summary>

```python
--8<-- "examples/recordings/calcium.py"
```

</details>

**Try**

- Press **Space** to watch the patches move. The round spots that stay in place are not part of the bridge.
- Press **/**, type `107` and press **Enter** to go to a fast turn. The fly turns by half a circle in three seconds, and each patch slides across a quarter of the bridge.

**Data.** Fly 25 of [Basnak et al.](https://doi.org/10.1101/2021.12.17.473253) from [DANDI 000289](https://doi.org/10.48324/dandi.000289/0.240801.1040), 220 MB of 8.7 GB. Each picture of the movie has the brightest of six depths at every pixel, a little smoothed. The decoding is that of the tutorial [Calcium imaging](https://pynapple.org/examples/tutorial_calcium_imaging.html).

## A running rat

*Which neurons fire when a rat runs?*

![A rat in a round arena from three sides, above its path in 3D, its speed, and the spikes of 20 units that grow denser as it runs](images/example-running.png)

[running.py](https://github.com/8Nero/viz/blob/main/examples/recordings/running.py) plays three cameras around a rat with a probe that is likely in the striatum. Of 179 units, 47 fire at least twice as fast in runs as at rest, and do so in the odd runs as well as in the even ones. They are at the bottom of the raster. With the spikes shifted in time, hardly any do.

<details markdown>
<summary>running.py</summary>

```python
--8<-- "examples/recordings/running.py"
```

</details>

**Try**

- Press **Space** to play the cameras, the path and the spikes together.
- Press **/**, type `1197.5` and press **Enter** to see a gap in the speed. There the tracking jumped from one frame to the next. Such jumps look like fast runs, so the script leaves out what is close to one. The cameras tell what the rat really did.

**Data.** Rat 1 on 16 February 2026 by Kiah Hardcastle in the Ölveczky lab, from [DANDI 001771](https://dandiarchive.org/dandiset/001771), 100 MB. The movies are smaller, gray and brighter than the originals.

## Planning a reach

*Does the brain know where the hand will go?*

![Paths of the activity of a motor cortex in a box, apart by their colors, beside the curved paths of the hand in the same colors](images/example-reaching.png)

[reaching.py](https://github.com/8Nero/viz/blob/main/examples/recordings/reaching.py) draws the activity of 142 units in the motor cortex of a monkey as a [path in 3D](paths.md#a-path-in-3d) for the 0.3 s before each of 100 reaches, when the hand is still. The path of the hand that follows has the same color. The box has the three axes along which the directions differ most in every second reach. For the other reaches, which had no part in this, the activity 0.1 s before the start tells the direction with a median error of 20°, against 90° by chance.

<details markdown>
<summary>reaching.py</summary>

```python
--8<-- "examples/recordings/reaching.py"
```

</details>

**Try**

- Click **A**, **B** or **C** beside the box to look along that axis, or drag to turn it.
- Scroll over **units** to zoom in to a few reaches. Both paths keep only these, with the others in gray.

**Data.** MC_Maze_Small by Mark Churchland and Matthew Kaufman from [DANDI 000140](https://doi.org/10.48324/dandi.000140/0.220113.0408), 29 MB. After [Churchland et al. 2012](https://doi.org/10.1038/nature11129).
