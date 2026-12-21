# Scientific visualization examples

Run `uv sync --locked` once from the repository root, then run any script below. Each generates its data locally. The examples use the public `viz` API and need no recordings.

Drag a time plot to pan, scroll to zoom, hold **Shift** to inspect a sample and press **R** to reset the view. The [viewer guide](../docs/viewer.md#controls) covers the rest of the controls.

## Linked probe

```sh
uv run --locked examples/linked_probe.py
```

[A traveling burst](linked_probe.py) reaches four shanks in sequence. The synthetic frame has 384 channels in shuffled file order. The raster has 96 units. Both are sorted by shank and depth, with the same color for each shank.

Start with the selector open. Hover the left contact on shank 0 at 240 µm to highlight its trace and unit. Choose **Row step → 4** to double the number of traces while keeping the same 64 units. Alt-click **S2** to isolate that shank. Uncheck **Units**, then click **All** to compare the isolated raster with LFP across the probe. Check **Units** again to restore the link.

![The selector highlights one contact on the four-shank map, in the LFP traces and in the raster.](../docs/images/linked-probe.png)

See [shared probes](../docs/viewer.md#shared-probes) for the metadata and API. The earlier [standalone selector](probe_selector.py) remains a separate ImGui experiment.

## Seismic array

```sh
uv run --locked examples/seismic_array.py
```

[The simulation](seismic_array.py) sends a pulse down a 6 km line of 61 receivers. The pulse reaches the far end at 4 s and returns with reversed polarity. The heatmap shows every station. The traces show every fifteenth station from the same frame.

Follow the first diagonal through the gap at 2–3 s. Three receivers went offline, including **S30** in the middle trace. Hold **Shift** over **S15** to compare its arrivals near 1.75 s and 6.25 s. Open **Columns** on the lower plot to choose other stations.

![A red and blue wave crosses the array and reflects. Missing samples leave matching gaps in the heatmap and the middle trace.](../docs/images/seismic-array.png)

## Crossing tones

```sh
uv run --locked examples/spectrogram.py
```

[The spectrogram](spectrogram.py) uses overlapping 256-sample Hann windows on a 1,024 Hz signal. Each spectrum sits at the center of its window. Brightness shows amplitude in decibels relative to a unit-amplitude tone. The short blank margins are where a full window would extend past the signal.

At 2 s, hold **Shift** over the bright ridges near 160 Hz and 340 Hz. Follow them to the crossing at 260 Hz and 4 s. Zoom in on the waveform until individual cycles appear. Both plots keep the same time window.

![Two frequency sweeps cross at the cursor above their combined waveform.](../docs/images/spectrogram.png)

## Lorenz trajectory

```sh
uv run --locked examples/lorenz.py
```

[The model](lorenz.py) maps one simulation time unit to one viewer second. The two projections show the last three seconds against the full trajectory. The amber dots mark the same sample. Below, each coordinate has its own vertical scale and blue bands mark the intervals where **x > 0**.

Press **L** at the opening position, then **Space** to replay one visit to the right lobe. Zoom into one projection and watch the other keep its camera. Press **R** to reset time and refit both projections. Use **+** to show the **x > 0** intervals.

![Two views of the Lorenz attractor with highlighted paths and three time traces shaded where x is positive.](../docs/images/lorenz.png)

## Photon detectors

```sh
uv run --locked examples/detectors.py
```

[The detector model](detectors.py) simulates counts around a ring as a light beam rotates and reverses. The raster sorts 36 detectors by azimuth and colors them around a full 360° cycle. The lower panel compares measured counts per second in 100 ms bins with the expected rate sampled every 10 ms.

Choose **Sort by → Original order** on **Detectors** to see how the wiring obscures the sweep. Sort by **azimuth** again. Point at **Measured** and press **N** to jump to the reverse sweep. Over the raster, **N** follows individual events on the pointed row.

![Colored event rows follow the beam in opposite directions above measured and expected rates on green and orange interval bands.](../docs/images/detectors.png)

## Sleep and behavior

```sh
uv run --locked examples/sleep_behavior.py
```

[The session](sleep_behavior.py) contains two synthetic `IntervalSet` objects and no video. Over ten minutes, the upper panel shows 13 sleep stages and the lower panel shows 18 behavior bouts. Zoom in around 201 s to find a gap in behavior scoring from 195 to 207 s while the animal is awake.

At the opening cursor (300 s), the animal is in REM and resting in the nest. Point at **Sleep** and press **N** to reach NREM at 318 s. Move the pointer to **Behavior** and press **N** again. Rest continues until exploration starts at 362 s.

**Sleep** shows every stage in one row. **Behavior** has one row per action. Hold **Shift** over the NREM epoch at 432 s to shade the same 79 seconds across both panels.

![The NREM epoch from 425 to 504 seconds is shaded across Sleep and all four Behavior rows.](../docs/images/sleep-behavior.png)

Right-click the **Rest** bout at 300 s and choose **Fit interval** to see all 98 seconds. Press **R** to restore the ten-minute window. Click **Behavior** and try **View → Single row**, then **Color by → Field → location**. The [interval controls](../docs/viewer.md#interval-categories) let you keep the action labels and filter by action while coloring by location.
