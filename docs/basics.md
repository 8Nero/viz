# Basics

Each of these scripts shows one part of viz with data that it makes itself, so it opens at once and needs no download. Run one from the root of a [local copy](start.md#try-an-example).

```sh
uv run examples/basics/quickstart.py
```

## Every data type

<picture>
  <source media="(prefers-color-scheme: light)" srcset="images/viewer-light.png">
  <img src="images/viewer-dark.png" alt="A figure-eight path above a speed trace with colored bands, six stacked signals, spikes of twelve units and single events, all at one cursor">
</picture>

[quickstart.py](https://github.com/8Nero/viz/blob/main/examples/basics/quickstart.py) follows a figure-eight path. The speed, six signals, twelve units, events and intervals all depend on it.

**Try**

- Press **L**, then **Space** to loop one side of the path. The units fire in turn as the dot moves, and the signals grow with speed.
- Click a unit to see its spikes on the path, and the name **units** to change the colors.

**In the guide:** [Open a session](session.md) tells what else you can show, and [Controls](controls.md) has all keys and gestures.

## Every kind of TsdFrame

![Eight views of an animal that walks around a loop: LFP traces and the same channels as an image, a spectrogram on a scale, tracking with gaps, areas of three states, the decoded place on a scale, 16 sections in rows, and the path](images/example-frames.png)

[frames.py](https://github.com/8Nero/viz/blob/main/examples/basics/frames.py) draws eight frames of one session. An animal walks around a loop, and the columns of each frame decide [how it opens](views.md#the-looks-of-a-tsdframe).

**Try**

- Click the name **decoded** and go through **Traces**, **Image**, **Areas** and **Path**. The inspectors of **states** and **sections** offer the same four, because their columns add up to one as well.
- Click the name **tracking** and choose **Scale → Shared**. The likelihood becomes a flat line beside centimeters.
- Point at a view to see its names and values, and press **Shift G** to keep those of all views.

**In the guide:** [Views and colors](views.md) explains each look.

## A shared probe

![A probe with four shanks beside the LFP traces and the raster, each shank in its own shade of blue. The contact of the selected unit is white.](images/linked-probe.png)

[linked_probe.py](https://github.com/8Nero/viz/blob/main/examples/basics/linked_probe.py) links the LFP of 384 channels and the units to the contacts of one [probe](probes.md).

**Try**

- Point at the left contact on shank 0 at 240 µm to light its trace and unit.
- Drag a box on the probe to keep other contacts, and double-click to bring all back.
- Click **LFP** beside the name of the probe and take **units** to see which contacts have one.
- Click the name **Probe A** and choose **Every → 4** to double the traces while keeping all 64 units.

**In the guide:** [Shared probes](probes.md) explains how rows find their contacts.

## A flight in 3D

![A flight in a box, colored by its speed, with a gray shadow on the floor and the spikes of the selected unit on the path, beside the speed and the raster of 16 units](images/path-3d.png)

[flight.py](https://github.com/8Nero/viz/blob/main/examples/basics/flight.py) flies a figure eight through a room. Each of its 16 units fires around one place, and the [path](views.md#a-path-in-3d) has three columns.

**Try**

- Drag the path to turn it, and scroll for a closer look at what is under the pointer.
- Click **z** beside the box to look from above, and again to turn back.
- Click a unit to see where in the room it fires, and turn again to tell how high.
- Click the name **flight** and choose **Z → None** for the flat path.

**In the guide:** [A path in 3D](views.md#a-path-in-3d) has all that a box can do.
