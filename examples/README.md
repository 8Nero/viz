# Synthetic examples

After [setup](../README.md#run-locally), run any script from the repository root with `uv run examples/<script>.py`. Each generates its own data.

| Script | Try it | Preview and API |
|---|---|---|
| [quickstart.py](quickstart.py) | Press **L**, then **Space** to loop one side of the path. The units fire in turn as the dot moves, and the signals grow with speed. Click a unit to see its spikes on the path, and the name **units** to change the colors. | [Controls](../docs/viewer.md#controls) |
| [linked_probe.py](linked_probe.py) | Point at the left contact on shank 0 at 240 µm to light its trace and unit. Drag a box on the probe to keep other contacts, and double-click to bring all back. Click the name **Probe A** and choose **Every → 4** to double the traces while keeping all 64 units. | [Shared probes](../docs/viewer.md#shared-probes) |
