# Examples

After [setup](../README.md#run-locally), run any script from the repository root with `uv run examples/<script>.py`. The [docs](../docs/examples.md) have a picture of each and things to try.

| Script | Shows | Data |
|---|---|---|
| [quickstart.py](quickstart.py) | Every data type on one timeline | Synthetic |
| [frames.py](frames.py) | Every way to draw a `TsdFrame`, and which one it opens as | Synthetic |
| [linked_probe.py](linked_probe.py) | LFP and units that follow the contacts of a probe | Synthetic |
| [flight.py](flight.py) | A flight in 3D and the places where units fire | Synthetic |
| [embed.py](embed.py) | A small figure without controls in a NiceGUI page that has its own. Run it with `uv run --with nicegui examples/embed.py` | Synthetic |
| [head_direction.py](head_direction.py) | Where a mouse faces, decoded from its spikes awake and in REM sleep | 26 MB |
| [ring.py](ring.py) | The ring that the activity of head-direction cells runs around, awake and in REM sleep | That of `head_direction.py` |
| [grid_cells.py](grid_cells.py) | Where grid cells fire in an arena, and which tell most about the place | 16 MB |
| [ripples.py](ripples.py) | Sharp-wave ripples of a sleeping rat and the cells that take part | 75 MB |
| [sleep_scoring.py](sleep_scoring.py) | Sleep states to correct by hand beside a spectrogram | That of `ripples.py` |
| [theta.py](theta.py) | The theta rhythm of the same rat on a track and the phases of its interneurons | That of `ripples.py` |
| [pose_video.py](pose_video.py) | A movie of a mouse with the body parts that DeepLabCut tracked | 2.4 MB |

[recordings.py](recordings.py) gets a recording once, checks it against [sources.json](sources.json) and keeps it in `data`, where Git ignores it. Each script credits its data and the tutorial or paper it follows.
