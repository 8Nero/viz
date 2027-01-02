# Examples

After [setup](../docs/start.md), run any script from the repository root with `uv run examples/<folder>/<script>.py`. The [docs](../docs/examples.md) have a picture of each and things to try.

## Basics

These make their own data.

| Script | Shows |
|---|---|
| [quickstart.py](basics/quickstart.py) | Every data type on one timeline |
| [frames.py](basics/frames.py) | Every way to draw a `TsdFrame`, and which one it opens as |
| [linked_probe.py](basics/linked_probe.py) | LFP and units that follow the contacts of a probe |
| [flight.py](basics/flight.py) | A flight in 3D and the places where units fire |

## Recordings

These open published recordings.

| Script | Shows | Data |
|---|---|---|
| [head_direction.py](recordings/head_direction.py) | Where a mouse faces, decoded from its spikes awake and in REM sleep | 26 MB |
| [ring.py](recordings/ring.py) | The ring that the activity of head-direction cells runs around, awake and in REM sleep | That of `head_direction.py` |
| [grid_cells.py](recordings/grid_cells.py) | Where grid cells fire in an arena, and which tell most about the place | 16 MB |
| [ripples.py](recordings/ripples.py) | Sharp-wave ripples of a sleeping rat and the cells that take part | 75 MB |
| [sleep_scoring.py](recordings/sleep_scoring.py) | Sleep states to correct by hand beside a spectrogram | That of `ripples.py` |
| [theta.py](recordings/theta.py) | The theta rhythm of the same rat on a track and the phases of its interneurons | That of `ripples.py` |
| [pose_video.py](recordings/pose_video.py) | A movie of a mouse with the body parts that DeepLabCut tracked | 2.4 MB |

[download.py](recordings/download.py) gets a recording once, checks it against [sources.json](recordings/sources.json) and keeps it in [data](data), where Git ignores it. Each script credits its data and the tutorial or paper it follows.
