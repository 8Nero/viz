# Interactive test recordings

These two sessions of the [pynaviz examples](https://pynapple-org.github.io/pynaviz/examples.html) are for testing videos beside neural data. The [examples](../../docs/examples.md) are smaller and need no preparation. [Restore a session](#restore-the-data), then run the [gallery launcher](../../proto.py) from the project root with `uv run --locked proto.py ibl`. Replace `ibl` with `head_direction` for the other preset.

To inspect the inputs, start a Python prompt with the local loaders in scope.

```sh
uv run --locked python -i tests/data/gallery.py
```

```python
inputs = ibl()
print(inputs["trials"][:3])
print(inputs["licks"].get(12, 26))
camera = inputs["left"]
print(camera.path, camera.t.searchsorted([12, 26]))
```

For a notebook started at the project root, use `from tests.data.gallery import head_direction, ibl`. Each loader returns a dictionary ready for `viz.show`. Each `viz.Video` holds a path and a frame timestamp array, so loading a session never decodes the movie. Times are in seconds on each session's own clock.

| Loader | Inputs | Suggested window |
|---|---|---|
| `head_direction()` | 13 units, 2D Isomap projection and seekable MP4 | 10–20 s for spikes, path and video |
| `ibl(videos_only=True)` | Left, body and right cameras | 12–26 s for seeking across three frame rates |
| `ibl()` | The same cameras, 15,433 lick events and 569 trial intervals | 12–26 s includes four trials and 177 licks |

For a synchronization check, the first trial starts at about 12.933 s. Its zero-based frame indices are 456 (left), 226 (body) and 1,141 (right).

```python
start = inputs["trials"].start[0]
for name in ("left", "body", "right"):
    print(name, inputs[name].index_at(start))
```

## Timing and provenance

- **Head direction.** A5044-240404A_wake comes from OSF ([NWB](https://osf.io/um4nb/), [AVI](https://osf.io/gyu2h/)). The AVI has 3,003 frames at 25 fps. It lacks reliable timestamps for random access, so the loader uses a lossless `seekable.mp4` with timestamps regenerated from the frame number. The original AVI stays in place. Frame zero at 0 s and 25 Hz are assumptions from the gallery. There are no recorded frame times in the NWB. The last frame starts at 120.08 s, well before the neural data end. Use `head_direction(include_video=False)` to open the NWB alone.
- **IBL.** Session `ebce500b-c530-47de-8cb1-963c552703ea` is MFD_09, 2023-10-19, run 001. The [public IBL archive](https://ibl-brain-wide-map-public.s3.amazonaws.com/?list-type=2&prefix=data/churchlandlab_ucla/Subjects/MFD_09/2023-10-19/001/) supplies the original MP4s and unversioned ALF files. Use the recorded camera times starting around 5.3 s. The gallery subtracts 5 s from video alone, which would shift it relative to events. `trials.npz` stores only the start and end times from the synchronized trial table. Duplicate lick timestamps are preserved.

## Restore the data

The recordings and derived files are ignored by Git. [sources.json](sources.json) records download URLs, byte counts and SHA-256 checksums. With `curl` installed, run this from the project root to restore one session or regenerate its Pynapple files.

```sh
uv run --locked --with pyarrow python -m tests.data.prepare head_direction
```

This gets 26 MB. Replace `head_direction` with `ibl` or `all` for about 25 GB. Rerun after an interrupted transfer to resume. `ibl` needs PyArrow for its trial table, and `head_direction` FFmpeg with libx264 for the seekable copy of its video.
