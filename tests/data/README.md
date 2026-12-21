# Interactive test recordings

The five [pynaviz examples](https://pynapple-org.github.io/pynaviz/examples.html) use four sessions. [Restore the session](#restore-the-data) you want to explore, then run the [gallery launcher](../../proto.py) from the project root. For example, `uv run --locked proto.py ibl` opens three cameras, licks and trial intervals. Use `uv run --locked proto.py dlc` for [pose tracking on video](../../docs/viewer.md#video-pose-overlays). The other sessions are `head_direction` and `lfp`.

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

For a notebook started at the project root, use `from tests.data.gallery import head_direction, lfp, dlc, ibl`. Each loader returns a dictionary ready for `viz.show`. Each `viz.Video` holds a path and a frame timestamp array, so loading a session never decodes the movie. Times are in seconds on each session's own clock.

| Loader | Inputs | Suggested window |
|---|---|---|
| `head_direction()` | 13 units, 2D Isomap projection and seekable MP4 | 10–20 s for spikes, trajectory and video |
| `lfp()` | Memory-mapped 16-channel EEG with channel and group metadata | 600–601 s, then zoom out to 60 s |
| `dlc()` | Four tracked body parts and the open-field MP4 | 0–10 s for the skeleton overlay and eight coordinate traces |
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
- **LFP substitute.** The gallery's 20 kHz `lfp.dat` has no public link. The [example script](https://github.com/pynapple-org/pynaviz/blob/9dd5ef49584a101fa854833c856a8fcc1a9006f9/docs/examples/example_lfp.py) identifies A2929-200711. This folder uses that session's [archived EEG and XML](https://github.com/pynapple-org/pynapple/tree/984ab5214661d5a8418fff0ed9f089a2100e2d97/data/A2929-200711). The XML specifies 1,250 Hz for field potentials. Keep the original int16 counts.
- **DeepLabCut.** The [pynaviz repository](https://github.com/pynapple-org/pynaviz/tree/9dd5ef49584a101fa854833c856a8fcc1a9006f9/docs/examples) supplies the MP4 and HDF5. `skeleton.npz` uses the frame index divided by 30 and `480 - y` for a bottom-left origin. The loader converts a copy back to image pixels for the overlay. The original table retains likelihoods. FFmpeg reported a decoding error when seeking into `m3v1mp4.mp4` near 39 s. The loader uses `seekable.mp4`, a lossless copy with a keyframe at least every 30 frames. Both videos decode to the same 2,330 frames.
- **IBL.** Session `ebce500b-c530-47de-8cb1-963c552703ea` is MFD_09, 2023-10-19, run 001. The [public IBL archive](https://ibl-brain-wide-map-public.s3.amazonaws.com/?list-type=2&prefix=data/churchlandlab_ucla/Subjects/MFD_09/2023-10-19/001/) supplies the original MP4s and unversioned ALF files. Use the recorded camera times starting around 5.3 s. The gallery subtracts 5 s from video alone, which would shift it relative to events. `trials.npz` stores only the start and end times from the synchronized trial table. Duplicate lick timestamps are preserved.

## Restore the data

The recordings and derived files are ignored by Git. [sources.json](sources.json) records download URLs, byte counts and SHA-256 checksums. With `curl` installed, run this from the project root to restore one session or regenerate its Pynapple files.

```sh
uv run --locked --with tables --with pyarrow python tests/data/prepare.py dlc
```

Replace `dlc` with `head_direction`, `lfp`, `ibl` or `all`. Allow about 25 GB for `ibl` or `all`. Rerun after an interrupted transfer to resume. PyTables and PyArrow are needed only for conversion. Rebuilding the DLC and head-direction videos requires FFmpeg with libx264. If you have the original AVI already, run `uv run --locked python tests/data/prepare.py head_direction` to create the seekable copy.
