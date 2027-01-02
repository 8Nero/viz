# NeuroBlueprint projects

If your data follows [NeuroBlueprint](https://neuroblueprint.neuroinformatics.dev/latest/specification.html), viz opens a session by its numbers. In a terminal, from any folder of the project:

```sh
viz 23 2   # sub-023, ses-02
```

In Python, `viz.load_session` reads it into a dictionary for `viz.show`:

```python
session = viz.load_session("~/data/my_project", 23, 2)
list(session)            # ["speed", "probe-A_units"]
session["probe-A_units"] = viz.Raster(session["probe-A_units"], color_by="region")
viewer = viz.show(session)

subject = viz.load_subject("~/data/my_project", 23)
list(subject)            # ["01", "02"]
viz.show(subject["02"])  # read now, then kept
```

[project.py](basics.md#a-project-on-disk) makes a small project to try this with.

## The viz command

The command comes with viz, in the environment where you installed it. In a copy of the repository, `uv run --locked viz` runs it and `uv tool install --editable .` puts it on your path.

```sh
viz                          # list the subjects
viz 23                       # print the folders and files of sub-023
viz 23 2                     # open session 2
viz 23 2 --window 280 300    # open on 280–300 s
viz 23 2 --list              # print the inputs with their types and times
viz 23 2 --only "*units"     # show just these, by name or pattern
viz 23 2 --without speed     # show all but these
viz 23 2 --project ~/data/my_project
```

Outside of a project, `viz` takes the one in the environment variable `VIZ_PROJECT`, unless `--project` tells another.

The tree tells what viz calls each file, after an arrow, or in brackets why it does not open it. It goes by the names alone, so it is quick, and only opening a session tells whether a file is damaged. Folders with many files of other kinds show their count.

```text
~/data/my_project
└── derivatives/sub-023/
    └── ses-02_date-20261015/
        ├── behav/
        │   ├── sub-023_ses-02_camera-top.mp4  → camera-top
        │   ├── sub-023_ses-02_camera-top_data-times.npz  → times of camera-top
        │   └── sub-023_ses-02_camera-side.mp4  (needs its frame times in sub-023_ses-02_camera-side_data-times.npz)
        └── notes.npz  (not read: it is in no folder of the session, such as behav)
```

## Which files open

Files are read from each folder directly inside of the session, in `rawdata` and in `derivatives`. If both have a file of the same name in the same folder, such as `behav`, that of `derivatives` counts. All times of a session are in seconds on one clock.

```text
my_project/
├── rawdata/sub-023/ses-02_date-20261015/behav/
│   └── sub-023_ses-02_camera-top.mp4
└── derivatives/sub-023/
    ├── ses-01_date-20261014/                                 with files like those of ses-02
    ├── ses-02_date-20261015/
    │   ├── behav/sub-023_ses-02_camera-top_data-times.npz    frame times, a Ts or Tsd
    │   ├── behav/sub-023_ses-02_camera-top_data-poses.npz    optional pose, a TsdFrame
    │   └── ephys/sub-023_ses-02_probe-A_data-units.npz       any saved Pynapple object
    └── joined/ProbeA/                                        optional LFP of joined sessions
        ├── eeg.dat
        ├── probe.json
        ├── sessions.csv
        └── sync_map.npy
```

- **Names.** A file is called what its name says beyond the subject, the session and `data-`. These are `camera-top` and `probe-A_units`. Objects in an NWB file keep their own names. If files in two folders have the same name, in one tree or across both, each gets its folder in front, such as `ephys/events`.
- **Videos.** A movie needs `_data-times`, `_data-poses` or both beside its own name, in either tree. [Poses](video.md#body-parts) are in image pixels with one row per frame.
- **What is left out.** One warning lists files that cannot be read or drawn, with the reason. Files of other kinds are passed over. Pynapple before 0.12 saved text in a way that can run code when it is read. viz does not read such files. If you trust one, save it again with `nap.load_file(path, allow_pickle=True).save(path)`. Pynapple before 0.12 may then no longer read it.
- **Units.** The probes come with the LFP of joined sessions below. A unit finds its contact by the metadata field `nearest_channel`, the number of its channel in `eeg.dat` counted from 0, or by the fields of a [shared probe](probes.md). Such units are linked to the probe in their name, or to the only one. They come as a `viz.Raster`, and `session["probe-A_units"].data` is the `TsGroup`.

## LFP of joined sessions

A recording that joins several sessions stays in one place, such as `joined/ProbeA`. This is a folder with the name of the probe, in any folder of the subject that is not a session. viz takes out the part of the session without reading the rest, and calls it `probe-A_lfp`. It opens as an image in raw counts. `viz.Traces(session["probe-A_lfp"])` draws lines instead and keeps the probe.

| File | Holds |
|---|---|
| `eeg.dat` | Samples by channels as `int16`, without a header |
| `probe.json` | One probe as [ProbeInterface](https://probeinterface.readthedocs.io/) writes it. SpikeInterface saves it with a recording. Since 0.105 it calls the file `probegroup.json`, so copy that one to `probe.json`. |
| `sync_map.npy` | Two columns with the same moments in seconds, on the clock of the probe since the first sample and on the clock of the ADC |
| `sessions.csv` | A row per session, with the columns below |

| Column | Meaning |
|---|---|
| `ses` | The session, such as `02` |
| `start`, `stop` | Its first sample in `eeg.dat` and the one after its last |
| `rate` | Samples per second of `eeg.dat` |
| `offset` | Seconds from the ADC clock in `sync_map.npy` to the clock of the session |

A sample `i` of `eeg.dat` is at `sync(i / rate) + offset` in the session, where `sync` goes in straight lines between the rows of `sync_map.npy` and on beyond them.
