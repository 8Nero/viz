"""Download the recordings that the examples open. Each arrives once and is checked."""

import hashlib
import io
import json
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from urllib.request import Request, urlopen

import av
import h5py
import numpy as np
import pandas as pd
import pynapple as nap
from scipy.ndimage import gaussian_filter
from scipy.signal import decimate

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
ACHILLES = "Achilles-10252013"
MFD_09 = "MFD_09-20231019"
FLY_25 = "Fly25-20210216"
RAT_1 = "Rat1-20260216"
RUNS = 1190, 1230  # seconds to keep of the movies of the rat
FILM = 350, 370  # seconds in the movie, which begins 5 s after the clock
SECONDS = 330, 390  # of the LFP to keep, counted from its first sample
SPIKES = 3_500_000, 800_000  # the first one and the number, to hold those seconds
REGIONS = {  # of the Allen atlas
    "SSp-tr": (9, 461, 670, 1086, 1111),
    "white matter": (466, 986, 484682512, 484682520),
    "CA1": (382,),
    "DG": (632, 10703),
    "CA3": (463,),
    "LP": (218,),
    "PO": (1020,),
}
REGIONS = {number: name for name, numbers in REGIONS.items() for number in numbers}


def fetch(path, source):
    """Resume interrupted transfers. Never replace an existing recording."""
    path.parent.mkdir(exist_ok=True)
    local = path if path.exists() else path.with_name(path.name + ".part")
    if local != path and (not local.exists() or local.stat().st_size < source["bytes"]):
        print(f"Downloading {path.name}", flush=True)
        curl = ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-"]
        subprocess.run([*curl, "--output", str(local), source["url"]], check=True)
    with local.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"Checksum mismatch for {local}. Move it aside before retrying.")
    if local != path:
        local.rename(path)


def recording(name):
    """The path of a file in examples/data. The first call downloads it."""
    fetch(DATA / name, SOURCES[name])
    return DATA / name


def achilles():
    """Fourteen minutes from the CA1 of a rat: the end of a nap, then its first laps on a track.

    The whole recording lasts 9.7 hours and takes 9.75 GB. This reads 75 MB of it over HTTP and
    keeps one channel of the LFP (µV), all units, the position on the track (m), the laps and
    the sleep states. The times are those of the original file.
    """
    return _parts(ACHILLES, 75, _read_achilles)


def mfd_09():
    """The first seven and a half minutes of a mouse that turns a wheel in the IBL task.

    The whole session takes 110 GB. This reads 130 MB of it over HTTP and keeps the spikes of the
    units that pass the quality checks of the lab, the wheel (rad), the licks, the trials from
    the stimulus on, and 21 s of the left camera with both paws (px).
    """
    return _parts(MFD_09, 130, _read_mfd_09) | {"movie": DATA / MFD_09 / "movie.mp4"}


def mfd_09_probe():
    """One minute of the Neuropixels probe in the same mouse.

    This reads 50 MB over HTTP and keeps the LFP of all 384 contacts at 250 Hz (µV), with the
    position (µm) and the brain area of each, and the units that pass the checks of the lab.
    """
    return _parts(f"{MFD_09}-probe00", 50, _read_mfd_09_probe)


def fly_25():
    """Three minutes of the compass neurons of a fly that steers, one of them as a movie.

    The whole file takes 8.7 GB. This reads 220 MB of it over HTTP and keeps the heading (rad)
    and the signals of 29 parts of the protocerebral bridge. The movie has the brightest of six
    depths at each pixel, a little smoothed.
    """
    return _parts(FLY_25, 220, _read_fly_25) | {"movie": DATA / FLY_25 / "movie.mp4"}


def rat_1():
    """Half an hour of a rat in an arena, with 40 s of three of the six cameras around it.

    This reads 100 MB over HTTP and keeps the single units of a probe, likely in the striatum,
    the position of the trunk (cm), and the movies, made smaller, gray and brighter. The
    position is the median of seven points of the body that the lab tracked with DANNCE.
    """
    folder = DATA / RAT_1
    data = _parts(RAT_1, 100, _read_rat_1)
    return data | {path.stem: path for path in sorted(folder.glob("*.mp4"))}


def _parts(name, megabytes, read):
    """What the folder of a recording holds. The first call fills it."""
    folder = DATA / name
    if not folder.exists():
        print(f"Reading {megabytes} MB of {name}", flush=True)
        _excerpt(folder, read)
    return {path.stem: nap.load_file(path) for path in sorted(folder.glob("*.npz"))}


def _excerpt(folder, read):
    partial = folder.with_name(folder.name + ".part")
    partial.mkdir(parents=True, exist_ok=True)
    for name, data in read(SOURCES[folder.name], partial).items():
        data.save(partial / f"{name}.npz")
    partial.rename(folder)


def _check(source, *parts):
    digest = hashlib.sha256(b"".join(parts)).hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"Checksum mismatch for the parts of {source['url']}")


def _read_achilles(source, _):
    with h5py.File(io.BufferedReader(_RemoteFile(source["url"]), 2**18)) as file:
        # The LFP is stored in blocks of 839 s and 16 channels. Block 21 holds both sleep and
        # laps. Of the first shank, channel 2 has the strongest ripples (120-250 Hz) in NREM.
        series = file["processing/ecephys/LFP/lfp"]
        length, rate = series["data"].chunks[0], series["starting_time"].attrs["rate"]
        samples = np.arange(21 * length, 22 * length)
        counts = series["data"][samples[0] : samples[-1] + 1, 2]
        microvolts = counts * series["data"].attrs["conversion"] * 1e6
        t = samples / rate  # the first sample of the file is at 0 s

        table = file["units"]
        spikes = table["spike_times"][:]
        _check(source, counts.tobytes(), spikes.tobytes())
        units = dict(zip(table["id"][:], np.split(spikes, table["spike_times_index"][:-1])))
        kinds = {
            "cell_type": table["cell_type"].asstr()[:],
            "shank": table["spike_group"][:],
        }

        track = file["processing/behavior/position/linearized_position"]
        position = track["data"][:] * track["data"].attrs["conversion"]
        clock = track["starting_time"]
        frames = clock[()] + np.arange(len(position)) / clock.attrs["rate"]

        # The lab joined separate recordings of the home cage and the track. End each at its
        # last sample, so that no filter runs across the seam.
        epochs = file["intervals/epochs"]
        support = nap.IntervalSet(epochs["start_time"][:], epochs["stop_time"][:] - 1 / rate)
        support = support.intersect(nap.IntervalSet(t[0], t[-1]))

        def intervals(path, column, name):
            table = file[path]
            labels = {name: table[column].asstr()[:]}
            found = nap.IntervalSet(
                table["start_time"][:], table["stop_time"][:], metadata=labels
            )
            return found.intersect(support)

        return {
            "LFP": nap.Tsd(t=t, d=microvolts, time_support=support),
            "units": nap.TsGroup(
                {unit: nap.Ts(t=times) for unit, times in units.items()},
                time_support=support,
                metadata=kinds,
            ),
            "position": nap.Tsd(t=frames, d=position).restrict(support),
            "laps": intervals("intervals/trials", "direction", "direction"),
            "sleep": intervals("processing/behavior/sleep_states", "label", "state"),
        }


def _read_fly_25(source, folder):
    with h5py.File(io.BufferedReader(_RemoteFile(source["url"]), 2**18)) as file:
        series = file["acquisition/TwoPhotonSeries"]
        t = series["timestamps"][:]
        heading = file["processing/behavior/Position/SpatialSeries/data"][:]
        bridge = file["processing/ophys/Fluorescence/RoiResponseSeries/data"][:]
        start, (_, *shape) = series["data"].id.get_offset(), series["data"].shape
    filmed = np.flatnonzero((t >= 65) & (t <= 125))

    # The volumes lie one after the other. The bridge is in the depths from 4 to 9.
    depth = 2 * shape[1] * shape[2]  # bytes

    def volume(i):
        return _range(source["url"], start + (shape[0] * i + 4) * depth, 6 * depth)

    with ThreadPoolExecutor(8) as pool:
        volumes = list(pool.map(volume, filmed))
    _check(source, heading.tobytes(), bridge.tobytes(), *volumes)

    brightest = [np.frombuffer(v, "<i2").reshape(6, *shape[1:]).max(axis=0) for v in volumes]
    frames = np.rot90(gaussian_filter(np.array(brightest, float), 0.7), axes=(1, 2))
    dark, bright = np.percentile(frames, (20, 99.8))
    frames = (255 * np.clip((frames - dark) / (bright - dark), 0, 1)).astype(np.uint8)
    _write_movie(folder / "movie.mp4", frames, 9)

    support = nap.IntervalSet(0, 199)  # after that the scene turns twice as far as the fly
    return {
        "heading": nap.Tsd(t=t, d=heading).restrict(support),
        "bridge": nap.TsdFrame(t=t, d=bridge).restrict(support),
        "frames": nap.Ts(t=t[filmed]),
    }


def _read_rat_1(source, folder):
    with (
        _remote(source, "session") as web,
        h5py.File(io.BytesIO(web.read(web.raw.size))) as file,
    ):
        pose = file["processing/behavior/PoseEstimation_DANNCE"]
        t = pose["HeadF/timestamps"][:]
        names = "SpineF SpineM SpineL ShoulderL ShoulderR HipL HipR".split()
        trunk = np.median([pose[f"{name}/data"][:] for name in names], axis=0) / 10  # cm
        table = file["units"]
        spikes, ends = table["spike_times"][:], table["spike_times_index"][:]
        single = np.flatnonzero(table["KSLabel"].asstr()[:] == "good")
    units = np.split(spikes, ends[:-1])
    parts = [trunk.tobytes(), spikes.tobytes()]

    # A frame of each camera goes with a row of the pose. Every second one is enough here.
    first, last = np.searchsorted(t, RUNS)
    for name in ("camera 1", "camera 3", "camera 5"):
        pictures = []
        with av.open(_remote(source, name)) as movie:
            stream = movie.streams.video[0]
            stream.thread_type = "AUTO"
            tick, rate = stream.time_base, stream.average_rate
            movie.seek(round(first / rate / tick), stream=stream)
            for packet in movie.demux(stream):
                parts.append(bytes(packet))
                for frame in packet.decode():
                    number = round(frame.pts * tick * rate)
                    if first <= number < last and (number - first) % 2 == 0:
                        small = frame.reformat(width=640, height=400, format="gray")
                        pictures.append(small.to_ndarray())
                if packet.pts * tick * rate > last + 50:
                    break
        levels = np.arange(256) / np.percentile(pictures[::100], 99.8)
        brighter = (255 * levels.clip(0, 1) ** 0.7).astype(np.uint8)
        _write_movie(folder / f"{name}.mp4", brighter[np.array(pictures)], 25)
    _check(source, *parts)

    support = nap.IntervalSet(t[0], t[-1])
    return {
        "units": nap.TsGroup({i: nap.Ts(t=units[i]) for i in single}, time_support=support),
        "trunk": nap.TsdFrame(t=t, d=trunk, columns=["x", "y", "z"]),
        "frames": nap.Ts(t=t[first:last:2]),
    }


def _write_movie(path, pictures, rate):
    with av.open(path, "w") as movie:
        stream = movie.add_stream("libx264", rate=rate, options={"crf": "16"})
        stream.height, stream.width = pictures.shape[1:]
        stream.pix_fmt = "yuv420p"
        for i, pixels in enumerate(pictures):
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="gray")
            frame.pts, frame.time_base = i, Fraction(1, rate)
            movie.mux(stream.encode(frame))
        movie.mux(stream.encode())


def _remote(source, name):
    return io.BufferedReader(_RemoteFile(source["url"] + source["files"][name]), 2**18)


def _array(source, name, first=0, count=None):
    """Some rows of an array on the web, or all of them."""
    with _remote(source, name) as file:
        np.lib.format.read_magic(file)
        shape, _, dtype = np.lib.format.read_array_header_1_0(file)
        size = dtype.itemsize * int(np.prod(shape[1:]))
        file.seek(first * size, io.SEEK_CUR)
        data = file.read((shape[0] if count is None else count) * size)
    return np.frombuffer(data, dtype).reshape(-1, *shape[1:])


def _table(source, name, columns=None):
    with _remote(source, name) as file:
        return pd.read_parquet(file, columns=columns)


def _units(source, times, labels, support):
    """The units that pass all three checks for single units, which gives them a label of 1."""
    units = _table(source, "units")
    good = units["cluster_id"][units["label"] == 1].to_numpy()
    contact = _array(source, "unit_contacts")[good]
    kinds = {
        "region": _regions(source)[contact],
        "depth": _array(source, "contact_positions")[contact, 1],  # µm up from the tip
        "contact": contact,
    }
    inside = (times >= support.start[0]) & (times <= support.end[0])
    times, labels = times[inside], labels[inside]
    order = np.argsort(labels, kind="stable")
    ends = np.searchsorted(labels[order], [good, good + 1])
    spikes = {
        int(unit): nap.Ts(t=times[order[start:stop]], time_support=support)
        for unit, start, stop in zip(good, *ends)
        if stop > start
    }
    kinds = pd.DataFrame(kinds, index=good).loc[list(spikes)]
    return nap.TsGroup(spikes, time_support=support, metadata=kinds)


def _regions(source):
    return np.array([REGIONS.get(i, "other") for i in _array(source, "contact_regions")])


def _read_mfd_09(source, folder):
    support = nap.IntervalSet(0, 450)
    spikes = [_array(source, name, 0, 4_900_000) for name in ("spike_times", "spike_units")]

    # The contrast is that of the stimulus on the left or on the right. The other is NaN.
    trials = _table(source, "trials")
    sides = {-1: "right", 0: "none", 1: "left"}  # the wheel turns the other way
    left, right = trials["contrastLeft"], trials["contrastRight"]
    trials = nap.IntervalSet(
        trials["stimOn_times"],
        trials["intervals_1"],
        metadata={
            "choice": trials["choice"].map(sides).to_numpy(),
            "outcome": np.where(trials["feedbackType"] > 0, "correct", "error"),
            "stimulus": np.where(left.isna(), "right", "left"),
            "contrast": 100 * left.fillna(right).to_numpy(),
            "response_time": (trials["feedback_times"] - trials["stimOn_times"]).to_numpy(),
        },
    )

    # Packets go from the movie into a smaller one as they are, from one whole picture to
    # another. They are not in the order in which the pictures show.
    frames = []
    with av.open(_remote(source, "movie")) as movie, av.open(folder / "movie.mp4", "w") as cut:
        stream = movie.streams.video[0]
        rate, tick = stream.average_rate, stream.time_base
        copy = cut.add_stream_from_template(stream)
        movie.seek(round(FILM[0] / tick), stream=stream)
        for packet in movie.demux(stream):
            if packet.is_keyframe and packet.pts * tick >= FILM[1]:
                break
            if not frames:
                start = packet.pts
            frames.append((round(packet.pts * tick * rate), bytes(packet)))
            packet.pts, packet.dts = packet.pts - start, packet.dts - start
            packet.stream = copy
            cut.mux(packet)
    _check(source, *(part.tobytes() for part in spikes), *(data for _, data in frames))
    numbers = sorted(number for number, _ in frames)

    columns = [f"paw_{side}_{axis}" for side in "lr" for axis in "xy"]
    paws = _table(source, "paws", columns).iloc[numbers]
    wheel = nap.Tsd(t=_array(source, "wheel_times"), d=_array(source, "wheel"))
    return {
        "units": _units(source, *spikes, support),
        "wheel": wheel.restrict(support),
        "licks": nap.Ts(t=_array(source, "licks")).restrict(support),
        "trials": trials.intersect(support),
        "paws": nap.TsdFrame(
            t=_array(source, "frame_times")[numbers], d=paws.to_numpy(), columns=columns
        ),
    }


def _read_mfd_09_probe(source, _):
    # Mtscomp keeps every second of all channels by itself, as the steps from one sample to the
    # next. The last channel is no contact.
    chunks = json.loads(_remote(source, "lfp_chunks").read())
    start, stop = SECONDS
    offsets = np.array(chunks["chunk_offsets"][start : stop + 1])
    with _remote(source, "lfp") as file:
        file.seek(offsets[0])
        packed = file.read(offsets[-1] - offsets[0])
    steps = [
        np.frombuffer(zlib.decompress(packed[a:b]), np.int16).reshape(chunks["n_channels"], -1)
        for a, b in pairwise(offsets - offsets[0])
    ]
    volts = np.concatenate([step.cumsum(axis=1, dtype=np.int16)[:-1] for step in steps], axis=1)
    lfp = decimate(volts * 4.6875, 10, ftype="fir").T.astype(np.float32)  # µV, at 250 Hz

    # The clock of the session gives the time of some samples of the spike band, at 30 kHz.
    first = chunks["chunk_bounds"][start]
    samples = 12 * (first + 10 * np.arange(len(lfp)))
    t = np.interp(samples, *_array(source, "clock").T)
    spikes = [_array(source, name, *SPIKES) for name in ("spike_times", "spike_units")]
    _check(source, packed, *(part.tobytes() for part in spikes))
    x, depth = _array(source, "contact_positions").T
    contacts = {"x": x, "depth": depth, "region": _regions(source)}
    return {
        "LFP": nap.TsdFrame(t=t, d=lfp, metadata=contacts),
        "units": _units(source, *spikes, nap.IntervalSet(t[0], t[-1])),
    }


def _range(url, first, size):
    """Some bytes of a file on the web."""
    part = {"Range": f"bytes={first}-{first + size - 1}"}
    with urlopen(Request(url, headers=part), timeout=60) as reply:
        if reply.status != 206:
            raise OSError(f"{url} cannot be read in parts")
        return reply.read()


class _RemoteFile(io.RawIOBase):
    """A file on the web. h5py reads the parts it needs."""

    def __init__(self, url):
        self.url, self.position = url, 0
        with urlopen(Request(url, method="HEAD"), timeout=60) as reply:
            self.size = int(reply.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        end = min(self.position + len(buffer), self.size)
        if self.position >= end:
            return 0
        data = _range(self.url, self.position, end - self.position)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)
