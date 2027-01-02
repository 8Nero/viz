"""Download the recordings that the examples open. Each arrives once and is checked."""

import hashlib
import io
import json
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

import av
import h5py
import numpy as np
import pandas as pd
import pynapple as nap

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
ACHILLES = "Achilles-10252013"
MFD_09 = "MFD_09-20231019"
FILM = 350, 370  # seconds in the movie, which begins 5 s after the clock
REGIONS = {  # of the Allen atlas
    9: "SSp-tr",
    461: "SSp-tr",
    670: "SSp-tr",
    1086: "SSp-tr",
    1111: "SSp-tr",
    382: "CA1",
    1020: "PO",
    218: "LP",
}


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


def _read_mfd_09(source, folder):
    def remote(name):
        return io.BufferedReader(_RemoteFile(source["url"] + source["files"][name]), 2**18)

    def array(name, count=None):
        with remote(name) as file:
            np.lib.format.read_magic(file)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(file)
            count = shape[0] if count is None else count
            values = np.frombuffer(
                file.read(count * dtype.itemsize * (shape[1:] or (1,))[0]), dtype
            )
            return values.reshape(-1, *shape[1:])

    def table(name, columns=None):
        with remote(name) as file:
            return pd.read_parquet(file, columns=columns)

    support = nap.IntervalSet(0, 450)
    times, labels = (array(name, 4_900_000) for name in ("spike_times", "spike_units"))

    # A label of 1 passes all three checks for single units. Depth counts up from the tip.
    units = table("units")
    good = units["cluster_id"][units["label"] == 1].to_numpy()
    contact = array("unit_contacts")[good]
    kinds = pd.DataFrame(
        {
            "region": [
                REGIONS.get(region, "other") for region in array("contact_regions")[contact]
            ],
            "depth": array("contact_positions")[contact, 1],
        },
        index=good,
    )
    order = np.argsort(labels, kind="stable")
    ends = np.searchsorted(labels[order], [good, good + 1])
    spikes = {
        int(unit): nap.Ts(t=times[order[start:stop]], time_support=support)
        for unit, start, stop in zip(good, *ends)
        if stop > start
    }

    # The contrast is that of the stimulus on the left or on the right. The other is NaN.
    trials = table("trials")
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
    with av.open(remote("movie")) as movie, av.open(folder / "movie.mp4", "w") as cut:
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
    _check(source, times.tobytes(), labels.tobytes(), *(data for _, data in frames))
    numbers = sorted(number for number, _ in frames)

    columns = [f"paw_{side}_{axis}" for side in "lr" for axis in "xy"]
    paws = table("paws", columns).iloc[numbers]
    wheel = nap.Tsd(t=array("wheel_times"), d=array("wheel"))
    return {
        "units": nap.TsGroup(spikes, time_support=support, metadata=kinds.loc[list(spikes)]),
        "wheel": wheel.restrict(support),
        "licks": nap.Ts(t=array("licks")).restrict(support),
        "trials": trials.intersect(support),
        "paws": nap.TsdFrame(
            t=array("frame_times")[numbers], d=paws.to_numpy(), columns=columns
        ),
    }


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
        part = {"Range": f"bytes={self.position}-{end - 1}"}
        with urlopen(Request(self.url, headers=part), timeout=60) as reply:
            if reply.status != 206:
                raise OSError(f"{self.url} cannot be read in parts")
            data = reply.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)
