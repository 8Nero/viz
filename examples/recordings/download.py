"""Download the recordings that the examples open. Each arrives once and is checked."""

import hashlib
import io
import json
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

import h5py
import numpy as np
import pynapple as nap

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
ACHILLES = "Achilles-10252013"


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
    folder = DATA / ACHILLES
    if not folder.exists():
        print(f"Reading 75 MB of {ACHILLES}", flush=True)
        excerpt = _excerpt(SOURCES[ACHILLES])
        partial = folder.with_name(folder.name + ".part")
        partial.mkdir(parents=True, exist_ok=True)
        for name, data in excerpt.items():
            data.save(partial / f"{name}.npz")
        partial.rename(folder)
    return {path.stem: nap.load_file(path) for path in sorted(folder.glob("*.npz"))}


def _excerpt(source):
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
        digest = hashlib.sha256(counts.tobytes() + spikes.tobytes()).hexdigest()
        if digest != source["sha256"]:
            raise ValueError(f"Checksum mismatch for the parts of {source['url']}")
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
