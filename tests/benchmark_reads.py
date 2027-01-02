"""Time the window reads of 384 channels at 30 kHz, as from a Neuropixels probe.

Run `uv run --locked tests/benchmark_reads.py`. Each time is the best of three, in ms.
"""

from time import perf_counter

import numpy as np
import pynapple as nap

from viz.data.adapters import FrameReader
from viz.data.reductions import Window

RATE, CHANNELS, SECONDS, PIXELS = 30_000, 384, 22, 1200
SPANS = 0.05, 0.2, 1, 5, 20


def recording():
    """Noise around a slow wave, as int16. One second is repeated, since noise takes long."""
    t = np.arange(SECONDS * RATE) / RATE
    wave = 40 * np.sin(2 * np.pi * 8 * t[:RATE, None])
    noise = np.random.default_rng(0).normal(0, 15, (RATE, CHANNELS))
    return nap.TsdFrame(t=t, d=np.tile((wave + noise).astype(np.int16), (SECONDS, 1)))


def best(read, *args):
    times = []
    for _ in range(3):
        start = perf_counter()
        result = read(*args)
        times.append(perf_counter() - start)
    return 1000 * min(times), result


def main():
    frame = recording()
    some = tuple(range(0, CHANNELS, 12))
    readers = {
        "traces": FrameReader(frame),
        f"traces of {len(some)}": FrameReader(frame, some),
        "traces of 3": FrameReader(frame, (0, 100, 200)),
        "mean": FrameReader(frame, None, "mean"),
    }
    print(f"{'':16}{'span':>8}{'whole':>10}{'5% pan':>10}")
    for name, reader in readers.items():
        reader.read(Window(SECONDS / 2, 1, PIXELS))  # compile first
        for span in SPANS:
            whole, last = best(reader.read, Window(SECONDS / 2, span, PIXELS))
            pan, _ = best(reader.read, Window(SECONDS / 2 + span / 20, span, PIXELS), last)
            print(f"{name:16}{span:>6} s{whole:>10.1f}{pan:>10.1f}")


if __name__ == "__main__":
    main()
