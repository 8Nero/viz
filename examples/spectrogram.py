"""Compare a waveform with a short-time Fourier transform of two crossing tones."""

import numpy as np
import pynapple as nap

import viz


def spectrogram(samples, rate):
    """Return one spectrum per Hann window, timestamped at the window center."""
    length, hop = 256, 8
    windows = np.lib.stride_tricks.sliding_window_view(samples, length)[::hop]
    taper = np.hanning(length)
    amplitude = np.abs(np.fft.rfft(windows * taper, axis=1)) / taper.sum()
    amplitude[:, 1:-1] *= 2  # combine positive and negative frequencies
    db = 20 * np.log10(np.maximum(amplitude, 1e-6))
    times = (np.arange(len(windows)) * hop + (length - 1) / 2) / rate
    hz = np.fft.rfftfreq(length, 1 / rate)
    # The viewer puts the first column at the top.
    return nap.TsdFrame(t=times, d=db[:, ::-1], columns=[f"{f:g} Hz" for f in hz[::-1]])


def demo():
    rate = 1024
    t = np.arange(8 * rate) / rate
    # Integrate the two instantaneous frequencies, 60 + 50t and 420 - 40t Hz.
    rising = np.sin(2 * np.pi * (60 * t + 25 * t**2))
    falling = np.sin(2 * np.pi * (420 * t - 20 * t**2))
    signal = (0.55 + 0.35 * np.cos(2 * np.pi * t / 3)) * rising
    signal += (0.4 + 0.35 * np.sin(2 * np.pi * t / 2)) * falling
    signal *= np.minimum(1, np.minimum(t, 8 - t) / 0.6)  # fade in and out

    viewer = viz.show(
        {"Spectrum": spectrogram(signal, rate), "Waveform": nap.Tsd(t=t, d=signal)},
        center=4,
        span=8,
        units={"Spectrum": "dB"},
        scales=True,
    )
    viewer.set_heatmap("Spectrum", palette="inferno", limits=(-75, 0))
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
