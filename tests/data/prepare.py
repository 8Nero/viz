"""Restore just the requested gallery recordings and prepare offline inputs."""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
import pynapple as nap

from examples.recordings.download import fetch

ROOT = Path(__file__).resolve().parent


def prepare_video(path):
    """Preserve decoded frames and add frequent keyframes for accurate random access."""
    # The head-direction AVI lacks reliable presentation timestamps.
    options = ["-vf", "setpts=N/(25*TB)", "-g", "25", "-preset", "ultrafast"]
    options.extend(["-color_range", "pc", "-pix_fmt", "yuvj420p"])
    output = path.with_name("seekable.mp4")
    temporary = output.with_suffix(".part.mp4")
    ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(path)]
    codec = ["-c:v", "libx264", "-crf", "0", *options]
    subprocess.run([*ffmpeg, *codec, "-movflags", "+faststart", str(temporary)], check=True)
    temporary.replace(output)


def prepare_trials(path):
    # The separate intervals_bpod file uses the behavior controller's clock.
    table = pd.read_parquet(path, columns=["intervals_0", "intervals_1"])
    trials = nap.IntervalSet(start=table["intervals_0"], end=table["intervals_1"])
    trials.save(path.with_name("trials.npz"))


if __name__ == "__main__":
    sources = json.loads((ROOT / "sources.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*sources, "all"])
    selection = parser.parse_args().dataset
    for name, files in sources.items():
        if selection not in (name, "all"):
            continue
        for filename, source in files.items():
            path = ROOT / name / filename
            print(f"Checking {path.name}", flush=True)
            fetch(path, source)
            if path.suffix == ".avi":
                prepare_video(path)
            elif path.suffix == ".pqt":
                prepare_trials(path)
