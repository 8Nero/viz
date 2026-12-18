"""Restore just the requested gallery recordings and prepare offline inputs."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import pynapple as nap

ROOT = Path(__file__).resolve().parent


def fetch(path, source):
    """Resume interrupted transfers. Never replace an existing recording."""
    path.parent.mkdir(exist_ok=True)
    local = path if path.exists() else path.with_name(path.name + ".part")
    if local != path and (not local.exists() or local.stat().st_size < source["bytes"]):
        subprocess.run(
            [
                "curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                "--output", str(local), source["url"],
            ],
            check=True,
        )
    with local.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"Checksum mismatch for {local}. Move it aside before retrying.")
    if local != path:
        local.rename(path)


def prepare_pose(path):
    table = pd.read_hdf(path)
    xy = table.loc[:, table.columns.get_level_values("coords").isin(["x", "y"])].copy()
    xy.columns = [f"{part}_{axis}" for _, part, axis in xy.columns]
    # The gallery uses a bottom-left origin for the 480-pixel image.
    y = xy.columns.str.endswith("_y")
    xy.loc[:, y] = 480 - xy.loc[:, y]
    pose = nap.TsdFrame(t=xy.index.to_numpy() / 30, d=xy.to_numpy(), columns=xy.columns)
    pose.save(path.with_name("skeleton.npz"))


def prepare_video(path):
    """Preserve decoded frames and add frequent keyframes for accurate random access."""
    if path.suffix == ".avi":
        # The head-direction AVI lacks reliable presentation timestamps.
        options = [
            "-vf", "setpts=N/(25*TB)", "-g", "25", "-preset", "ultrafast",
            "-color_range", "pc", "-pix_fmt", "yuvj420p",
        ]
    else:
        # The original DLC video decodes sequentially but some seeks are corrupt.
        options = ["-g", "30", "-preset", "fast"]
    output = path.with_name("seekable.mp4")
    temporary = output.with_suffix(".part.mp4")
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y",
            "-i", str(path), "-c:v", "libx264", "-crf", "0", *options,
            "-movflags", "+faststart", str(temporary),
        ],
        check=True,
    )
    temporary.replace(output)


def prepare_trials(path):
    table = pd.read_parquet(path)
    # The separate intervals_bpod file uses the behavior controller's clock.
    start = table.pop("intervals_0").to_numpy()
    end = table.pop("intervals_1").to_numpy()
    trials = nap.IntervalSet(start=start, end=end, metadata=table)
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
            if path.suffix == ".h5":
                prepare_pose(path)
            elif name in ("head_direction", "dlc") and path.suffix in (".avi", ".mp4"):
                prepare_video(path)
            elif path.suffix == ".pqt":
                prepare_trials(path)
