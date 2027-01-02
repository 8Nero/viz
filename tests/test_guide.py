"""The Python on each page of the docs runs from top to bottom, with the names it assumes."""

import importlib.util
import re
from contextlib import suppress
from pathlib import Path

import numpy as np
import pynapple as nap
import pytest

import viz
from tests._offscreen import draw

ROOT = Path(__file__).resolve().parents[1]
# Not the scripts of the examples, which test_examples.py runs.
CODE = re.compile(r"^```python\n(?!--8<--)(.*?)^```", flags=re.MULTILINE | re.DOTALL)
PAGES = [page for page in sorted((ROOT / "docs").glob("*.md")) if CODE.search(page.read_text())]


def recording():
    """What a reader would have: one short session by the names that the pages use."""
    rng = np.random.default_rng(0)
    t = np.arange(0, 80, 0.02)
    ids = np.arange(384)
    shanks, site = divmod(ids, 96)
    turn = np.column_stack((np.cos(t), np.sin(t), np.sin(t / 3)))
    speed = nap.Tsd(t=t, d=10 + 9 * np.sin(t))
    odds = np.column_stack((speed.d / 20, 1 - speed.d / 20))
    bumps = np.exp(-((np.arange(0, 360, 10) - (20 * t[:, None]) % 360) ** 2) / 800)
    frame_times = np.arange(0, 60, 0.5)
    trials = nap.IntervalSet(
        np.arange(10, 70, 5), np.arange(13, 73, 5), metadata={"choice": ["left", "right"] * 6}
    )
    wave = nap.TsdFrame(t=t, d=rng.normal(0, 50, (len(t), 384)), metadata={"depth": site})
    units = nap.TsGroup(
        {i: nap.Ts(t=np.sort(rng.uniform(0, 80, 200))) for i in range(20)},
        metadata={
            "region": ["CA1", "CA3"] * 10,
            "depth": rng.permutation(20),
            "peak_contact": ids[:20],
        },
    )
    return {
        "np": np,
        "nap": nap,
        "viz": viz,
        "speed": speed,
        "position": nap.TsdFrame(t=t, d=turn, columns=["x", "y", "z"]),
        "lfp": wave,
        "units": units,
        "raw": nap.Tsd(t=t, d=wave.d[:, 0]),
        "trials": trials,
        "licks": nap.Ts(t=np.arange(0, 80, 1.5)),
        "sleep": nap.IntervalSet([0, 20], [19, 79], metadata={"state": ["NREM", "REM"]}),
        "states": nap.TsdFrame(t=t, d=odds, columns=["run", "rest"]),
        "posterior": nap.TsdFrame(
            t=t, d=bumps / bumps.sum(axis=1, keepdims=True), columns=np.arange(0, 360, 10)
        ),
        "heading": nap.Tsd(t=t, d=(20 * t) % 360),
        "frame_times": frame_times,
        "pose": nap.TsdFrame(
            t=frame_times,
            d=rng.uniform(2, 10, (len(frame_times), 4)),
            columns=["nose_x", "nose_y", "tail_x", "tail_y"],
        ),
        "probe": viz.Probe("Probe A", ids, np.column_stack((shanks * 250, site * 15)), shanks),
        "ids": ids,
        "xy_um": np.column_stack((shanks * 250, site * 15)),
        "shanks": shanks,
        "contacts_in_lfp_column_order": rng.permutation(ids),
        "contacts_in_unit_index_order": ids[:20],
    }


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_the_python_of_a_page_runs(page, movie, offscreen, tmp_path, monkeypatch):
    if "viz.Video(" in page.read_text():
        movie(120)
    monkeypatch.chdir(tmp_path)
    for name in "camera.mp4", "mouse.mp4":
        Path(name).touch()
    names = {"__name__": "__main__"} | recording()
    layered = {"raw": names["raw"], "filtered": names["raw"], "runs": names["trials"]}
    names["session"] = layered | {name: names[name] for name in ("position", "units", "lfp")}
    names["found"] = names["trials"]
    if page.stem in ("project", "basics"):
        source = ROOT / "examples/basics/project.py"
        spec = importlib.util.spec_from_file_location("project", source)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "data").symlink_to(example.project().parent)
        Path("my_project").symlink_to("data/my_project")

    viewers, original = [], viz.show

    def show(*args, **options):
        viewers.append(original(*args, **options))
        return viewers[-1]

    monkeypatch.setattr(viz, "show", show)
    monkeypatch.setattr(viz, "run", lambda: None)
    names["viewer"] = viz.show(names["session"])
    try:
        for block in CODE.finditer(page.read_text()):
            line = page.read_text()[: block.start()].count("\n") + 1
            exec(compile("\n" * line + block[1], page, "exec"), names)
            if not viewers[-1].playing:
                draw(viewers[-1])
            assert viewers[-1].error is None
    finally:
        for viewer in viewers:
            with suppress(Exception):
                viewer.close()
