"""See how the columns of a TsdFrame decide what it opens as, in one synthetic session."""

import numpy as np
import pynapple as nap

import viz


def shares(scores):
    """Turn the scores of each row into probabilities, which add up to one."""
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


def session():
    """An animal walks around a loop of 2 m, now faster and now slower. All else follows."""
    rng = np.random.default_rng(0)
    dt = 0.004
    t = np.arange(0, 120, dt)
    speed = 20 * (1.2 + np.sin(0.9 * t) + 0.6 * np.sin(2.3 * t)).clip(0)
    place = np.cumsum(speed) * dt % 200  # along the loop

    # Eight channels with a rhythm of 8 Hz that grows with speed and shifts with depth.
    depth = np.arange(8) * 100
    size = 30 + 4 * speed[:, None] * np.linspace(0.4, 1, 8)
    wave = size * np.sin(2 * np.pi * 8 * t[:, None] - depth / 250)
    lfp = nap.TsdFrame(
        t=t,
        d=wave + rng.normal(0, 25, wave.shape),
        columns=[f"ch{i}" for i in range(8)],
        metadata={"depth": depth, "layer": ["pyramidal"] * 3 + ["radiatum"] * 5},
    )
    power = nap.compute_wavelet_transform(lfp[:, 7], freqs=np.arange(4.0, 31, 2))
    power = nap.TsdFrame(t=t, d=abs(power.d), columns=power.columns)

    # The camera is slower. It paused once, and lost the animal for a moment.
    seen, pace, along = t[::10], speed[::10], place[::10]
    around = 2 * np.pi * along / 200
    pose = np.column_stack(
        (40 * np.cos(around), 22 * np.sin(around), np.full(len(t[::10]), 0.98))
    )
    pose[:, :2] += rng.normal(0, 0.3, (len(seen), 2))
    pose[(seen > 26) & (seen < 26.8)] = np.nan, np.nan, 0.1
    recorded = nap.IntervalSet([0, 33.5], [32.5, 120])
    tracking = nap.TsdFrame(t=seen, d=pose, columns=["x", "y", "likelihood"]).restrict(recorded)

    # Three frames of probabilities: of what the animal does, and twice of its place.
    doing = shares(np.column_stack((2 - pace / 4, 1 - abs(pace - 18) / 9, pace / 6 - 6)))
    guess = along + rng.normal(0, 4, len(seen))
    bins, sections = np.arange(5.0, 200, 10), np.arange(6.25, 200, 12.5)
    near, section = (
        shares(-((((guess[:, None] - q + 100) % 200 - 100) / 13) ** 2))
        for q in (bins, sections)
    )
    return {
        # Lines are what most frames open as. Metadata of the columns can color and sort them.
        "lfp": viz.Traces(lfp, unit="µV", color_by="layer"),
        # The same frame a second time, as an image.
        "lfp image": viz.Image(lfp, unit="µV"),
        # Columns that are even steps of a number, such as frequencies, can lie on a scale.
        "power": viz.Image(power, scale=True),
        # Columns in different units need a range each. Gaps and missing values stay empty.
        "tracking": viz.Traces(tracking, scale="independent"),
        # Two columns against each other are a path.
        "path": viz.Path(tracking, "x", "y", unit="cm", reference=recorded),
        # Without settings, columns that add up to one open in the form that suits them. A few
        # with names are areas,
        "states": nap.TsdFrame(t=seen, d=doing, columns=["rest", "walk", "run"]),
        # even steps of a number are an image on a scale
        "decoded": nap.TsdFrame(t=seen, d=near, columns=bins),
        # and more than twelve names are an image with a row for each.
        "sections": nap.TsdFrame(t=seen, d=section, columns=list("ABCDEFGHIJKLMNOP")),
    }


def demo():
    layout = (
        ["lfp", "lfp image", "power", "tracking"],
        ["states", "decoded", "sections", "path"],
    )
    return viz.show(
        session(), center=30, span=12, units={"decoded": "cm"}, layout=layout, guides=True
    )


if __name__ == "__main__":
    viewer = demo()
    viz.run()
