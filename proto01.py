# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "pynapple==0.11.4", "fastplotlib[imgui]==0.7.0", "glfw",
#   "imgui-bundle==1.92.801", "pygfx==0.17.0", "rendercanvas==2.7.2",
#   "wgpu==0.33.0", "numpy==2.5.5",
# ]
# ///
"""Two minimal fastplotlib panels for Pynapple. Run with uv run pynapple_panels.py.

The demo loads one signal window and one matching spike window. The two cameras
can then pan and zoom independently. For long recordings, call the window
functions again when the viewport leaves a cached region. This small example
does not implement background I/O, acquisition, video playback or decimation.
"""

import math

import numpy as np
import pynapple as nap


def trace_window(signal, start, stop, channels=slice(None), *, gain=1.0):
    """Read only [start, stop] in seconds. Return float32 (channel, sample, xy).

    Pass a Tsd or TsdFrame. The channel argument is a positional slice. Use
    gain to convert stored readings to the desired units, e.g. µV per ADC count.
    Apply an identical gain to all traces sharing a single voltage bar.
    """
    if not isinstance(signal, (nap.Tsd, nap.TsdFrame)):
        raise TypeError("Expected a Pynapple Tsd or TsdFrame")
    if not isinstance(channels, slice):
        raise TypeError("Use a positional slice, such as slice(0, 8)")
    sl = signal.get_slice(start, stop)
    t = np.asarray(signal.t[sl], dtype=np.float64)
    if isinstance(signal, nap.TsdFrame):
        y = np.asarray(signal.values[sl, channels])
    else:
        y = np.asarray(signal.values[sl])[:, None]
    xy = np.empty((y.shape[1], len(t), 2), dtype=np.float32)
    xy[:, :, 0] = t - start
    np.multiply(y.T, gain, out=xy[:, :, 1], dtype=np.float32)
    # Do not connect across gaps in the object's declared time support.
    if len(t) and len(signal.time_support) > 1:
        breaks = np.searchsorted(t, np.asarray(signal.time_support.start))
        breaks = np.unique(breaks[(breaks > 0) & (breaks < len(t))])
        xy = np.insert(xy, breaks, np.nan, axis=1)
    return xy


def index_spikes(group):
    """Flatten once for moderately sized groups. Keep unit IDs for picking."""
    ids = np.asarray(group.index).copy()
    return group.to_tsd(np.arange(len(ids))), ids


def spike_window(events, start, stop):
    """Use the same local time origin as trace_window. Never subsample events."""
    sl = events.get_slice(start, stop)
    x = np.asarray(events.t[sl], dtype=np.float64) - start
    return np.column_stack((x, events.values[sl])).astype(np.float32)


def _nice_distance(units):
    """Round a positive length down to 1, 2 or 5 times a power of ten."""
    base = 10.0 ** math.floor(math.log10(units))
    return max(k * base for k in (1, 2, 5) if k * base <= units * (1 + 1e-12))


def _draw_bar(panel, y_unit=None):
    """Overlay for a 2D, linear, axis-aligned panel. World x units are seconds."""
    from imgui_bundle import imgui

    left, top, w, h = panel.viewport.rect
    if w < 155 or h < 90:
        return
    x0, y0 = panel.map_world_to_screen((0, 0, 0))
    x1, y1 = panel.map_world_to_screen((1, 1, 0))
    sx, sy = abs(float(x1 - x0)), abs(float(y1 - y0))
    if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0 and sy > 0):
        return

    # A transparent, input-free ImGui window keeps the scale in the corner.
    # Calculate its pixel length from the current camera on every frame.
    draw = imgui.get_window_draw_list()
    draw.push_clip_rect((left, top), (left + w, top + h), True)
    try:
        dt = _nice_distance(min(145, w * 0.32) / sx)
        label = f"{dt * 1000:g} ms" if dt < 1 else f"{dt:g} s"
        x, y = left + 20, top + h - 32
        for offset, color in ((1, 0xEF000000), (0, 0xFFFFFFFF)):
            u, v = x + offset, y + offset
            draw.add_line((u, v), (u + dt * sx, v), color, 2.0)
            draw.add_text((u, v + 4), color, label)
            if y_unit:
                dy = _nice_distance(min(72, h * 0.35) / sy)
                draw.add_line((u, v), (u, v - dy * sy), color, 2.0)
                draw.add_text((u + 7, v - dy * sy - 10), color, f"{dy:g} {y_unit}")
    finally:
        draw.pop_clip_rect()


def add_scale_bars(figure, panels):
    """Pass [(subplot, y_unit), ...]. Use None for a time-only scale."""
    from imgui_bundle import imgui

    flags = imgui.WindowFlags_
    options = (
        flags.no_inputs
        | flags.no_background
        | flags.no_decoration
        | flags.no_saved_settings
        | flags.no_move
        | flags.no_focus_on_appearing
    )

    @figure.add_imgui_window(rect=(0, 0, 1, 1), window_flags=options)
    def overlay():
        for panel, unit in panels:
            _draw_bar(panel, unit)

    return overlay


def demo():
    import fastplotlib as fpl

    rng = np.random.default_rng(4)
    t = np.arange(12_500) / 1250
    phase = np.arange(8) * 0.6
    uv = 55 * np.sin(2 * np.pi * 7 * t[:, None] + phase)
    uv += 12 * rng.standard_normal(uv.shape)
    lfp = nap.TsdFrame(t=t, d=uv)
    units = nap.TsGroup(
        {100 + 2 * k: nap.Ts(t=np.sort(rng.uniform(0, 10, 45 + 3 * k))) for k in range(24)},
        time_support=nap.IntervalSet(start=0.0, end=10.0),
    )
    events, unit_ids = index_spikes(units)
    start, stop = 2.0, 6.0
    xy = trace_window(lfp, start, stop)
    spikes = spike_window(events, start, stop)

    figure = fpl.Figure(shape=(2, 1), size=(1080, 680))
    traces, raster = figure[0, 0], figure[1, 0]
    steps = np.tile([0, 215, 0], (len(xy), 1))
    traces.add_line_stack(xy, steps=steps, colors="#74D6D1", thickness=1.5)
    raster.add_scatter(spikes, markers="tick", sizes=8, edge_width=1.5, edge_colors="#FFBC6E")
    for panel, bottom, upper in ((traces, -405, 215 * len(xy)), (raster, -5, len(unit_ids))):
        panel.toolbar = False
        panel.camera.maintain_aspect = False
        panel.camera.show_rect(0, stop - start, bottom, upper)
    add_scale_bars(figure, [(traces, "µV"), (raster, None)])
    figure.show(axes_visible=False, autoscale=False)
    fpl.loop.run()


if __name__ == "__main__":
    demo()
