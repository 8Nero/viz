
"""Own sync + loading on a plain fastplotlib Figure (no NDWidget). Offscreen check."""
import os, sys, time, threading
os.environ["RENDERCANVAS_FORCE_OFFSCREEN"] = "1"
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import numpy as np
import pynapple as nap
import fastplotlib as fpl
import rendercanvas

out = sys.argv[1]


class Clock:
    """The one shared state: current time and visible span, float64 seconds."""
    def __init__(self, start, stop, span=1.0):
        self.start, self.stop, self.t, self.span = float(start), float(stop), float(start), float(span)
        self._subs, self._play = [], None
    def subscribe(self, fn):
        self._subs.append(fn)
    def set(self, t=None, span=None, source=None):
        if t is not None:
            self.t = min(max(float(t), self.start), self.stop)
        if span is not None:
            self.span = float(span)
        for fn in self._subs:
            if getattr(fn, "__self__", None) is not source:
                fn()
    def play(self, speed=1.0):
        self._play = (time.perf_counter(), self.t, speed)
    def pause(self):
        self._play = None
    def tick(self):                       # call once per frame
        if self._play:
            w0, t0, speed = self._play
            self.set(t=t0 + speed * (time.perf_counter() - w0))


@dataclass
class Block:
    t0: float          # absolute seconds covered, float64; also the origin x is relative to
    t1: float
    step: int          # decimation the block was read at
    data: object


class WindowLoader:
    """Keeps one cached block wider than the view; reads on a worker thread; latest request wins."""
    def __init__(self, read, margin=1.0):
        self._read, self.margin = read, margin
        self._pool = ThreadPoolExecutor(1)
        self._gen, self._pending, self._ready, self.block = 0, None, None, None
    def request(self, lo, hi, step):      # render thread; never blocks
        b = self.block
        if b and b.t0 <= lo and hi <= b.t1 and b.step <= step:
            return
        want = (lo, hi, step)
        if self._pending == want:
            return
        self._pending, self._gen = want, self._gen + 1
        pad = self.margin * (hi - lo)
        self._pool.submit(self._work, lo - pad, hi + pad, step, self._gen)
    def _work(self, a, b, step, gen):
        if gen != self._gen:
            return                        # superseded while queued
        blk = self._read(a, b, step)
        if gen == self._gen:
            self._ready = blk
    def poll(self):                       # render thread; returns a new block once
        blk, self._ready = self._ready, None
        if blk is not None:
            self.block, self._pending = blk, None
        return blk


def read_traces(tsd, a, b, step):
    """[a, b] of a (possibly lazy) TsdFrame as float32 (channel, point, xy), x relative to block start."""
    sl = tsd.get_slice(max(a, tsd.t[0]), min(b, tsd.t[-1]))
    i0, i1 = sl.start, sl.stop
    t0 = float(tsd.t[i0])
    y = np.asarray(tsd.d[i0:i1])                       # the only read of the values
    x = tsd.t[i0:i1] - t0                              # float64 subtraction, then cast
    if step > 1:                                       # min/max per bin keeps spikes visible
        m = (len(x) // step) * step
        yb = y[:m].reshape(-1, step, y.shape[1])
        y = np.stack((yb.min(1), yb.max(1)), 1).reshape(-1, y.shape[1])
        x = np.repeat(x[:m:step], 2)
    xy = np.empty((y.shape[1], len(x), 2), np.float32)
    xy[:, :, 0], xy[:, :, 1] = x, y.T
    return Block(t0, float(tsd.t[i1 - 1]), step, xy)


class TraceView:
    MAX_POINTS = 4000
    def __init__(self, subplot, tsd, clock, spacing):
        self.sp, self.tsd, self.clock, self.spacing = subplot, tsd, clock, spacing
        self.loader = WindowLoader(lambda a, b, s: read_traces(tsd, a, b, s))
        self.fs = 1 / float(np.median(np.diff(tsd.t[:1000])))
        self.origin, self.graphic, self._applied = clock.t, None, None
        subplot.camera.maintain_aspect = False
        clock.subscribe(self.on_clock)
        self.on_clock()
    def on_clock(self):                                # clock -> camera, in local coordinates
        c, h = self.clock.t - self.origin, self.clock.span / 2
        self.sp.x_range = (c - h, c + h)
        self._applied = self.sp.x_range
    def update(self):                                  # once per frame
        xr = self.sp.x_range
        if xr != self._applied:                        # the user panned or zoomed this view
            self._applied = xr
            self.clock.set(t=self.origin + (xr[0] + xr[1]) / 2, span=xr[1] - xr[0], source=self)
        lo, hi = self.clock.t - self.clock.span / 2, self.clock.t + self.clock.span / 2
        step = max(1, int((hi - lo) * self.fs) // self.MAX_POINTS)
        self.loader.request(lo, hi, step)
        blk = self.loader.poll()
        if blk is not None:
            self._show(blk)
    def _show(self, blk):
        if self.graphic is not None:
            self.sp.delete_graphic(self.graphic)
        n = blk.data.shape[0]
        self.graphic = self.sp.add_line_stack(blk.data, steps=np.tile([0, self.spacing, 0], (n, 1)),
                                              colors="#74D6D1", thickness=1.0)
        self.origin = blk.t0                           # rebase: keep the picture still
        self.on_clock()


class FrameView:
    """One frame per time point: TsdTensor here; a video reader has the same shape."""
    def __init__(self, subplot, tensor, clock):
        self.t, self.d, self.clock, self.i = tensor.t, tensor.d, clock, -1
        self.graphic = subplot.add_image(np.asarray(self.d[0]), cmap="gray")
        clock.subscribe(self.on_clock)
    def on_clock(self):
        i = int(np.clip(np.searchsorted(self.t, self.clock.t, side="right") - 1, 0, len(self.t) - 1))
        if i != self.i:
            self.i = i
            self.graphic.data = np.asarray(self.d[i])


# ---------------------------------------------------------------- check with a lazy 1 h, 30 kHz source
FS, DUR, NCH, LAT = 30_000, 3600.0, 16, 0.05
N = int(FS * DUR)

class LazySine:
    shape, dtype, ndim = (N, NCH), np.dtype("float32"), 2
    def __init__(self): self.log = []
    def __len__(self): return N
    def __iter__(self): return (self[slice(j, j + 1)][0] for j in range(N))
    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return self[slice(k, k + 1)][0]
        i = np.arange(*k.indices(N))
        self.log.append(len(i)); time.sleep(LAT)
        return (40 * np.sin(2 * np.pi * 3000 * i[:, None] / FS + np.arange(NCH))).astype(np.float32)

lazy = LazySine()
lfp = nap.TsdFrame(t=np.arange(N) / FS, d=lazy, load_array=False)
vt = np.arange(0, DUR, 1 / 30)
movie = nap.TsdTensor(t=vt[:900], d=np.random.default_rng(0).random((900, 48, 64), dtype=np.float32))

fig = fpl.Figure(shape=(2, 1), size=(900, 600))
clock = Clock(0.0, DUR, span=1.0)
clock.set(t=100.0)
traces = TraceView(fig[0, 0], lfp, clock, spacing=100.0)
frames = FrameView(fig[1, 0], movie, clock)
fig.show()
print("rendercanvas", rendercanvas.__version__, "| fastplotlib", fpl.__version__, "| figure:", type(fig).__name__)

def frame(wait=0.0):
    t0 = time.perf_counter()
    clock.tick(); traces.update(); fig.canvas.draw()
    dt = time.perf_counter() - t0
    time.sleep(wait)
    return dt

def settle():
    for _ in range(40):
        frame(0.02)

settle(); lazy.log.clear()

# 1 s of real-time playback, 1 s window
clock.play(1.0); t_end = time.perf_counter() + 1.0; worst = 0.0; n = 0
while time.perf_counter() < t_end:
    worst = max(worst, frame(0.005)); n += 1
clock.pause(); settle()
print(f"playback 1 s, 1 s window: {n} frames, {len(lazy.log)} reads, {sum(lazy.log):,} rows; worst frame {worst*1000:.1f} ms; clock advanced to {clock.t:.3f}")

# pan by dragging the camera, as the controller would
lazy.log.clear(); worst = 0.0
for _ in range(5):
    lo, hi = fig[0, 0].x_range
    fig[0, 0].x_range = (lo + 0.05, hi + 0.05)
    worst = max(worst, frame())
print(f"5 pan steps of 50 ms: {len(lazy.log)} reads; worst frame {worst*1000:.1f} ms; clock.t {clock.t:.3f}; frame index {frames.i}")

# precision an hour in
clock.set(t=3599.0, span=0.005); settle()
x = traces.graphic.graphics[0].data.value[:, 0]
lo = (clock.t - clock.span / 2) - traces.origin
vis = x[(x >= lo) & (x <= lo + clock.span)]
print(f"t=3599 s, 5 ms window: origin {traces.origin:.4f}, block of {len(x)} points, {len(vis)} visible, "
      f"{len(np.unique(vis))} distinct x, x_range {tuple(round(float(v), 5) for v in fig[0, 0].x_range)}")
fig[0, 0].y_range = (-60, 100 * 3 + 60)
frame()
import zlib, struct
a = np.ascontiguousarray(fig.export_numpy(rgb=True)); h, w, _ = a.shape
ch = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)
open(f"{out}/own.png", "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
     + ch(b"IDAT", zlib.compress(b"".join(b"\x00" + a[i].tobytes() for i in range(h)))) + ch(b"IEND", b""))

# zoomed out: min/max decimation
lazy.log.clear(); clock.set(t=1800.0, span=60.0); settle()
x = traces.graphic.graphics[0].data.value
print(f"60 s window: block step {traces.loader.block.step}, {x.shape[0]} points per trace, reads {lazy.log}")
