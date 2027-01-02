"""A figure in a web page: Python draws it and sends pictures, and both tell each other changes."""

import asyncio
import gc
import json
import logging
import math
import os
import re
import warnings
import webbrowser
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from socket import SO_REUSEADDR, SOL_SOCKET, socket
from string import Template
from time import monotonic

import numpy as np
from numba import njit

from .style.theme import palette
from .viewer import show

logger = logging.getLogger(__name__)
LOCAL = "http://127.0.0.1:*", "http://localhost:*"
NAMES = "127.0.0.1", "localhost"  # of this computer, with which a browser can ask
SETTINGS = "time", "span", "playing", "speed", "theme"  # what a message can change by itself
SETTLED = 0.2  # seconds without a new picture until the last one is sent in full
LONGEST = 1 << 20  # bytes of a message


class Page:
    """Show a figure in a web page, alone or inside a page of your own.

    Make the page before any other figure, because it decides how this process draws. It needs
    `pip install "viz[web]"`. One process has one page, and the page one figure at a time. All
    tabs that open it see the same picture, and the first one can move it.

    `port` is that of the `address`, or a free one. Only a browser on this computer can open
    it. The `parents` are the pages that can show this one in a frame, such as
    "https://lab.example". By default these are all on this computer.

    `on_message` is called with the `Viewer` and a dict, for the messages of such a page that
    viz does not know.
    """

    def __init__(self, *, port=0, parents=LOCAL, on_message=None):
        parents = (parents,) if isinstance(parents, str) else tuple(parents)
        for parent in parents:
            if not re.fullmatch(r"https?://[\w.-]+(:(\d+|\*))?", parent):
                raise ValueError(f"A parent is an origin like 'http://host:80', not {parent!r}")
        if not find_spec("uvicorn") or not find_spec("websockets"):
            raise ImportError('A page needs a web server: pip install "viz[web]"')
        os.environ["RENDERCANVAS_BACKEND"] = "http"
        from fastplotlib.utils.gui import GUI_BACKEND

        if GUI_BACKEND != "http":
            raise RuntimeError("Make the page in a new process, before the first figure")
        from rendercanvas.http import asgi

        # A canvas that closes leaves its connections open, which another one needs here.
        warnings.filterwarnings("ignore", "coroutine 'Queue.put' was never awaited")
        self._pictures = asgi
        self._socket, self._parents, self._on_message = _listen(port), parents, on_message
        self._changes = set()  # a queue for each browser that listens
        self._worker = ThreadPoolExecutor(1, "viz-jpeg")
        self._server = None
        self._viewer = None
        self._html = Template(Path(__file__).with_suffix(".html").read_text(encoding="utf-8"))

    @property
    def viewer(self):
        """The `Viewer` on show, or None before the first one."""
        return self._viewer

    def show(self, objects, **options):
        """Open a figure, with the options of `viz.show`, and return its `Viewer`.

        Another call puts the new figure in place of the last one. Tabs that are open show it
        at once. The last viewer is closed, and edits that were not saved are lost. If the new
        one cannot open, the last one stays.

        Call it in the thread that draws, such as from `on_message`.
        """
        from rendercanvas.http import loop

        last, answers = self._viewer, self._pictures._event_callback
        try:
            viewer = show(objects, **options)
        except Exception:
            self._pictures._event_callback = answers  # a new canvas takes it at once
            raise
        self._viewer = viewer
        _Aside(viewer.figure.canvas, self._worker)
        if last is not None:
            self._hand_over(last.figure.canvas)
            last.close()
            # Python would keep several closed figures of some 30 MB before it looks for them.
            loop.call_later(1, gc.collect)
        viewer.on_change(self.tell)
        self.tell(self._state())
        return viewer

    def _hand_over(self, canvas):
        """Tell the new canvas who is looking and how large, as the browsers did the last one."""
        clients = tuple(self._pictures._websockets)
        self._pictures._on_event({"type": "_clients_change", "ids": clients}, 0)
        if clients:
            width, height = canvas.get_physical_size()
            size = {"pwidth": width, "pheight": height, "ratio": canvas.get_pixel_ratio()}
            self._pictures._on_event({"type": "resize", **size}, clients[0])

    def _state(self):
        return {"ready": True, **self._viewer._state()}

    def tell(self, message):
        """Send a dict to the page around this one. Its values become JSON."""
        for changes in self._changes:
            changes.put_nowait(message)

    @property
    def address(self):
        """Where a browser finds the page, such as "http://127.0.0.1:8200/"."""
        return f"http://{NAMES[0]}:{self._socket.getsockname()[1]}/"

    def run(self, *, browser=False, idle=None):
        """Serve the page until Ctrl C or until its viewer is closed.

        `browser=True` opens a tab. With `idle` it also ends once no browser has shown the page
        for so many seconds.
        """
        if browser:
            webbrowser.open(self.address)
        try:
            asyncio.run(self.serve(idle=idle))
        except KeyboardInterrupt:
            pass

    async def serve(self, *, idle=None):
        """The same as `run`, inside an app that has its own asyncio loop."""
        import uvicorn

        options = {"log_level": "warning", "timeout_graceful_shutdown": 3}
        options["ws_per_message_deflate"] = False  # a JPEG gets no smaller, only later
        self._server = server = uvicorn.Server(uvicorn.Config(self, **options))
        watch = asyncio.create_task(self._watch(server, idle))
        try:
            await server.serve(sockets=[self._socket])
        finally:
            watch.cancel()
            if self._viewer is not None:
                self._viewer.close()

    async def _watch(self, server, idle):
        """End with the viewer on show, or once nobody has looked for so long.

        Rendercanvas takes Ctrl C for itself and closes all figures, so that ends here too.
        """
        seen = monotonic()
        while not server.should_exit:
            await asyncio.sleep(0.2)
            if self._pictures.get_count():
                seen = monotonic()
            closed = self._viewer is not None and self._viewer.figure.canvas.get_closed()
            if closed or (idle is not None and monotonic() - seen > idle):
                server.should_exit = True

    async def __call__(self, scope, receive, send):
        """Answer a browser, as an ASGI app."""
        if scope["type"] == "lifespan":
            return await self._pictures(scope, receive, send)
        heads = dict(scope["headers"])
        if not _ours(heads):
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close"})
            return await _answer(send, 403, "Another website asks")
        if scope["type"] == "websocket":
            return await self._pictures(scope, receive, send)
        match scope["method"], scope["path"]:
            case "GET", "/":
                return await self._page(send)
            case "GET", "/changes":
                return await self._tell_changes(receive, send)
            case "POST", "/message" if heads.get(b"content-type") == b"application/json":
                return await self._hear(receive, send)
        await self._pictures(scope, receive, send)

    async def _page(self, send):
        colors = palette("dark") if self._viewer is None else self._viewer.palette
        html = self._html.substitute(
            surface=colors.surface, text=colors.text, parents=json.dumps(self._parents)
        )
        await _answer(send, 200, html, "text/html", " ".join(self._parents))

    async def _hear(self, receive, send):
        body, more = b"", True
        while more:
            part = await receive()
            body, more = body + part.get("body", b""), part.get("more_body", False)
            if len(body) > LONGEST:
                return await _answer(send, 413, "The message is too long")
        try:
            message = json.loads(body)
            if not isinstance(message, dict):
                raise TypeError("A message is an object, such as {time: 3}")
            self._obey(message)
        except Exception as exc:  # noqa: BLE001 (the page that sent it hears why)
            if not isinstance(exc, TypeError | ValueError | LookupError):
                logger.exception("Could not do what the page asked for")
            return await _answer(send, 400, f"{type(exc).__name__}: {exc}")
        await _answer(send, 200)

    def _obey(self, message):
        """Apply the settings of a message, and pass on the rest."""
        viewer = self._viewer
        known = {name: message[name] for name in SETTINGS if name in message}
        rest = {name: value for name, value in message.items() if name not in known}
        if rest and self._on_message is None:
            raise ValueError(f"viz does not know {', '.join(rest)}")
        if viewer is None and known:
            raise ValueError("There is no figure yet")
        if "theme" in known:
            viewer.theme = known["theme"]
        if "speed" in known:
            viewer.speed = known["speed"]
        if "time" in known:
            viewer.seek(known["time"], known.get("span"))
        elif "span" in known:
            viewer.span = known["span"]
        if "playing" in known and bool(known["playing"]) != viewer.playing:
            viewer.play(viewer.speed) if known["playing"] else viewer.pause()
        if rest:
            self._on_message(viewer, rest)

    async def _tell_changes(self, receive, send):
        """A line for every change, for as long as the browser listens."""
        heads = [(b"content-type", b"text/event-stream"), (b"cache-control", b"no-cache")]
        await send({"type": "http.response.start", "status": 200, "headers": heads})
        # Something at once, or the browser does not know that it is connected.
        await send({"type": "http.response.body", "body": b":\n\n", "more_body": True})
        changes, gone = asyncio.Queue(), asyncio.create_task(_left(receive))
        if self._viewer is not None:
            changes.put_nowait(self._state())
        self._changes.add(changes)
        try:
            while not gone.done() and not (self._server and self._server.should_exit):
                try:
                    change = await asyncio.wait_for(changes.get(), 0.5)
                except TimeoutError:
                    continue
                line = f"data: {json.dumps(_plain(change))}\n\n".encode()
                await send({"type": "http.response.body", "body": line, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
        finally:
            self._changes.discard(changes)
            gone.cancel()


class _Aside:
    """Make the JPEGs of a canvas in another thread, while the next picture is drawn.

    On a screen of high resolution this and the browser take longer than the drawing. While
    pictures follow each other they are sent at half the size there, and the last one again
    in full.

    One picture can wait for its turn. Those here count as on their way to the browser, because
    rendercanvas drops one that is ready while the browser still has too many.
    """

    def __init__(self, canvas, worker):
        self._canvas, self._worker = canvas, worker
        self._busy, self._waiting = False, None
        self._blurred = None  # the pixels of the last picture, if it went out at half the size
        self._taken = 0.0  # when that was
        self._send, self._draw = canvas._rc_present_bitmap, canvas._maybe_draw
        canvas._encoding_params["codec"] = "array"  # a copy of the pixels as they are
        canvas._rc_present_bitmap, canvas._maybe_draw = self._take, self._maybe_draw

    def _maybe_draw(self):
        canvas = self._canvas
        sent = canvas._frame_info_per_client.get(canvas._active_client)
        there = sent["sent"] - sent["confirmed"] if sent else 0
        if self._waiting is None and there + self._busy < canvas._max_buffered_frames:
            self._draw()
        else:
            canvas._pending_maybe_draw = False

    def _take(self, *, data, **_):
        from rendercanvas.http import loop

        last, self._taken = self._taken, monotonic()
        small = self._taken - last < SETTLED and self._canvas.get_pixel_ratio() >= 1.5
        self._blurred = data if small else None
        if small:
            loop.call_later(SETTLED, self._sharpen)
        self._waiting = data, small
        self._start()

    def _sharpen(self):
        if self._blurred is not None and monotonic() - self._taken >= SETTLED * 0.9:
            self._waiting, self._blurred = (self._blurred, False), None
            self._start()

    def _start(self):
        if not self._busy and self._waiting is not None:
            self._busy, waiting, self._waiting = True, self._waiting, None
            self._worker.submit(self._encode, *waiting)
        self._canvas._schedule_maybe_draw()

    def _encode(self, data, small):
        from rendercanvas.core.encoders import encode_jpeg
        from rendercanvas.http import loop

        try:
            done = encode_jpeg(_halved(data) if small else data)
        except Exception:
            logger.exception("Could not make a JPEG of the figure")
            done = None
        loop.call_soon_threadsafe(self._finish, done)

    def _finish(self, data):
        self._busy = False
        if self._canvas.get_closed():
            return
        if data is not None:
            self._send(data=data, format="rgba-u8", encoding="jpeg")
        self._start()


def _halved(pixels):
    """The mean of every two by two pixels, which are RGBA in bytes."""
    high, wide = pixels.shape[0] // 2, pixels.shape[1] // 2
    out = np.empty((high, wide), np.uint32)
    _average(np.ascontiguousarray(pixels).view(np.uint32)[..., 0], out)
    return out.view(np.uint8).reshape(high, wide, 4)


@njit(cache=True, nogil=True)
def _average(pixels, out):
    """Add two of the four bytes of a pixel at once, each with room for the sum of four."""
    mask, half = np.uint32(0x00FF00FF), np.uint32(0x00020002)
    two, eight = np.uint32(2), np.uint32(8)
    for y in range(out.shape[0]):
        top, low = pixels[2 * y], pixels[2 * y + 1]
        for x in range(out.shape[1]):
            a, b, c, d = top[2 * x], top[2 * x + 1], low[2 * x], low[2 * x + 1]
            even = (a & mask) + (b & mask) + (c & mask) + (d & mask) + half
            odd = ((a >> eight) & mask) + ((b >> eight) & mask)
            odd += ((c >> eight) & mask) + ((d >> eight) & mask) + half
            out[y, x] = ((even >> two) & mask) | (((odd >> two) & mask) << eight)


def _listen(port):
    """Take the port at once, so that a browser that is early waits."""
    place = socket()
    if os.name != "nt":
        # A port that was in use a moment ago is fine. Windows would share one still in use.
        place.setsockopt(SOL_SOCKET, SO_REUSEADDR, 1)
    try:
        place.bind((NAMES[0], port))
        place.listen()
    except OSError as exc:
        place.close()
        raise OSError(f"Port {port} is taken. Leave it out for a free one") from exc
    return place


def _ours(heads):
    """Whether the page itself asks, and no other website that the same browser has open.

    The port can be that of a tunnel, so it only has to be the same in both.
    """
    host = heads.get(b"host", b"").decode("latin-1")
    origin = heads.get(b"origin", b"").decode("latin-1")
    return host.rpartition(":")[0] in NAMES and origin in ("", f"http://{host}")


async def _left(receive):
    while (await receive())["type"] != "http.disconnect":
        pass


async def _answer(send, status, text="", kind="text/plain", parents=None):
    heads = {"content-type": f"{kind}; charset=utf-8", "cache-control": "no-store"}
    if parents is not None:
        heads["content-security-policy"] = f"frame-ancestors {parents or "'none'"}"
    heads = [(name.encode(), value.encode()) for name, value in heads.items()]
    await send({"type": "http.response.start", "status": status, "headers": heads})
    await send({"type": "http.response.body", "body": text.encode()})


def _plain(value):
    """A value as JSON has it: lists, text and numbers, and null for one that is not finite."""
    if isinstance(value, Mapping):
        return {str(name): _plain(item) for name, item in value.items()}
    if isinstance(value, np.ndarray | np.generic):
        value = value.tolist()
    if isinstance(value, list | tuple | set | frozenset):
        return [_plain(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value if value is None or isinstance(value, str | int) else str(value)
