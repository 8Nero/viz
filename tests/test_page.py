"""A figure in a web page: what a browser sees, tells and hears, and who may ask.

Each page has a process of its own, because it decides how the process draws. Instead of a
browser the tests send what its scripts would send.
"""

import json
import os
import signal
import subprocess
import sys
from http.client import HTTPConnection
from io import BytesIO
from time import monotonic

import pytest

pytest.importorskip("uvicorn")
connect = pytest.importorskip("websockets.sync.client").connect

SERVER = """
import numpy as np, pynapple as nap, viz

def session(stop):
    t = np.linspace(0, stop, 2001)
    return {"speed": nap.Tsd(t=t, d=np.sin(t))}

def asked(viewer, message):
    if "stop" in message:
        page.show(session(message["stop"]), theme="light")
    elif "broken" in message:
        page.show({"speed": "no data"})
    else:
        page.tell({"heard": message})

page = viz.Page(on_message=asked, parents="https://lab.example")
page.show(session(20), center=5, span=4)
print(page.address, flush=True)
page.run(idle=IDLE)
"""


class Browser:
    def __init__(self, address, socket):
        self.host = address.removeprefix("http://").rstrip("/")
        self.socket = socket
        self.resize(320, 200)
        listening = HTTPConnection(self.host, timeout=20)
        listening.request("GET", "/changes")
        self.changes = listening.getresponse()

    def resize(self, width, height, ratio=1):
        size = {"type": "resize", "pwidth": width, "pheight": height, "ratio": ratio}
        self.socket.send(json.dumps(size))

    def picture(self, until):
        """The next picture for which this is true, as an array."""
        from simplejpeg import decode_jpeg

        deadline = monotonic() + 20
        while monotonic() < deadline:
            message = json.loads(self.socket.recv(timeout=20))
            if message["type"] != "framebufferdata":
                continue
            image = decode_jpeg(BytesIO(self.socket.recv(timeout=20)).getvalue())
            seen = {"type": "_framefeedback", **{k: message[k] for k in ("index", "timestamp")}}
            self.socket.send(json.dumps(seen))
            if until(image):
                return image
        pytest.fail("No such picture came")

    def ask(self, method="POST", path="/message", body=None, **heads):
        connection = HTTPConnection(self.host, timeout=20)
        heads = {"Content-Type": "application/json"} | {
            name.replace("_", "-"): value for name, value in heads.items()
        }
        connection.request(method, path, json.dumps(body), heads)
        answer = connection.getresponse()
        return answer.status, answer.read().decode(), answer.headers

    def hears(self, name):
        """The next change with this name."""
        while line := self.changes.readline():
            if line.startswith(b"data: "):
                change = json.loads(line.removeprefix(b"data: "))
                if name in change:
                    return change
        pytest.fail("The page has stopped")


def dial(address, origin=None):
    """Connect as the page does, or as one of another origin."""
    here = address.rstrip("/")
    return connect(here.replace("http", "ws") + "/", proxy=None, origin=origin or here)


def serve(idle=None):
    env = {k: v for k, v in os.environ.items() if k != "RENDERCANVAS_FORCE_OFFSCREEN"}
    code = SERVER.replace("IDLE", repr(idle))
    return subprocess.Popen(
        [sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True
    )


@pytest.fixture(scope="module")
def address():
    process = serve()
    yield process.stdout.readline().strip()
    process.kill()
    process.wait()


@pytest.fixture
def browser(address):
    with dial(address) as socket:
        browser = Browser(address, socket)
        yield browser
        browser.changes.close()


def test_an_open_page_takes_another_session_at_its_own_size(browser):
    dark = browser.picture(lambda image: image.shape[:2] == (200, 320))
    assert dark.mean() < 80 and browser.hears("ready")["ready"]
    assert browser.ask(body={"stop": 30})[0] == 200
    light = browser.picture(lambda image: image.mean() > 150)
    assert light.shape == dark.shape
    assert browser.hears("ready")["span"] == 10
    # It answers the one that is on show now, and still gets its pictures.
    assert browser.ask(body={"time": 25})[0] == 200
    assert browser.hears("time")["time"] == 25
    browser.resize(300, 100)
    browser.picture(lambda image: image.shape[:2] == (100, 300))


def test_pictures_of_a_fine_screen_are_smaller_until_things_rest(browser):
    browser.resize(640, 400, ratio=2)
    browser.picture(lambda image: image.shape[:2] == (400, 640))
    browser.ask(body={"playing": True})
    browser.picture(lambda image: image.shape[:2] == (200, 320))
    browser.ask(body={"playing": False})
    browser.picture(lambda image: image.shape[:2] == (400, 640))


def test_a_session_that_cannot_open_leaves_the_last_one(browser):
    browser.picture(lambda image: True)
    status, text, _ = browser.ask(body={"broken": True})
    assert status == 400 and "speed must be" in text
    browser.resize(280, 120)
    browser.picture(lambda image: image.shape[:2] == (120, 280))


def test_messages_set_the_clock_and_others_go_to_the_app(browser):
    browser.hears("ready")
    assert browser.ask(body={"time": 3, "span": 2, "speed": 0.5, "playing": True})[0] == 200
    change = browser.hears("playing")
    assert change["playing"] and change["span"] == 2
    browser.ask(body={"playing": False, "unit": 7})
    assert browser.hears("heard")["heard"] == {"unit": 7}
    status, text, _ = browser.ask(body={"time": "late"})
    assert status == 400 and "TypeError" in text


def test_no_other_website_gets_in(address, browser):
    ours = f"http://{browser.host}"
    assert browser.ask(body={"time": 1}, Origin=ours)[0] == 200
    assert browser.ask(body={"time": 1}, Origin="http://localhost:1")[0] == 403
    assert browser.ask(body={"time": 1}, Host="evil.example:80")[0] == 403
    # A form of another website can send this one without asking first.
    assert browser.ask(body={"time": 1}, Content_Type="text/plain")[0] == 404
    with pytest.raises(Exception, match="403"), dial(address, "http://evil.example"):
        pass
    _, html, heads = browser.ask("GET", "/")
    assert heads["Content-Security-Policy"] == "frame-ancestors https://lab.example"
    assert '["https://lab.example"]' in html


def test_ctrl_c_ends_a_page_that_is_open():
    process = serve()
    with dial(process.stdout.readline().strip()) as socket:
        socket.recv(timeout=20)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=20) == 0


def test_a_page_ends_once_nobody_looks():
    process = serve(idle=0.5)
    with dial(process.stdout.readline().strip()) as socket:
        socket.recv(timeout=20)
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout=2)
    assert process.wait(timeout=20) == 0
