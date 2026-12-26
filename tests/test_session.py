"""Moving views, pointing, stepping and playback in one session, and in no order at all."""

import random

import numpy as np
import pynapple as nap
import pytest

from tests._offscreen import (
    carry,
    click,
    drag,
    draw,
    open_viewer,
    overlaid,
    place,
    point,
    send,
    strike,
    told,
)

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def session():
    t = np.arange(0, 60, 0.01)
    objects = {
        "path": nap.TsdFrame(t, np.c_[np.sin(t), np.cos(t)], columns=["x", "y"]),
        "speed": nap.Tsd(t, t),
        "units": nap.TsGroup({i: nap.Ts(np.arange(0.25 + i / 10, 60, 0.5)) for i in range(4)}),
        "signals": nap.TsdFrame(t, np.random.default_rng(0).normal(size=(len(t), 3))),
        "licks": nap.Ts(np.arange(1, 60, 1.7)),
        "laps": nap.IntervalSet(
            np.arange(0, 50, 5), np.arange(3, 53, 5), metadata={"side": [*"LR"] * 5}
        ),
    }
    with open_viewer(objects, center=20, span=10) as v:
        v.set_state_space("path", "x", "y", reference=nap.IntervalSet(0, 60))
        draw(v)
        yield v


def test_every_gesture_keeps_to_the_plot_where_a_moved_view_lies(session):
    v = session
    speed, units = v.views["speed"], v.views["units"]
    left, top, width, height = speed.subplot.viewport.rect
    carry(v, units, left + width - 20, top + height / 2)
    narrow = units.subplot.viewport.rect[2]
    assert narrow == pytest.approx(width / 2, abs=1) and v._pixels > 1.9 * narrow
    pixel = v.span / narrow
    for name in "speed", "units":
        assert told(v, "speed", 21).startswith("speed  21")
        x, y = place(v, name, 20, 0.9)
        drag(v, y, x, x - 50)
        assert v.center == pytest.approx(20 + 50 * pixel)
        v.center = 20
        draw(v)
    # A click finds the spike in the narrow plot, and the arrows go on from it.
    click(v, (place(v, "units", 21.25, units.row_center(0)),) * 2)
    assert (units.picked, v.time, v.center) == (0, 21.25, 20)
    strike(v, "ArrowRight")
    assert v.time == 21.75
    # A measured time ends with the window, even over the neighbor.
    x, y = place(v, "speed", 19)
    drag(v, y, x, place(v, "units", 18)[0], held=("Shift",))
    assert v.range == pytest.approx((19, 25), abs=pixel) and v.focused is speed
    x, y = place(v, "units", 22)
    point(v, x, y)
    t = v.controls.pointer
    send(v, "wheel", x=x, y=y, dx=0, dy=-200)
    draw(v)
    assert v.span < 10 and v.controls.pointer == pytest.approx(t)
    v.play()
    for size in (900, 500), (1280, 800):
        v.figure.canvas.set_logical_size(*size)
        v.figure.canvas.draw()
        assert v.error is None and list(v.placed.views) == v.layout.shown
    v.pause()


def test_a_trace_on_a_raster_has_its_value_and_its_dots(session):
    v = session
    carry(v, v.views["speed"], *place(v, "units", 20))
    assert told(v, "units", 22, row=1).endswith("speed  22.0 a.u.")
    units = v.views["units"]
    line = units.layers["speed"]
    top, height = units.lane
    dots = [args[0] for name, args in overlaid(v) if name == "add_circle_filled"]
    for t in v.time, v.controls.pointer:
        y = top + height * (0.5 - (t - line.own.center) / line.own.spacing)
        x = units.x(t, v._window)
        assert any(np.allclose(dot, (x, y), atol=1) for dot in dots)


def test_a_selected_interval_is_there_as_long_as_a_tint_shows_it(session):
    v = session
    click(v, (place(v, "laps", 21),) * 2)
    v.maximize("signals")
    draw(v)
    strike(v, "ArrowRight")
    assert v._picked_interval == (25, 28) and v.time == 25
    strike(v, "l", "l")
    assert v.loop == (25, 28)
    strike(v, "Escape")  # the tint loses its light before the others come back
    assert v.selected is None and v.maximized is v.views["signals"]
    v.loop = None
    strike(v, "l", "l")  # the lap at the cursor, though its own view is not on screen
    assert v.loop == v._picked_interval == (25, 28)


def test_the_words_in_front_of_a_band_do_not_lie_on_its_label(session):
    v = session
    v.group_intervals("laps", "side")
    point(v, *place(v, "laps", 21))
    draw(v)
    _, top, _, height = v.views["laps"].subplot.viewport.rect
    calls = [args for name, args in overlaid(v) if name == "add_text" and len(args) == 3]
    texts = sorted((x, text) for (x, y), _, text in calls if top <= y < top + height)
    assert [text for _, text in texts][:5] == ["laps", "4", "3.00", "s", "R"]


def test_no_gesture_loses_a_view_or_fails(session):
    v, rng = session, random.Random(0)
    canvas, hidden, hide = v.figure.canvas, set(), v.hide
    v.hide = lambda name: (hidden.add(name), hide(name))
    x, y, held, down = 300, 100, (), False
    keys = "ArrowLeft ArrowRight ArrowUp ArrowDown Home End Backspace Escape l f i + - ?"

    def pointer(kind):
        buttons = (1,) if down else ()
        button = int(kind != "pointer_move")
        fields = {"x": x, "y": y, "button": button, "buttons": buttons, "modifiers": held}
        canvas.submit_event({"event_type": kind, **fields})

    for _ in range(300):
        shown = set(v.layout.shown)
        hidden.clear()
        action = rng.choice(["move", "move", "press", "press", "key", "scroll", "other"])
        if action == "press" and not down:
            places = [(q[0] + 16, q[1] + min(14, q[3] / 2)) for q in v.placed.views.values()]
            places += [(q.rect[0], q.rect[1]) for q in v.placed.borders]
            x, y = rng.choice([(x, y), *places])
            pointer("pointer_move")
            canvas.draw()
        if action == "press":
            down = not down
            pointer("pointer_down" if down else "pointer_up")
        elif action == "move":
            x, y = (rng.uniform(0, q) for q in canvas.get_logical_size())
            pointer("pointer_move")
        elif action == "key":
            held = rng.choice([(), (), ("Shift",), ("Alt",)])
            canvas.submit_event(
                {"event_type": "key_down", "key": rng.choice(keys.split()), "modifiers": ()}
            )
        elif action == "scroll":
            fields = {"x": x, "y": y, "dx": rng.uniform(-90, 90), "dy": rng.uniform(-90, 90)}
            canvas.submit_event({"event_type": "wheel", "modifiers": held, **fields})
        else:
            rng.choice(
                [
                    v.play,
                    v.pause,
                    lambda: canvas.set_logical_size(rng.choice([700, 1280]), 800),
                    lambda: v.show(rng.choice([*v.views])),
                ]
            )()
        canvas._process_events()
        canvas.draw()
        assert v.error is None
        assert shown - set(v.layout.shown) <= hidden  # by a button, or on top of another
        assert v.maximized or list(v.placed.views) == v.layout.shown
        assert v.range is None or v.selected is None
        for name, rect in v.placed.views.items():
            assert v.views[name].subplot.viewport.rect == pytest.approx(rect, abs=0.51)
