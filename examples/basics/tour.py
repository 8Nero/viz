"""Play the steps of a basic example, one after the other, in its open window."""

import linecache


def take(steps):
    """Take the next step and return its code, or None after the last one."""
    frame, before = steps.gi_frame, steps.gi_frame.f_lineno
    try:
        next(steps)
    except StopIteration:
        return None
    lines = linecache.getlines(steps.gi_code.co_filename)[before : frame.f_lineno - 1]
    return "\n".join(line.strip() for line in lines if line.strip())


def play(steps, pause=3.0):
    """Take a step, print its code and go on after some seconds."""
    import fastplotlib as fpl  # only now, because viz has to come first on macOS

    code = take(steps)
    if code is not None:
        print(code, flush=True)
        fpl.loop.call_later(pause, play, steps, pause)
