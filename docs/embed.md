# Python and embedding

All that the mouse can do has a call, and an app of your own can move the plots and hear what happens in them.

![Plots without controls that play, pause, move and zoom by code](images/embed.webp)

```python
viewer = viz.show(session, controls=False)  # only the plots


def changed(change):
    if "time" in change:
        print(f"{change['time']:.2f} s")
    if change.get("selection"):
        name, item = change["selection"]
        print(f"{item} of {name}")


viewer.on_change(changed)
```

[embed.py](basics.md#in-your-own-app) takes the part of such an app.

## Move the viewer

This starts playback at the first trial and loops it at half speed. Here `trials` is the `IntervalSet` that the session shows.

```python
viewer = viz.show(session, center=19, span=14)
viewer.loop = trials.start[0], trials.end[0]
viewer.seek(trials.start[0])
viewer.play(speed=0.5)
```

Do it by hand first, then [copy the look as Python](controls.md#copy-as-python). The [API reference](reference/viewer.md) lists every call by topic. It is built from the docstrings, so it always matches the code.

## Embed a figure

- **Without controls** the plots take the whole figure. The bar, the rulers, the inspector, the menus, the corner tools and all keys are gone, and so are drags of names and borders. Pointing, clicks, double-clicks, Shift + drag, scrolling and drags of the plots work as [always](controls.md#pointer), except for Alt + scroll.
- **Your controls** call the viewer, such as `viewer.play()`, `viewer.seek(t)` or `viewer.span = 2`. The time of the cursor has no ruler to stand on, so show it yourself if it matters.
- **Changes** by hand, by playback and from Python all come to `on_change`, with or without controls. It gets the new values of `time`, `center`, `span`, `playing`, `range`, `selection`, `editing`, `edits`, `thresholds` and `threshold_methods` that differ from the last call. Setting a value that the viewer already has tells nothing, so a slider and the viewer can follow each other.
- **New results** of your own computation go in with `viewer.replace("bursts", found)`, so far for intervals only. The figure stays open and keeps its place.
- **Long work** belongs in another thread or process, because the function runs on the thread that draws. `on_change` returns a function that ends the calls.
- **Rest.** While nothing moves the figure draws once a second. Input and every call of the viewer wake it. After a change that you make to `viewer.figure` itself, call `viewer.figure.canvas.request_draw()` to see it at once.
- **In a web page** the figure is drawn in Python and sent as pictures, as with [data on a server](server.md). One Python process can show one figure there, and only the first page that opens it can move it.
- **Size.** In a notebook, `viewer.figure.canvas.set_logical_size(400, 200)` makes the figure small. `viewer.figure.canvas` is also the widget to put in a layout of `ipywidgets`.
