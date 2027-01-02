# Python and embedding

## Python API

This script starts playback at the first trial and loops it at half speed. Here `trials` is the `IntervalSet` that the session shows.

```python
viewer = viz.show(session, center=19, span=14)
viewer.loop = trials.start[0], trials.end[0]
viewer.seek(trials.start[0])
viewer.play(speed=0.5)
```

The [API reference](reference/viewer.md) lists every call by topic. It is built from the docstrings, so it always matches the code.

## Embed a figure

A figure can be a small part of an app of your own, which brings the buttons and sliders itself.

```python
viewer = viz.show(session, controls=False)


def changed(change):
    if "time" in change:
        print(f"{change['time']:.2f} s")
    if change.get("selection"):
        name, item = change["selection"]
        print(f"{item} of {name}")


viewer.on_change(changed)
```

- **Without controls** the plots take the whole figure. The bar, the rulers, the inspector, the menus, the corner tools and all keys are gone, and so are drags of names and borders. Pointing, clicks, double-clicks, Shift + drag, scrolling and drags of the plots work as [always](controls.md#pointer), except for Alt + scroll.
- **Your controls** call the viewer, such as `viewer.play()`, `viewer.seek(t)` or `viewer.span = 2`. The time of the cursor has no ruler to stand on, so show it yourself if it matters.
- **Changes** by hand, by playback and from Python all come to `on_change`, with or without controls. It gets the new values of `time`, `center`, `span`, `playing`, `range`, `selection`, `editing`, `edits`, `thresholds` and `threshold_methods` that differ from the last call. Setting a value that the viewer already has tells nothing, so a slider and the viewer can follow each other.
- **New results** of your own computation go in with `viewer.replace("bursts", found)`, so far for intervals only. The figure stays open and keeps its place.
- **Long work** belongs in another thread or process, because the function runs on the thread that draws. `on_change` returns a function that ends the calls.
- **Rest.** While nothing moves the figure draws once a second. Input and every call of the viewer wake it. After a change that you make to `viewer.figure` itself, call `viewer.figure.canvas.request_draw()` to see it at once.
- **Size.** In a notebook, `viewer.figure.canvas.set_logical_size(400, 200)` makes the figure small. `viewer.figure.canvas` is also the widget to put in a layout of `ipywidgets`.

## A figure in a web page

Python draws the figure and sends pictures to the browser, as in a notebook. This needs a web server, which `pip install "viz[web]"` brings along. `viz 23 2 --web` opens a session of a [project](session.md#load-a-neuroblueprint-session) this way. In Python, make the page first:

```python
if __name__ == "__main__":
    page = viz.Page(port=8200)
    page.show(session, span=10)
    page.run(browser=True)
```

- **Another session.** Call `page.show` again. Tabs that are open show the new figure in place of the last one, without a reload. Save edits before, because this closes the last viewer.
- **Close the tab** and the process goes on, so the figure is back at once and where it was. Pass `idle=300` to end it after five minutes without a tab.
- **Several tabs** see the same picture, and the first one can move it. For two figures at once start two processes, each with a page.
- **On a screen of high resolution** the pictures have half the size while something moves, which is faster. They are sharp again 0.2 s after it stops.
- **On another computer.** The page answers only a browser on its own computer, because it asks for no password. Use a tunnel, such as `ssh -L 8200:localhost:8200 lab`.
- **In your own app** `await page.serve()` runs it in an asyncio loop that is there already. The time to the first picture is mostly Python loading its packages. To save it, make a `viz.Page` in a process of its own before you know the session.

### Inside a page of your own

Put the address in a frame, and send messages to it once it is ready.

```html
<iframe id="viz" src="http://127.0.0.1:8200/"></iframe>
<script>
  const frame = document.getElementById('viz').contentWindow
  const origin = 'http://127.0.0.1:8200'
  addEventListener('message', ({ source, data }) => {
    if (source !== frame) return
    if (data.ready) frame.postMessage({ time: 19, span: 5 }, origin)
    if (data.time != null) console.log(data.time)
  })
</script>
```

- **To viz** go `time`, `span`, `playing`, `speed` and `theme`. Any other message goes to the function that you pass as `on_message`, which can call every method of the viewer:

    ```python
    def asked(viewer, message):
        if "unit" in message:
            viewer.set_color("units", {message["unit"]: "yellow"})


    page = viz.Page(on_message=asked)
    ```

- **From viz** come the same changes as to `on_change`. A click on a unit tells `selection: ["units", 14]`, the view and the original ID, and letting go tells `selection: null`. `ready: true` comes with all of them when the page opens and after each `page.show`, and `ready: false` when Python has stopped. A message that failed brings an `error`. Send your own with `page.tell({"found": 12})`.
- **Other websites** cannot show the page or ask it for anything. Pages on the same computer can. Name any other one in `parents`, such as `viz.Page(parents="https://lab.example")`.
