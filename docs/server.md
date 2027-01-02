# Data on a server

Run viz on the server where the data is and use it in your browser. Python draws there and sends pictures, so the recording stays where it is.

On your computer, connect with a tunnel:

```sh
ssh -L 60649:localhost:60649 you@server
```

In that terminal, start a script or the [`viz` command](project.md):

```sh
pip install uvicorn websockets   # once, beside viz
RENDERCANVAS_BACKEND=http python script.py
RENDERCANVAS_BACKEND=http viz 23 2
```

Then open <http://localhost:60649> in your browser. With uv, start it with `uv run --with uvicorn --with websockets script.py` and install nothing.

- **The page** has all plots, keys and gestures. Drag its lower right corner to make it larger.
- **The end.** Closing the page leaves Python running, so you can open it again. **Ctrl C** in the terminal ends it.
- **One figure.** A process shows one figure there. If several pages open it, the first one controls it.
- **Another port.** If someone else on the server already uses this one, call `fpl.loop.run(port=60650)` instead of `viz.run()`, with `import fastplotlib as fpl` after `import viz`. The tunnel is then `-L 60650:localhost:60650`.
- **Who can see it.** The page has no password. Only the server itself and your tunnel reach it, but that includes everyone with an account on the server.
- **Copy as Python** has no clipboard there. Short lines show in the window instead.

## In a notebook

A notebook on the server needs none of this. End the cell with `viewer`, as on [your own computer](start.md#open-your-own-data), and the plots come through the notebook.
