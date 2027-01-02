# Get started

## Install

viz needs Python 3.12 or later.

```sh
uv add git+https://github.com/8Nero/viz        # in a uv project
pip install git+https://github.com/8Nero/viz   # in any other environment
```

On Linux without a GPU, install a software renderer too, such as `mesa-vulkan-drivers` on Debian and Ubuntu. If a window stays empty, see [when nothing draws](help.md).

## Try an example

Clone the repository and open a synthetic session.

```sh
git clone https://github.com/8Nero/viz
cd viz
uv run examples/basics/quickstart.py
```

- **Space** plays. Drag to move the window, scroll to zoom and click to move the cursor.
- Click the name of a plot to change how it looks, or drag the name to move the plot.
- **D** shows the whole session. **/** finds anything and **?** lists all keys.

There are more [basics](basics.md) like this one, and [use cases](use-cases.md) with published recordings of head-direction cells, grid cells, ripples, theta, a tracked mouse, a decision task, a Neuropixels probe, calcium imaging, a running rat and a reaching monkey.

## Open your own data

Give `viz.show` a dictionary of names and Pynapple objects. All times are in seconds on one clock.

```python
import numpy as np
import pynapple as nap
import viz

if __name__ == "__main__":
    t = np.arange(0, 60, 0.01)
    session = {
        "speed": nap.Tsd(t=t, d=10 + 5 * np.sin(t)),
        "events": nap.Ts(t=[0.2, 0.9, 1.1, 2.6, 3.4]),
        "trials": nap.IntervalSet(start=[0, 2], end=[1.5, 4]),
    }
    viewer = viz.show(session)
    viz.run()
```

In a notebook, end the cell with `viewer` and leave out `viz.run()`. An NWB file opens with `viz.show(nap.load_file(path))`, and a NeuroBlueprint project with the [`viz` command](project.md). If the data is on a server, use viz there [in your browser](server.md).

Next, see what else you can [show](session.md) and the [controls](controls.md).
