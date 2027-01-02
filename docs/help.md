# When nothing draws

viz draws with the graphics card, through [WGPU](https://wgpu-py.readthedocs.io/en/stable/start.html). This lists what it can draw with:

```python
import viz  # before fastplotlib
import fastplotlib as fpl

adapters = fpl.enumerate_adapters()
for adapter in adapters:
    print(adapter.summary)
```

| What you see | What helps |
|---|---|
| `could not enumerate any adapters` or `No suitable graphics adapter found` | There is no driver. Install that of your graphics card. On Linux add `mesa-vulkan-drivers`, which also draws without a card. |
| `The DISPLAY environment variable is missing`, then `ZeroDivisionError` | There is no screen, as on a server. Use viz [in your browser](server.md). |
| The page in the browser says **Disconnected** | Install `websockets` beside `uvicorn`, and start again. |
| It draws, but slowly | A name with `llvmpipe` or `CPU` means that the processor does the work. Install the driver of your card, or choose another adapter. |
| Wrong colors, flicker or a crash | Update the driver of your card. |

To choose one from this list, call `fpl.select_adapter(adapters[1])` at the start of your script, before the first `viz.show`.

fastplotlib has more on [drivers and adapters](https://www.fastplotlib.org/ver/dev/user_guide/gpu.html). If a file or a view cannot be read instead, see [when something cannot be read](controls.md#when-something-cannot-be-read).
