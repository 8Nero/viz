# Colors and sizes

One call colors an input wherever it is drawn. Colors belong to the rows and labels, so they stay when you sort or filter.

![A raster that gets colored by region, sorted by depth, placed on a scale of depths and filtered by rate](images/units.webp)

```python
viewer = viz.show({"units": units, "speed": speed})
viewer.set_color("units", by="region")                     # a metadata field
viewer.set_color("units", {"CA1": "tomato"}, by="region")  # one of its labels
viewer.set_color("units", {12: "gold"})                    # only this unit
viewer.set_color("units")                                  # viz decides again
viewer.set_color("speed", "tomato")                        # one color
viewer.set_color("speed", cmap="crameri:batlow", limits=(0, 40))  # its values
```

The [inspector](inspector.md) has the same choices under **Color**. Rest the pointer on a color or a map to see it in the plots, and click to keep it. [units.py](basics.md#units) takes some of these steps.

## What a color can follow

| Input | Automatic | What `by` can follow |
|---|---|---|
| `Tsd` | One color | `"value"` |
| Traces of a `TsdFrame` | One color, `"each"` for states | `"each"` or a metadata field |
| Image | `"value"` | |
| Areas | `"each"` | A metadata field |
| Path | One color | `"time"` along the trail or the name of a `Tsd` input |
| `TsGroup` | One color | `"each"` or a metadata field |
| `Ts` | One color | |
| `IntervalSet` | Its label, else one color | `"length"` or a metadata field |
| Pose of a video | `"each"` | |
| Probe | The `"rows"` of the input that it [shows](probes.md), else `"y_um"` | `"rows"`, `"shank"`, `"x_um"` or `"y_um"` |

## Maps and limits

- `cmap` takes any map that [cmap](https://cmap-docs.readthedocs.io) knows, by a name such as `"viridis"`, `"viridis_r"` or `"colorbrewer:set2"`, a list of colors or a `cmap.Colormap`. `"viz"` holds the label colors of the theme, and `"probe1"` to `"probe4"` the shades for the shanks of a [probe](probes.md).
- Without `cmap`, the values decide: separate colors for labels, coolwarm for values around zero, inferno for probabilities, viridis for other numbers and a cyclic map for angles. An input with the unit `rad` or `deg` is an angle. So is a metadata field whose name says so, such as `preferred_direction` or `phase_deg`. The colors of an angle span one turn unless you pass `limits`.
- `limits` are the values at the ends of the map. Values beyond them take the color at the end, and a cyclic map starts over there. Without limits a field spans all of its values, or for lengths all but the longest 3%. An image and a line colored by its values span [the whole session](images.md#images).

## Labels

- Fields with the same labels give them the same colors in every input, until you choose others for one of them. A field whose labels are all [states](images.md#probabilities) has the colors of these states.
- A dict colors only what it names, whatever the others follow. Its keys are columns, units, body parts or the labels of intervals. With `by="region"` they are the labels of that field. `None` takes a color back.
- Missing values are grey. Lines, ticks and bands leave out the part of a map that would vanish against the background.
- An image, the traces and the path of one frame keep separate choices.

## Sizes and shapes

```python
viewer.set_marks("units", height=0.6, width=2)
viewer.set_marks("speed", shape="steps", width=1.5, opacity=0.7)
```

`viewer.set_marks` sets factors on the automatic sizes, so that the marks still follow the plot when it changes. What you leave out is automatic. The inspector has them under **Style**.

`shape` draws traces as a `"line"`, as `"steps"` that hold each value, or as `"dots"` alone. A window with more than two samples per pixel always shows the line. Videos take `brightness` and `contrast`, intervals only `opacity`.
