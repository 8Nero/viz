# Inputs

A session maps names to Pynapple objects and videos. The guide shows [settings beside the data](../session.md#settings-beside-the-data).

## Data with settings

- `color`, `cmap` and `limits` are those of [`set_color`][viz.Viewer.set_color], and `color_by` is its `by`.
- `sort_by` is the `field` of [`Viewer.sort_by`][viz.Viewer.sort_by], with the same `descending`.
- A `unit` labels the values without rescaling them. For probabilities it is the unit of the columns, such as the `cm` of a decoded position.
- Values in `rad` or `deg` are angles. Their colors and their mean in an image go around the circle, and a line breaks where they start over.

::: viz.Traces

::: viz.Image

::: viz.Areas

::: viz.Path

::: viz.Raster

::: viz.Intervals

## Videos and probes

::: viz.Video

::: viz.Probe
