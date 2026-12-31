"""Pynapple data together with how to draw it. Each option stands for a call of the viewer."""

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, fields
from typing import ClassVar

import pynapple as nap

from .probe import Probe


@dataclass(frozen=True, eq=False)
class Input:
    """Data to pass to `viz.show` in place of the bare Pynapple object.

    The data can be another input, such as one of `viz.load_session`. Only its unit and its
    probe stay, unless you give others. `cmap` and `limits` are those of `Viewer.set_color`.
    """

    takes: ClassVar[tuple] = ()
    unit: ClassVar[None] = None
    probe: ClassVar[None] = None

    data: object
    _: KW_ONLY
    cmap: object = None
    limits: tuple[float, float] | None = None

    def __post_init__(self):
        if isinstance(self.data, Input):
            given = self.data
            object.__setattr__(self, "data", given.data)
            for name in {"unit", "probe"} & {field.name for field in fields(self)}:
                if getattr(self, name) is None:
                    object.__setattr__(self, name, getattr(given, name))
        if not isinstance(self.data, self.takes):
            types = " or ".join(kind.__name__ for kind in self.takes)
            raise TypeError(
                f"viz.{type(self).__name__} is for {types} data, not {type(self.data).__name__}"
            )

    def _apply(self, viewer, name):
        """Make the calls that the options stand for, once the view is there."""
        self._draw(viewer, name)
        self._color(viewer, name, {"cmap": self.cmap, "limits": self.limits})

    def _draw(self, viewer, name):
        raise NotImplementedError

    def _color(self, viewer, name, options):
        if any(option is not None for option in options.values()):
            viewer.set_color(name, **options)

    def _sort(self, viewer, name, **options):
        if (self.sort_by, self.descending) != (None, None) or any(options.values()):
            viewer.sort_by(name, self.sort_by, descending=self.descending, **options)


@dataclass(frozen=True, eq=False)
class _Colored(Input):
    """Data whose rows, intervals or path can also have one color, or follow something."""

    _: KW_ONLY
    color: str | Mapping | None = None
    color_by: str | None = None

    def _color(self, viewer, name, options):
        super()._color(viewer, name, {"color": self.color, "by": self.color_by} | options)


@dataclass(frozen=True, eq=False)
class Traces(_Colored):
    """A Tsd or TsdFrame as lines over time.

    `scale` is "shared", or "independent" to fit each row for itself. A `probe` links the
    columns to its contacts. `threshold` is a number, or one for each of some columns.
    What lies "above" it is shaded, or "below" with that as the `threshold_method`.
    """

    takes = nap.Tsd, nap.TsdFrame

    _: KW_ONLY
    unit: str | None = None
    probe: Probe | None = None
    sort_by: str | None = None
    descending: bool | None = None
    scale: str = "shared"
    threshold: float | Mapping | None = None
    threshold_method: str | None = None

    def _draw(self, viewer, name):
        viewer.set_traces(name)
        self._sort(viewer, name)
        if self.scale != "shared":
            viewer.set_scale(name, self.scale)
        if self.threshold is not None:
            viewer.set_threshold(name, self.threshold, self.threshold_method)


@dataclass(frozen=True, eq=False)
class Image(Input):
    """A TsdFrame as an image of time by column.

    `statistic` and `scale` are those of `Viewer.set_heatmap`. A `probe` links the columns to
    its contacts. To see only some columns, call `Viewer.set_columns`.
    """

    takes = (nap.TsdFrame,)

    _: KW_ONLY
    unit: str | None = None
    probe: Probe | None = None
    statistic: str = "mean"
    scale: bool | None = None
    sort_by: str | None = None
    descending: bool | None = None

    def _draw(self, viewer, name):
        viewer.set_heatmap(name, statistic=self.statistic, scale=self.scale)
        self._sort(viewer, name)


@dataclass(frozen=True, eq=False)
class Areas(_Colored):
    """A TsdFrame of floats that add up to one, such as decoded states, as stacked areas."""

    takes = (nap.TsdFrame,)

    _: KW_ONLY
    unit: str | None = None

    def _draw(self, viewer, name):
        viewer.set_areas(name)


@dataclass(frozen=True, eq=False)
class Path(_Colored):
    """Two or three columns of a TsdFrame against each other, as in `Viewer.set_state_space`."""

    takes = (nap.TsdFrame,)

    x: object
    y: object
    z: object = None
    _: KW_ONLY
    unit: str | None = None
    trail: float | None = None
    reference: nap.IntervalSet | None = None
    equal_aspect: bool = True
    follow: bool = False
    angle: tuple | None = None

    def _draw(self, viewer, name):
        options = {
            "trail": self.trail,
            "reference": self.reference,
            "equal_aspect": self.equal_aspect,
            "follow": self.follow,
            "angle": self.angle,
        }
        viewer.set_state_space(name, self.x, self.y, self.z, **options)


@dataclass(frozen=True, eq=False)
class Raster(_Colored):
    """The events of a Ts or the spikes of a TsGroup, with the options of `Viewer.sort_by`.

    A `probe` links the units to its contacts.
    """

    takes = nap.Ts, nap.TsGroup

    _: KW_ONLY
    probe: Probe | None = None
    sort_by: str | None = None
    descending: bool | None = None
    scale: bool = False

    def _draw(self, viewer, name):
        self._sort(viewer, name, scale=self.scale)


@dataclass(frozen=True, eq=False)
class Intervals(_Colored):
    """An IntervalSet with its labels, as in `Viewer.group_intervals`.

    Without `label_by` viz chooses the field of the labels. To have none, call
    `Viewer.group_intervals` with only the name of the view. `labels` are all that can occur,
    in their order, also those that no interval has yet.
    """

    takes = (nap.IntervalSet,)

    _: KW_ONLY
    label_by: str | None = None
    separate: bool = False
    named: bool = True
    labels: Sequence | None = None

    def _draw(self, viewer, name):
        field = self.label_by
        if field is None:
            field = viewer.views[name].track.usual_labels()
            if field is None and self.labels is not None:
                field = "label"
        options = {"separate": self.separate, "named": self.named, "labels": self.labels}
        viewer.group_intervals(name, field, **options)
