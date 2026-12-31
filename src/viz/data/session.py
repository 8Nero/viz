"""Resolve the inputs of one figure, their original keys, units, probe links and time bounds."""

from collections.abc import Mapping

from .adapters import Track
from .inputs import Input
from .probe import Probe, ProbeSelection
from .video import Video


class Session:
    """Prepare a mapping for one viewer before it opens a figure or starts a worker.

    Tracks and probe selections belong to this session. Two sessions can share the same
    Pynapple objects and probe geometry while selecting different rows.
    """

    def __init__(self, objects, *, probes=None, units=None):
        if not isinstance(objects, Mapping) or not objects:
            raise TypeError("Pass a nonempty mapping of names to Pynapple objects or videos")
        # A loaded NWB file builds each object when it is read by name, not through items().
        objects = {name: objects[name] for name in objects}
        self.keys = {str(name): name for name in objects}
        if len(self.keys) < len(objects):
            raise ValueError("Two names are the same as text, such as 1 and '1'. Rename one")

        # Resolve overrides by original key. The viewer applies the remaining options by name.
        inputs = {k: v for k, v in objects.items() if isinstance(v, Input)}
        self.inputs = {str(name): given for name, given in inputs.items()}
        objects |= {name: given.data for name, given in inputs.items()}
        self.videos = {k: v for k, v in objects.items() if isinstance(v, Video)}
        self.tracks = [Track(k, v) for k, v in objects.items() if k not in self.videos]
        self.intervals = [t for t in self.tracks if t.kind == "intervals"]
        self._bind_probes(probes, inputs)
        self.names = [*self.keys, *(probe.name for probe in self.probes)]
        for probe in self.probes:
            if self.names.count(probe.name) > 1:
                raise ValueError(
                    f"A probe is a view with a name of its own, but {probe.name!r} is taken"
                )
        self.units = {t.name: t.unit for t in self.tracks if t.kind == "trace"}
        own = {k: v.unit for k, v in inputs.items() if v.unit is not None}
        for name, unit in (own | dict(units or {})).items():
            if str(name) not in self.units or not isinstance(unit, str):
                raise ValueError(
                    f"units must map names of traces to unit labels, not {name!r} to {unit!r}"
                )
            self.units[str(name)] = unit

    def _bind_probes(self, probes, inputs):
        """Join the rows of each named input to a probe, which several inputs can share."""
        if not isinstance(probes, Mapping | None):
            raise TypeError("probes must map input names to Probe objects")
        own = {k: v.probe for k, v in inputs.items() if v.probe is not None}
        tracks = {t.name: t for t in self.tracks}
        self.probes = {}  # probe -> what is selected on it
        self.probe_for = {}  # the same by the name of each input
        for name, probe in (own | dict(probes or {})).items():
            name = str(name)
            if name not in tracks or name in self.probe_for:
                raise ValueError(f"Unknown or repeated view {name!r} in probes")
            if not isinstance(probe, Probe):
                raise TypeError("probes must map input names to Probe objects")
            if probe not in self.probes:
                self.probes[probe] = ProbeSelection(probe, len(self.probes) + 1)
            link = self.probes[probe]
            link.bind(tracks[name])
            self.probe_for[name] = link

    @property
    def bounds(self):
        """First and last session times, including coverage supplied only by a video."""
        filmed = [(v.t[0], v.t[-1]) for v in self.videos.values()]
        bounds = [t.bounds for t in self.tracks if t.bounds is not None] + filmed
        if not bounds:
            raise ValueError("The inputs need a time support")
        return float(min(lo for lo, hi in bounds)), float(max(hi for lo, hi in bounds))
