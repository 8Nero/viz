"""The geometry of a probe, the contacts selected on it and the rows that belong to them."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .fields import Field


def _ids(values, kind):
    if isinstance(values, (str, bytes)):
        raise TypeError(f"Pass a sequence of {kind} IDs")
    ids = tuple(values)
    if not ids or any(
        not isinstance(v, (str, Integral)) or isinstance(v, bool) or v == "" for v in ids
    ):
        raise ValueError(f"Use integers or nonempty strings for {kind} IDs")
    return ids


@dataclass(frozen=True, eq=False)
class Probe:
    """The contacts of a recording probe. It links the rows of all inputs recorded with it.

    Give each of these inputs the same object, not an equal one. The `name` is that of its view.
    Each contact has a unique ID and an (x, y) position in µm, with larger y higher on the map.
    Without `shank_ids` all are on one shank.
    Pass `shanks`, the IDs of all shanks in their order, to also show those without contacts.
    Inputs are copied into immutable tuples so figures can safely share a probe.
    """

    name: str
    contact_ids: tuple
    positions: tuple
    shank_ids: tuple | None = None
    shanks: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Give the probe a name")
        ids = _ids(self.contact_ids, "contact")
        if len(set(ids)) != len(ids):
            raise ValueError("Contact IDs must be unique across the probe")
        xy = np.asarray(self.positions, dtype=float)
        if xy.shape != (len(ids), 2) or not np.isfinite(xy).all():
            raise ValueError("Supply one finite (x, y) position per contact in µm")
        shanks = (0,) * len(ids) if self.shank_ids is None else _ids(self.shank_ids, "shank")
        if len(shanks) != len(ids):
            raise ValueError("Supply one shank ID per contact")
        if len(set(zip(shanks, *xy.T))) != len(ids):
            raise ValueError("Contact positions must be distinct within each shank")
        used = tuple(dict.fromkeys(shanks))
        every = used if self.shanks is None else _ids(self.shanks, "shank")
        if len(set(every)) != len(every) or not set(used) <= set(every):
            raise ValueError("Supply every shank ID once, also those of all contacts")
        object.__setattr__(self, "contact_ids", ids)
        object.__setattr__(self, "positions", tuple(map(tuple, xy.tolist())))
        object.__setattr__(self, "shank_ids", shanks)
        object.__setattr__(self, "shanks", every)


class ProbeSelection:
    """Index all panels by original source position, independent of display order."""

    def __init__(self, probe, number=1):
        self.probe = probe
        self.number = number  # of the probe in the figure, from 1, which gives it its colors
        self.lookup = {key: i for i, key in enumerate(probe.contact_ids)}
        self.xy = np.asarray(probe.positions)
        shanks = np.asarray(probe.shank_ids, dtype=object)
        # Those with contacts. The probe also knows the others.
        self.shanks = {
            key: np.flatnonzero(shanks == key) for key in probe.shanks if key in probe.shank_ids
        }
        # The row of each contact on its shank, from the lowest up. One height is one row.
        self.rows = np.empty(len(self.lookup), dtype=np.intp)
        for indices in self.shanks.values():
            self.rows[indices] = np.unique(self.xy[indices, 1], return_inverse=True)[1]
        self.contacts = {}  # panel name -> original row to probe index
        self.frames = set()  # names of the panels with a TsdFrame, which the step thins out
        self.targets = set()  # names of the panels that follow the selection
        self.selected = np.ones(len(self.lookup), dtype=bool)
        self.sampled = self.selected  # what the step leaves of it, for the frames
        self.step = 1

    def indices(self, ids):
        ids = tuple(ids)
        if any(isinstance(key, (bool, np.bool_)) for key in ids):
            raise ValueError("Pass contact IDs, not a mask, such as contact_ids[mask]")
        try:
            return np.array([self.lookup[key] for key in ids], dtype=np.intp)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unknown contact on {self.probe.name}: {exc}") from exc

    def nearest(self, metadata):
        """Assign a unit to the nearest contact on its own shank. Ties use input order."""
        if not {"x_um", "y_um"} <= set(metadata):
            raise ValueError("Units need peak_contact or x_um and y_um metadata")
        if len(self.shanks) > 1 and "shank" not in metadata:
            raise ValueError("Unit positions on a multi-shank probe also need shank metadata")
        xy = metadata[["x_um", "y_um"]].to_numpy(dtype=float)
        if not np.isfinite(xy).all():
            raise ValueError("Unit positions must be finite")
        keys = metadata.get("shank", [self.probe.shank_ids[0]] * len(xy))
        result = np.empty(len(xy), dtype=np.intp)
        for i, (key, point) in enumerate(zip(keys, xy)):
            if key not in self.shanks:
                raise ValueError(f"Unknown shank {key!r} on {self.probe.name}")
            sites = self.shanks[key]
            delta = self.xy[sites] - point
            result[i] = sites[np.argmin(np.sum(delta * delta, axis=1))]
        return result

    def bind(self, track):
        """Resolve the joins once. Expose geometry for sorting without mutating Pynapple."""
        if not (track.is_frame or track.is_group):
            raise TypeError("Probes can only be attached to a TsdFrame or TsGroup")
        metadata = track.source.metadata
        field = "contact_id" if track.is_frame else "peak_contact"
        if field in metadata or track.is_frame:
            sites = self.indices(metadata.get(field, track.labels))
        else:
            sites = self.nearest(metadata)
        if track.is_frame:
            if len(set(sites)) != len(sites):
                raise ValueError(f"{track.name} needs a distinct contact_id per column")
            self.frames.add(track.name)
        shanks = [self.probe.shank_ids[i] for i in sites]
        if "shank" in metadata and not metadata["shank"].eq(shanks).fillna(False).all():
            raise ValueError(f"{track.name} shank metadata disagrees with {self.probe.name}")
        ids = self.probe.contact_ids
        # With the labels of the whole probe, a shank has one color in every panel.
        track.fields[field] = Field(field, [ids[i] for i in sites], labels=ids)
        track.fields["shank"] = self.shank_field(shanks)
        # A depth has one color as well, whichever contacts an input has.
        for key, values, places in zip(("x_um", "y_um"), self.xy[sites].T, self.xy.T):
            ends = places.min().item(), places.max().item()
            track.fields[key] = Field(key, metadata.get(key, values), "µm", ends=ends)
        self.contacts[track.name] = sites
        self.targets.add(track.name)

    def shank_field(self, values):
        """A field of shank IDs, in shades of the color of the probe."""
        cmap = f"probe{(self.number - 1) % 4 + 1}"
        return Field("shank", values, labels=self.probe.shanks, cmap=cmap)

    @property
    def lit(self):
        """The contacts with rows on show: those of a frame that follows, else all selected."""
        return self.sampled if self.frames & self.targets else self.selected

    def lit_by(self, selected):
        """The contacts that would have rows on show after such a selection."""
        return self.sample(selected) if self.frames & self.targets else selected

    def site(self, view, row):
        """The contact behind a row of a view, by its name. In the probe's own a row is one."""
        if view == self.probe.name or row is None:
            return row
        return self.contacts[view][row].item() if view in self.contacts else None

    def row(self, view, site):
        """The first row of a view on a contact, or None if it shows no such row."""
        if site is None:
            return None
        rows = np.flatnonzero(self.contacts[view.name] == site)
        return next((i for i in rows.tolist() if view.shows(i)), None)

    def keep(self, shank, more=False):
        """The contacts after a click on a shank: it alone, or none if it was alone before.

        With `more` it only joins the others or leaves them.
        """
        alone = np.zeros_like(self.selected)
        alone[self.shanks[shank]] = True
        if more:
            on = (self.selected & alone).any()
            return self.selected & ~alone if on else self.selected | alone
        if np.array_equal(self.selected, alone):
            return np.zeros_like(alone)
        return alone

    def select(self, selected, step, targets):
        if not isinstance(step, Integral) or isinstance(step, bool) or step < 1:
            raise ValueError("Choose a positive integer row step")
        if not targets <= self.contacts.keys():
            raise ValueError(f"Choose views attached to {self.probe.name}")
        self.selected, self.step, self.targets = selected, step, targets
        # Units always follow the entire selection, including skipped LFP rows.
        self.sampled = self.sample(selected)

    def sample(self, selected):
        """One stride per shank, anchored to its lowest selected physical row."""
        if self.step == 1:
            return selected
        sampled = selected.copy()
        for indices in self.shanks.values():
            rows = self.rows[indices[selected[indices]]]
            if len(rows):
                sampled[indices] &= (self.rows[indices] - rows.min()) % self.step == 0
        return sampled

    def source_rows(self, name):
        mask = self.sampled if name in self.frames else self.selected
        return tuple(np.flatnonzero(mask[self.contacts[name]]).tolist())
