"""Colors and color maps by any name that the cmap package reads."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from difflib import get_close_matches
from functools import cache, cached_property, partial
from numbers import Real

import cmap
import numpy as np

from .theme import linear_rgb, rgba

# The categories of cmap and the words for them here, in the order of the catalog.
KINDS = {
    "sequential": "sequential",
    "diverging": "diverging",
    "cyclic": "cyclic",
    "qualitative": "labels",
    "miscellaneous": "other",
}
USUAL = {"angle": "phase", "signed": "coolwarm", "density": "inferno", "number": "viridis"}
# For each kind of value a heading, the order of all maps by the first letter of their kind,
# and the maps that suit it. cmap settles which map a shared name such as "ice" means.
CHOICES = {
    "angle": ("For angles", "csdlo", "phase twilight romao cet_c6 infinity hsv"),
    "signed": ("For values around zero", "dsclo", "coolwarm vik rdbu_r icefire vlag berlin"),
    "number": ("For values", "sdclo", "viridis batlow inferno magma cividis ice gray turbo"),
    "label": (
        "For labels",
        "lcsdo",
        "viz {more} okabeito petroff10 tab10 set2 bright observable10",
    ),
}
EVEN = np.linspace(0, 1, 256)  # the positions of the steps of a gradient
# Whole numbers often lie on the border between two single colors, and rounding could put them
# below it. So fractions go up by this much, which nobody can see.
HAIR = 1e-5


@dataclass(eq=False)
class ColorMap:
    """One object stands for each map, so compare by identity. Colors load on first use."""

    key: str | None  # what `colormap` reads as this map, None for your own colors
    name: str
    source: str  # empty for your own colors
    kind: str
    _load: Callable = field(repr=False)

    @cached_property
    def _parts(self):
        """The 256 steps of a gradient and the single colors. Either can be None."""
        return self._load()

    @property
    def table(self):
        """The steps, or else the single colors, as rows of sRGB. Copy them before a change."""
        steps, colors = self._parts
        return colors if steps is None else steps

    @property
    def colors(self):
        """The rows to take one by one, None for a smooth map."""
        return self._parts[1]

    @property
    def single(self):
        """Whether values also take these colors one by one, without a gradient between them."""
        return self._parts[0] is None

    def each(self, count):
        """The colors of `count` things in order."""
        i = np.arange(count)
        if self.colors is not None:
            return self.colors[i % len(self.colors)]
        if self.kind == "cyclic":
            return self.at(i / count)
        return self.at(i / (count - 1) if count > 1 else i + 0.5)  # one has the middle

    def at(self, fraction):
        """The colors at fractions from 0 to 1. Outside, a cyclic map repeats and others end.

        A missing value has no place on a map, so leave it out.
        """
        cyclic = self.kind == "cyclic"
        fraction = np.asarray(fraction) % 1 if cyclic else np.clip(fraction, 0, 1)
        return self.table[self.rows(fraction)]

    def rows(self, fraction):
        """The rows of the table for fractions that lie from 0 to 1."""
        count = len(self.table)
        if self.single:  # which have equal shares
            return np.minimum((count * (fraction + HAIR)).astype(np.int16), count - 1)
        return np.rint((count - 1) * fraction).astype(np.int16)

    def strip(self, count):
        """At most `count` colors for a preview: the first labels, or all of another map."""
        if self.kind == "labels":
            return self.table[:count]
        last = len(self.table) - 1
        return self.table[np.linspace(0, last, min(last + 1, count)).astype(int)]

    @cached_property
    def smooth(self):
        """For lines, which go through this map between two values."""
        steps = "nearest" if self.single else "linear"
        return cmap.Colormap(self.table, interpolation=steps)

    @cached_property
    def reversed(self):
        """The same map turned around. Twice gives this one back."""
        turned = replace(
            self,
            key=self.key and _turned(self.key),
            name=_turned(self.name),
            _load=lambda: [None if part is None else part[::-1].copy() for part in self._parts],
        )
        turned.reversed = self
        return turned

    def clear_of(self, surface):
        """This map for lines, ticks and fills, without the colors that vanish on a surface.

        Cyclic maps and your own colors stay as they are. The key still names the whole map.
        """
        return self if self.kind == "cyclic" or not self.source else _clear(self, surface)


def hex_color(value):
    """The code "#rrggbb" of any solid color that `cmap.Color` reads."""
    try:
        numbers = value
        if isinstance(value, (list, tuple, np.ndarray)):
            # cmap reads only Python integers as 0 to 255, and cuts off what is out of range.
            numbers = tuple(v.item() if isinstance(v, np.generic) else v for v in value)
            most = 255 if all(isinstance(v, int) for v in numbers[:3]) else 1
            if not all(0 <= v <= most for v in numbers):
                raise ValueError(value)
        color = cmap.Color(numbers)
    except (TypeError, ValueError):
        color = None
    # cmap reads None as transparent, and lets a sign in a code or 150 % in hsl() pass.
    if value is None or color is None or min(color) < 0 or max(color) > 1:
        raise ValueError(
            f"Unknown color {value!r}. Use a name such as 'tomato', a code such as '#ff6347' "
            "or numbers such as (255, 99, 71)"
        )
    if color.alpha < 1:
        raise ValueError(
            f"The color {value!r} is transparent. Use a solid one, opacity has its own setting"
        )
    return color.hex.lower()


def color_name(code):
    """The name of a color in cmap, else its code again."""
    return cmap.Color(code).name or code


def colormap(value, palette):
    """The map for a name, a list of colors, a dict of positions and colors or a cmap.Colormap.

    The palette defines more names: "viz" for labels, and "probe1" to "probe4" for the shanks
    of one probe.
    """
    if isinstance(value, ColorMap):
        return value
    if isinstance(value, str):
        found = _find(value, palette)
        if found is None:
            raise ValueError(f"Unknown color map {value!r}.{_guess(value)}")
        return found
    if not isinstance(value, cmap.Colormap):
        return _own("custom", "other", *_gradient(value))
    own = _own(value.name, KINDS.get(value.category, "other"), *_read(value))
    found = _find(value.name, palette)
    # The name alone proves nothing: a map keeps it when its colors or steps change.
    if found and len(found.table) == len(own.table) and np.allclose(found.table, own.table):
        return found
    return own


def automatic(kind, palette, count=0, own=None):
    """The map for a kind of value until the user chooses one. Labels and rows need a count.

    Labels that have a map of their `own` get more shades of it if there are more of them.
    """
    if own:
        return spread(colormap(own, palette), count)
    if kind not in ("label", "row"):
        return colormap(USUAL[kind], palette)
    if count <= len(palette.labels):
        return colormap("viz", palette)
    more = colormap(palette.more, palette)
    if kind == "row" and count > len(more.colors):
        # Labels can share a color. So many rows are better off if neighbors look alike.
        return colormap(USUAL["number"], palette)
    return more


@cache
def catalog():
    """Every map of cmap by kind and name. The sizes of one, such as accent_3, count once."""
    families = {}
    for m in _maps().values():
        name, size = re.fullmatch(r"(.*?)(?:_(\d+))?", m.name).groups()
        families.setdefault((m.source, name), {})[size] = m
    # The plain name has no size. Without one, the largest stands for the others.
    maps = [sizes.get(None) or sizes[max(sizes, key=int)] for sizes in families.values()]
    kinds = list(KINDS.values())
    return tuple(sorted(maps, key=lambda m: (kinds.index(m.kind), m.name, m.source)))


def choices(kind, palette, text):
    """The maps to choose from, as pairs of a heading and a list: what suits first, then all.

    Text leaves one list without a heading, the closest names first, or nothing at all.
    """
    heading, order, suited = CHOICES[{"density": "number", "row": "label"}.get(kind, kind)]
    names = suited.format(more=palette.more).split()
    groups = [(heading, [colormap(name, palette) for name in names])]
    for k in sorted(KINDS.values(), key=lambda k: order.index(k[0])):
        groups.append((k.capitalize(), [m for m in catalog() if m.kind == k]))
    words = [_plain(word) for word in text.replace(":", " ").split()]
    if not words:
        return groups
    maps = dict.fromkeys(m for _, group in groups for m in group)
    found = [m for m in maps if all(w in f"{m.name} {m.source} {m.kind}" for w in words)]
    found.sort(key=lambda m: (m.name not in words, not m.name.startswith(tuple(words))))
    return [(None, found)] if found else []


def _plain(name):
    """Any spelling of a name as cmap keeps it."""
    return name.lower().replace(" ", "_").replace("-", "_")


def _turned(name):
    return name[:-2] if name.endswith("_r") else f"{name}_r"


@cache
def _maps():
    """Every map of cmap by its full name. A key needs the source if several share the name."""
    names = cmap.Colormap.catalog()
    maps = {}
    for category, kind in KINDS.items():
        for key in names.unique_keys(normalized_names=True, categories=(category,)):
            full = _plain(names.resolve(key))
            source, name = full.split(":")
            maps[full] = ColorMap(key, name, source, kind, partial(_read, full))
    return maps


def _find(name, palette):
    """The map of that name or None. Only full names go to cmap, it warns about shared ones."""
    name = _plain(name)
    if name.endswith("_r"):
        found = _find(name[:-2], palette)
        return found and found.reversed
    ours = _theme_maps(palette.labels, palette.shanks)
    if name in ours:
        return ours[name]
    try:
        return _maps()[_plain(cmap.Colormap.catalog().resolve(name))]
    except KeyError:
        return None


@cache
def _theme_maps(labels, shanks):
    """The maps of a theme by name."""
    maps = {"viz": labels} | {f"probe{i}": shades for i, shades in enumerate(shanks, 1)}
    return {
        name: ColorMap(name, name, "viz", "labels", partial(_labels, colors))
        for name, colors in maps.items()
    }


def _labels(colors):
    return None, rgba(colors)


def spread(m, count):
    """The shades of a probe go from the first to the last label. Other maps begin again."""
    ours = m.source == "viz" and m.name.startswith("probe")
    return _shades(m, count) if ours and count > len(m.colors) else m


@cache
def _shades(m, count):
    """This many colors from the first to the last one of a map for labels."""
    stops = np.linspace(0, 1, len(m.colors))
    steps = [np.interp(np.linspace(0, 1, count), stops, c) for c in m.colors.T]
    return replace(m, _load=lambda: (None, np.column_stack(steps).astype(np.float32)))


def _guess(name):
    """A question with up to three names that are close to an unknown one."""
    name = _plain(name)
    end = "_r" if name.endswith("_r") else ""
    name = name.removesuffix(end)
    names = {"viz", "probe1", *(m.name for m in catalog())}
    close = partial(get_close_matches, possibilities=names, cutoff=0.8)
    # The name can be right and only its source wrong.
    found = close(name) or close(name.rpartition(":")[2])
    return f" Did you mean {' or '.join(n + end for n in found)}?" if found else ""


def _own(name, kind, *parts):
    return ColorMap(None, name, "", kind, lambda: parts)


def _gradient(value):
    """The parts of a map through a list of colors, or through colors at their positions."""
    if isinstance(value, dict):
        if not all(isinstance(at, Real) and 0 <= at <= 1 for at in value):
            raise ValueError(
                "The positions of a color map go from 0 to 1, as in {0: 'navy', 1: 'gold'}"
            )
        stops = sorted(value)
        colors = [value[at] for at in stops]
    elif np.iterable(value):
        colors = list(value)
        stops = np.linspace(0, 1, len(colors))
    else:
        raise ValueError(
            f"Unknown color map {value!r}. Use a name such as 'viridis', a list of colors "
            "or a dict of positions and colors"
        )
    if not colors:
        raise ValueError("A color map needs at least one color")
    colors = rgba([hex_color(color) for color in colors])
    return _blend(stops, colors), None if isinstance(value, dict) else colors


def _read(value):
    """The parts of a map by its full name or as a cmap.Colormap, all of them opaque."""
    read = cmap.Colormap(value)
    colors = np.clip(read.color_stops.color_array, 0, 1)
    colors[:, 3] = 1
    if read.interpolation == "nearest" or read.category == "qualitative":
        return None, colors.astype(np.float32)
    # Colormap.lut(256) would give 257 steps to a map with 257 stops.
    return _blend(read.color_stops.stops, colors), None


def _blend(stops, colors):
    """The 256 steps of a gradient through colors at their positions."""
    return np.column_stack([np.interp(EVEN, stops, c) for c in colors.T]).astype(np.float32)


def _luminance(colors):
    """The brightness that WCAG compares as a contrast, for rows of sRGB."""
    return linear_rgb(colors[:, :3]) @ (0.2126, 0.7152, 0.0722) + 0.05


@cache
def _clear(m, surface):
    """Leave out single colors, or the ends of a gradient and spread what is left."""
    light, ground = _luminance(m.table), _luminance(rgba([surface]))
    contrast = np.maximum(light, ground) / np.minimum(light, ground)
    if m.colors is not None:
        seen = contrast >= 1.7
        if seen.all() or seen.sum() < 2:
            return m
        return replace(m, _load=lambda: (None, m.colors[seen]))
    seen = EVEN[contrast >= 2.2]
    if len(seen) < 2 or seen[-1] - seen[0] == 1:
        return m
    low, high = seen[0], seen[-1]
    # Zero keeps the middle color of a diverging map when one end loses more than the other.
    middle = 0.5 if m.kind == "diverging" and low < 0.5 < high else (low + high) / 2
    steps = m.at(np.interp(EVEN, (0, 0.5, 1), (low, middle, high)))
    return replace(m, _load=lambda: (steps, None))
