"""What is known about each row, interval or event, and how to write it in a few words."""

import math
import re
from functools import cached_property, partial

import numpy as np
import pandas as pd
import pynapple as nap
from pandas.api.types import is_scalar, is_string_dtype

from ..style.scales import TURNS, grouped, number

IDS = {"id", "index", "uuid", "number"}
ANGLES = {"angle", "phase", "heading", "direction", "orientation", "azimuth", "theta", "phi"}
# What viz knows itself, in seconds, and the fewest decimals of each.
SECONDS = {"start": 2, "end": 2, "length": 2, "duration": 2, "time": 3, "since last": 3}


def fields_of(source):
    """Every field by name: the metadata, then what viz knows itself. Nothing is read yet."""
    names = map(str, getattr(source, "metadata_columns", ()))
    fields = {name: Field(name, partial(source.get_info, name)) for name in names}
    own = {}
    if isinstance(source, nap.TsGroup):
        fields["rate"] = Field("rate", source.rates, "Hz")
    elif isinstance(source, nap.IntervalSet):
        own["start"] = source.start
        own["end"] = source.end
        # Rounded to a nanosecond, so that equal lengths stay equal.
        name = "length" if "length" not in fields else "duration"  # one of the user stays
        own[name] = lambda: np.round(source.end - source.start, 9)
    elif isinstance(source, nap.Ts):
        own["time"] = source.t
        own["since last"] = lambda: np.round(np.diff(source.t, prepend=np.nan), 9)
    return fields | {name: Field(name, own[name], "s") for name in own if name not in fields}


def first_fields(fields, used=(), live=()):
    """The names of up to six fields that tell the rows apart, and what sorts and colors them.

    `live` are facts of the moment. Arrays, IDs and constants need fewer than seven in all.
    What is `used` never moves the others, because a click on a field can sort the rows.
    """
    ranks = {}
    for name, field in fields.items():
        if field.kind != "other":
            ranks[name] = 3 if field.constant else {"array": 2, "id": 3}.get(field.kind, 0)
    for name in live:
        ranks.setdefault(name, 1)
    rest = [name for name in ranks if len(ranks) < 7 or ranks[name] < 2]
    names = sorted(rest, key=ranks.get)[:6]
    for name in used:
        if name in ranks and name not in names:
            if len(names) == 6:
                names.remove(next(other for other in reversed(names) if other not in used))
            names.append(name)
    return names


class Field:
    """One value per row at its source position. Everything is worked out on first use.

    `values` can be a function that reads them. `labels` are all that can occur, in their
    order, and `ends` the lowest and the highest number, so that the shanks and contacts of a
    probe have the same colors in every input. They are `defined` if the user gave them or an
    edit has to keep them. `cmap` names a map that is made for the labels.
    """

    def __init__(
        self, name, values, unit="", labels=None, ends=None, cmap=None, *, defined=False
    ):
        self.name = name
        self.cmap = cmap
        self.defined = defined
        self._values = values
        self._unit = unit
        self._labels = labels
        self._ends = ends

    @cached_property
    def values(self):
        """The values with a plain index, a NumPy or text type and one kind of missing value."""
        values = self._values() if callable(self._values) else self._values
        if getattr(values, "ndim", 1) > 1:
            values = list(values)
        values = pd.Series(np.asarray(pd.Series(values, copy=False)), copy=False)
        if values.dtype == object:
            values = values.where(values.notna(), None).infer_objects()
        if is_string_dtype(values):
            # A missing text becomes "nan" in a NumPy array and stays empty in many files.
            values = values.mask(values.isin(["", "nan"]))
        return values

    @cached_property
    def _missing(self):
        return self.values.isna().to_numpy()

    @property
    def numeric(self):
        """Measured in numbers, which yes and no are not."""
        return self.values.dtype.kind in "iuf"

    @cached_property
    def texts(self):
        """Whether the values are texts, which a search can look through."""
        return is_string_dtype(self.values.dropna())

    @property
    def plain(self):
        """Whether each row has one value, which can sort and color the rows."""
        return self.kind not in ("array", "other")

    @property
    def labeling(self):
        """Whether the values can label groups of rows, as a few directions can."""
        return self.kind == "label" or (self.kind == "angle" and self.values.nunique() <= 12)

    @property
    def lasting(self):
        """Whether these are the lengths of intervals, as viz works them out."""
        return self.own and self.name in ("length", "duration")

    @property
    def measured(self):
        """Whether rows can lie at their values on a scale, unlike those of an ID."""
        return self.numeric and self.kind != "id" and self.low is not None

    @cached_property
    def kind(self):
        """One of angle, signed, number, label, id, array and other."""
        if self.turn:
            return "angle"
        if self.numeric:
            if self._whole and self._words[-1] in IDS:
                return "id"
            # Whole numbers that repeat are labels, unless a unit says that they are measured.
            few = self._whole and not self._unit
            few = few and self.values.nunique() < min(9, self.values.count())
            if self._labels is not None or few:
                return "label"
            low, high = self._ends or self._range
            return "signed" if low is not None and low < 0 < high else "number"
        if self.defined:
            return "label"
        present = self.values.dropna()
        if self.texts:
            long = len(present) > 8 and present.str.len().min() > 8
            return "id" if long and present.is_unique else "label"
        if all(map(is_scalar, present)):
            return "label"
        return "array" if all(map(_holds_numbers, present)) else "other"

    @cached_property
    def _words(self):
        """The name in lower case, split at camelCase and at anything but letters."""
        words = re.findall("[A-Z]+(?![a-z])|[A-Z]?[a-z]+", self.name)
        return [word.lower() for word in words] or [""]

    @cached_property
    def _whole(self):
        """Whether there are numbers and none has a fraction."""
        values = self.values.dropna().to_numpy()
        whole = np.isfinite(values) & (values == np.rint(values))
        return len(values) > 0 and bool(whole.all())

    @cached_property
    def turn(self):
        """2π or 360 for an angle and None for anything else."""
        if not self.numeric or self._unit:
            return TURNS.get(self._unit)
        # With another word at the end it is something else: theta power, degrees per second.
        if self._words[-1] not in ANGLES | TURNS.keys():
            return None
        told = [TURNS[word] for word in self._words if word in TURNS]
        size = self._size / (1 + 1e-6)  # 2π can be rounded up
        # Small whole numbers, such as 1 and -1 or from 1 to 8, only number the directions.
        if not told and self._whole and size <= 45:
            return None
        return next((turn for turn in told or (math.tau, 360.0) if size <= turn), None)

    @property
    def unit(self):
        """rad or deg for an angle, else the unit that was given."""
        return {math.tau: "rad", 360.0: "deg"}.get(self.turn, self._unit)

    @cached_property
    def _range(self):
        values = self.values.to_numpy()
        values = values[np.isfinite(values)]
        return (values.min().item(), values.max().item()) if len(values) else (None, None)

    @property
    def low(self):
        """The lowest finite number, None without any."""
        return self._range[0]

    @property
    def high(self):
        """The highest finite number, None without any."""
        return self._range[1]

    @property
    def _size(self):
        """The largest finite number, whatever its sign."""
        return 0.0 if self.low is None else float(max(-self.low, self.high))

    @cached_property
    def limits(self):
        """The ends of a color map for these numbers, always increasing."""
        if self.turn or self.low is None:
            return 0.0, self.turn or 1.0
        low, high = map(float, self._ends or self._range)
        if self.kind == "signed":
            high = max(-low, high)
            low = -high
        elif self.lasting:
            # A few long ones would leave one color for the rest. Epochs that touch lose a
            # microsecond in pynapple, so lengths that read the same get one color too.
            high = float(self.values[np.isfinite(self.values)].quantile(0.97))
            if self._write(low) == self._write(high):
                high = low
        if low == high:
            half = max(0.5, math.ulp(low))
            low, high = low - half, high + half
        return low, high

    @cached_property
    def _labeled(self):
        """The code of each position and the original value of each code.

        The codes are in order, so that equal sets of labels have equal colors.
        """
        if not self.plain:
            return None, None
        if self._labels is not None:
            codes = {label: code for code, label in enumerate(self._labels)}
            return np.array([codes.get(q, -1) for q in self.values], np.intp), self._labels
        numbers = self.numeric or self.values.dtype.kind == "b"
        codes, labels = self.values.factorize(sort=numbers)
        if not numbers:
            order = sorted(range(len(labels)), key=lambda code: _natural(str(labels[code])))
            ranks = np.full(len(labels) + 1, -1)  # the last one is for a missing value
            ranks[order] = np.arange(len(labels))
            codes, labels = ranks[codes], [labels[code] for code in order]
        return codes, tuple(labels)

    @property
    def reordered(self):
        """Whether the labels are others than the values alone would give."""
        return self.defined and self.labels != Field(self.name, self.values).labels

    @property
    def codes(self):
        """The label of each position by number. Missing is -1."""
        return self._labeled[0]

    @property
    def labels(self):
        """The original value of each code."""
        return self._labeled[1]

    @cached_property
    def groups(self):
        """A code for every position and the name of each code. Missing is the last group."""
        codes, names = self.codes, self.names
        if codes.min(initial=0) < 0:
            missing = "Missing (null)" if "Missing" in names else "Missing"
            codes, names = np.where(codes < 0, len(names), codes), (*names, missing)
        return codes, names

    def code_for(self, label):
        """The group of an original value, or of the text that stands for it."""
        if label in self.labels:
            return self.labels.index(label)
        names = self.groups[1]
        if str(label) in names:
            return names.index(str(label))
        if is_scalar(label) and pd.isna(label) and len(names) > len(self.labels):
            return len(self.labels)  # a missing value
        raise ValueError(f"{self.name} has no label {label!r}")

    def code_of(self, other, code):
        """The group here of a group of another field, or None if no row can have it."""
        missing = code >= len(other.labels)
        if missing:
            return len(self.labels) if len(self.groups[1]) > len(self.labels) else None
        label = other.labels[code]
        return self.labels.index(label) if label in self.labels else None

    @cached_property
    def names(self):
        """A distinct text for each code, even for 1 and "1" in one field."""
        if self.labels is None:
            return None
        names, used = [], set()
        for code, label in enumerate(self.labels):
            # A name has the digits that a column of numbers can do without.
            fraction = self.numeric and not self._whole
            name = number(self.values.dtype.type(label), 9) if fraction else self._write(label)
            while name in used:
                name += f" · {code}"
            names.append(name)
            used.add(name)
        return tuple(names)

    @cached_property
    def constant(self):
        """More than one row and all the same. A missing value differs from any other."""
        if len(self.values) < 2:
            return False
        if self._missing.any():
            return bool(self._missing.all())
        first = self.values.iat[0]
        if self.kind == "array":
            return all(np.array_equal(first, value, equal_nan=True) for value in self.values)
        return bool((self.values == first).all())

    def order(self, descending=False):
        """Source positions sorted by the field. Equal ones stay in order, missing ones last."""
        if not self.plain:
            raise ValueError(
                f"The values of {self.name!r} have no order. Sort by a field of numbers or "
                "labels"
            )
        keys = self.values
        if not self.numeric:
            keys = pd.Series(self.codes).where(self.codes >= 0)  # NaN for a missing value
        return keys.sort_values(kind="stable", ascending=not descending).index.to_numpy()

    @property
    def own(self):
        """Whether these are seconds that viz knows itself and writes with all their digits."""
        return self._unit == "s" and self.name in SECONDS

    @cached_property
    def _format(self):
        """How each number here is written: whole, with equal decimals or with three digits."""
        # A format with z writes 0.00 where rounding would leave -0.00.
        if self.own:
            # Neighbors a microsecond apart or more read differently. A length has two digits.
            steps = self.values.to_numpy()
            if self.name in ("start", "end", "time"):
                steps = np.diff(steps).round(9)
            step = steps.min(where=steps >= 1e-6, initial=1.0)
            if self.name == "length":
                step /= 10
            return f"z.{max(SECONDS[self.name], 1 + math.floor(-math.log10(step)))}f"
        if self._whole:
            return "d"
        decimals = (200, "z.0f"), (20, "z.1f"), (0.2, "z.2f"), (0.02, "z.3f")
        return next((text for least, text in decimals if self._size >= least), "z.3g")

    def _write(self, value):
        """The text of a value that is not missing."""
        if self.kind == "array":
            size = " × ".join(map(str, np.shape(value)))
            return f"{size} value" if size == "1" else f"{size} values"
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        if not self.numeric:
            return str(value)
        if self._format != "d":
            return format(value, self._format)
        value = int(value)
        return grouped(value) if abs(value) >= 10_000 and self.kind != "id" else str(value)

    def text(self, i):
        """The value at a source position without its unit, empty if it is missing."""
        return "" if self._missing[i] else self._write(self.values.iat[i])

    def full(self, i):
        """The same with all of its digits, or nine of a fraction, for a tooltip."""
        if not self.numeric or self.own or self._missing[i]:
            return self.text(i)
        value = self.values.iat[i]
        return f"{int(value)}" if self._whole else number(value, 9)

    @cached_property
    def samples(self):
        """The texts of a few values, with the longest number among them."""
        count = len(self.values)
        texts = [self.text(i) for i in np.linspace(0, count - 1, min(40, count)).astype(int)]
        if self.numeric and self.low is not None:
            texts += map(self._write, self._range)  # the longest is at one of the ends
        return texts

    @cached_property
    def summary(self):
        """What all rows span, empty if every value is missing."""
        present = self.values.dropna()
        if present.empty or self.kind == "other":
            return ""
        if self.kind == "array":
            ends = min(present, key=np.size), max(present, key=np.size)
        elif self.numeric and self.kind != "label":
            ends = present.min(), present.max()
        else:
            names = [self.names[code] for code in np.unique(self.codes[self.codes >= 0])]
            return ", ".join(names) if len(names) < 4 else f"{grouped(len(names))} different"
        span = " to ".join(dict.fromkeys(map(self._write, ends)))
        return re.sub(" values? to ", " to ", span)  # 1 to 3 values

    def array(self, i):
        """The numbers at a source position or None. Of a matrix the column that varies most."""
        if self.kind != "array" or self._missing[i]:
            return None
        values = np.asarray(self.values.iat[i], dtype=float)
        if values.ndim > 1 and values.size:
            values = values.reshape(len(values), -1)
            spans = np.fmax.reduce(values) - np.fmin.reduce(values)
            values = values[:, np.nan_to_num(spans).argmax()]
        return values.ravel()


def _natural(text):
    """A key that sorts the numbers in a text by value, so that block 2 precedes block 10."""
    parts = re.split(r"(\d+(?:\.\d+)?)", text)
    return [float(part) if i % 2 else part for i, part in enumerate(parts)], text


def _holds_numbers(value):
    """Whether it is a list, tuple or array of numbers, its rows of one length."""
    if not isinstance(value, (list, tuple, np.ndarray)):
        return False
    try:
        value = np.asarray(value)
    except ValueError:
        return False
    return value.ndim > 0 and value.dtype.kind in "iuf"
