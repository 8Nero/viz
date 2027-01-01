"""What viz makes of metadata, from the type of a column to the text of one value."""

import math
import tracemalloc

import numpy as np
import pandas as pd
import pynapple as nap
import pytest

from viz.data.fields import Field, fields_of, first_fields

NAN = math.nan
UUIDS = [f"unit-{i:04d}" for i in range(9)]


def objects(*values):
    """A column of any values, as pynapple keeps the ones that share no NumPy type."""
    column = np.empty(len(values), dtype=object)
    column[:] = values
    return column


def texts(field):
    return [field.text(i) for i in range(len(field.values))]


def epochs(count, metadata):
    return nap.IntervalSet(np.arange(count), np.arange(count) + 0.5, metadata=metadata)


@pytest.mark.parametrize(
    "kind, name, values",
    [
        ("label", "good", [True, False]),
        ("label", "good", objects(True, None)),
        ("label", "good", pd.array([True, None], dtype="boolean")),
        # Whole numbers with such a name are IDs, a burst index of 0.35 is measured.
        ("id", "contact_id", [3, 3, 8]),
        ("id", "unitID", [1, NAN, 2]),
        ("id", "trial_number", np.arange(20)),
        ("id", "direction_id", [0, 90, NAN, 90]),
        ("number", "burst_index", [0.1, 0.35]),
        ("number", "grid", [1, 2]),
        ("number", "number_of_spikes", [27549, 120]),
        ("angle", "preferred_direction", [-3.1, 0.2]),
        ("angle", "HDAngle", np.float32([0, math.tau])),
        ("angle", "orientation", [0.0, 45.0, 90.0, 45.0]),
        ("angle", "phase_rad", [1.0, 2.0, 1.0]),
        ("angle", "phase", [NAN, NAN]),
        # The last telling word of a name decides.
        ("angle", "index_finger_angle", [0.3, 1.2]),
        ("angle", "theta_modulation_phase", [0.3, 1.2]),
        ("number", "theta_amp", [0.3, 1.2]),
        ("number", "phase_rad", [0.5, 12.5]),
        ("number", "heading", [0.5, 361]),
        ("label", "direction", [1, -1, NAN, 1]),
        ("label", "direction", [8.0, 1.0, 8.0]),
        ("angle", "orientation", [0, 90, 0]),
        ("angle", "preferred_direction", np.arange(12) * 30),
        # Few whole numbers are labels, unless every row has its own.
        ("label", "choice", [-1, 1, 1]),
        ("label", "count", [*range(8), 0]),
        ("number", "count", [*range(9), 0]),
        ("number", "depth", [10, 20, NAN, 40]),
        ("number", "lap", [1]),
        ("label", "shank", pd.array([0, None, 1, 1], dtype="Int64")),
        ("label", "shank", pd.Categorical([3, 1, 3])),
        ("signed", "score", [-0.2, 0.5, NAN]),
        ("signed", "offset", [-20, 0, 35]),
        ("number", "score", [0, 0.5]),
        ("number", "gain", [1, math.inf, 1]),
        ("number", "gain", [NAN, NAN]),
        ("number", "gain", objects(0.5, pd.NA)),
        ("id", "cell", UUIDS),
        ("label", "cell", UUIDS[1:]),
        ("label", "cell", [*UUIDS, UUIDS[0]]),
        ("label", "cell", [name[1:] for name in UUIDS]),
        ("label", "region", ["CA1", None, "CA3"]),
        ("label", "region", pd.Categorical(["CA1", "CA3"])),
        ("label", "mixed", objects(1, "1", 2.5, None)),
        ("label", "empty", [None, None]),
        ("label", "day", pd.to_datetime(["2026-01-01", None])),
        ("array", "waveform", np.zeros((2, 82))),
        ("array", "waveform", np.zeros((2, 82, 4))),
        ("array", "position", objects((1, 2), None)),
        ("array", "tuning", objects([1, 2.5], np.arange(3))),
        ("other", "peak", objects(np.array(3.5), None)),
        ("other", "notes", objects({"a": 1}, {})),
        ("other", "tags", objects(["a"], ["b"])),
        ("other", "pair", objects(("a", 1), ("b", 2))),
        ("other", "uneven", objects([[1, 2], [3]], [1])),
        ("other", "electrode_group", objects(object(), object())),
    ],
)
def test_the_kind_follows_from_the_name_and_the_values(kind, name, values):
    for field in Field(name, values), fields_of(epochs(len(values), {name: values}))[name]:
        assert field.kind == kind
        assert (field.turn is not None) == (kind == "angle")


@pytest.mark.parametrize(
    "name, values, unit, kind, turn, short",
    [
        ("heading", np.float32([0.1, math.tau]), "", "angle", math.tau, "rad"),
        ("heading", [0.1, 30], "", "angle", 360, "deg"),
        ("heading_deg", [0.1, 3], "", "angle", 360, "deg"),
        ("phase_deg", [0, 90, 180, 90], "", "angle", 360, "deg"),
        ("x", [1, 2, 1], "°", "angle", 360, "deg"),
        ("x", [-5, 700], "radians", "angle", math.tau, "rad"),
        ("heading", [0.1, 3], "cm", "number", None, "cm"),
        ("rate", [1, 2, 1], "Hz", "number", None, "Hz"),
    ],
)
def test_a_unit_decides_before_the_name(name, values, unit, kind, turn, short):
    field = Field(name, values, unit)
    assert (field.kind, field.turn, field.unit) == (kind, turn, short)


def test_each_label_has_a_code_and_a_name_of_its_own():
    field = Field("group", objects("b", 1, None, "1", "b", 2.5))
    assert field.codes.tolist() == [3, 0, -1, 1, 3, 2]
    assert field.labels == (1, "1", 2.5, "b")
    assert field.names == ("1", "1 · 1", "2.5", "b")
    assert Field("mixed", objects(np.float32(0.1), "a")).names == ("0.1", "a")
    contrasts = Field("contrast", np.float32([0.1, 1, 0.0625]))
    assert contrasts.names == ("0.0625", "0.1", "1") and contrasts.full(0) == "0.1"

    # NumPy turns the missing one of these texts into "nan".
    region = fields_of(epochs(4, {"region": ["CA1", NAN, "", "CA1"]}))["region"]
    assert (region.codes.tolist(), region.names) == ([0, -1, -1, 0], ("CA1",))
    assert Field("shank", [2, NAN, 1]).names == ("1", "2")
    waveform = Field("waveform", np.zeros((2, 82)))
    assert (waveform.codes, waveform.names) == (None, None)


@pytest.mark.parametrize(
    "labels",
    [
        ("NREM", "REM", "Wake"),
        ("block 2", "block 10", "break"),
        ("run 01", "run 1", "run 2"),
        ("0.25 mW", "0.5 mW", "10 mW"),
        ("7", "12", "x²"),
    ],
)
def test_the_same_labels_have_one_order_wherever_they_come_first(labels):
    for turned in labels, labels[::-1]:
        field = Field("label", objects(*turned, None, *turned))
        assert field.names == labels
        assert [labels[code] for code in field.codes[:3]] == list(turned)
        assert field.codes[3] == -1 and field.order()[-1] == 3


def test_given_labels_keep_their_order_and_the_ones_without_a_row():
    shank = Field("shank", [7, 3], labels=(9, 7, 3))
    assert (shank.kind, shank.codes.tolist()) == ("label", [1, 2])
    assert (shank.labels, shank.names) == ((9, 7, 3), ("9", "7", "3"))
    assert Field("shank", [], labels=(9, 7)).names == ("9", "7")
    state = Field("state", objects("run", None, "rest"), labels=("run", "groom", "rest"))
    assert (state.codes.tolist(), state.order().tolist()) == ([0, -1, 2], [0, 2, 1])
    assert state.summary == "run, rest"


def test_missing_values_are_the_last_group_and_have_a_name():
    region = Field("region", objects("CA3", None, "CA1", "CA3"))
    codes, names = region.groups
    assert (codes.tolist(), names) == ([1, 2, 0, 1], ("CA1", "CA3", "Missing"))
    assert (region.code_for("CA3"), region.code_for("Missing")) == (1, 2)
    # A label can have the same name.
    assert Field("region", objects("Missing", None)).groups[1] == ("Missing", "Missing (null)")

    lap = Field("lap", [2, 1, 2])
    assert (lap.code_for(2), lap.code_for("2")) == (1, 1)
    with pytest.raises(ValueError, match="lap has no label 3"):
        lap.code_for(3)


def test_a_full_text_keeps_the_digits_that_a_short_one_leaves_out():
    depth = Field("depth", [1234.5678, NAN])
    assert (depth.text(0), depth.full(0), depth.full(1)) == ("1235", "1234.5678", "")
    assert Field("count", [1234567, 1]).full(0) == "1234567"
    assert Field("region", ["CA1"]).full(0) == "CA1"


@pytest.mark.parametrize(
    "values, expected, summary",
    [
        ([0, 2.004, NAN], ["0.00", "2.00", ""], "0.00 to 2.00"),
        ([200.4, 3.6], ["200", "4"], "4 to 200"),
        ([-20.02, 5], ["-20.0", "5.0"], "-20.0 to 5.0"),
        ([0.2, 0.013], ["0.20", "0.01"], "0.01 to 0.20"),
        ([0.02, -0.0043], ["0.020", "-0.004"], "-0.004 to 0.020"),
        ([0.01234, 0.0005], ["0.0123", "0.0005"], "0.0005 to 0.0123"),
        ([1e-12, -0.0], ["1e-12", "0"], "0 to 1e-12"),
        ([-0.001, 1.004, 1], ["0.00", "1.00", "1.00"], "0.00 to 1.00"),
        ([1.001, 1.004], ["1.00", "1.00"], "1.00"),
        ([1.5, math.inf], ["1.50", "inf"], "1.50 to inf"),
        ([27549.0, NAN, 9999], ["27 549", "", "9999"], "9999 to 27 549"),
        # Exact where a float is not, down to the lowest integer.
        ([2**53 + 1, 2**53 + 1], ["9 007 199 254 740 993"] * 2, "9 007 199 254 740 993"),
        ([-(2**63), 5], ["-9 223 372 036 854 775 808", "5"], "-9 223 372 036 854 775 808 to 5"),
        ([3, 1, 3], ["3", "1", "3"], "1, 3"),
        (objects(True, None, False), ["yes", "", "no"], "no, yes"),
        (["b", None, "a", "b"], ["b", "", "a", "b"], "a, b"),
        (list("abca"), ["a", "b", "c", "a"], "a, b, c"),
        (list("abcd"), ["a", "b", "c", "d"], "4 different"),
        ([None, None], ["", ""], ""),
        (np.zeros((2, 82)), ["82 values", "82 values"], "82 values"),
        (np.zeros((1, 82, 4)), ["82 × 4 values"], "82 × 4 values"),
        (objects([1], None, [1, 2, 3]), ["1 value", "", "3 values"], "1 to 3 values"),
    ],
)
def test_values_of_one_field_are_written_alike(values, expected, summary):
    field = Field("x", values)
    assert (texts(field), field.summary) == (expected, summary)


def test_an_id_is_written_as_it_is():
    assert texts(Field("unit_id", [27549, 120])) == ["27549", "120"]


def test_times_have_the_decimals_that_tell_neighbors_apart():
    trials = fields_of(nap.IntervalSet([18.94, 25], [21.63, 27.69]))
    assert trials["length"].constant  # despite the rounding of a difference
    assert [trials[name].text(0) for name in ("start", "end", "length")] == [
        "18.94",
        "21.63",
        "2.69",
    ]
    events = fields_of(nap.Ts([13.68, 18.736]))
    assert texts(events["time"]) == ["13.680", "18.736"]
    assert texts(events["since last"]) == ["", "5.056"]
    assert texts(fields_of(nap.Ts([1, 1, 1.0004]))["time"]) == ["1.0000", "1.0000", "1.0004"]
    assert texts(fields_of(nap.Ts([0, 1e-6]))["time"]) == ["0.0000000", "0.0000010"]

    # Every end lies half-way between two steps of 10 µs.
    start = np.arange(50) / 100_000
    pulses = fields_of(nap.IntervalSet(start, start + 5e-6))
    assert len(set(texts(pulses["end"]))) == 50
    assert pulses["length"].text(0) == "0.0000050"


@pytest.mark.parametrize(
    "name, values, limits",
    [
        ("direction", [-3, 3.1], (0, math.tau)),
        ("angle_deg", [10.0, 20.0], (0, 360)),
        ("score", [-0.2, 0.5, NAN], (-0.5, 0.5)),
        ("depth", [10, math.inf, 40], (10, 40)),
        ("depth", [7, 7], (6.5, 7.5)),
        ("depth", [NAN, math.inf], (0, 1)),
        ("hash", [2**62], (2**62 - 1024, 2**62 + 1024)),  # 0.5 is lost in such a float
    ],
)
def test_limits_suit_what_a_number_means(name, values, limits):
    assert Field(name, values).limits == limits


def test_a_few_long_epochs_leave_the_colors_to_the_others():
    lengths = np.r_[np.linspace(1, 2, 99), 500]
    start = np.arange(100) * 1000
    field = fields_of(nap.IntervalSet(start, start + lengths))["length"]
    assert field.limits == pytest.approx((1, np.percentile(lengths, 97)))
    assert field.high == 500

    # Pynapple shortens an epoch by a microsecond where the next one begins.
    bins = fields_of(nap.IntervalSet([0, 1, 2], [1 - 1e-6, 2 - 1e-6, 3]))["length"]
    assert bins.summary == "1.00"
    assert bins.limits == pytest.approx((0.5, 1.5), abs=1e-5)


@pytest.mark.parametrize(
    "values",
    [
        [2.5, NAN, 1.5, 2.5],
        [20, NAN, 3, 20],
        ["b", None, "a", "b"],
        objects(True, None, False, True),
        objects("b", None, 10, "b"),  # by the text of both
    ],
)
def test_order_is_stable_with_missing_values_last(values):
    field = Field("x", np.tile(np.array(values, dtype=object), 50))
    up, down = np.tile([1, 2, 0, 1], 50), np.tile([0, 2, 1, 0], 50)
    np.testing.assert_array_equal(field.order(), np.argsort(up, kind="stable"))
    np.testing.assert_array_equal(field.order(True), np.argsort(down, kind="stable"))


def test_arrays_have_no_order():
    with pytest.raises(
        ValueError, match="'waveform' have no order. Sort by a field of numbers"
    ):
        Field("waveform", np.zeros((2, 82))).order()


def test_an_array_of_several_columns_gives_the_one_that_varies_most():
    waveform = np.random.default_rng(0).normal(size=(2, 82, 4)).astype(np.float32)
    waveform[1, 40, 2] = -20
    waveform[1, 5, 3] = NAN
    field = Field("waveform", waveform)
    np.testing.assert_array_equal(field.array(1), waveform[1, :, 2])
    assert field.array(1).dtype == np.float64

    tuning = Field("tuning", objects([1, 2], None))
    assert (tuning.array(0).tolist(), tuning.array(1)) == ([1, 2], None)
    assert Field("depth", [1, 2]).array(0) is None


@pytest.mark.parametrize(
    "values, constant",
    [
        ([3, 3], True),
        ([3], False),
        ([3, NAN], False),
        ([NAN, NAN], True),
        (["a", "a"], True),
        (["a", None], False),
        ([True, False], False),
        (np.ones((2, 82)), True),
        (objects([1, 2], [1, 3]), False),
    ],
)
def test_constant_means_several_rows_that_are_all_the_same(values, constant):
    assert Field("x", values).constant == constant


def test_each_source_has_its_metadata_and_what_viz_knows_itself():
    signals = np.zeros((3, 2))
    frame = nap.TsdFrame(t=np.arange(3), d=signals, metadata={"shank": [1, 1], "depth": [5, 9]})
    assert list(fields_of(frame)) == ["shank", "depth"]

    times, support = {7: [0, 1, 2, 3], 3: [1], 5: []}, nap.IntervalSet(0, 4)
    units = {unit: nap.Ts(t, time_support=support) for unit, t in times.items()}
    group = nap.TsGroup(units, support, metadata={"region": ["a", "b", "a"]})
    fields = fields_of(group)
    assert list(fields) == ["rate", "region"]
    assert fields["rate"].unit == "Hz"
    pd.testing.assert_series_equal(fields["rate"].values, pd.Series([0.25, 0, 1]))
    assert fields["region"].values.index.tolist() == [0, 1, 2]

    # Metadata of the same name wins and stays in its place.
    laps = fields_of(epochs(2, {"length": ["short", "long"], "day": [1, 1]}))
    assert list(laps) == ["length", "day", "start", "end", "duration"]
    assert (texts(laps["length"]), laps["end"].unit) == (["short", "long"], "s")

    assert list(fields_of(nap.Ts([0, 1]))) == ["time", "since last"]
    assert fields_of(nap.Tsd(t=[0, 1], d=[1, 2])) == {}


def test_epochs_without_rows_keep_their_fields():
    fields = fields_of(epochs(2, {"label": ["a", "b"], "depth": [1.5, 2]})[np.zeros(2, bool)])
    assert repr(list(fields)) == "['label', 'depth', 'start', 'end', 'length']"
    for field in fields.values():
        assert (field.summary, field.names, field.constant) == ("", (), False)
        assert len(field.order()) == len(field.codes) == 0
    assert fields["length"].limits == (0, 1)


def test_the_first_fields_tell_rows_apart():
    fields = {
        "uuid": Field("uuid", UUIDS),
        "notes": Field("notes", objects(*[{}] * 9)),
        "waveform": Field("waveform", np.eye(9)),
        "one": Field("one", [1] * 9),
        "region": Field("region", list("aabbccdde")),
        "depth": Field("depth", np.arange(9)),
    }
    first = first_fields(fields, used=("depth", None, "each"), live=("now", "region"))
    assert first == ["region", "depth", "now", "waveform", "uuid", "one"]

    # The seventh leaves no room for arrays, IDs and constants, except to sort or color.
    fields["rate"] = Field("rate", np.arange(9) / 7, "Hz")
    four = ["region", "depth", "rate", "now"]
    assert first_fields(fields, live=("now", "region")) == four
    assert first_fields(fields, ("uuid", "uuid"), ("now",)) == [*four, "uuid"]


def test_a_sorted_recording_with_an_atlas_shows_six_of_its_fields():
    rows = np.arange(9)
    table = {
        "rate": rows / 7,
        "preferred": 40.5 * rows - 170,
        "vector length": rows / 10,
        "tuning": np.eye(9),
        "acronym": ["PRE", "POST", "RSPv5"] * 3,
        "atlas_id": [1084, 1037, 279] * 3,
        "cluster_id": 9 * rows + 14,
        "label": [0.33, 0.67, 1] * 3,
        "depths": 20 * rows,
        "uuids": UUIDS,
        "pid": ["da8dfec1-d265"] * 9,
    }
    fields = {name: Field(name, values) for name, values in table.items()}
    first = ["rate", "preferred", "vector length", "acronym", "label", "depths"]
    for used in ((), ("preferred", "label")):  # a click on one of them never moves the others
        assert first_fields(fields, used, ("now",)) == first
    assert first_fields(fields, ("pid", "acronym"), ("now",)) == [*first[:5], "pid"]


def test_ten_million_events_cost_nothing_until_a_field_is_read():
    events = nap.Ts(np.arange(10_000_000) / 1000)
    laps = epochs(100_000, {"speed": np.arange(100_000) / 7})
    tracemalloc.start()
    fields, speed = fields_of(events), fields_of(laps)["speed"]
    assert np.shares_memory(fields["time"].values, events.t)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 100_000

    assert fields["time"].text(18_736) == "18.7360"
    assert fields["since last"].text(1) == "0.0010"
    assert fields["time"].limits == (0, 9999.999)
    assert speed.text(7) == "1"
