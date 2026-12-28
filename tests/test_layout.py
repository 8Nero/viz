"""The arrangement of views as pure geometry, by hand-written rules and at random."""

import ast
import random

import pytest

from viz.layout import RULER, Shape, Tree, band_height, parse, probe_height, probe_width

SIZE = 1280, 770


def shapes(text):
    """Shapes by name. The first letters of a name say what the view is."""
    known = {
        "cam": lambda: Shape("picture"),
        "trials": lambda: Shape("time", height=band_height()),
        "licks": lambda: Shape("time", height=36),
        "probe": lambda: Shape(
            "probe", width=probe_width(1), height=probe_height(1), follows=("lfp", "units")
        ),
    }
    kinds = {
        name: next((k for k in known if name.startswith(k)), None) for name in text.split()
    }
    return {name: known[kind]() if kind else Shape("time") for name, kind in kinds.items()}


def laid(text, spec=None):
    tree = Tree(shapes(text))
    if spec is not None:
        tree.set(parse(spec, tree.views))
    return tree


def rects(tree, size=SIZE):
    return tree.rects(*size).views


def border(tree, before, after, size=SIZE):
    return next(b for b in tree.rects(*size).borders if b.key == (before, after))


def check(tree, size=SIZE):
    """Views, rulers and borders cover each pixel of the area once."""
    width, height = size
    placed = tree.rects(*size)
    every = [*placed.views.values(), *placed.rulers.values(), *(b.rect for b in placed.borders)]
    assert all(0 <= x and 0 <= y and x + w <= width and y + h <= height for x, y, w, h in every)
    assert all(isinstance(v, int) and v >= 0 for rect in every for v in rect)
    # With the right total, no overlap means that nothing is left out.
    assert sum(w * h for *_, w, h in every) == (width * height if tree.shown else 0)
    for i, (x, y, w, h) in enumerate(every):
        for a, b, c, d in every[:i]:
            assert x >= a + c or a >= x + w or y >= b + d or b >= y + h
    keys = [b.key for b in placed.borders]
    assert len(set(keys)) == len(keys) == max(0, len(placed.views) - 1)
    return placed


@pytest.mark.parametrize(
    "views, code",
    [
        ("lfp units", '["lfp", "units"]'),
        ("cam1 cam2 cam3", '("cam1", "cam2", "cam3")'),
        ("lfp cam units", '("cam", ["lfp", "units"])'),
        ("cam1 lfp cam2", '(["cam1", "cam2"], "lfp")'),
        ("cam1 cam2 cam3 lfp units", '[("cam1", "cam2", "cam3"), "lfp", "units"]'),
        ("probeA lfp probeB units", '(["probeA", "probeB"], ["lfp", "units"])'),
        ("cam probe lfp units", '("cam", "probe", ["lfp", "units"])'),
        ("cam1 cam2 cam3 probe lfp", '[("cam1", "cam2", "cam3"), ("probe", "lfp")]'),
        ("lfp", '"lfp"'),
    ],
)
def test_default_arrangement(views, code):
    tree = laid(views)
    assert tree.format() == code
    check(tree)


def test_default_shares():
    beside = rects(laid("cam lfp units"))
    assert beside["cam"] == (0, 0, round(1279 * 0.38), 770)
    above = rects(laid("cam1 cam2 cam3 lfp units"))
    assert above["cam1"][3] == pytest.approx((770 - 2 - RULER) * 0.4, abs=1)
    assert above["lfp"][3] == pytest.approx(above["units"][3], abs=1)
    # What has fixed pixels takes nothing from the time views that share the rest.
    slim = rects(laid("cam1 cam2 cam3 trials licks lfp units"))
    assert slim["cam1"][3] == pytest.approx((770 - 26 - 36 - 4 - RULER) * 0.4, abs=1)
    # The same rule holds for a layout without numbers.
    assert rects(laid("cam lfp units", ("cam", ["lfp", "units"]))) == beside
    assert [probe_width(n) for n in (1, 4, 8)] == [104, 260, 320]
    assert [band_height(n) for n in (1, 3, 4, 5, 100)] == [26, 70, 92, 142, 400]


def test_fixed_views_keep_their_pixels_and_fill_what_nothing_else_can():
    tree = laid("trials licks lfp")
    placed = check(tree)
    assert [placed.views[n][3] for n in ("trials", "licks")] == [26, 36]
    assert placed.views["lfp"][3] == 770 - 26 - 36 - 2 - RULER
    tree.views["trials"].height = band_height(3)
    assert rects(tree)["trials"][3] == 70
    tree.remove("lfp")
    placed = check(tree)
    assert abs(placed.views["trials"][3] - placed.views["licks"][3]) <= 1
    # A row of fixed views is as high as the highest, each above its own ruler.
    placed = check(laid("trials licks lfp", ["lfp", ("trials", "licks")]))
    assert placed.views["trials"][3] == placed.views["licks"][3] == 36


def test_a_column_of_time_views_ends_in_one_ruler():
    placed = check(laid("a b cam", ["a", "b", "cam"]))
    assert list(placed.rulers) == ["b"]
    x, y, w, h = placed.views["b"]
    assert placed.rulers["b"] == (x, y + h, w, RULER)
    assert set(check(laid("a b c d", (["a", "b"], ["c", ["d"]]))).rulers) == {"b", "d"}
    assert set(check(laid("a b c", [("a", "b"), "c"])).rulers) == {"a", "b", "c"}
    assert not check(laid("cam probe")).rulers
    # A column inside another has the same time axis.
    assert list(check(laid("a b c", ["a", ["b", "c"]])).rulers) == ["c"]


@pytest.mark.parametrize("size", [(200, 150), (331, 240), (1280, 770)])
def test_least_size_when_there_is_room(size):
    tree = laid("a b trials c", [1000, "a", 1, "b", "trials", 1, "c"])
    assert min(rect[3] for rect in check(tree, size).views.values()) >= 20
    tree = laid("probe a b", ("probe", 1, "a", 1000, "b"))
    assert min(rect[2] for rect in check(tree, size).views.values()) >= 20


def test_too_little_room_overlaps_nothing():
    tree = laid("a b c d trials licks probe cam")
    for size in ((40, 30), (90, 60), (150, 90)):
        check(tree, size)


def test_insert_takes_half_of_a_view_or_a_third_of_the_window():
    tree = laid("a b c", ["a", "b"])
    before = rects(tree)
    tree.insert("c", "a", "right")
    after = rects(tree)
    x, y, w, h = before["a"]
    assert after["a"] == (x, y, round((w - 1) / 2), h - RULER)
    assert after["c"][0] == after["a"][2] + 1 and after["b"] == before["b"]
    # From one place to another, closing the gap.
    tree.insert("c", "b", "top")
    assert tree.format() == '[0.5, "a", 0.25, "c", 0.25, "b"]'
    tree.insert("a", None, "left")
    assert tree.format() == '(0.34, "a", 0.66, ["c", "b"])'
    tree.insert("b", None, "right")
    assert rects(tree)["b"][2] == pytest.approx(1278 * 0.34, abs=1)
    assert tree.shown == ["a", "c", "b"]
    # A view of fixed size takes its pixels and leaves the shares alone.
    tree = laid("a b trials", ["a", "b"])
    tree.insert("trials", "a", "bottom")
    assert tree.format() == '["a", "trials", "b"]'
    check(tree)


def test_a_probe_opens_beside_the_views_that_follow_it():
    tree = laid("cam probe trials lfp units", ("cam", ["trials", "lfp", "units"]))
    tree.show("probe")
    assert tree.format() == '("cam", "probe", ["trials", "lfp", "units"])'
    assert check(tree).views["probe"][2] == 104
    tree = laid("cam probeA probeB x lfp", [("x", "cam"), "lfp"])
    tree.show("probeA")
    tree.show("probeB")
    assert tree.format() == '[("x", "cam"), (["probeA", "probeB"], "lfp")]'


def test_views_without_a_place_open_near_their_kind():
    tree = laid("cam1 cam2 a b", "a")
    for name in ("cam1", "b", "cam2"):
        tree.show(name)
    assert tree.format() == '(["cam1", "cam2"], ["a", "b"])'


def test_hidden_views_come_back_in_any_order():
    tree = laid("cam1 cam2 probe trials lfp units")
    tree.resize(border(tree, "lfp", "units"), 90)
    tree.resize(border(tree, "trials", "lfp"), 14)
    before = check(tree)
    for names in (["cam1"], ["cam2", "cam1"], ["lfp", "trials", "units"], list(tree.views)):
        for name in names:
            tree.remove(name)
            check(tree)
            assert name not in tree.shown
        for name in names:
            tree.show(name)
        assert check(tree)[:2] == before[:2]
    # Its neighbors may have changed meanwhile.
    tree.remove("lfp")
    tree.insert("units", None, "bottom")
    tree.show("lfp")
    assert tree.shown == ["cam1", "cam2", "probe", "trials", "lfp", "units"]
    check(tree)


def test_hidden_views_leave_the_visible_ones_alone():
    tree = laid("cam1 cam2 a b c", ["cam1", "cam2", "a", "b"])
    tree.remove("cam2")
    before = rects(tree)
    tree.insert("c", "b", "right")
    after = check(tree).views
    assert after["cam1"] == before["cam1"] and after["a"][3] + RULER >= before["a"][3]
    tree.insert("c", "a", "top")
    assert check(tree).views["cam1"] == before["cam1"]
    # A drag meanwhile does not change what the hidden one comes back to.
    tree = laid("a b c")
    tree.remove("c")
    tree.resize(border(tree, "a", "b"), 1)
    tree.show("c")
    assert rects(tree)["c"][3] == pytest.approx((768 - RULER) / 3, abs=2)


def test_hiding_a_view_without_a_place_does_not_keep_it_hidden():
    tree = laid("a b", "a")
    tree.remove("b")
    tree.show("b")
    assert tree.shown == ["a", "b"]


def test_swap_and_maximize():
    tree = laid("cam trials lfp units")
    before = rects(tree)
    tree.swap("lfp", "cam")
    after = check(tree).views
    assert after["lfp"][:3] == before["cam"][:3] and after["cam"] == before["lfp"]
    tree.maximized = "lfp"
    placed = check(tree)
    assert placed.views == {"lfp": (0, 0, 1280, 770 - RULER)} and list(placed.rulers) == ["lfp"]
    assert set(tree.shown) == {"cam", "trials", "lfp", "units"}
    tree.remove("lfp")
    assert set(rects(tree)) == {"cam", "trials", "units"}
    # The sizes are automatic again if a view of fixed size made room for another.
    tree = laid("cam trials a b", (["cam", "trials", "a"], "b"))
    tree.swap("trials", "b")
    assert tree.format() == '(["cam", "b", "a"], "trials")'


def test_a_border_follows_the_pointer_and_moves_nothing_else():
    tree = laid("a trials licks b c", ["a", "trials", "licks", "b", ["c"]])
    for before, after, delta in [
        ("b", "c", 50),
        ("a", "trials", -30),
        ("licks", "b", -9),
        ("trials", "licks", 5),
    ]:
        grabbed = border(tree, before, after)
        others = {b.key: b.rect for b in tree.rects(*SIZE).borders if b is not grabbed}
        for step in (delta // 2, 3 * delta, delta):  # always from where the drag began
            tree.resize(grabbed, step)
        x, y, w, h = grabbed.rect
        assert border(tree, before, after).rect == (x, y + delta, w, h)
        others.pop((before, after))
        assert others == {k: border(tree, *k).rect for k in others}
    # Two fixed views trade pixels.
    tree = laid("trials licks a")
    tree.resize(border(tree, "trials", "licks"), 10)
    assert tree.pixels == {"trials": 36, "licks": 26}
    tree.resize(border(tree, "licks", "a"), 1000)
    assert tree.pixels["licks"] == 400
    tree.resize(border(tree, "licks", "a"), -1000)
    assert tree.pixels["licks"] == 20
    assert tree.format() == '["trials:36", "licks:20", "a"]'


def test_borders_of_groups():
    # Only the neighbor gives way in a column inside another.
    tree = laid("a b c d", ["a", ["b", "c"], "d"])
    before = rects(tree)
    tree.resize(border(tree, "a", "b"), 60)
    after = check(tree).views
    assert after["b"][3] == before["b"][3] - 60
    assert after["c"] == before["c"] and after["d"] == before["d"]
    # Probes in one column share its width.
    tree = laid("probeA probeB lfp")
    tree.resize(border(tree, "probeB", "lfp"), 24)
    assert {rects(tree)[name][2] for name in ("probeA", "probeB")} == {128}
    # Fixed views that fill a column divide it by share.
    tree = laid("trials licks")
    tree.resize(border(tree, "trials", "licks"), 200)
    assert not tree.pixels and check(tree).views["trials"][3] == 574


def test_drop():
    tree = laid("cam trials a b c", ("cam", ["trials", "a", "b"]))
    views = rects(tree)
    x, y, w, h = views["a"]
    assert tree.drop(5, 300, "a") == (None, "left", (0, 0, round(1280 * 0.34), 770))
    assert tree.drop(700, 765, "c")[:2] == (None, "bottom")
    assert tree.drop(x + w / 2, y + h / 2, "b") == ("a", "middle", views["a"])
    assert tree.drop(x + w / 2, y + h * 0.26, "b") == ("a", "top", (x, y, w, round(h / 2)))
    target, side, rect = tree.drop(x + w * 0.8, y + h / 2, "c")
    assert (target, side) == ("a", "right") and rect[0] + rect[2] == x + w
    assert tree.drop(x + 100, y + h / 2, "a") is None
    assert tree.drop(1300, 300, "a") is None
    # A low view has only an upper and a lower half, also at its left end.
    assert tree.drop(x + 1, 14, "a")[:2] == ("trials", "bottom")
    # A slim view shows how little it takes. The ruler belongs to the view above it.
    assert tree.drop(x + w / 2, y + h - 5, "trials").rect == (x, y + h - 26, w, 26)
    bx, by, bw, bh = views["b"]
    assert tree.drop(bx + bw / 2, by + bh + 5, "a")[:2] == ("b", "bottom")
    # An empty window takes a view as a whole.
    tree.set(parse([], tree.views))
    assert tree.drop(300, 300, "a") == (None, "left", (0, 0, 1280, 770))
    tree.insert("a", None, "left")
    assert tree.format() == '"a"' and tree.drop(300, 300, "a") is None
    # A window with room for the ruler alone.
    tree.rects(200, 15)
    assert tree.drop(100, 8, "b").target == "a"


def test_parse_reads_looks_pixels_shares_and_views_on_top():
    names = ["camera", "position", "sides", "units", "speed", "a:b + c"]
    plan = parse(
        (["camera", "position:path"], [2, "sides:60", "units:image + speed + sides"]), names
    )
    assert plan.looks == {"position": "path", "units": "image"}
    assert plan.over == {"units": ["speed", "sides"]} and plan.pixels == {"sides": 60}
    # A name may contain the signs.
    plan = parse(["a:b + c:traces + speed", "units"], names)
    assert plan.root.kids == ["a:b + c", "units"] and plan.looks == {"a:b + c": "traces"}

    views = {name: Shape("time") for name in names} | {"sides": Shape("time", height=26)}
    tree = Tree(views)
    tree.set(parse(["sides:60", ("units", "a:b + c")], names))
    code = tree.format({"units": "image"}, {"units": ["speed"]})
    assert code == '["sides:60", ("units:image + speed", "a:b + c")]'
    # Pixels of a view that shares the space by now would be refused.
    views["sides"].height = None
    assert tree.format() == '["sides", ("units", "a:b + c")]'
    again = parse(ast.literal_eval(code), names)
    assert again.looks == {"units": "image"} and again.over == {"units": ["speed"]}


@pytest.mark.parametrize(
    "spec, message",
    [
        (["unit"], "No view is called 'unit'. Choose from units, speed, trials"),
        ("units + sped", "No view is called 'sped'"),
        (["units", ("speed", "units")], "names units twice"),
        ("units + units", "names units twice"),
        ("units + speed + speed", "names speed twice"),
        ("units:pth", "no look 'pth'. Choose from traces, image, areas, path"),
        ("units + speed:image", "speed has no look of its own on top of units"),
        ("trials:5", "20 to 400 pixels, not 5"),
        ("units:60", "units has no size in pixels"),
        ([0, "units"], "one positive number"),
        ([1, 2, "units"], "one positive number"),
        (["units", 2], "share 2 needs a view"),
        (["units", []], "needs a view"),
    ],
)
def test_parse_says_what_is_wrong(spec, message):
    tree = laid("units speed trials")
    before = tree.format()
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        tree.set(parse(spec, tree.views))
    assert tree.format() == before
    with pytest.raises(TypeError, match="names, lists and tuples"):
        parse({"units": 1}, tree.views)


@pytest.mark.parametrize("seed", range(12))
def test_random_arrangements(seed):
    rng = random.Random(seed)
    tree = laid("cam1 cam2 probeA probeB probeC trials runs licks lfp units speed theta")
    tree.views["runs"].height = band_height(4)
    sizes = [(1280, 770), (1921, 1043), (3840, 2050), (640, 401), (300, 260)]
    done = dict.fromkeys(("insert", "remove", "show", "swap", "resize", "drop"), 0)
    for _ in range(300):
        size = rng.choice(sizes)
        shown = tree.shown
        name = rng.choice(list(tree.views))
        what = rng.choice(list(done))
        if what == "insert":
            others = [other for other in shown if other != name]
            target = rng.choice([None, *others])
            tree.insert(name, target, rng.choice(["left", "right", "top", "bottom"]))
            assert name in tree.shown
        elif what == "remove" and name in shown:
            before = tree.rects(*size)[:2]
            tree.remove(name)
            check(tree, size)
            tree.show(name)
            assert tree.rects(*size)[:2] == before
            if len(shown) > 3:
                tree.remove(name)
        elif what == "show" and name not in shown:
            tree.show(name)
            assert set(tree.shown) == {*shown, name}
        elif what == "swap" and len(shown) > 1:
            tree.swap(*rng.sample(shown, 2))
            assert sorted(tree.shown) == sorted(shown)
        elif what == "resize" and (borders := tree.rects(*size).borders):
            grabbed = rng.choice(borders)
            before = tree.rects(*size)[:2]
            tree.resize(grabbed, rng.randint(-900, 900))
            check(tree, size)
            tree.resize(grabbed, 0)
            assert tree.rects(*size)[:2] == before
            delta = rng.randint(-300, 300)
            tree.resize(grabbed, delta)
            low, high = grabbed.reach
            moved = border(tree, *grabbed.key, size).rect
            axis = 0 if grabbed.across else 1
            assert moved[axis] - grabbed.rect[axis] == min(max(delta, low), high)
        elif what == "drop":
            tree.rects(*size)
            spot = tree.drop(rng.randrange(size[0]), rng.randrange(size[1]), name)
            if spot is None:
                continue
            x, y, w, h = spot.rect
            assert 0 <= x and 0 <= y and x + w <= size[0] and y + h <= size[1]
            if spot.side != "middle":
                tree.insert(name, spot.target, spot.side)
                if name.startswith("probe") and h > 4:
                    assert tree.rects(*size).views[name] == spot.rect
            elif name in shown:
                tree.swap(name, spot.target)
        else:
            continue
        done[what] += 1
        placed = check(tree, size)
        again = Tree(tree.views)
        again.set(parse(ast.literal_eval(tree.format()), tree.views))
        for other in sizes:
            assert again.rects(*other)[:2] == tree.rects(*other)[:2], tree.format()
        if size[0] > 1900:  # room for all of them, whatever the arrangement
            assert min(min(rect[2:]) for rect in placed.views.values()) >= 20
    assert min(done.values()) > 0


def test_a_probe_stands_beside_other_views_and_lies_above_or_below_them():
    tree = laid("probe lfp units", ("probe", ["lfp", "units"]))
    assert check(tree).views["probe"][2:] == (104, SIZE[1])
    tree.resize(border(tree, "probe", "lfp"), 40)
    assert tree.format() == '("probe:144", ["lfp", "units"])'
    # The place where it would go is as high as it will be there.
    lies = probe_height(1)
    assert tree.drop(400, 5, "probe").rect[3] == lies
    before = rects(tree)
    tree.insert("probe", None, "top")
    assert tree.format() == '["probe", "lfp", "units"]'  # without the pixels of its width
    now = check(tree).views
    assert now["probe"] == (0, 0, SIZE[0], lies)
    assert now["lfp"][3] == pytest.approx(before["lfp"][3] - (lies + 1) / 2, abs=1)
    tree.resize(border(tree, "probe", "lfp"), 30)
    assert rects(tree)["probe"][3] == lies + 30
    assert tree.format().startswith(f'["probe:{lies + 30}", ')
    tree.insert("probe", "units", "bottom")
    assert rects(tree)["probe"][3] == lies + 30  # it still lies, so it keeps them
    tree = laid("probe lfp units cam", ["cam", ("probe:144", ["lfp", "units"])])
    tree.swap("probe", "lfp")
    assert "probe:" not in tree.format()
    # The size of the other direction does not count, and comes back with it.
    tree = laid("probe lfp cam", ["cam", ("probe:300", "lfp")])
    tree.remove("lfp")
    assert tree.format() == '["cam", "probe"]' and rects(tree)["probe"][3] == lies
    tree.show("lfp")
    assert tree.format() == '["cam", ("probe:300", "lfp")]'


def test_stacked_probes_beside_other_views_share_their_height():
    tree = laid("probeA probeB probeC lfp")
    wide = [rects(tree)[name][2] for name in ("probeA", "probeB", "probeC")]
    tree.resize(border(tree, "probeC", "lfp"), 200)
    assert tree.format() == '(["probeA:304", "probeB:304", "probeC:304"], "lfp")'
    before = rects(tree)
    tree.resize(border(tree, "probeA", "probeB"), -100)
    after = check(tree).views
    assert after["probeA"][3] == before["probeA"][3] - 100
    assert after["probeC"] == before["probeC"] and after["lfp"] == before["lfp"]
    assert tree.pixels == {} and ', "probeA:304"' in tree.format()  # as shares, not as pixels
    again = laid("probeA probeB probeC lfp", ast.literal_eval(tree.format()))
    assert rects(again) == after
    # One more takes its part of the column, as the preview says.
    tree = laid("probeA probeB lfp", ("probeA", "lfp"))
    x, y, w, h = rects(tree)["probeA"]
    drop = tree.drop(x + w / 2, y + h - 40, "probeB")
    tree.insert("probeB", *drop[:2])
    assert (
        abs(rects(tree)["probeB"][3] - drop.rect[3]) <= 1
        and rects(tree)["probeB"][2] == wide[0]
    )
    # Carried to the top it lies, with a height of its own.
    tree.resize(border(tree, "probeB", "lfp"), 200)
    assert tree.drop(400, 5, "probeA").rect[3] == probe_height(1)
    tree.insert("probeA", None, "top")
    assert rects(tree)["probeA"][3] == probe_height(1)
    assert tree.format() == '["probeA", ("probeB:304", "lfp")]'


def test_a_pair_among_stacked_probes_keeps_the_heights_in_the_code():
    code = (["probeA", ("probeB", "probeC")], "lfp")
    tree = laid("probeA probeB probeC lfp", code)
    tree.resize(border(tree, "probeA", "probeB"), -200)
    again = laid("probeA probeB probeC lfp", ast.literal_eval(tree.format()))
    assert rects(again) == rects(tree) != rects(laid("probeA probeB probeC lfp", code))


def test_a_probe_in_a_row_asks_for_no_height():
    tree = laid("cam probe licks lfp", [("cam", "probe", "licks"), "lfp"])
    alone = laid("cam licks lfp", [("cam", "licks"), "lfp"])
    assert check(tree).views["probe"][3] == check(alone).views["cam"][3]
