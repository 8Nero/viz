"""A selection and the look of a figure, written as the Python that brings them back.

The text uses three names: the `viewer`, the `session` that it shows and `nap` for Pynapple.
"""

import json
import math
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from .layout import reads_back
from .style.coloring import AUTOMATIC, ONE
from .style.colormaps import color_name, hex_color


class Unwritable(ValueError):
    """Why no call can say something, in words for the user."""


class _Code(str):
    """An argument that is Python already."""


def _write(value):
    """A value as Python, for scripts that import only viz and Pynapple."""
    if isinstance(value, _Code):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        return f"{{{', '.join(f'{_write(k)}: {_write(v)}' for k, v in value.items())}}}"
    if isinstance(value, list):
        return f"[{', '.join(map(_write, value))}]"
    if isinstance(value, tuple):
        return f"({', '.join(map(_write, value))}{',' * (len(value) == 1)})"
    return repr(value)


def _call(method, *args, **options):
    options = (f"{name}={_write(value)}" for name, value in options.items())
    return f"viewer.{method}({', '.join([*map(_write, args), *options])})"


def _is_plain(label):
    """Whether a label is a text or a number, which Python can write."""
    label = label.item() if isinstance(label, np.generic) else label
    return isinstance(label, (str, int)) or isinstance(label, float) and math.isfinite(label)


def _short(number):
    """Four digits, more than anybody sees of a size."""
    return float(f"{number:.4g}")


def _ends(low, high):
    """Two limits to a ten thousandth of what lies between them."""
    digits = 4 - math.floor(math.log10(high - low))
    return round(float(low), digits), round(float(high), digits)


# The data.


def source(viewer, view, index=None):
    """The input of a view, or one row, interval, event or body part of it."""
    if view in viewer.probe_views:
        if index is None:
            return _call("selected_contacts", view.name)
        for panel in view.panels:
            row = view.link.row(panel, index)
            if row is not None:
                return source(viewer, panel, row)
        raise Unwritable(f"No input shows a row on contact {view.row_name(index)}")
    whole = f"session[{_write(viewer.keys[view.name])}]"
    if view.name in viewer._exchanged:
        whole = _call("data", view.name)
    elif view.name in viewer.inputs:
        whole += ".data"
    if index is None:
        return whole
    if view not in viewer.panels:
        part = view.row_name(index)
        return f"{whole}.pose.loc[{_write([f'{part}_x', f'{part}_y'])}]"
    label = view.track.labels[index] if view.has_rows else index
    if view.track.is_frame:
        # Pynapple finds no label as long as two columns share any of them.
        named = view.track.source.columns.is_unique and _is_plain(label)
        return f"{whole}.loc[{_write(label)}]" if named else f"{whole}[:, {index}]"
    return f"{whole}[{_write(label)}]"


def selection(viewer):
    """What is selected, or else where the cursor is."""
    if viewer.range is not None:
        return f"nap.IntervalSet{_write(tuple(map(float, viewer.range)))}"
    view = viewer.selected
    if view is not None and viewer._in_sight(view) and view.told is not None:
        return source(viewer, view, view.told)
    # In full, since a rounded time can lie just before the frame that is on screen.
    return _call("seek", float(viewer.time), float(viewer.span))


# The look.


class Settings(NamedTuple):
    """What an input can open with: the calls that set it, also to what viz chooses itself."""

    path: bool  # whether it is drawn as one
    drawn: str
    labels: str
    order: str
    scale: str
    thresholds: tuple  # their values and their methods
    rules: dict


def settings(viewer):
    """The settings of every panel now. A look only tells what differs from the first ones."""
    return {
        panel.name: Settings(
            panel.state is not None,
            _drawn(viewer, panel),
            _labels(panel),
            _order(panel),
            _range(panel),
            (dict(panel.thresholds), dict(panel.methods)),
            dict(panel.rules),
        )
        for panel in viewer.panels
    }


def look(viewer):
    """What the figure shows and viz.show(session) does not, one call per line.

    A comment tells what no call can say. Settings of looks that are not on show are left out,
    and so are limits and colors of labels that wait for another map.
    """
    lines = []
    if not viewer.controls.shown:
        lines.append("# Only viz.show(session, controls=False) leaves out the controls")
    if viewer.theme != "dark":
        lines.append(f"viewer.theme = {_write(viewer.theme)}")
    if viewer.guides:
        lines.append("viewer.guides = True")
    else:
        kept = (view.name for view in viewer.views.values() if view.guides)
        lines.extend(_call("show_guides", name) for name in kept)
    for panel in viewer.panels:
        if panel.track.kind == "intervals":
            lines.extend(_intervals(viewer, panel))
    # The rows first, because a layout checks what fits on them.
    for link in viewer._probes.values():
        lines.extend(_contacts(viewer.views[link.probe.name]))
    for panel in viewer.panels:
        if panel.track.kind != "intervals":
            lines.extend(_rows(viewer, panel))
    # Before the layout as well, because its pixels are for a probe that stands or lies so.
    for view in viewer.probe_views:
        if view.chosen_input is not None:
            lines.append(_call("set_probe", view.name, shows=view.chosen_input))
        if view.orientation != "auto":
            lines.append(_call("set_orientation", view.name, view.orientation))
    lines.extend(_layout(viewer))
    for view in viewer.views.values():
        if view in viewer.panels:
            lines.extend(_scale(viewer, view))
            if (view.thresholds, view.methods) != viewer.opened[view.name].thresholds:
                lines.append(_try(_thresholds, viewer, view))
        lines.extend(_colors(viewer, view))
        if view in viewer.cameras.values():
            pose = {"points": view.show_points, "links": view.show_connections}
            if hidden := {key: False for key, on in pose.items() if not on}:
                lines.append(_call("show_pose", view.name, **hidden))
        sizes = {}
        for key in view.sizes:
            size = getattr(view.marks, key)
            if size != getattr(type(view.marks), key):
                sizes[key] = size if isinstance(size, str) else _short(size)
        if sizes:
            lines.append(_call("set_marks", view.name, **sizes))
        if view.chosen_fields is not None and view.shown_fields:
            lines.append(_call("show_fields", view.name, *view.shown_fields))
    return "\n".join(lines)


def _try(write, *args):
    """A line, or the comment that takes its place."""
    try:
        return write(*args)
    except Unwritable as reason:
        return f"# {' '.join(str(reason).split())}"


def _label(track, i):
    """The label of a column or unit, if it tells the row apart."""
    label = track.labels[i]
    if not _is_plain(label):
        raise Unwritable(f"A label of {track.name} is neither a text nor a number: {label!r}")
    if track.is_frame and track.source.columns.duplicated(keep=False)[i]:
        raise Unwritable(
            f"Several columns of {track.name} are called {_write(label)}. No call can choose "
            "between them"
        )
    return label


def _named(field, code):
    """A label of a field. Its text can stand for it, as for those that are missing."""
    label = field.labels[code] if code < len(field.labels) else None
    return label if _is_plain(label) else field.groups[1][code]


def _labeling(panel):
    return panel.track.groups.name if panel.track.groups else None


def _labels(panel):
    """The labels of the intervals."""
    groups, options = panel.track.groups, {}
    if groups and groups.separate:
        options["separate"] = True
    if panel.track.kind == "intervals" and not panel.named:
        options["named"] = False
    if groups and groups.field.reordered:
        options["labels"] = [_named(groups.field, i) for i in range(len(groups.field.labels))]
    return _call("group_intervals", panel.name, *([groups.name] if groups else ()), **options)


def _intervals(viewer, panel):
    name, groups = panel.name, panel.track.groups
    if (labels := _labels(panel)) != viewer.opened[name].labels:
        yield labels
    for field, kept in panel.filters.chosen.items():
        hidden = np.flatnonzero(~groups.shown) if groups and groups.name == field else ()
        if isinstance(kept, frozenset) and 0 < len(hidden) <= len(kept):
            for code in hidden:  # shorter than all that are left
                yield _call("set_category_visible", name, _named(groups.field, code), False)
        else:
            yield _filter(panel, field, kept)
    if panel.shades != viewer._shades_first(panel):
        yield _call("shade", name, panel.shades)


def _contacts(view):
    link, options = view.link, {}
    if link.step != 1:
        options["step"] = link.step
    if link.targets != set(link.contacts):
        options["targets"] = sorted(link.targets)
    ids = link.probe.contact_ids
    rows = view.filters.rows(np.flatnonzero(link.selected).tolist())
    kept = [] if len(rows) == len(ids) else [[ids[i] for i in sorted(rows)]]
    if kept or options:
        yield _call("select_contacts", link.probe.name, *kept, **options)
    for field, chosen in view.filters.chosen.items():
        yield _filter(view, field, chosen)


def _rows(viewer, panel):
    """Which columns or units are on show, how they are drawn and in what order."""
    name, track, opened = panel.name, panel.track, viewer.opened[panel.name]
    is_path, drawn = panel.state is not None, _drawn(viewer, panel)
    before = opened.drawn
    if opened.path and not is_path:
        before = _call("set_traces", name)
        yield before  # only a plot over time has rows to choose and to sort
    link = viewer._probe_for.get(name)
    usual = tuple(range(len(track.labels)))
    if link is not None and name in link.targets:
        usual = link.source_rows(name)  # which can still be in an order of their own
    if panel.unfiltered not in (None, usual) and not is_path:
        yield _try(_columns, panel)
    for field, kept in panel.filters.chosen.items():
        yield _filter(panel, field, kept)
    if drawn != before:
        yield drawn
    if not is_path and not panel.graded and (order := _order(panel)) != opened.order:
        yield order


def _drawn(viewer, panel):
    """How a frame is drawn."""
    look, name = panel.view_type.lower(), panel.name
    if look == "path":
        columns = panel.state.reader.columns
        return _call("set_state_space", name, *columns, **_path(viewer, panel))
    if look == "image":
        options = {} if panel.statistic == "mean" else {"statistic": panel.statistic}
        if panel.scale_choice is not None:
            options["scale"] = panel.scale_choice
        return _call("set_heatmap", name, **options)
    return _call("set_areas" if look == "areas" else "set_traces", name)


def _order(panel):
    """The order of the rows, even while a scale or a path has no use for it."""
    options = {} if panel.descending is None else {"descending": panel.descending}
    ordered = options or panel.sort_field is not None
    if ordered and panel.track.is_group and panel.scale_choice:
        options["scale"] = True
    return _call("sort_by", panel.name, panel.sort_field, **options)


def _columns(panel):
    return _call("set_columns", panel.name, [_label(panel.track, i) for i in panel.unfiltered])


def _filter(panel, name, kept):
    if isinstance(kept, frozenset):
        field = panel.fields[name]
        missing = len(field.labels)
        labels = [None if k == missing else _named(field, k) for k in sorted(kept)]
        return _call("filter_rows", panel.name, name, labels=labels)
    ends = {key: end for key, end in zip(("low", "high"), kept) if math.isfinite(end)}
    return _call("filter_rows", panel.name, name, **ends)


def _path(viewer, panel):
    """The options of a path that are not the usual ones."""
    given, options = panel.state.options, {}
    if given["trail"] is not None:
        options["trail"] = given["trail"]
    if given["reference"] is not None:
        options["reference"] = _Code(_epochs(viewer, panel, given["reference"]))
    if not given["equal_aspect"]:
        options["equal_aspect"] = False
    if given["follow"]:
        options["follow"] = True
    if given.get("angle") is not None:
        options["angle"] = given["angle"]
    return options


def _epochs(viewer, panel, wanted):
    """An IntervalSet by the name that the session has for it, else by its times."""
    if np.array_equal(wanted.values, panel.track.support):
        return f"{source(viewer, panel)}.time_support"
    for other in viewer.panels:
        if other.track.source is wanted:
            return source(viewer, other)
    starts, ends = (_write(times.tolist()) for times in (wanted.start, wanted.end))
    return f"nap.IntervalSet({starts}, {ends})"


def _layout(viewer):
    layout = viewer.layout
    # A look without room for a layer keeps it for the others, but no call puts it there or
    # hides it.
    # Lines come by the number of their color, because a new figure counts them again.
    layers_on = {
        p.name: sorted(p.time_layers, key=lambda q: q.slot if q.track.kind == "trace" else -1)
        for p in viewer.panels
        if p.state is None
    }
    over = {
        name: [layer.name for layer in layers if layer is not viewer.views[name].primary]
        for name, layers in layers_on.items()
    }
    placed = () if layout.automatic else layout.shown
    if layout.automatic:
        yield from (_call("hide", name) for name in viewer.views if name in layout.hidden)
    else:
        # Beside a view called "a + b", what lies on top of a needs a call of its own.
        names = list(viewer.views)
        joined = {name: q for name, q in over.items() if reads_back([name, *q], names)}
        placed = [name for name in placed if name in joined]
        yield _call("set_layout", _Code(layout.format(over=joined)))
    for name, tops in over.items():
        if name not in placed:
            yield from (_call("add_layer", name, source=top) for top in tops)
        for layer in layers_on[name]:
            if not layer.visible:
                yield _call("set_layer_visible", name, layer.name, False)
    for name in over:
        chosen = viewer.views[name].selected
        if chosen in [track.name for track in viewer.views[name].jump_targets]:
            yield _call("select_interval", name, chosen)
    if layout.maximized:
        yield _call("maximize", layout.maximized)


def _range(panel):
    """The range of the traces, also while something else is drawn."""
    scale, args, options = panel.scale, [], {}
    if scale.independent:
        args.append("independent")
    apart = scale.independent or scale.centered
    if scale.locked and not apart and scale.span:
        half = scale.span / 2
        options["limits"] = _ends(scale.center - half, scale.center + half)
    elif scale.locked:
        options["locked"] = True
    if scale.gain != 1:
        options["gain"] = _short(scale.gain)
    return _call("set_scale", panel.name, *args, **options)


def _thresholds(viewer, panel):
    """The thresholds that differ from the first ones. None takes one away."""
    now, methods = panel.thresholds, panel.methods
    before, former = viewer.opened[panel.name].thresholds
    if not now:
        return _call("set_threshold", panel.name, None)
    changed = {}  # columns by the method that has to be told, or None
    for i in sorted(now.keys() | before.keys()):
        if (now.get(i), methods.get(i)) != (before.get(i), former.get(i)):
            told = i in now and methods[i] != former.get(i, "above")
            changed.setdefault(methods[i] if told else None, []).append(i)
    lines = []
    for method, columns in changed.items():
        values = {_label(panel.track, i): now.get(i) for i in columns}
        value = values if panel.track.is_frame else now[0]
        lines.append(_call("set_threshold", panel.name, value, *([method] if method else [])))
    return "\n".join(lines)


def found(viewer, panel, column):
    """The intervals that a threshold finds, with Pynapple alone."""
    trace = source(viewer, panel, column if panel.track.is_frame else None)
    value, method = _write(panel.thresholds[column]), _write(panel.methods[column])
    return f"{trace}.threshold({value}, {method}).time_support"


def _scale(viewer, panel):
    """The range of traces. Other looks have none, and only the traces keep theirs."""
    scale, name = panel.scale, panel.name
    if any(layer.alone and layer.own.fitted for layer in panel.trace_layers):
        yield f"# The line on {_write(name)} is fitted to what is in view when this runs"
        yield _call("refit", name)
    if panel.track.kind != "trace" or panel.state is not None or panel.primary.fills:
        return
    line = _range(panel)
    if scale.fitted and (scale.independent or scale.centered):
        # No limits suit all rows.
        if scale.independent:
            yield _call("set_scale", name, "independent")
        yield f"# The rows of {_write(name)} are fitted to what is in view when this runs"
        yield _call("refit", name)
        if scale.gain != 1:
            yield line
    elif line != viewer.opened[name].scale:
        yield line


def _colors(viewer, view):
    """The colors that a view did not open with."""
    name, rule = view.name, view.chosen
    opened = viewer.opened[name].rules if view in viewer.panels else {}
    before = opened.get(view.look, AUTOMATIC)
    if rule == before:
        return
    # Colors of single rows come on top. Anything else starts from what viz chooses.
    added = before.own.items() <= rule.own.items()
    if not added or replace(rule, own=before.own) != before:
        lines = list(_followed(view))
        if before != AUTOMATIC and not any(line.startswith("viewer.") for line in lines):
            yield _call("set_color", name)
        yield from lines
    by = view.follows(view.look, rule)
    rows = {i: color for (owner, i), color in rule.own.items() if owner is None}
    labels = {i: color for (owner, i), color in rule.own.items() if owner == by}
    if rows:
        yield _try(_own_rows, view, rows)
    if labels and view.paint.swatches is not None:  # else they wait for another map
        field = view.fields[by]
        if view in viewer.panels and field.defined and by != _labeling(view):
            # A new figure would not know a label that an edit has used up.
            used = {*np.unique(field.codes).tolist()}
            labels = {i: q for i, q in labels.items() if i in used or i >= len(field.labels)}
        keys = [_named(field, code) for code in labels]
        named = dict(zip(keys, map(color_name, labels.values())))
        if not named:
            return
        yield _call("set_color", name, named, **({} if rule.by is None else {"by": by}))


def _followed(view):
    """The one color of a view, or what its colors follow."""
    name, look, rule = view.name, view.look, view.chosen
    by, usual = view.follows(look, rule), view.follows(look, AUTOMATIC)
    if by == ONE:
        if rule.color or by != usual:
            color = color_name(hex_color(rule.color or view.paint.plain))
            yield _call("set_color", name, color)
        return
    options = {} if by == usual else {"by": by}
    if by in rule.limits and view.paint.limits is not None:  # else they wait for another map
        options["limits"] = _ends(*rule.limits[by])
    yield from _mapped(view, rule.maps.get(by), options)


def _own_rows(view, colors):
    if view.look == "rows":
        keys = [_label(view.track, i) for i in colors]
    else:
        names = view.link.probe.contact_ids if view.look == "contacts" else view.video.parts
        keys = [names[i] for i in colors]
    return _call("set_color", view.name, dict(zip(keys, map(color_name, colors.values()))))


def _mapped(view, cmap, options):
    """What the colors follow, through which map. One of your own has colors but no name."""
    if isinstance(cmap, str):
        options["cmap"] = cmap
    elif cmap is not None and cmap.colors is not None:
        # A list would give numbers a gradient, also where this map has none.
        if not cmap.single or view.paint.suits in ("label", "row"):
            options["cmap"] = [hex_color(color[:3]) for color in cmap.colors]
    if options:
        yield _call("set_color", view.name, **options)
    if cmap is not None and "cmap" not in options:
        name = _write(view.name)
        yield f"# The color map of {name} is your own and has no name to write here"
