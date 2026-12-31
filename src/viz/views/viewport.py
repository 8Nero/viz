"""Build the plots of a session, check their layers and place them in the figure."""

from ..layout import EVENTS, Shape, band_height, probe_shape
from .camera import Camera
from .panel import Panel
from .probe_view import ProbeView

FEW_STATES = 12  # more shares of one than this are an image, because their areas get too thin


def share_labels(tracks, among=None):
    """Give a state one color in its stack and as the label of an interval or unit.

    That holds for the tracks `among` these, by default all of them.
    """
    for stack in tracks:
        few = stack.shares and len(stack.labels) <= FEW_STATES
        if few and all(isinstance(name, str) for name in stack.labels):
            for track in tracks if among is None else among:
                track.share_labels(stack.labels)


def make_views(figure, session, colors):
    """Assign subplots to cameras, tracks and probes in their opening order."""
    subplots = iter(figure)
    cameras = {
        k: Camera(next(subplots), k, video, colors) for k, video in session.videos.items()
    }
    # Interval sets without labels start in different colors: the last one of the palette,
    # then those after the labels.
    labels = max((len(t.groups.names) for t in session.intervals if t.groups), default=0)
    plain_first = sorted(session.intervals, key=lambda t: t.groups is not None)
    slots = {t.name: labels + i if i else 0 for i, t in enumerate(plain_first)}
    panels = [
        Panel(
            next(subplots),
            t,
            colors,
            session.units.get(t.name, ""),
            slots.get(t.name, 0),
            session.probe_for.get(t.name),
        )
        for t in session.tracks
    ]
    probe_views = [
        ProbeView(
            next(subplots),
            link,
            [p for p in panels if p.link is link],
            colors,
        )
        for link in session.probes.values()
    ]
    for panel in panels:
        # Only one interval set shades the others by default.
        if session.intervals and panel.track is session.intervals[0]:
            panel.shades = True
        if panel.track.shares:
            few = panel.states and len(panel.labels) <= FEW_STATES
            panel.set_cells("areas" if few else "image", panel.columns, "mean")
    return cameras, panels, probe_views


def _shape(view):
    """What the layout needs to know about a view as it looks now."""
    if isinstance(view, ProbeView):
        shanks, follows = len(view.link.probe.shanks), tuple(view.link.contacts)
        units = any(panel.track.is_group for panel in view.panels)
        return probe_shape(shanks, follows, view.orientation, units)
    if not isinstance(view, Panel) or view.state is not None:
        return Shape("picture")
    if view.track.kind == "intervals":
        return Shape("time", height=band_height(view.lanes))
    alone = view.track.kind == "events" and not view.track.is_group
    return Shape("time", height=EVENTS if alone else None)


def shapes(views):
    return {name: _shape(view) for name, view in views.items()}


def place(figure, layout, views):
    """Place the views in the pixels that the bar and the inspector leave.

    `placed` has the rectangles of the views, of the ruler below the last time view of each
    column and of the borders.
    """
    layout.follow(shapes(views))
    size = tuple(map(int, figure.get_pygfx_render_area()[2:]))
    if size != layout.size:
        figure._fpl_reset_layout()  # or the frames refuse what the old canvas lacked
    placed = layout.rects(*size)
    # A window that is nearly closed has no room for some. fastplotlib takes sizes up to one
    # for shares of the canvas.
    visible = {name: rect for name, rect in placed.views.items() if min(rect[2:]) > 1}
    for name, view in views.items():
        if (name in visible) != view.visible:
            view.set_visible(name in visible)
    for name, rect in visible.items():
        foot = placed.rulers[name][3] if name in placed.rulers else 0
        views[name].place_at(rect, foot)
    return placed._replace(views=visible)


def layer_issue(panel, source, units, *, look=None, beside=None):
    """Why the overlay cannot go here, or None if it fits.

    A layout asks for the `look` that the panel is going to have, by its word, and for the
    names of what will lie on it by then.
    """
    look = look or panel.view_type.lower()
    if not isinstance(panel, Panel) or look == "path":
        return "Choose a time view"
    if not isinstance(source, Panel):
        return f"{source.type_name} needs its own view"
    track = source.track
    if track.kind == "intervals":
        return None
    if track.kind != "trace":
        return "Choose a single trace or interval bands"
    unit = units.get(track.name)
    single = len(track.labels) == 1
    if look == "image":
        axis = panel.image_axis
        if axis and single:
            if unit and axis.unit and unit != axis.unit:
                return f"{panel.name} lies on a scale in {axis.unit}"
            return None
        if single and any(panel.column_scales(panel.columns)):
            return f"The rows of {panel.name} have to lie on a scale for a trace"
    if look in ("image", "areas"):
        return f"{look.capitalize()} view accepts interval bands"
    if single and panel.track.is_group:
        return None  # with a scale of its own
    if not single or panel.track.kind != "trace" or len(panel.track.labels) != 1:
        return "Both views must contain a single trace"
    names = panel.name, *(panel.layers if beside is None else beside)
    given = next(filter(None, map(units.get, names)), None)
    if given and unit and given != unit:
        return f"Incompatible units ({given} and {unit}). Use separate views"
    return None


def check_layers(plan, views, units, *, again=False):
    """Check all requested looks and overlays before changing any plots.

    On reset, skip overlays that no longer fit, such as a line over an image that lost its
    scale when a column was hidden.
    """
    for name, look in plan.looks.items():
        if issue := views[name].look_issue(look):
            raise ValueError(issue)
    for name, tops in plan.over.items():
        look, fitting = plan.looks.get(name), []
        for top in tops:
            view, source = views[name], views[top]
            issue = layer_issue(view, source, units, look=look, beside=fitting)
            if issue is None:
                fitting.append(top)
            elif not again:
                raise ValueError(f"{top} cannot lie on top of {name}. {issue}")
        plan.over[name] = fitting
