"""The sizes of what a view draws: factors to drag, and the list of looks that few change."""

import math
from functools import partial

from ..style.scales import bounded
from .pickers import FOOT, Popup

LINE = 30  # from one look to the next
DRAGGED = 0.25, 4.0  # how far a drag changes the size of a mark


def written(name, value):
    """A factor as its control shows it. An opacity is a share."""
    return f"{value:.2g}{'×' * (name != 'opacity')}"


def factor(widgets, name, marks, x, y, width):
    """One factor, which is 1 as long as it is automatic. Return a new one, or None."""
    value, share = getattr(marks, name), name == "opacity"

    def move(held, pixels):
        if share:
            new = bounded(held + pixels / 140, held, 0.1, 1.0)
        else:
            new = bounded(held * math.exp(pixels / 80), held, *DRAGGED)
        return 1.0 if abs(new - 1) < 0.04 else new

    own = value != 1
    text = written(name, value) if own else ""
    changed, new = widgets.knob(
        name.capitalize(), name, text, value, move, x, y, width, own=own
    )
    if changed and new is None:
        return 1.0
    return new if changed and 0 < new <= (1 if share else math.inf) else None


class Style(Popup):
    """Shape, sizes and opacity of a view, the names of its intervals or the axes of its path."""

    width = 224

    def __init__(self, ui, view, rect, named):
        super().__init__(ui, ("style", view.name), view, rect)
        self._named = named  # whether its intervals have names anywhere
        lines = len(view.sizes) + len(self.switches(ui.viewer, view, named))
        self.height = 10 + LINE * lines + FOOT

    @staticmethod
    def switches(viewer, view, named):
        """What is on or off: its text, its role, whether it is on and how to set it."""
        if view.state is not None:
            apply = partial(viewer.set_state_space, view.name, **view.state.options)
            equal = view.state.options["equal_aspect"]
            return [("Equal axes", "equal", equal, lambda on: apply(equal_aspect=on))]
        if named:
            return [("Names", "names", view.named, partial(setattr, view, "named"))]
        return []

    @classmethod
    def told(cls, viewer, view, named):
        """What there is to set, and what of it is not automatic, in words."""
        names = [name.capitalize() for name in view.sizes]
        own = []
        for name in view.sizes:
            value = getattr(view.marks, name)
            if value != getattr(type(view.marks), name):
                shape = name == "shape"
                own.append(
                    value.capitalize()
                    if shape
                    else f"{name.capitalize()} {written(name, value)}"
                )
        for text, _, on, _ in cls.switches(viewer, view, named):
            names.append(text)
            if not on:
                own.append(f"{text} off")
        return names, own

    def draw(self, x, y):
        w, viewer, view = self.ui.widgets, self.ui.viewer, self.view
        left, at, room = x + 8, y + 20, self.width - 16
        for name in view.sizes:
            if name == "shape":
                shapes = view.marks.shapes
                texts = [shape.capitalize() for shape in shapes]
                now = shapes.index(view.marks.shape)
                chosen = w.choice("shape", texts, now, left, at, room)
                new = None if chosen is None else shapes[chosen]
            else:
                new = factor(w, name, view.marks, left, at, room)
            if new is not None:
                viewer._set_marks(view, **{name: new})
            at += LINE
        switches = self.switches(viewer, view, self._named)
        for text, role, on, set_on in switches:
            if w.switch(text, role, on, left + 7, at, room - 14):
                set_on(not on)
            at += LINE
        foot = y + self.height - FOOT
        w.line(x + 1, foot, self.width - 2)
        _, own = self.told(viewer, view, self._named)
        if w.button("Auto", "auto", left, foot + 18, 52, on=not own):
            usual = type(view.marks)
            viewer._set_marks(view, **{name: getattr(usual, name) for name in view.sizes})
            for _, _, on, set_on in switches:
                if not on:
                    set_on(True)
