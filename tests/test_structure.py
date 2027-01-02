"""Check the imports of every module, including those at the root of viz."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

import viz

ROOT = Path(viz.__file__).parent
# Each package or module may import from itself and from what is listed here.
# The viewer brings the plots and the controls together. The plots know nothing of the controls.
BELOW = {
    "clock": set(),
    "intervals": {"data"},
    "layout": set(),
    "style": set(),
    "data": {"style"},
    "code": {"layout", "style", "data", "views"},
    "views": {"layout", "style", "data"},
    "interface": {"layout", "style", "data", "code", "views"},
    "viewer": {"clock", "intervals", "layout", "style", "data", "code", "views", "interface"},
    "page": {"style", "viewer"},
    "project": {"data"},
    "cli": {"data", "page", "project", "viewer"},
    "__init__": {"data", "page", "viewer"},
}
FILES = sorted(path.relative_to(ROOT) for path in ROOT.rglob("*.py"))


def _nodes(tree):
    """Every node that runs, leaving out imports that only the type checker sees."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            yield from (n for child in node.orelse for n in ast.walk(child))
            continue
        yield node
        yield from _nodes(node)


def imported(path):
    """First part of the name of each viz module that this file imports at run time."""
    package = ".".join(("viz", *path.parent.parts))
    for node in _nodes(ast.parse((ROOT / path).read_text())):
        if isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), package)
            if name == "viz":
                yield from (alias.name for alias in node.names)
            elif name.startswith("viz."):
                yield name.split(".")[1]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "viz":
                    yield "__init__"
                elif alias.name.startswith("viz."):
                    yield alias.name.split(".")[1]


def owner(path):
    return path.with_suffix("").parts[0]


def test_every_package_and_module_has_its_place():
    assert set(map(owner, FILES)) == BELOW.keys()


@pytest.mark.parametrize("path", FILES, ids=str)
def test_imports_only_reach_down(path):
    here = owner(path)
    assert not set(imported(path)) - {here} - BELOW[here]
