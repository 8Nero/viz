"""Check the imports of every module, including those at the root of viz."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

import viz

ROOT = Path(viz.__file__).parent
# Each package or module may import from itself and from what is listed here.
# The viewer brings the plots and the controls together. Neither imports the other.
BELOW = {
    "clock": set(),
    "layout": set(),
    "style": set(),
    "data": {"style"},
    "code": {"layout", "style"},
    "views": {"layout", "style", "data"},
    "interface": {"layout", "style", "data", "code"},
    "viewer": {"clock", "layout", "style", "data", "code", "views", "interface"},
    "project": {"data"},
    "cli": {"data", "project", "viewer"},
    "__init__": {"data", "viewer"},
}
FILES = sorted(path.relative_to(ROOT) for path in ROOT.rglob("*.py"))


def imported(path):
    """First part of the name of each viz module that this file imports."""
    package = ".".join(("viz", *path.parent.parts))
    for node in ast.walk(ast.parse((ROOT / path).read_text())):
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
