"""The folders of viz build on each other in one direction."""

import ast
from pathlib import Path

import pytest

import viz

ROOT = Path(viz.__file__).parent
# Each folder may import from itself and from what is listed here.
BELOW = {
    "style": set(),
    "data": {"style"},
    "views": {"style", "data"},
    "interface": {"style", "data", "views", "code"},
}


def imported(path):
    """First part of the name of each viz module that this file imports."""
    package = path.relative_to(ROOT).parent.parts
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[: len(package) + 1 - node.level]
            parts = (*base, *(node.module or "").split(".")) if node.module else base
            yield from [parts[0]] if parts else [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module.split(".")[0] == "viz":
            yield (node.module.split(".") + [node.names[0].name])[1]
        elif isinstance(node, ast.Import):
            yield from (a.name for a in node.names if a.name.split(".")[0] == "viz")


def test_every_folder_has_its_place():
    folders = {path.parent.name for path in ROOT.glob("*/*.py")}
    assert folders == BELOW.keys()


@pytest.mark.parametrize("folder", BELOW)
def test_a_folder_only_imports_what_lies_below_it(folder):
    allowed = BELOW[folder] | {folder}
    wrong = {
        f"{path.relative_to(ROOT)} imports {name}"
        for path in (ROOT / folder).glob("*.py")
        for name in imported(path)
        if name not in allowed
    }
    assert not wrong
