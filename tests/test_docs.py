"""The docs list each public name and every example, and the workflow every test file."""

import ast
import inspect
import re
from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest

import viz

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "docs").rglob("*.md"))
MEMBERS = {f"Viewer.{name}": vars(viz.Viewer)[name] for name in vars(viz.Viewer)}
PUBLIC = {name: getattr(viz, name) for name in viz.__all__}
PUBLIC |= {name: member for name, member in MEMBERS.items() if "._" not in name}


def test_the_reference_has_every_public_name_once():
    text = "\n".join(page.read_text() for page in PAGES)
    listed = re.findall(r"^::: viz\.(\S+)$", text, flags=re.MULTILINE)
    assert sorted(listed) == sorted(PUBLIC)


@pytest.mark.parametrize("name", PUBLIC)
def test_a_public_name_is_described(name):
    # A dataclass without a docstring gets its signature as one.
    text = inspect.cleandoc(PUBLIC[name].__doc__ or "")
    assert text and not text.startswith(f"{name}(")


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_links_to_the_repository_lead_to_files(page):
    links = re.findall(r"github\.com/8Nero/viz/blob/main/([^)#\s]+)", page.read_text())
    assert not [path for path in links if not (ROOT / path).exists()]


@pytest.mark.parametrize("page, folder", [("basics", "basics"), ("use-cases", "recordings")])
def test_every_example_is_in_the_docs(page, folder):
    text = (ROOT / "docs" / f"{page}.md").read_text()
    listed = re.findall(rf"\[(\w+\.py)\]\(\S+/examples/{folder}/\1\)", text)
    scripts = {path.name for path in (ROOT / "examples" / folder).glob("*.py")}
    included = re.findall(rf'^--8<-- "examples/{folder}/(\w+\.py)"$', text, flags=re.MULTILINE)
    scripts -= {"download.py", "tour.py"}  # what the others import
    assert sorted({*listed} - {"tour.py"}) == sorted(included) == sorted(scripts)


def test_the_basic_examples_use_every_public_call_and_option():
    used = set()
    for path in (ROOT / "examples/basics").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            used |= {getattr(node, name, None) for name in ("attr", "arg")}
            used |= {node.value} if isinstance(getattr(node, "value", None), str) else set()
    calls = {name for name in dir(viz.Viewer) if not name.startswith("_")}
    inputs = {name for name, value in vars(viz).items() if is_dataclass(value)}
    options = {
        field.name for name in inputs for field in fields(getattr(viz, name)) if field.init
    }
    # What only reads the state, ends the viewer, or says the same in another way.
    left = {"edits", "error", "focused", "frame_indices", "maximized", "selected_contacts"}
    left |= {"unsaved", "close", "quit", "reload"}
    positional = {"data", "x", "y", "z", "path"}
    positional |= {"name", "contact_ids", "positions", "shank_ids", "shanks"}
    assert calls | inputs | options <= used | left | positional


def test_every_test_file_runs_once_on_github():
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    listed = re.findall(r"tests/(test_\w+\.py)", workflow)
    assert sorted(listed) == sorted(path.name for path in (ROOT / "tests").glob("test_*.py"))
