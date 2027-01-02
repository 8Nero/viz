"""The docs list each public name and every example, and the workflow every test file."""

import inspect
import re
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


@pytest.mark.parametrize("page", ["docs/examples.md", "examples/README.md"])
def test_every_example_is_listed(page):
    links = re.findall(r"\[\w+\.py\]\((\S+)\)", (ROOT / page).read_text())
    listed = {
        link.removeprefix("https://github.com/8Nero/viz/blob/main/examples/") for link in links
    }
    assert listed | {"recordings/download.py"} == {
        path.relative_to(ROOT / "examples").as_posix()
        for path in (ROOT / "examples").rglob("*.py")
    }


def test_every_test_file_runs_once_on_github():
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    listed = re.findall(r"tests/(test_\w+\.py)", workflow)
    assert sorted(listed) == sorted(path.name for path in (ROOT / "tests").glob("test_*.py"))
