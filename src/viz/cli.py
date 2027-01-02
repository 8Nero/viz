"""The `viz` command: print what a NeuroBlueprint project has, or open a session."""

import argparse
import os
import sys
import warnings
from fnmatch import fnmatchcase
from pathlib import Path

from .data.blueprint import TREES, level, load_session, trees
from .data.inputs import Image, Raster
from .data.video import Video
from .page import Page
from .project import tree
from .viewer import run, show


def arguments():
    parser = argparse.ArgumentParser(
        prog="viz",
        description="Open a session of a NeuroBlueprint project. "
        "Without a session, print the folders of the subject. Without a subject, list the subjects.",
    )
    parser.add_argument("sub", nargs="?", help="the subject, such as 23 for sub-023")
    parser.add_argument("ses", nargs="?", help="the session, such as 2 for ses-02")
    parser.add_argument(
        "--project",
        type=Path,
        help=f"the folder with {' or '.join(TREES)}. By default the nearest one around here, else that in the variable VIZ_PROJECT",
    )
    parser.add_argument(
        "--window", nargs=2, type=float, metavar=("START", "STOP"), help="the first view in s"
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="show just these inputs. A pattern in quotes finds several, such as '*units'",
    )
    parser.add_argument(
        "--without", nargs="+", metavar="NAME", help="leave out these inputs, also by pattern"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the inputs of the session with their type and times, and open no window",
    )
    parser.add_argument(
        "--web", action="store_true", help="open the session in a browser instead of a window"
    )
    return parser


def nearest_project(folder):
    """The folder, or the closest one around it, that has the data of a project."""
    for path in (folder, *folder.parents):
        if any((path / name).is_dir() for name in TREES):
            return path
    if os.environ.get("VIZ_PROJECT"):
        return Path(os.environ["VIZ_PROJECT"])
    raise FileNotFoundError(
        f"No {' or '.join(TREES)} folder in or around {folder}. Pass --project or set VIZ_PROJECT"
    )


def tell(message, *_):
    """Print a warning without the line of code behind it."""
    print(f"viz: {message}", file=sys.stderr)


def choose(names, only, without):
    """The names to show, in their order, and the wishes that match none of them."""

    def matches(name, wishes):
        return any(name == wish or fnmatchcase(name, wish) for wish in wishes)

    wishes = [*(only or ()), *(without or ())]
    unknown = [wish for wish in wishes if not any(matches(name, [wish]) for name in names)]
    kept = [name for name in names if only is None or matches(name, only)]
    return [name for name in kept if not matches(name, without or ())], unknown


def describe(session):
    """A line for each input of a session: its name, its type and its first and last time."""
    wide = max(map(len, session), default=0)
    for name, item in session.items():
        data = item.data if isinstance(item, (Image, Raster)) else item
        if isinstance(data, Video):
            times = data.t[[0, -1]]
        else:
            support = data.time_support
            times = (support.start[0], support.end[-1]) if len(support) else ()
        span = "  {:.2f} to {:.2f} s".format(*times) if len(times) else ""
        yield f"{name:<{wide}}  {type(data).__name__:<11}{span}".rstrip()


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
    if args.list and args.ses is None:
        parser.error("--list needs a subject and a session")
    window = {}
    if args.window:
        start, stop = args.window
        if not start < stop:
            parser.error("--window needs a start before its stop")
        window = {"center": (start + stop) / 2, "span": stop - start}
    try:
        project = args.project or nearest_project(Path.cwd())
        if args.ses is None:
            if args.sub is None:
                names = [f"sub-{value}" for value in level(trees(project), "sub")]
                print("\n".join(names) or f"Nothing in {project}")
            else:
                print(tree(project, args.sub))
            return
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            # Only the developers of other packages can act on theirs.
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.showwarning = tell
            session = load_session(project, args.sub, args.ses)
        names, unknown = choose(session, args.only, args.without)
        if unknown or not names:
            problem = f"There is no {' or '.join(unknown)}. " if unknown else ""
            if session and not names and not unknown:
                problem = "Nothing is left to show. "
            told = ", ".join(session) or "nothing to show"
            sys.exit(f"viz: {problem}The session has: {told}")
        chosen = {name: session[name] for name in names}
        if args.list:
            print("\n".join(describe(chosen)))
            return
        page = Page() if args.web else None
        (page.show if page else show)(chosen, **window)
    except (ImportError, OSError, ValueError) as exc:
        sys.exit(f"viz: {exc}")
    if page is None:
        run()
    else:
        print(f"{page.address}  Press Ctrl C to end", flush=True)
        page.run(browser=True)
