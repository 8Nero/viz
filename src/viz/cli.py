"""The `viz` command: list the sessions of a NeuroBlueprint project, or open one."""

import argparse
import sys
import warnings
from pathlib import Path

from .data.blueprint import TREES, level, load_session, load_subject, trees
from .viewer import run, show


def arguments():
    parser = argparse.ArgumentParser(
        prog="viz",
        description="Open a session of a NeuroBlueprint project. "
        "Without a session, list those of the subject. Without a subject, list the subjects.",
    )
    parser.add_argument("sub", nargs="?", help="the subject, such as 23 for sub-023")
    parser.add_argument("ses", nargs="?", help="the session, such as 2 for ses-02")
    parser.add_argument(
        "--project",
        type=Path,
        help=f"the folder with {' or '.join(TREES)}. By default the nearest one around here",
    )
    parser.add_argument(
        "--window", nargs=2, type=float, metavar=("START", "STOP"), help="the first view in s"
    )
    parser.add_argument("--only", nargs="+", metavar="NAME", help="show just these inputs")
    parser.add_argument(
        "--allow-pickle",
        action="store_true",
        help="also read files from before Pynapple 0.12. They can run code, so be sure of them",
    )
    return parser


def nearest_project(folder):
    """The folder, or the closest one around it, that has the data of a project."""
    for path in (folder, *folder.parents):
        if any((path / name).is_dir() for name in TREES):
            return path
    raise FileNotFoundError(
        f"No {' or '.join(TREES)} folder in or around {folder}. Pass --project"
    )


def tell(message, *_):
    """Print a warning without the line of code behind it."""
    print(f"viz: {message}", file=sys.stderr)


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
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
            else:
                names = [f"ses-{value}" for value in load_subject(project, args.sub)]
            print("\n".join(names) or f"Nothing in {project}")
            return
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            # Only the developers of other packages can act on theirs.
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.showwarning = tell
            session = load_session(project, args.sub, args.ses, allow_pickle=args.allow_pickle)
        unknown = set(args.only or ()) - set(session)
        if unknown or not session:
            problem = f"There is no {' or '.join(sorted(unknown))}. " if unknown else ""
            told = ", ".join(session) or "nothing to show"
            sys.exit(f"viz: {problem}The session has: {told}")
        show({name: session[name] for name in args.only or session}, **window)
    except (OSError, ValueError) as exc:
        sys.exit(f"viz: {exc}")
    run()
