"""`study` command line: the terminal side of the same backend the website uses."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .content import ContentError, load_library


def find_repo(start: Path | None = None) -> Path:
    if env := os.environ.get("STUDY_ROOT"):
        return Path(env).resolve()
    here = (start or Path.cwd()).resolve()
    for p in (here, *here.parents):
        if (p / "books").is_dir() and (p / "pyproject.toml").is_file():
            return p
    sys.exit("could not find the study repo (a folder with books/ and pyproject.toml); set STUDY_ROOT")


def cmd_validate(repo: Path, _args) -> int:
    try:
        lib = load_library(repo / "books")
    except ContentError as e:
        print("Content problems:", file=sys.stderr)
        for p in e.problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    for b in lib.values():
        print(f"ok  {b.slug}: {len(b.topics)} topics, {len(b.lessons)} lessons, "
              f"{len(b.cards)} cards, {len(b.exercises)} exercises")
    return 0


def cmd_test(repo: Path, args) -> int:
    """Run an exercise's tests on your workspace solution (same isolated runner as the website's Submit)."""
    from . import exercises as ex

    lib = load_library(repo / "books")
    matches = [(b, e) for b in lib.values() for eid, e in b.exercises.items()
               if eid == args.exercise and (args.book is None or b.slug == args.book)]
    if not matches:
        known = ", ".join(sorted(eid for b in lib.values() for eid in b.exercises))
        print(f"unknown exercise {args.exercise!r}; known: {known}", file=sys.stderr)
        return 2
    b, e = matches[0]
    sol = ex.ensure_solution(repo / "workspace", b.slug, e)
    r = ex.run(e, sol.parent)
    for t in r.tests:
        print(f"{'PASS' if t.passed else 'FAIL'}  {t.name}" + (f"\n      {t.message}" if t.message and not t.passed else ""))
    print(f"\n{r.passed}/{r.total} tests passed" + (" (timed out)" if r.timed_out else "") + f"  [{sol.relative_to(repo)}]")
    if args.verbose:
        print(r.output)
    return 0 if r.all_passed else 1


def cmd_build_static(repo: Path, args) -> int:
    from .static_build import main as build_main

    argv = ["--repo", str(repo), "--out", args.output] + (["--serve", str(args.serve)] if args.serve else [])
    for slug in args.book or []:
        argv += ["--book", slug]
    return build_main(argv)


def cmd_serve(repo: Path, args) -> int:
    import uvicorn

    from .web.app import create_app

    if args.host not in ("127.0.0.1", "localhost") and not args.i_know_this_is_exposed:
        sys.exit("refusing to bind beyond localhost (exercise code runs on this machine); "
                 "pass --i-know-this-is-exposed to override")
    print(f"Study site: http://{args.host}:{args.port}")
    uvicorn.run(create_app(repo), host=args.host, port=args.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="study", description="Textbook study system")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="check every book's content")
    sv = sub.add_parser("serve", help="run the website locally (with exercise tests, PDF, tutor)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--i-know-this-is-exposed", action="store_true", help=argparse.SUPPRESS)
    te = sub.add_parser("test", help="run an exercise's tests on your workspace solution")
    te.add_argument("exercise", help="exercise id, e.g. cs01-hull-projection")
    te.add_argument("--book", help="book slug (if several books share an exercise id)")
    te.add_argument("-v", "--verbose", action="store_true", help="also print the full pytest output")
    bs = sub.add_parser("build-static", help="build the public static site")
    bs.add_argument("-o", "--output", default="dist")
    bs.add_argument("--serve", type=int, metavar="PORT", help="preview the build on this port")
    bs.add_argument("--book", action="append", metavar="SLUG", help="include only this book (repeatable)")
    args = ap.parse_args(argv)
    repo = find_repo()
    return {"validate": cmd_validate, "serve": cmd_serve, "test": cmd_test, "build-static": cmd_build_static}[args.cmd](repo, args)


if __name__ == "__main__":
    raise SystemExit(main())
