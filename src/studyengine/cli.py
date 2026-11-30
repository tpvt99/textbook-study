"""`study` command line: the terminal side of the same backend the website uses."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .content import ContentError, load_library
from .service import Paths, StudyService
from .store import Store


def find_repo(start: Path | None = None) -> Path:
    if env := os.environ.get("STUDY_ROOT"):
        return Path(env).resolve()
    here = (start or Path.cwd()).resolve()
    for p in (here, *here.parents):
        if (p / "books").is_dir() and (p / "pyproject.toml").is_file():
            return p
    sys.exit("could not find the study repo (a folder with books/ and pyproject.toml); set STUDY_ROOT")


def make_service(repo: Path) -> StudyService:
    paths = Paths.from_repo(repo)
    return StudyService(load_library(paths.books), Store(paths.db), paths)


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


def cmd_status(repo: Path, args) -> int:
    svc = make_service(repo)
    if args.json:
        print(json.dumps({"books": svc.books_summary(), "stats": svc.stats()}, indent=2, default=str))
        return 0
    st = svc.stats()
    print(f"streak: {st['streak']} day(s)   due now: {st['due_now']}   due today: {st['due_today']}")
    for b in svc.books_summary():
        print(f"\n{b['title']}  ({b['mastered']}/{b['topics']} mastered)")
        for t in svc.graph(b["slug"])["topics"]:
            mark = {"mastered": "✔", "practising": "◐", "learning": "…", "available": "○", "locked": "·"}[t["status"]]
            lesson = "" if t["has_lesson"] else "  (no lesson yet)"
            print(f"  {mark} {t['id']:<32} {t['status']:<11}{lesson}")
        nxt = st["next_topic"].get(b["slug"])
        print(f"  next: {nxt or '—'}")
    return 0


def cmd_due(repo: Path, args) -> int:
    svc = make_service(repo)
    q = svc.review_queue()
    if args.json:
        print(json.dumps(q, indent=2))
        return 0
    if not q:
        print("Nothing due. 🎉")
    for c in q:
        print(f"[{c['topic']}] {c['front']}")
    return 0


def cmd_ics(repo: Path, args) -> int:
    svc = make_service(repo)
    out = Path(args.output)
    out.write_text(svc.ics(), encoding="utf-8", newline="")
    print(f"wrote {out} — import it into Google Calendar / TickTick / Apple Calendar")
    return 0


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
    s = sub.add_parser("status", help="streak, due cards and topic map")
    s.add_argument("--json", action="store_true")
    d = sub.add_parser("due", help="list the review queue")
    d.add_argument("--json", action="store_true")
    i = sub.add_parser("ics", help="export the study plan as an .ics calendar file")
    i.add_argument("-o", "--output", default="study-plan.ics")
    sv = sub.add_parser("serve", help="run the website")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--i-know-this-is-exposed", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    repo = find_repo()
    return {"validate": cmd_validate, "status": cmd_status, "due": cmd_due, "ics": cmd_ics,
            "serve": cmd_serve}[args.cmd](repo, args)


if __name__ == "__main__":
    raise SystemExit(main())
