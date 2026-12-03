"""Build the public static site: the same frontend, with the study engine running in the browser.

    PYTHONPATH=src python -m studyengine.static_build --out dist            # build
    PYTHONPATH=src python -m studyengine.static_build --out dist --serve 8770   # build and preview

Only needs pyyaml and pydantic (no solvers, no server), so it runs in Cloudflare Pages' build step.
The output has no 404.html on purpose: Cloudflare Pages then serves index.html for every unknown
path, which is what this single-page app needs.
"""

from __future__ import annotations

import argparse
import http.server
import json
import shutil
from functools import partial
from pathlib import Path

from .content import load_goals, load_library
from .exercises import pack_zip, test_files

PKG = Path(__file__).parent
STATIC = PKG / "web" / "static"
STATIC_FLAG = '<script>window.STUDY_STATIC = true;</script>\n  '
APP_TAG = '<script type="module" src="/static/app.js"></script>'


def _select(lib: dict, only: list[str] | None) -> dict:
    """Keep only the requested books (one site per book); all books when `only` is empty."""
    if not only:
        return lib
    unknown = [s for s in only if s not in lib]
    if unknown:
        raise SystemExit(f"unknown book(s) {', '.join(unknown)}; available: {', '.join(lib)}")
    return {s: lib[s] for s in only}


def library_json(repo: Path, only: list[str] | None = None) -> dict:
    lib = _select(load_library(repo / "books"), only)
    books = {}
    for slug, b in lib.items():
        books[slug] = {
            "book": b.book.model_dump(mode="json"),
            "topics": [t.model_dump(mode="json") for t in b.topics.values()],
            "lessons": {tid: lesson.model_dump(mode="json") for tid, lesson in b.lessons.items()},
            "cards": {cid: c.model_dump(mode="json") for cid, c in b.cards.items()},
            "exercises": {
                eid: {"id": e.id, "topic": e.topic, "title": e.title, "readme": e.readme, "starter": e.starter,
                      "playground": e.playground, "download_url": f"/data/zips/{slug}/{eid}.zip"}
                for eid, e in b.exercises.items()
            },
        }
    rules = (repo / "tutor" / "TUTOR_RULES.md").read_text(encoding="utf-8")
    chat = repo / "tutor" / "CHAT_TUTOR_RULES.md"
    return {"books": books, "goals": load_goals(repo / "books").model_dump(mode="json"), "tutor_rules": rules,
            "chat_tutor_rules": chat.read_text(encoding="utf-8") if chat.is_file() else rules}


# The look of a one-book site, written into index.html so the first paint already has it (app.js applyTheme does
# the same at runtime; keep the two in step).
THEME_ICON = {"atlas": "icon.svg", "typeset": "icon-typeset.svg"}
THEME_FONTS = {"typeset": "https://fonts.googleapis.com/css2?family=STIX+Two+Text:ital,wght@0,400;0,600;1,400;1,600"
                          "&family=Source+Sans+3:wght@400;500;600;700&display=swap"}


def themed_index(index: str, book) -> str:
    import html
    import re
    t = book.theme if book.theme in THEME_ICON else "atlas"
    index = index.replace("<title>Study</title>", f"<title>{html.escape(book.title)}</title>", 1)
    if t == "atlas":
        return index
    index = index.replace("<body>", f'<body data-book-theme="{t}">', 1)
    index = index.replace('href="/static/icon.svg"', f'href="/static/{THEME_ICON[t]}"', 1)
    if t in THEME_FONTS:
        index = index.replace("</head>", f'  <link rel="stylesheet" href="{THEME_FONTS[t]}" data-theme-fonts="{t}">\n</head>', 1)
    brand = (f'<img src="/static/{THEME_ICON[t]}" alt="" width="30" height="30">'
             f'<span class="brand-name">{html.escape(book.title)}</span>')
    new, n = re.subn(r'(<a class="brand"[^>]*>).*?(</a>)', lambda m: m.group(1) + brand + m.group(2), index, count=1, flags=re.S)
    if n != 1:
        raise SystemExit("index.html no longer has the brand link; update static_build.themed_index")
    return new


def build(repo: Path, out: Path, only: list[str] | None = None) -> Path:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(STATIC, out / "static", ignore=shutil.ignore_patterns("__pycache__"))
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    if APP_TAG not in index:
        raise SystemExit("index.html no longer loads /static/app.js the expected way; update static_build.APP_TAG")
    index = index.replace(APP_TAG, STATIC_FLAG + APP_TAG)
    books = _select(load_library(repo / "books"), only)
    theme = next(iter(books.values())).book.theme if len(books) == 1 else "atlas"
    if len(books) == 1:
        index = themed_index(index, next(iter(books.values())).book)
    (out / "index.html").write_text(index, encoding="utf-8")
    # Cloudflare reads _headers: browsers must revalidate every file, so a new app.js is never paired with a
    # cached old module it imports (unchanged files still answer 304, so this costs almost nothing).
    (out / "_headers").write_text("/*\n  Cache-Control: no-cache\n", encoding="utf-8")
    (out / "favicon.ico").write_bytes((STATIC / THEME_ICON.get(theme, "icon.svg")).read_bytes())  # browsers that ask for /favicon.ico
    data = out / "data"
    data.mkdir(parents=True)
    lib = library_json(repo, only)
    (data / "library.json").write_text(json.dumps(lib, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    loaded = _select(load_library(repo / "books"), only)
    for slug, b in loaded.items():
        for eid, e in b.exercises.items():
            z = data / "zips" / slug / f"{eid}.zip"
            z.parent.mkdir(parents=True, exist_ok=True)
            z.write_bytes(pack_zip(e))
            t = data / "exercises" / slug / f"{eid}.json"      # for "Run tests" in the browser (Pyodide)
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(json.dumps({"files": test_files(e)}, ensure_ascii=False), encoding="utf-8")
    return out


class _SpaHandler(http.server.SimpleHTTPRequestHandler):
    """Local preview that behaves like Cloudflare Pages: unknown paths get index.html."""

    def send_head(self):
        path = Path(self.translate_path(self.path))
        if not path.exists() and not self.path.startswith(("/static/", "/data/")):
            self.path = "/index.html"
        return super().send_head()

    def log_message(self, *args):  # keep the preview quiet
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the static study site")
    ap.add_argument("--repo", default=".", help="repo root (contains books/ and tutor/)")
    ap.add_argument("--out", default="dist")
    ap.add_argument("--serve", type=int, metavar="PORT", help="serve the build on 127.0.0.1:PORT after building")
    ap.add_argument("--book", action="append", metavar="SLUG",
                    help="include only this book (repeatable). One site per book: build each with its own --book")
    args = ap.parse_args(argv)
    out = build(Path(args.repo).resolve(), Path(args.out).resolve(), args.book)
    n = len(json.loads((out / "data" / "library.json").read_text())["books"])
    print(f"built {out} ({n} book{'s' if n != 1 else ''})")
    if args.serve:
        handler = partial(_SpaHandler, directory=str(out))
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.serve), handler) as srv:
            print(f"preview: http://127.0.0.1:{args.serve}")
            srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
