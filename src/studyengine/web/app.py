"""Local server for the study site.

Learning logic (grading, reviews, mastery, plan) runs in the browser engine, the same code the public site uses.
This server only adds what a browser can't do on its own, on your machine:

- serves the site and the course data (/data/library.json, /data/zips/...)
- exercises: your code in workspace/ (edit it in your editor) and running the tests
- the textbook PDF
- the optional AI tutor (needs ANTHROPIC_API_KEY)
- progress sync, using the same protocol as the public site's sync function (functions/api/sync/[key].js),
  stored in progress/sync.db. Set STUDY_SYNC_URL to use the public site's sync instead.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import exercises as ex
from ..content import ContentError, LoadedBook, load_library
from ..static_build import library_json
from ..tutor import TutorBackend, make_tutor
from .sync_local import SyncStore

STATIC = Path(__file__).parent / "static"


class CodeIn(BaseModel):
    code: str = Field(max_length=200_000)


class TutorIn(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=8000)
    context: str = Field(default="", max_length=8000)


class _Context:
    """The browser engine builds the tutor context (it knows what you've attempted)."""

    def __init__(self, text: str):
        self.text = text

    def render(self) -> str:
        return self.text


def create_app(repo: Path, tutor: TutorBackend | None = None, sync_db: Path | None = None) -> FastAPI:
    books_dir = repo / "books"
    workspace = repo / "workspace"
    tut = tutor or make_tutor(repo)
    sync = SyncStore(sync_db or repo / "progress" / "sync.db")
    app = FastAPI(title="Textbook Study (local)", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.middleware("http")
    async def revalidate(request: Request, call_next):
        # The site's JS files import each other: a browser must never mix a cached old file with a new one,
        # so it checks for a newer version on every load (cheap: unchanged files answer 304).
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

    def library() -> dict[str, LoadedBook]:
        try:
            return load_library(books_dir)
        except ContentError as e:
            raise HTTPException(500, "Content problems:\n" + "\n".join(e.problems)) from None

    def exercise(book: str, exercise_id: str):
        b = library().get(book)
        if b is None or exercise_id not in b.exercises:
            raise HTTPException(404, f"unknown exercise {book}/{exercise_id}")
        return b.exercises[exercise_id]

    # ------------------------------------------------------------------ course data
    @app.get("/data/library.json")
    def data():
        return JSONResponse(library_json(repo), headers={"Cache-Control": "no-store"})

    @app.get("/data/zips/{book}/{name}")
    def zip_pack(book: str, name: str):
        if not name.endswith(".zip"):
            raise HTTPException(404)
        e = exercise(book, name[:-4])
        return Response(ex.pack_zip(e), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/data/exercises/{book}/{name}")
    def exercise_tests(book: str, name: str):
        if not name.endswith(".json"):
            raise HTTPException(404)
        return {"files": ex.test_files(exercise(book, name[:-5]))}

    # ------------------------------------------------------------------ local extras
    @app.get("/api/local/status")
    def status():
        return {"local": True, "tutor_available": tut.available, "sync_url": os.environ.get("STUDY_SYNC_URL", "").rstrip("/")}

    @app.get("/api/local/books/{book}/exercises/{exercise_id}/code")
    def get_code(book: str, exercise_id: str):
        e = exercise(book, exercise_id)
        sol = ex.ensure_solution(workspace, book, e)
        return {"code": sol.read_text(encoding="utf-8"), "solution_path": str(sol.relative_to(repo))}

    @app.put("/api/local/books/{book}/exercises/{exercise_id}/code")
    def put_code(book: str, exercise_id: str, body: CodeIn):
        e = exercise(book, exercise_id)
        ex.ensure_solution(workspace, book, e).write_text(body.code, encoding="utf-8")
        return {"ok": True}

    @app.post("/api/local/books/{book}/exercises/{exercise_id}/run")
    def run(book: str, exercise_id: str, body: CodeIn):
        e = exercise(book, exercise_id)
        sol = ex.ensure_solution(workspace, book, e)
        sol.write_text(body.code, encoding="utf-8")
        r = ex.run(e, sol.parent)
        return {"passed": r.passed, "total": r.total, "all_passed": r.all_passed, "timed_out": r.timed_out,
                "output": r.output, "tests": [{"name": t.name, "passed": t.passed, "message": t.message} for t in r.tests]}

    @app.get("/api/books/{book}/pdf")
    def pdf(book: str):
        b = library().get(book)
        if b is None or not b.book.pdf:
            raise HTTPException(404, "no PDF configured for this book")
        path = (b.root / b.book.pdf).resolve()
        if not path.is_relative_to(b.root.resolve()) or not path.is_file():
            raise HTTPException(404, "PDF not found; put it at books/<book>/" + b.book.pdf)
        return FileResponse(path, media_type="application/pdf")

    @app.post("/api/tutor")
    async def tutor_chat(body: TutorIn):
        conv = body.conversation_id or str(uuid.uuid4())

        async def events():
            yield f"event: meta\ndata: {json.dumps({'conversation_id': conv, 'backend': tut.name})}\n\n"
            try:
                async for chunk in tut.stream(conv, body.message, _Context(body.context)):
                    yield f"data: {json.dumps({'text': chunk})}\n\n"
            except Exception as e:  # surface backend failures in the chat instead of a dead stream
                yield f"data: {json.dumps({'text': f'(tutor unavailable: {type(e).__name__}: {e})'})}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ sync (same protocol as the public site)
    @app.api_route("/api/sync/{key}", methods=["GET", "PUT", "OPTIONS"])
    async def sync_route(key: str, request: Request):
        status_code, payload = sync.handle(request.method, key, await request.body())
        if status_code == 204:
            return Response(status_code=204, headers=SyncStore.CORS)
        return JSONResponse(payload, status_code=status_code, headers={"Cache-Control": "no-store", **SyncStore.CORS})

    # ------------------------------------------------------------------ the site
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return FileResponse(STATIC / "icon.svg", media_type="image/svg+xml")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith(("api/", "data/")):
            raise HTTPException(404)
        return FileResponse(STATIC / "index.html")

    return app
